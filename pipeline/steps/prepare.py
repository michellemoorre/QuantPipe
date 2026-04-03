from __future__ import annotations

import math
from typing import Any

import torch
import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.train_runtime import SpinQuantTrainRuntime, TrainableParametersSpec


def prepare_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    method = config.get("method")
    if method == "spinquant":
        _prepare_spinquant(context, config, artifacts)
        return
    if method == "kill_exp_fg":
        _prepare_kill_exp_fg(context, config, artifacts)
        return
    raise ValueError(f"Unsupported prepare.method: {method}")


class _KillExpFGNonlinearity:
    _SUPPORTED = {
        "identity",
        "relu",
        "gelu",
        "silu",
        "tanh",
        "sigmoid",
        "square",
        "abs",
        "asinh",
        "x_abs",
        "sin",
        "log1p_abs",
    }

    def __init__(self, name: str):
        canonical = name.lower()
        if canonical not in self._SUPPORTED:
            supported = ", ".join(sorted(self._SUPPORTED))
            raise ValueError(
                f"Unsupported kill_exp_fg nonlinearity: {name}. Supported: {supported}"
            )
        self.name = canonical

    def __call__(self, x):
        import torch
        import torch.nn.functional as F

        if self.name == "identity":
            return x
        if self.name == "relu":
            return F.relu(x)
        if self.name == "gelu":
            return F.gelu(x)
        if self.name == "silu":
            return F.silu(x)
        if self.name == "tanh":
            return torch.tanh(x)
        if self.name == "sigmoid":
            return torch.sigmoid(x)
        if self.name == "square":
            return x.square()
        if self.name == "abs":
            return x.abs()
        if self.name == "asinh":
            return torch.asinh(x)
        if self.name == "x_abs":
            return x * x.abs()
        if self.name == "sin":
            return torch.sin(x)
        return torch.log1p(x.abs())


class _KillExpFGWeightParametrization(torch.nn.Module):
    def __init__(self, out_features: int, projector_dim: int, *, dtype, device):
        super().__init__()
        self.B = torch.nn.Parameter(
            torch.zeros(
                out_features,
                projector_dim,
                dtype=dtype,
                device=device,
            )
        )

    def forward(self, base_weight):
        import torch

        return torch.cat((base_weight, self.B), dim=1)


def _make_projector(
    in_features: int,
    projector_dim: int,
    *,
    seed: int,
    dtype,
    device,
):
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    base = torch.randn(in_features, projector_dim, generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(base, mode="reduced")
    scale = 1.0 / math.sqrt(max(projector_dim, 1))
    return (q * scale).to(device=device, dtype=dtype)


def _kill_exp_fg_pre_hook(module, inputs):
    import torch

    x = inputs[0]
    base_in_features = module._kill_exp_fg_base_in_features
    if x.shape[-1] == module.in_features:
        return inputs
    if x.shape[-1] != base_in_features:
        raise RuntimeError(
            f"kill_exp_fg expected last dim {base_in_features} or {module.in_features}, "
            f"got {x.shape[-1]}"
        )
    projected = torch.matmul(x, module.kill_exp_fg_projector)
    expanded = torch.cat(
        (x, module.kill_exp_fg_nonlinearity(projected)),
        dim=-1,
    )
    if len(inputs) == 1:
        return (expanded,)
    return (expanded, *inputs[1:])


def _iter_named_linear_modules(module):
    import torch

    for name, child in module.named_modules():
        if isinstance(child, torch.nn.Linear):
            yield name, child


def _adapt_linear_to_kill_exp_fg(
    module,
    *,
    projector_dim: int,
    nonlinearity: _KillExpFGNonlinearity,
    trainable_projector: bool,
    seed: int,
) -> None:
    import torch
    from torch.nn.utils import parametrize

    if hasattr(module, "_kill_exp_fg_hook_handle"):
        raise RuntimeError("kill_exp_fg adapter already registered on module")

    base_in_features = int(module.in_features)
    old_weight = module.weight.detach()
    old_out_features = int(module.out_features)
    module.weight.requires_grad_(False)
    module.kill_exp_fg_weight_adapter = _KillExpFGWeightParametrization(
        old_out_features,
        projector_dim,
        dtype=old_weight.dtype,
        device=old_weight.device,
    )
    parametrize.register_parametrization(
        module,
        "weight",
        module.kill_exp_fg_weight_adapter,
        unsafe=True,
    )
    module.in_features = base_in_features + projector_dim
    module._kill_exp_fg_base_in_features = base_in_features
    module._kill_exp_fg_projector_dim = projector_dim
    module.kill_exp_fg_projector = torch.nn.Parameter(
        _make_projector(
            base_in_features,
            projector_dim,
            seed=seed,
            dtype=old_weight.dtype,
            device=old_weight.device,
        ),
        requires_grad=trainable_projector,
    )
    module.kill_exp_fg_nonlinearity = nonlinearity
    module._kill_exp_fg_hook_handle = module.register_forward_pre_hook(_kill_exp_fg_pre_hook)


def _prepare_kill_exp_fg(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("prepare step requires model in runtime state.")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for prepare.") from exc

    projector_dim = int(
        config.get(
            "projector_dim",
            config.get("adapter_dim", config.get("expansion_dim", 0)),
        )
    )
    if projector_dim <= 0:
        raise ValueError("kill_exp_fg requires a positive projector_dim")

    trainable_projector = bool(config.get("trainable_projector", True))
    nonlinearity_name = str(config.get("nonlinearity", "gelu"))
    nonlinearity = _KillExpFGNonlinearity(nonlinearity_name)
    exclude = {str(name) for name in (config.get("exclude_modules") or [])}
    if bool(config.get("exclude_lm_head", True)):
        exclude.add("lm_head")

    adapted_names: list[str] = []
    handles = []
    projector_specs: dict[str, dict[str, Any]] = {}
    trainable_names: list[str] = []

    log.info(
        "method: kill_exp_fg  |  "
        f"projector_dim: {projector_dim}  |  "
        f"nonlinearity: {nonlinearity.name}  |  "
        f"trainable_projector: {trainable_projector}"
    )

    for index, (name, module) in enumerate(_iter_named_linear_modules(model)):
        if name in exclude:
            continue
        _adapt_linear_to_kill_exp_fg(
            module,
            projector_dim=projector_dim,
            nonlinearity=nonlinearity,
            trainable_projector=trainable_projector,
            seed=context.seed + index,
        )
        adapted_names.append(name)
        handles.append(module._kill_exp_fg_hook_handle)
        trainable_names.append(f"{name}.kill_exp_fg_weight_adapter.B")
        if trainable_projector:
            trainable_names.append(f"{name}.kill_exp_fg_projector")
        projector_specs[name] = {
            "base_in_features": int(module._kill_exp_fg_base_in_features),
            "expanded_in_features": int(module.in_features),
            "out_features": int(module.out_features),
            "projector_dim": projector_dim,
        }

    if not adapted_names:
        raise ValueError("kill_exp_fg did not find any torch.nn.Linear modules to adapt")

    meta = {
        "method": "kill_exp_fg",
        "nonlinearity": nonlinearity.name,
        "projector_dim": projector_dim,
        "trainable_projector": trainable_projector,
        "adapted_modules": adapted_names,
        "exclude_modules": sorted(exclude),
        "modules": projector_specs,
    }
    context.write_json(artifacts.step_dir / "adapter_meta.json", meta)
    context.state["objects"]["kill_exp_fg_hooks"] = handles
    context.state["objects"]["trainable_parameters"] = TrainableParametersSpec(
        names=trainable_names,
        stiefel_names=[],
    )
    context.state["objects"]["kill_exp_fg"] = {
        "nonlinearity": nonlinearity.name,
        "projector_dim": projector_dim,
        "trainable_projector": trainable_projector,
        "adapted_modules": adapted_names,
    }
    artifacts.metrics["method"] = "kill_exp_fg"
    artifacts.metrics["nonlinearity"] = nonlinearity.name
    artifacts.metrics["projector_dim"] = projector_dim
    artifacts.metrics["trainable_projector"] = trainable_projector
    artifacts.metrics["adapted_modules"] = len(adapted_names)
    artifacts.metrics["excluded_modules"] = len(exclude)

    # Keep parameters materialized on the adapted Linear itself so later QLIP hooks
    # observe expanded activations and expanded weights without touching quantize.py.
    for _, module in _iter_named_linear_modules(model):
        if hasattr(module, "kill_exp_fg_projector"):
            assert isinstance(module.kill_exp_fg_projector, torch.nn.Parameter)


def _prepare_spinquant(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    method = "spinquant"

    model = context.state.get("model")
    if model is None:
        raise RuntimeError("prepare step requires model in runtime state.")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for prepare.") from exc

    from pipeline.rotations import (
        apply_r1_rotation,
        build_r2_rotations,
        fuse_layer_norms,
        generate_orthogonal_matrix,
        register_down_proj_hadamard_hooks,
    )

    fuse_norms = config.get("fuse_norms", True)
    rotations_cfg = config.get("rotations") or {}
    online_hadamard = config.get("online_hadamard", True)
    residual_mode = config.get("residual_mode", "runtime_hooks")

    if not fuse_norms:
        raise ValueError("SpinQuant prepare requires fuse_norms: true for equivalence.")

    # --- Norm fusion --------------------------------------------------------
    log.info("fusing layer norms into adjacent linears ...")
    fuse_layer_norms(model)

    if config.get("trainable", False):
        _setup_trainable_r1(model, context, config, rotations_cfg, artifacts)
        return

    _prepare_inference_spinquant(
        model=model,
        context=context,
        config=config,
        artifacts=artifacts,
        rotations_cfg=rotations_cfg,
        online_hadamard=online_hadamard,
        residual_mode=residual_mode,
    )


def _prepare_inference_spinquant(
    *,
    model: Any,
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
    rotations_cfg: dict[str, Any],
    online_hadamard: bool,
    residual_mode: str,
) -> None:
    import torch

    r1_cfg = rotations_cfg.get("r1")
    if not r1_cfg:
        log.info(
            f"method: {config.get('method')}  |  fuse_norms: {config.get('fuse_norms', True)}  |  "
            "baseline_only: true"
        )
        log.info("no rotations.r1 configured; leaving model in fused-only baseline state")
        context.state["objects"]["spinquant_runtime_r1_hooks"] = None
        context.state["objects"]["down_proj_hadamard_hooks"] = None
        artifacts.metrics["rotation_mode"] = None
        artifacts.metrics["residual_mode"] = None
        artifacts.metrics["apply_r2"] = False
        artifacts.metrics["apply_r4"] = False
        artifacts.metrics["online_hadamard"] = False
        artifacts.metrics["method"] = config.get("method")
        artifacts.metrics["fuse_norms"] = config.get("fuse_norms", True)
        return

    # --- R1 rotation --------------------------------------------------------
    r2_cfg = (rotations_cfg.get("r2") or {}) if rotations_cfg else {}
    apply_r2 = bool(r2_cfg.get("enabled", True))
    apply_r4 = bool(config.get("apply_r4", True))
    log.info(
        f"method: {config.get('method')}  |  fuse_norms: {config.get('fuse_norms', True)}  |  "
        f"online_hadamard: {online_hadamard}  |  residual_mode: {residual_mode}  |  "
        f"apply_r2: {apply_r2}  |  apply_r4: {apply_r4}"
    )

    mode = r1_cfg["mode"]
    hidden_size = model.config.hidden_size
    device = next(model.parameters()).device

    if mode in ("hadamard", "random"):
        log.info(f"generating R1 ({mode}, dim={hidden_size}) ...")
        torch.manual_seed(context.seed)
        R1 = generate_orthogonal_matrix(hidden_size, mode, device=device)
        r2_mode = r2_cfg.get("mode", mode)
        r2_rotations = build_r2_rotations(model, mode=r2_mode) if apply_r2 else []
        rotation_source = None
        rotation_mode = mode
    else:
        log.info(f"loading rotations from {mode} ...")
        ckpt = torch.load(mode, map_location=device, weights_only=True)
        R1 = ckpt["R1"].to(dtype=torch.float64, device=device)
        r2_raw = ckpt.get("R2")
        if apply_r2 and r2_raw is None:
            raise ValueError("Rotation checkpoint must contain 'R2' for each layer.")
        r2_rotations = (
            [tensor.to(dtype=torch.float64, device=device) for tensor in r2_raw]
            if apply_r2
            else []
        )
        rotation_source = mode
        rotation_mode = "checkpoint"
        r2_mode = "checkpoint"

    log.info(f"applying rotations ({model.config.num_hidden_layers} layers) ...")
    rotation_meta = apply_r1_rotation(
        model,
        R1,
        r2_rotations=r2_rotations,
        r2_mode=r2_mode,
        residual_mode=residual_mode,
        apply_r2=apply_r2,
        apply_r4=apply_r4,
    )

    rotation_path = artifacts.step_dir / "rotation.pt"
    torch.save(
        {
            "R1": R1.cpu(),
            "R2": [tensor.cpu() for tensor in r2_rotations],
        },
        rotation_path,
    )
    log.info(f"saved rotations → {rotation_path}")
    context.state["objects"]["spinquant_rotations"] = {
        "R1": R1,
        "R2": list(r2_rotations),
        "path": rotation_path,
    }
    context.state["objects"]["spinquant_runtime_r1_hooks"] = getattr(
        model,
        "_spinquant_residual_rotation_hooks",
        None,
    )

    context.write_json(
        artifacts.step_dir / "rotation_meta.json",
        {
            "mode": rotation_mode,
            "source": rotation_source,
            "seed": context.seed,
            "has_r2": apply_r2,
            "r2_layers": len(r2_rotations),
            **rotation_meta,
        },
    )
    artifacts.metrics["rotation_mode"] = rotation_mode
    artifacts.metrics["residual_mode"] = residual_mode
    artifacts.metrics["apply_r2"] = apply_r2
    artifacts.metrics["apply_r4"] = apply_r4

    if apply_r4 and not online_hadamard:
        raise ValueError(
            "SpinQuant prepare requires online_hadamard: true to compensate down_proj."
        )

    if apply_r4:
        log.info("registering online Hadamard hooks on down_proj ...")
        manager = register_down_proj_hadamard_hooks(model)
        context.state["objects"]["down_proj_hadamard_hooks"] = manager
        artifacts.metrics["online_hadamard"] = True
    else:
        context.state["objects"]["down_proj_hadamard_hooks"] = None
        artifacts.metrics["online_hadamard"] = False

    artifacts.metrics["method"] = config.get("method")
    artifacts.metrics["fuse_norms"] = config.get("fuse_norms", True)


def _setup_trainable_r1(
    model: Any,
    context: "RunContext",
    config: dict[str, Any],
    rotations_cfg: dict[str, Any],
    artifacts: "StepArtifacts",
) -> None:
    """Register train-time SpinQuant R1 as the learned rotation itself."""
    import torch

    from pipeline.rotations import build_r2_rotations, generate_orthogonal_matrix

    r1_cfg = rotations_cfg.get("r1") or {}
    r2_cfg = rotations_cfg.get("r2") or {}
    mode = str(r1_cfg.get("mode", "hadamard"))
    apply_r2 = bool(r2_cfg.get("enabled", True))
    r2_mode = str(r2_cfg.get("mode", mode))
    apply_r4 = bool(config.get("apply_r4", True))
    hidden_size = model.config.hidden_size
    device = next(model.parameters()).device

    torch.manual_seed(context.seed)
    R1_init = generate_orthogonal_matrix(hidden_size, mode, device=device)
    r2_rotations = build_r2_rotations(model, mode=r2_mode) if apply_r2 else []
    r2_names: list[str] = []
    for param in model.parameters():
        param.requires_grad_(False)
        param.data = param.data.clone()
    model.register_parameter(
        "_sq_R1",
        torch.nn.Parameter(R1_init.to(device=device, dtype=torch.float32).clone()),
    )
    if apply_r2:
        for idx, r2 in enumerate(r2_rotations):
            name = f"_sq_R2_{idx}"
            model.register_parameter(
                name,
                torch.nn.Parameter(r2.to(device=device, dtype=torch.float32).clone()),
            )
            r2_names.append(name)
    log.info(f"initialized train-time R1 ({mode}, dim={hidden_size}) without offline baking")

    context.state["objects"]["trainable_parameters"] = TrainableParametersSpec(
        names=["_sq_R1", *r2_names],
        stiefel_names=["_sq_R1", *r2_names],
    )
    context.state["objects"]["spinquant_rotations"] = {
        "R1": model._sq_R1,
        "R2": [getattr(model, name) for name in r2_names] if r2_names else list(r2_rotations),
        "path": None,
    }
    context.state["objects"]["down_proj_hadamard_hooks"] = getattr(
        model,
        "_spinquant_down_proj_hadamard_hooks",
        None,
    )
    context.state["objects"]["train_runtime"] = SpinQuantTrainRuntime(
        r2_rotations=list(r2_rotations),
        r2_names=list(r2_names),
        apply_r2=apply_r2,
        apply_r4=apply_r4,
    )

    log.info(
        f"trainable rotations initialized  |  R1 dim: {hidden_size}  |  R2 count: {len(r2_names)}  |  device: {device}  |  apply_r4: {apply_r4}"
    )

    artifacts.metrics["method"] = config.get("method", "spinquant")
    artifacts.metrics["fuse_norms"] = config.get("fuse_norms", True)
    artifacts.metrics["rotation_mode"] = mode
    artifacts.metrics["trainable"] = True
    artifacts.metrics["apply_r2"] = apply_r2
    artifacts.metrics["apply_r4"] = apply_r4
