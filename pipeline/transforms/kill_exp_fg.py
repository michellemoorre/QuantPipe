from __future__ import annotations

import math
from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.selectors import iter_named_linear_modules, resolve_excluded_module_names
from pipeline.train_runtime import TrainableParametersSpec


class KillExpFGNonlinearity:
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


class KillExpFGWeightParametrization(torch.nn.Module):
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


def make_projector(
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


def kill_exp_fg_pre_hook(module, inputs):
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


def adapt_linear_to_kill_exp_fg(
    module,
    *,
    projector_dim: int,
    nonlinearity: KillExpFGNonlinearity,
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
    module.kill_exp_fg_weight_adapter = KillExpFGWeightParametrization(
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
        make_projector(
            base_in_features,
            projector_dim,
            seed=seed,
            dtype=old_weight.dtype,
            device=old_weight.device,
        ),
        requires_grad=trainable_projector,
    )
    module.kill_exp_fg_nonlinearity = nonlinearity
    module._kill_exp_fg_hook_handle = module.register_forward_pre_hook(kill_exp_fg_pre_hook)


def prepare_kill_exp_fg(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("transform/prepare step requires model in runtime state.")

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
    nonlinearity = KillExpFGNonlinearity(nonlinearity_name)
    exclude = resolve_excluded_module_names(config)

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

    for index, (name, module) in enumerate(iter_named_linear_modules(model)):
        if name in exclude:
            continue
        adapt_linear_to_kill_exp_fg(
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
        "step_kind": "transform",
        "nonlinearity": nonlinearity.name,
        "projector_dim": projector_dim,
        "trainable_projector": trainable_projector,
        "adapted_modules": adapted_names,
        "exclude_modules": sorted(exclude),
        "modules": projector_specs,
    }
    context.write_json(artifacts.step_dir / "adapter_meta.json", meta)
    context.write_json(artifacts.step_dir / "meta.json", meta)
    context.record_runtime_value(
        "transforms",
        "kill_exp_fg_hooks",
        handles,
        legacy_object_key="kill_exp_fg_hooks",
    )
    context.record_runtime_value(
        "train",
        "trainable_parameters",
        TrainableParametersSpec(
            names=trainable_names,
            stiefel_names=[],
        ),
        legacy_object_key="trainable_parameters",
    )
    context.record_runtime_value(
        "transforms",
        "kill_exp_fg",
        {
            "nonlinearity": nonlinearity.name,
            "projector_dim": projector_dim,
            "trainable_projector": trainable_projector,
            "adapted_modules": adapted_names,
        },
        legacy_object_key="kill_exp_fg",
    )
    artifacts.metrics["method"] = "kill_exp_fg"
    artifacts.metrics["nonlinearity"] = nonlinearity.name
    artifacts.metrics["projector_dim"] = projector_dim
    artifacts.metrics["trainable_projector"] = trainable_projector
    artifacts.metrics["adapted_modules"] = len(adapted_names)
    artifacts.metrics["excluded_modules"] = len(exclude)

    for _, module in iter_named_linear_modules(model):
        if hasattr(module, "kill_exp_fg_projector"):
            assert isinstance(module.kill_exp_fg_projector, torch.nn.Parameter)
