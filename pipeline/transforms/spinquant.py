from __future__ import annotations

from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.train_runtime import SpinQuantTrainRuntime, TrainableParametersSpec


def prepare_spinquant(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("transform/prepare step requires model in runtime state.")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for transform/prepare.") from exc

    from pipeline.rotations import fuse_layer_norms

    fuse_norms = config.get("fuse_norms", True)
    rotations_cfg = config.get("rotations") or {}
    online_hadamard = config.get("online_hadamard", True)
    residual_mode = config.get("residual_mode", "runtime_hooks")

    if not fuse_norms:
        raise ValueError("SpinQuant transform requires fuse_norms: true for equivalence.")

    log.info("fusing layer norms into adjacent linears ...")
    fuse_layer_norms(model)

    if config.get("trainable", False):
        setup_trainable_r1(model, context, config, rotations_cfg, artifacts)
        return

    prepare_inference_spinquant(
        model=model,
        context=context,
        config=config,
        artifacts=artifacts,
        rotations_cfg=rotations_cfg,
        online_hadamard=online_hadamard,
        residual_mode=residual_mode,
    )


def prepare_inference_spinquant(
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

    from pipeline.rotations import (
        apply_r1_rotation,
        build_r2_rotations,
        generate_orthogonal_matrix,
        register_down_proj_hadamard_hooks,
    )

    r1_cfg = rotations_cfg.get("r1")
    if not r1_cfg:
        log.info(
            f"method: {config.get('method')}  |  fuse_norms: {config.get('fuse_norms', True)}  |  "
            "baseline_only: true"
        )
        log.info("no rotations.r1 configured; leaving model in fused-only baseline state")
        meta = {
            "method": config.get("method"),
            "step_kind": "transform",
            "fuse_norms": config.get("fuse_norms", True),
            "baseline_only": True,
            "rotation_mode": None,
            "residual_mode": None,
            "apply_r2": False,
            "apply_r4": False,
            "online_hadamard": False,
        }
        context.write_json(artifacts.step_dir / "meta.json", meta)
        context.record_runtime_value(
            "transforms",
            "spinquant_runtime_r1_hooks",
            None,
            legacy_object_key="spinquant_runtime_r1_hooks",
        )
        context.record_runtime_value(
            "transforms",
            "down_proj_hadamard_hooks",
            None,
            legacy_object_key="down_proj_hadamard_hooks",
        )
        artifacts.metrics["rotation_mode"] = None
        artifacts.metrics["residual_mode"] = None
        artifacts.metrics["apply_r2"] = False
        artifacts.metrics["apply_r4"] = False
        artifacts.metrics["online_hadamard"] = False
        artifacts.metrics["method"] = config.get("method")
        artifacts.metrics["fuse_norms"] = config.get("fuse_norms", True)
        return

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
    log.info(f"saved rotations -> {rotation_path}")
    context.record_runtime_value(
        "transforms",
        "spinquant_rotations",
        {
            "R1": R1,
            "R2": list(r2_rotations),
            "path": rotation_path,
        },
        legacy_object_key="spinquant_rotations",
    )
    context.record_runtime_value(
        "transforms",
        "spinquant_runtime_r1_hooks",
        getattr(model, "_spinquant_residual_rotation_hooks", None),
        legacy_object_key="spinquant_runtime_r1_hooks",
    )

    meta = {
        "method": config.get("method"),
        "step_kind": "transform",
        "mode": rotation_mode,
        "source": rotation_source,
        "seed": context.seed,
        "has_r2": apply_r2,
        "r2_layers": len(r2_rotations),
        **rotation_meta,
    }
    context.write_json(artifacts.step_dir / "rotation_meta.json", meta)
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics["rotation_mode"] = rotation_mode
    artifacts.metrics["residual_mode"] = residual_mode
    artifacts.metrics["apply_r2"] = apply_r2
    artifacts.metrics["apply_r4"] = apply_r4

    if apply_r4 and not online_hadamard:
        raise ValueError(
            "SpinQuant transform requires online_hadamard: true to compensate down_proj."
        )

    if apply_r4:
        log.info("registering online Hadamard hooks on down_proj ...")
        manager = register_down_proj_hadamard_hooks(model)
        context.record_runtime_value(
            "transforms",
            "down_proj_hadamard_hooks",
            manager,
            legacy_object_key="down_proj_hadamard_hooks",
        )
        artifacts.metrics["online_hadamard"] = True
    else:
        context.record_runtime_value(
            "transforms",
            "down_proj_hadamard_hooks",
            None,
            legacy_object_key="down_proj_hadamard_hooks",
        )
        artifacts.metrics["online_hadamard"] = False

    artifacts.metrics["method"] = config.get("method")
    artifacts.metrics["fuse_norms"] = config.get("fuse_norms", True)


def setup_trainable_r1(
    model: Any,
    context: RunContext,
    config: dict[str, Any],
    rotations_cfg: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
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

    context.record_runtime_value(
        "train",
        "trainable_parameters",
        TrainableParametersSpec(
            names=["_sq_R1", *r2_names],
            stiefel_names=["_sq_R1", *r2_names],
        ),
        legacy_object_key="trainable_parameters",
    )
    context.record_runtime_value(
        "transforms",
        "spinquant_rotations",
        {
            "R1": model._sq_R1,
            "R2": [getattr(model, name) for name in r2_names] if r2_names else list(r2_rotations),
            "path": None,
        },
        legacy_object_key="spinquant_rotations",
    )
    context.record_runtime_value(
        "transforms",
        "down_proj_hadamard_hooks",
        getattr(model, "_spinquant_down_proj_hadamard_hooks", None),
        legacy_object_key="down_proj_hadamard_hooks",
    )
    context.record_runtime_value(
        "train",
        "runtime",
        SpinQuantTrainRuntime(
            r2_rotations=list(r2_rotations),
            r2_names=list(r2_names),
            apply_r2=apply_r2,
            apply_r4=apply_r4,
        ),
        legacy_object_key="train_runtime",
    )

    log.info(
        f"trainable rotations initialized  |  R1 dim: {hidden_size}  |  R2 count: {len(r2_names)}  |  device: {device}  |  apply_r4: {apply_r4}"
    )
    meta = {
        "method": config.get("method", "spinquant"),
        "step_kind": "transform",
        "trainable": True,
        "rotation_mode": mode,
        "fuse_norms": config.get("fuse_norms", True),
        "apply_r2": apply_r2,
        "apply_r4": apply_r4,
        "r2_count": len(r2_names),
    }
    context.write_json(artifacts.step_dir / "rotation_meta.json", meta)
    context.write_json(artifacts.step_dir / "meta.json", meta)

    artifacts.metrics["method"] = config.get("method", "spinquant")
    artifacts.metrics["fuse_norms"] = config.get("fuse_norms", True)
    artifacts.metrics["rotation_mode"] = mode
    artifacts.metrics["trainable"] = True
    artifacts.metrics["apply_r2"] = apply_r2
    artifacts.metrics["apply_r4"] = apply_r4
