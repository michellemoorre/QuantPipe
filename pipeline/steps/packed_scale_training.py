from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.packed_checkpoint import HYBRID_CHECKPOINT_FORMAT, load_hybrid_checkpoint
from pipeline.quantization.trainable_packed_scales import (
    TrainablePackedEmbedding,
    TrainablePackedLinear,
    TrainablePackedWeightCore,
)
from pipeline.selectors import get_named_module


def packed_scale_training_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    device = context.state.get("device", "cuda")
    if model is None:
        raise RuntimeError("packed_scale_training step requires a loaded model.")

    input_module_name = str(config.get("input_module", "model.language_model.embed_tokens"))
    lm_head_name = str(config.get("lm_head_module", "lm_head"))
    payload_module_name = str(config.get("payload_module", input_module_name))
    quantized_modules = _resolve_quantized_modules(context, config)
    if payload_module_name not in quantized_modules:
        available = ", ".join(sorted(quantized_modules)[:20])
        raise KeyError(
            f"Packed payload for {payload_module_name!r} not found. "
            f"Available quantized modules: {available}"
        )

    input_module = get_named_module(model, input_module_name)
    lm_head = get_named_module(model, lm_head_name)
    if not isinstance(input_module, torch.nn.Embedding):
        raise TypeError(f"{input_module_name} must be torch.nn.Embedding, got {type(input_module)}")
    if not isinstance(lm_head, torch.nn.Linear):
        raise TypeError(f"{lm_head_name} must be torch.nn.Linear, got {type(lm_head)}")

    payload = quantized_modules[payload_module_name]
    storage_dtype = _resolve_torch_dtype(config.get("storage_dtype", "bfloat16"))
    core = TrainablePackedWeightCore(
        payload,
        train_scale_d=bool(config.get("train_scale_d", True)),
        train_min_d=bool(config.get("train_min_d", not bool(payload.get("symmetric", True)))),
        storage_dtype=storage_dtype,
    ).to(device)
    expected_shape = tuple(int(value) for value in payload["shape"])
    if tuple(input_module.weight.shape) != expected_shape:
        raise ValueError(
            f"{input_module_name} shape mismatch with packed payload: "
            f"{tuple(input_module.weight.shape)} vs {expected_shape}"
        )
    if tuple(lm_head.weight.shape) != expected_shape:
        raise ValueError(
            f"{lm_head_name} shape mismatch with tied packed payload: "
            f"{tuple(lm_head.weight.shape)} vs {expected_shape}"
        )

    _replace_module(model, input_module_name, TrainablePackedEmbedding(core, input_module))
    _replace_module(model, lm_head_name, TrainablePackedLinear(core, lm_head))

    params: list[torch.nn.Parameter] = []
    param_names: list[str] = []
    if core.scale_d.requires_grad:
        params.append(core.scale_d)
        param_names.append("scale_d")
    if core.min_d is not None and core.min_d.requires_grad:
        params.append(core.min_d)
        param_names.append("min_d")
    if not params:
        raise ValueError("packed_scale_training did not expose any trainable side-channel scales.")

    group: dict[str, Any] = {
        "name": "embed_lm_head_packed_scales",
        "namespace": "packed_scale_training",
        "params": params,
        "param_names": param_names,
    }
    if "lr" in config:
        group["lr"] = float(config["lr"])
    if "weight_decay" in config:
        group["weight_decay"] = float(config["weight_decay"])

    drop_modules = []
    if bool(config.get("drop_lm_head_payload", True)) and lm_head_name in quantized_modules:
        drop_modules.append(lm_head_name)

    context.replace_runtime_namespace(
        "packed_scale_training",
        {
            "param_groups": [group],
            "input_module": input_module_name,
            "lm_head_module": lm_head_name,
            "payload_module": payload_module_name,
            "payload_overrides": {payload_module_name: core.to_packed_payload},
            "drop_quantized_modules": drop_modules,
            "exclude_dense_state_keys": _wrapper_state_keys(input_module_name, lm_head_name, core),
        },
    )
    meta = {
        "step_kind": "packed_scale_training",
        "input_module": input_module_name,
        "lm_head_module": lm_head_name,
        "payload_module": payload_module_name,
        "trainable_parameters": param_names,
        "trainable_parameter_count": int(sum(param.numel() for param in params)),
        "drop_quantized_modules": drop_modules,
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics.update(
        {
            "trainable_parameter_count": float(meta["trainable_parameter_count"]),
            "trainable_tensors": float(len(params)),
            "dropped_quantized_modules": float(len(drop_modules)),
        }
    )


def _resolve_quantized_modules(context: RunContext, config: dict[str, Any]) -> dict[str, Any]:
    path_value = config.get("packed_checkpoint_path", config.get("hybrid_checkpoint_path", "auto"))
    if path_value is not None and str(path_value) != "auto":
        return _load_quantized_modules_from_path(Path(str(path_value)))

    quantization_namespace = context.runtime_namespace("quantization")
    packed_path = quantization_namespace.get("packed_quant_checkpoint_path")
    if packed_path:
        return _load_quantized_modules_from_path(Path(str(packed_path)))
    hybrid_path = quantization_namespace.get("hybrid_checkpoint_path")
    if hybrid_path:
        return _load_quantized_modules_from_path(Path(str(hybrid_path)))

    checkpoint_meta = context.state.get("model_checkpoint") or {}
    checkpoint_path = checkpoint_meta.get("path") or checkpoint_meta.get("resolved_path")
    if checkpoint_path:
        return _load_quantized_modules_from_path(Path(str(checkpoint_path)))
    raise ValueError(
        "packed_scale_training could not resolve a packed checkpoint. Set "
        "packed_checkpoint_path/hybrid_checkpoint_path or run it after quantize/load."
    )


def _load_quantized_modules_from_path(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Packed checkpoint path does not exist: {path}")
    if path.suffix.lower() == ".gguf":
        payload = load_hybrid_checkpoint(path)
    else:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Packed checkpoint payload is not a mapping: {path}")
    if payload.get("format") == HYBRID_CHECKPOINT_FORMAT:
        modules = payload.get("quantized_modules")
    else:
        modules = payload.get("modules")
    if not isinstance(modules, dict):
        raise ValueError(f"Packed checkpoint has no quantized modules: {path}")
    return dict(modules)


def _replace_module(root: Any, qualified_name: str, replacement: torch.nn.Module) -> None:
    parts = [part for part in str(qualified_name).split(".") if part]
    if not parts:
        raise ValueError("module name cannot be empty")
    owner_path = ".".join(parts[:-1])
    attr = parts[-1]
    owner = get_named_module(root, owner_path) if owner_path else root
    setattr(owner, attr, replacement)


def _wrapper_state_keys(
    input_module_name: str,
    lm_head_name: str,
    core: TrainablePackedWeightCore,
) -> list[str]:
    keys = [
        f"{input_module_name}.core.scale_d",
        f"{lm_head_name}.core.scale_d",
    ]
    if core.min_d is not None:
        keys.extend(
            [
                f"{input_module_name}.core.min_d",
                f"{lm_head_name}.core.min_d",
            ]
        )
    return keys


def _resolve_torch_dtype(value: Any) -> torch.dtype:
    name = str(value).replace("torch.", "").lower()
    aliases = {
        "bf16": "bfloat16",
        "fp16": "float16",
        "half": "float16",
        "fp32": "float32",
    }
    name = aliases.get(name, name)
    if not hasattr(torch, name):
        raise ValueError(f"Unsupported storage dtype: {value!r}")
    dtype = getattr(torch, name)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported storage dtype: {value!r}")
    return dtype
