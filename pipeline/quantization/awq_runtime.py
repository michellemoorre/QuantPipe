from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class AWQEffectiveWeight:
    module: torch.nn.Module
    name: str
    weight: torch.Tensor


def collect_awq_runtime_diagnostics(model: Any) -> dict[str, Any]:
    """Describe live QLIP AWQ adapters without mutating the model."""
    records: list[dict[str, Any]] = []
    suffix_counts: dict[str, int] = {}
    summary = {
        "candidate_modules": 0,
        "with_input_adapter": 0,
        "with_weight_adapter": 0,
        "with_weights_quantizer": 0,
        "with_input_scale": 0,
        "with_weight_scale": 0,
        "input_scale_shape_mismatches": 0,
        "zero_input_scales": 0,
    }

    for name, module in _iter_awq_candidate_modules(model):
        summary["candidate_modules"] += 1
        suffix = name.rsplit(".", 1)[-1] if name else "<root>"
        suffix_counts[suffix] = suffix_counts.get(suffix, 0) + 1

        input_adapter = getattr(module, "input_adapter", None)
        weight_adapter = getattr(module, "weight_adapter", None)
        weights_quantizer = getattr(module, "weights_quantizer", None)
        input_scale = _adapter_scale(input_adapter)
        weight_scale = _adapter_scale(weight_adapter)
        weight = getattr(module, "weight", None)
        in_features = int(weight.shape[1]) if isinstance(weight, torch.Tensor) and weight.ndim >= 2 else None

        if input_adapter is not None:
            summary["with_input_adapter"] += 1
        if weight_adapter is not None:
            summary["with_weight_adapter"] += 1
        if weights_quantizer is not None:
            summary["with_weights_quantizer"] += 1
        if input_scale is not None:
            summary["with_input_scale"] += 1
        if weight_scale is not None:
            summary["with_weight_scale"] += 1

        input_scale_meta = _scale_meta(input_scale, in_features=in_features)
        if input_scale_meta.get("shape_mismatch"):
            summary["input_scale_shape_mismatches"] += 1
        if input_scale_meta.get("has_zero"):
            summary["zero_input_scales"] += 1

        records.append(
            {
                "name": name,
                "class": module.__class__.__name__,
                "weight_shape": list(weight.shape) if isinstance(weight, torch.Tensor) else None,
                "input_adapter": _adapter_meta(input_adapter, input_scale_meta),
                "weight_adapter": _adapter_meta(
                    weight_adapter,
                    _scale_meta(weight_scale, in_features=in_features),
                ),
                "weights_quantizer_class": (
                    weights_quantizer.__class__.__name__ if weights_quantizer is not None else None
                ),
            }
        )

    return {
        "summary": summary,
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "modules": records,
    }


def snapshot_awq_effective_weights(model: Any) -> tuple[list[AWQEffectiveWeight], dict[str, Any]]:
    """Capture dense weights equivalent to the currently active AWQ runtime.

    QLIP AWQ applies an input adapter ``x / s`` and a parametrized/quantized
    weight. For an HF fake-quant checkpoint we can remove the runtime input
    adapter by baking it into the dense weight columns:
    ``linear(x / s, W_runtime) == linear(x, W_runtime / s)``.
    """
    diagnostics = collect_awq_runtime_diagnostics(model)
    snapshots: list[AWQEffectiveWeight] = []
    materialized_records: list[dict[str, Any]] = []

    for name, module in _iter_awq_candidate_modules(model):
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim < 2:
            continue
        effective_weight = weight.detach().clone()
        input_adapter = getattr(module, "input_adapter", None)
        input_scale = _adapter_scale(input_adapter)
        absorbed_input_scale = False

        if _adapter_enabled(input_adapter) and input_scale is not None:
            effective_weight = _absorb_input_adapter_scale(
                module_name=name,
                weight=effective_weight,
                scale=input_scale,
                multiply=bool(getattr(input_adapter, "multiply", False)),
            )
            absorbed_input_scale = True

        snapshots.append(
            AWQEffectiveWeight(
                module=module,
                name=name,
                weight=effective_weight,
            )
        )
        materialized_records.append(
            {
                "name": name,
                "weight_shape": list(effective_weight.shape),
                "absorbed_input_scale": absorbed_input_scale,
            }
        )

    meta = {
        **diagnostics,
        "materialization": {
            "strategy": "dense_effective_weight",
            "modules": materialized_records,
            "modules_materialized": len(materialized_records),
        },
    }
    return snapshots, meta


def restore_awq_effective_weights(snapshots: list[AWQEffectiveWeight]) -> None:
    for snapshot in snapshots:
        weight = getattr(snapshot.module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise RuntimeError(f"AWQ materialization target disappeared: {snapshot.name}")
        if tuple(weight.shape) != tuple(snapshot.weight.shape):
            raise RuntimeError(
                "AWQ materialization target changed shape for "
                f"{snapshot.name}: {tuple(weight.shape)} vs {tuple(snapshot.weight.shape)}"
            )
        with torch.no_grad():
            weight.copy_(snapshot.weight.to(device=weight.device, dtype=weight.dtype))


def _iter_awq_candidate_modules(model: Any):
    for name, module in model.named_modules():
        if not hasattr(module, "weight"):
            continue
        if (
            hasattr(module, "input_adapter")
            or hasattr(module, "weight_adapter")
            or hasattr(module, "weights_quantizer")
        ):
            yield name, module


def _adapter_scale(adapter: Any) -> torch.Tensor | None:
    if adapter is None:
        return None
    scale = getattr(adapter, "equalization_scale", None)
    if isinstance(scale, torch.Tensor):
        return scale.detach()
    return None


def _adapter_enabled(adapter: Any) -> bool:
    return adapter is not None and bool(getattr(adapter, "enabled", True))


def _absorb_input_adapter_scale(
    *,
    module_name: str,
    weight: torch.Tensor,
    scale: torch.Tensor,
    multiply: bool,
) -> torch.Tensor:
    if scale.ndim != 1:
        scale = scale.reshape(-1)
    if int(scale.numel()) != int(weight.shape[1]):
        raise RuntimeError(
            "AWQ input scale shape does not match Linear input dimension for "
            f"{module_name}: scale={tuple(scale.shape)} weight={tuple(weight.shape)}"
        )
    if torch.any(scale == 0):
        raise RuntimeError(f"AWQ input scale contains zeros for {module_name}.")
    scale = scale.to(device=weight.device, dtype=weight.dtype).view(1, -1)
    return weight * scale if multiply else weight / scale


def _scale_meta(scale: torch.Tensor | None, *, in_features: int | None) -> dict[str, Any]:
    if scale is None:
        return {"present": False}
    flat = scale.detach().reshape(-1).float()
    shape_mismatch = in_features is not None and int(flat.numel()) != int(in_features)
    return {
        "present": True,
        "shape": list(scale.shape),
        "numel": int(flat.numel()),
        "expected_numel": in_features,
        "shape_mismatch": bool(shape_mismatch),
        "has_zero": bool(torch.any(flat == 0).item()),
        "min": float(flat.min().item()) if flat.numel() else None,
        "max": float(flat.max().item()) if flat.numel() else None,
        "mean": float(flat.mean().item()) if flat.numel() else None,
    }


def _adapter_meta(adapter: Any, scale_meta: dict[str, Any]) -> dict[str, Any] | None:
    if adapter is None:
        return None
    return {
        "class": adapter.__class__.__name__,
        "enabled": bool(getattr(adapter, "enabled", True)),
        "multiply": getattr(adapter, "multiply", None),
        "scale": scale_meta,
    }
