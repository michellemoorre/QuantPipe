from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.quantization.awq_runtime import (
    restore_awq_effective_weights,
    snapshot_awq_effective_weights,
)
from pipeline.quantization.qlip import save_qlip_config


def materialize_quantized_model(
    model: Any,
    quantization_runtime: dict[str, Any],
    output_dir: Path,
    *,
    save_full_state: bool = False,
    save_model_state: bool = False,
) -> dict[str, Any]:
    try:
        import torch
        from torch.nn.utils import parametrize
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for quantization materialization.") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    manager = quantization_runtime.get("manager")
    full_state_path: Path | None = None
    model_state_path: Path | None = None
    is_awq = quantization_runtime.get("method") == "awq"
    awq_snapshots = []
    awq_meta: dict[str, Any] = {"materialized": False}

    if save_full_state:
        full_state_path = output_dir / "full_state.pth"
        save_qlip_config(model, full_state_path, use_full_state_dict=True)

    if is_awq:
        awq_snapshots, awq_meta = snapshot_awq_effective_weights(model)
        awq_meta["materialized"] = True

    removed = False
    if manager is not None:
        remove = getattr(manager, "remove", None)
        if callable(remove):
            remove(leave_parametrized=not is_awq)
            removed = True

    parametrized_modules_removed = 0
    for module in model.modules():
        if not hasattr(module, "weight"):
            continue
        if not parametrize.is_parametrized(module, "weight"):
            continue
        parametrize.remove_parametrizations(module, "weight", leave_parametrized=not is_awq)
        parametrized_modules_removed += 1

    if is_awq:
        restore_awq_effective_weights(awq_snapshots)

    if save_model_state:
        model_state_path = output_dir / "model_state_dict.pt"
        torch.save(model.state_dict(), model_state_path)
    return {
        "quantization_manager_removed": removed,
        "weight_parametrizations_removed": parametrized_modules_removed,
        "awq_materialized": bool(is_awq),
        "awq_runtime": awq_meta,
        "full_state_path": full_state_path,
        "model_state_path": model_state_path,
    }
