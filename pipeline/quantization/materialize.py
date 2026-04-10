from __future__ import annotations

from pathlib import Path
from typing import Any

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
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for quantization materialization.") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    manager = quantization_runtime.get("manager")
    full_state_path: Path | None = None
    model_state_path: Path | None = None

    if save_full_state:
        full_state_path = output_dir / "full_state.pth"
        save_qlip_config(model, full_state_path, use_full_state_dict=True)

    removed = False
    if manager is not None:
        remove = getattr(manager, "remove", None)
        if callable(remove):
            remove(leave_parametrized=True)
            removed = True

    if save_model_state:
        model_state_path = output_dir / "model_state_dict.pt"
        torch.save(model.state_dict(), model_state_path)
    return {
        "quantization_manager_removed": removed,
        "full_state_path": full_state_path,
        "model_state_path": model_state_path,
    }
