from __future__ import annotations

from numbers import Number
from pathlib import Path
from typing import Any


def create_summary_writer(run_dir: Path) -> Any | None:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        return None
    return SummaryWriter(log_dir=str(run_dir / "tensorboard"))


def log_step_metrics(
    writer: Any | None,
    step_kind: str,
    step_name: str,
    step_index: int,
    metrics: dict[str, Any],
) -> None:
    if writer is None:
        return
    namespace = _namespace_for_step(step_kind, step_name)
    for tag, value in _flatten_numeric_metrics(metrics):
        writer.add_scalar(f"{namespace}/{tag}", value, step_index)
    writer.flush()


def _flatten_numeric_metrics(payload: Any, prefix: str = "") -> list[tuple[str, float]]:
    values: list[tuple[str, float]] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            values.extend(_flatten_numeric_metrics(value, child_prefix))
        return values
    if isinstance(payload, Number) and not isinstance(payload, bool):
        values.append((prefix, float(payload)))
    return values


def _namespace_for_step(step_kind: str, step_name: str) -> str:
    if step_kind == "eval":
        return "eval"
    if step_kind == "train":
        return "train"
    if step_kind == "quantize":
        return "quantize"
    if step_kind == "sparsify":
        return "sparsify"
    if step_kind == "transform":
        return "transform"
    if step_kind == "materialize":
        return "materialize"
    if step_kind == "load":
        return "load"
    return step_name
