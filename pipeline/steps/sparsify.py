from __future__ import annotations

from pipeline.context import RunContext, StepArtifacts
from pipeline.sparsity.magnitude import magnitude_semi_structured_mask, run_magnitude_sparsify
from pipeline.sparsity.sparsegpt import run_sparsegpt_sparsify
from pipeline.sparsity.wanda import run_wanda_sparsify


def sparsify_step(context: RunContext, config: dict[str, object], artifacts: StepArtifacts) -> None:
    method = str(config.get("method", "")).lower()
    if method == "magnitude":
        run_magnitude_sparsify(context, config, artifacts)
        return
    if method == "sparsegpt":
        run_sparsegpt_sparsify(context, config, artifacts)
        return
    if method == "wanda":
        run_wanda_sparsify(context, config, artifacts)
        return
    raise ValueError(f"Unsupported sparsify.method: {method}")


_magnitude_semi_structured_mask = magnitude_semi_structured_mask
