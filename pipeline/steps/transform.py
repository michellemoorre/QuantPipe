from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.transforms.kill_exp_fg import transform_kill_exp_fg
from pipeline.transforms.obr import transform_obr
from pipeline.transforms.spinquant import transform_spinquant, setup_trainable_r1


def transform_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    method = config.get("method")
    if method == "spinquant":
        transform_spinquant(context, config, artifacts)
        return
    if method == "kill_exp_fg":
        transform_kill_exp_fg(context, config, artifacts)
        return
    if method == "obr":
        transform_obr(context, config, artifacts)
        return
    raise ValueError(f"Unsupported transform.method: {method}")


_setup_trainable_r1 = setup_trainable_r1
