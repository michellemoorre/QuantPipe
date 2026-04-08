from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.transforms.kill_exp_fg import prepare_kill_exp_fg
from pipeline.transforms.spinquant import prepare_spinquant, setup_trainable_r1


def transform_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    method = config.get("method")
    if method == "spinquant":
        prepare_spinquant(context, config, artifacts)
        return
    if method == "kill_exp_fg":
        prepare_kill_exp_fg(context, config, artifacts)
        return
    raise ValueError(f"Unsupported transform/prepare.method: {method}")


_setup_trainable_r1 = setup_trainable_r1
