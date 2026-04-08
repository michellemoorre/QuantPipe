from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.transform import _setup_trainable_r1, transform_step


def prepare_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    transform_step(context, config, artifacts)
