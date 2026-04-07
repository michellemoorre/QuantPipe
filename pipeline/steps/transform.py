from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.prepare import prepare_step


def transform_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    prepare_step(context, config, artifacts)
