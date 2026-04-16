from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.transforms.obr import run_obr


def obr_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    run_obr(context, config, artifacts)
