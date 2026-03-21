from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class StepArtifacts:
    step_name: str
    step_dir: Path
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunContext:
    run_name: str
    seed: int
    root_dir: Path
    state: dict[str, Any] = field(default_factory=lambda: {"objects": {}})
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def steps_dir(self) -> Path:
        return self.root_dir / "steps"

    def ensure(self, force: bool = False) -> None:
        if self.root_dir.exists():
            if not force:
                raise FileExistsError(
                    f"Run directory already exists: {self.root_dir}. Use --force to overwrite."
                )
            shutil.rmtree(self.root_dir)
        self.steps_dir.mkdir(parents=True, exist_ok=True)

    def step_artifacts(self, step_name: str) -> StepArtifacts:
        step_dir = self.steps_dir / step_name
        step_dir.mkdir(parents=True, exist_ok=True)
        return StepArtifacts(step_name=step_name, step_dir=step_dir)

    def write_json(self, path: Path, payload: Any) -> None:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    def write_text(self, path: Path, text: str) -> None:
        with path.open("w", encoding="utf-8") as handle:
            handle.write(text)


def collect_manifest(seed: int) -> dict[str, Any]:
    manifest = {
        "seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    manifest.update(_git_manifest())
    try:
        import torch  # type: ignore

        manifest["torch"] = torch.__version__
        manifest["cuda"] = torch.version.cuda
    except Exception:
        manifest["torch"] = None
        manifest["cuda"] = None
    return manifest


def _git_manifest() -> dict[str, Any]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}
