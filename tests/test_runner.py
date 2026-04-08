from __future__ import annotations

import json
from pathlib import Path

import pipeline.runner as runner


def test_run_pipeline_writes_per_step_config_snapshot(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
run:
  name: runner-config-snapshot
  seed: 5

pipeline:
  - step: fake
    name: fake_step
    config:
      answer: 42
      nested:
        enabled: true
""".strip(),
        encoding="utf-8",
    )

    observed: dict[str, object] = {}

    def _fake_step(context, config, artifacts) -> None:
        observed["config"] = dict(config)
        artifacts.metrics["ok"] = True

    monkeypatch.setattr(runner, "STEP_REGISTRY", {"fake": _fake_step})

    context = runner.run_pipeline(
        config_path=config_path,
        runs_root=tmp_path / "runs",
    )

    step_config_path = context.root_dir / "steps" / "fake_step" / "config.json"
    payload = json.loads(step_config_path.read_text(encoding="utf-8"))

    assert observed["config"] == {"answer": 42, "nested": {"enabled": True}}
    assert payload["step"] == "fake"
    assert payload["name"] == "fake_step"
    assert payload["use"] is None
    assert payload["config"] == observed["config"]
