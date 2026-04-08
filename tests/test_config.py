from __future__ import annotations

from pathlib import Path

from pipeline.config import load_config


def test_load_config_resolves_transform_step_from_prepare_namespace(tmp_path: Path) -> None:
    config_path = tmp_path / "transform_from_prepare.yaml"
    config_path.write_text(
        """
run:
  name: transform-from-prepare

pipeline:
  - step: transform
    name: rotate
    use: spinquant_base

prepare:
  spinquant_base:
    method: spinquant
    fuse_norms: true
""".strip(),
        encoding="utf-8",
    )

    resolved = load_config(config_path)

    assert len(resolved.steps) == 1
    assert resolved.steps[0].step == "transform"
    assert resolved.steps[0].config["method"] == "spinquant"


def test_load_config_resolves_prepare_step_from_transform_namespace(tmp_path: Path) -> None:
    config_path = tmp_path / "prepare_from_transform.yaml"
    config_path.write_text(
        """
run:
  name: prepare-from-transform

pipeline:
  - step: prepare
    name: rotate
    use: spinquant_base

transform:
  spinquant_base:
    method: spinquant
    fuse_norms: true
""".strip(),
        encoding="utf-8",
    )

    resolved = load_config(config_path)

    assert len(resolved.steps) == 1
    assert resolved.steps[0].step == "prepare"
    assert resolved.steps[0].config["method"] == "spinquant"
