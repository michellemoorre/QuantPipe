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


def test_stage_configs_do_not_use_legacy_prepare_entries() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    legacy_hits: list[str] = []
    for config_path in repo_root.joinpath("configs").rglob("*.yaml"):
        text = config_path.read_text(encoding="utf-8")
        if (
            "step: prepare" in text
            or "\nprepare:" in text
            or text.startswith("prepare:")
            or '"step": "prepare"' in text
            or '"prepare": {' in text
        ):
            legacy_hits.append(str(config_path.relative_to(repo_root)))

    assert legacy_hits == []


def test_all_repo_configs_load() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_paths = sorted(repo_root.joinpath("configs").rglob("*.yaml"))

    assert config_paths
    for config_path in config_paths:
        resolved = load_config(config_path)
        assert resolved.steps
