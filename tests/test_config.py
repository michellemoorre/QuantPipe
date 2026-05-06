from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.config import load_config


def test_load_config_rejects_legacy_prepare_step(tmp_path: Path) -> None:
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
    method: rotate
    fuse_norms: true
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="legacy step type 'prepare'"):
        load_config(config_path)


def test_load_config_rejects_legacy_train_step(tmp_path: Path) -> None:
    config_path = tmp_path / "train_to_optimize.yaml"
    config_path.write_text(
        """
run:
  name: optimize-cutover

pipeline:
  - step: train
    name: optimize
    config:
      data:
        dataset: toy
        split: train
      optimizer:
        name: adamw
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="legacy step type 'train'"):
        load_config(config_path)


def test_load_config_rejects_legacy_spinquant_transform(tmp_path: Path) -> None:
    config_path = tmp_path / "spinquant_to_rotate.yaml"
    config_path.write_text(
        """
run:
  name: rotate-cutover

pipeline:
  - step: transform
    name: rotate
    config:
      method: spinquant
      fuse_norms: true
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="legacy transform.method 'spinquant'"):
        load_config(config_path)


def test_load_config_rejects_legacy_obr_transform(tmp_path: Path) -> None:
    config_path = tmp_path / "obr_step.yaml"
    config_path.write_text(
        """
run:
  name: obr-cutover

pipeline:
  - step: transform
    name: obr
    config:
      method: obr
      artifacts_from: sparse
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="legacy transform.method 'obr'"):
        load_config(config_path)


def test_legacy_stage_config_directories_are_removed() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    assert not repo_root.joinpath("configs", "stage1").exists()
    assert not repo_root.joinpath("configs", "stage2").exists()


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


def test_stage_configs_do_not_use_legacy_load_profile_or_tokenizer_overrides() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    yaml = pytest.importorskip("yaml")

    legacy_hits: list[str] = []
    for config_path in repo_root.joinpath("configs").rglob("*.yaml"):
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        relative = str(config_path.relative_to(repo_root))
        for name, cfg in (raw.get("load") or {}).items():
            if isinstance(cfg, dict) and ("profile" in cfg or "tokenizer" in cfg):
                legacy_hits.append(f"{relative}:load.{name}")
        for index, step in enumerate(raw.get("pipeline") or []):
            if not isinstance(step, dict) or step.get("step") != "load":
                continue
            cfg = step.get("config")
            if isinstance(cfg, dict) and ("profile" in cfg or "tokenizer" in cfg):
                legacy_hits.append(f"{relative}:pipeline[{index}]")

    assert legacy_hits == []


def test_all_repo_configs_load() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_paths = sorted(repo_root.joinpath("configs").rglob("*.yaml"))

    assert config_paths
    for config_path in config_paths:
        resolved = load_config(config_path)
        assert resolved.steps
