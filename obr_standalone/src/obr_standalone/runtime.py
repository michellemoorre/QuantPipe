"""Runtime paths and environment helpers for standalone OBR scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = REPO_ROOT / "obr_standalone"
SPINQUANT_ROOT = REPO_ROOT / "SpinQuant"
RESEARCH_ROOT = SPINQUANT_ROOT / "research"


def install_paths() -> None:
    for path in (str(RESEARCH_ROOT), str(SPINQUANT_ROOT), str(PACKAGE_ROOT / "src")):
        if path not in sys.path:
            sys.path.insert(0, path)


def install_default_env() -> None:
    obr_home = os.environ.get("OBR_HOME", "/workspace/obr")
    cache_root = os.environ.get("CACHE_ROOT", f"{obr_home}/cache")
    hf_home = os.environ.setdefault("HF_HOME", f"{cache_root}/huggingface")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", f"{hf_home}/hub")
    os.environ.setdefault("HF_DATASETS_CACHE", f"{hf_home}/datasets")
    os.environ.setdefault("TRANSFORMERS_CACHE", f"{hf_home}/transformers")
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")


def hf_token() -> str | None:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
