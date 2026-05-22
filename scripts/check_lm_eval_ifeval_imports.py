#!/usr/bin/env python3
"""Smoke-test optional imports needed by lm-eval's IFEval task."""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Iterable


REQUIRED_MODULES = (
    "langdetect",
    "immutabledict",
    "lm_eval.tasks.ifeval.instructions_util",
    "lm_eval.tasks.ifeval.instructions_registry",
)


def _version(distribution: str) -> str {
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _check_modules(modules: Iterable[str]) -> None:
    for module_name in modules:
        importlib.import_module(module_name)
        print(f"ok import {module_name}")


def main() -> None:
    print(f"langdetect version: {_version('langdetect')}")
    print(f"immutabledict version: {_version('immutabledict')}")
    print(f"lm-eval version: {_version('lm-eval')}")
    _check_modules(REQUIRED_MODULES)


if __name__ == "__main__":
    main()
