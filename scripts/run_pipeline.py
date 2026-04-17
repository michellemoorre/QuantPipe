#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.runner import run_pipeline


def default_runs_root() -> str:
    env_value = os.environ.get("TORSIONQUANT_RUNS_ROOT")
    if env_value:
        return env_value
    if Path("/mount/mikhail").exists():
        return "/mount/mikhail/logs"
    if Path("/workspace").exists():
        return "/workspace/logs"
    return "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a research pipeline config.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--runs-root",
        default=default_runs_root(),
        help="Directory where run artifacts are written.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Override run.name from config.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing run directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_pipeline(
        config_path=Path(args.config),
        runs_root=Path(args.runs_root),
        run_name_override=args.run_name,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
