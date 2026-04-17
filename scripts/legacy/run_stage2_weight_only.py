#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
import sys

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


CONFIG_SETS = {
    "llama3_8b": ROOT / "configs" / "stage2" / "llama3_8b",
    "gemma3_12b": ROOT / "configs" / "stage2" / "gemma3_12b",
}
CONFIG_FILENAMES = {
    "dense-fp16": "fp16.yaml",
    "dense-w4": "dense_w4.yaml",
    "dense-w2": "dense_w2.yaml",
    "magnitude[2:4]-w4": "magnitude_2_4_w4.yaml",
    "magnitude[1:4]-w4": "magnitude_1_4_w4.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the stage-2 weight-only matrix.")
    parser.add_argument(
        "--model-config-set",
        choices=sorted(CONFIG_SETS),
        required=True,
        help="Config set under configs/stage2/ to execute.",
    )
    parser.add_argument("--runs-root", default=default_runs_root())
    parser.add_argument("--configs", nargs="*", default=list(CONFIG_FILENAMES))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary-path", default=None)
    return parser.parse_args()


def _write_summary(path: Path, summary: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)


def main() -> int:
    args = parse_args()
    runs_root = Path(args.runs_root)
    config_root = CONFIG_SETS[args.model_config_set]
    summary_path = (
        Path(args.summary_path)
        if args.summary_path
        else runs_root / f"stage2_{args.model_config_set}_weight_only_summary.json"
    )
    summary: list[dict[str, Any]] = []

    for setting in args.configs:
        config_path = config_root / CONFIG_FILENAMES[setting]
        try:
            context = run_pipeline(
                config_path=config_path,
                runs_root=runs_root,
                force=args.force,
            )
            summary.append(
                {
                    "model": args.model_config_set,
                    "setting": setting,
                    "run_name": context.run_name,
                    "perplexity": float(context.metrics["eval"]["perplexity"]),
                    "status": "ok",
                }
            )
        except Exception as exc:
            summary.append(
                {
                    "model": args.model_config_set,
                    "setting": setting,
                    "run_name": None,
                    "perplexity": None,
                    "status": "error",
                    "error": str(exc),
                }
            )
        _write_summary(summary_path, summary)

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
