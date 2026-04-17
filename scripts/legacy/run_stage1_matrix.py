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


MODELS = ["llama3_2_1b", "llama3_2_3b", "llama3_8b"]
BASELINES = ["fp16", "ptq", "spinquant"]
WA_KEYS = ["48", "44", "24"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the stage1 model/baseline/WA matrix.")
    parser.add_argument("--configs-root", default="configs/stage1/matrix")
    parser.add_argument("--runs-root", default=default_runs_root())
    parser.add_argument("--models", nargs="*", default=MODELS)
    parser.add_argument("--baselines", nargs="*", default=BASELINES)
    parser.add_argument("--wa", nargs="*", default=WA_KEYS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args()


def _config_path(configs_root: Path, model: str, baseline: str, wa: str | None) -> Path:
    model_dir = configs_root / model
    if baseline == "fp16":
        return model_dir / "fp16.yaml"
    assert wa is not None
    return model_dir / f"{baseline}_{wa}.yaml"


def _write_summary(path: Path, summary: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)


def _append_model_unavailable(
    summary: list[dict[str, Any]],
    *,
    model: str,
    wa_values: list[str],
    error: str,
) -> None:
    for wa in wa_values:
        for baseline in ("fp16", "ptq", "spinquant"):
            summary.append(
                {
                    "model": model,
                    "baseline": baseline,
                    "wa": wa,
                    "perplexity": None,
                    "run_name": None,
                    "status": "error",
                    "error": error,
                }
            )


def main() -> int:
    args = parse_args()
    configs_root = Path(args.configs_root)
    runs_root = Path(args.runs_root)
    summary_path = Path(args.summary_path) if args.summary_path else runs_root / "stage1_matrix_summary.json"
    summary: list[dict[str, Any]] = []
    fp16_cache: dict[str, float] = {}

    for model in args.models:
        model_failed = False
        for baseline in args.baselines:
            if model_failed:
                break
            wa_values = [None] if baseline == "fp16" else list(args.wa)
            for wa in wa_values:
                config_path = _config_path(configs_root, model, baseline, wa)
                try:
                    context = run_pipeline(
                        config_path=config_path,
                        runs_root=runs_root,
                        force=args.force,
                    )
                    ppl = float(context.metrics["eval"]["perplexity"])
                    if baseline == "fp16":
                        fp16_cache[model] = ppl
                        continue
                    summary.append(
                        {
                            "model": model,
                            "baseline": baseline,
                            "wa": wa,
                            "perplexity": ppl,
                            "run_name": context.run_name,
                            "status": "ok",
                        }
                    )
                    _write_summary(summary_path, summary)
                except Exception as exc:
                    if baseline == "fp16":
                        _append_model_unavailable(
                            summary,
                            model=model,
                            wa_values=list(args.wa),
                            error=str(exc),
                        )
                        model_failed = True
                    else:
                        summary.append(
                            {
                                "model": model,
                                "baseline": baseline,
                                "wa": wa,
                                "perplexity": None,
                                "run_name": None,
                                "status": "error",
                                "error": str(exc),
                            }
                        )
                    _write_summary(summary_path, summary)
                    if args.stop_on_error:
                        raise

        if model in fp16_cache:
            for wa in args.wa:
                summary.append(
                    {
                        "model": model,
                        "baseline": "fp16",
                        "wa": wa,
                        "perplexity": fp16_cache[model],
                        "run_name": f"{model}_fp16",
                        "status": "ok",
                    }
                )
            _write_summary(summary_path, summary)

    summary.sort(key=lambda item: (item["model"], item["wa"] or "", item["baseline"]))
    _write_summary(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Summary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
