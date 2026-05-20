#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METRIC_ALIASES = {
    "ifeval_prompt_strict": (
        "prompt_level_strict_acc",
        "prompt_level_strict_acc,none",
    ),
    "ifeval_inst_strict": (
        "inst_level_strict_acc",
        "inst_level_strict_acc,none",
    ),
    "ifeval_prompt_loose": (
        "prompt_level_loose_acc",
        "prompt_level_loose_acc,none",
    ),
    "ifeval_inst_loose": (
        "inst_level_loose_acc",
        "inst_level_loose_acc,none",
    ),
    "mmlu_pro_acc": (
        "acc",
        "acc,none",
        "exact_match",
        "exact_match,none",
    ),
    "mmlu_pro_stderr": (
        "acc_stderr",
        "acc_stderr,none",
        "exact_match_stderr",
        "exact_match_stderr,none",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize fixed IFEval + MMLU-Pro benchmark runs."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("/workspace/logs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--markdown-name",
        default="calibration_selected_benchmarks.md",
    )
    parser.add_argument(
        "--csv-name",
        default="calibration_selected_benchmarks.csv",
    )
    args = parser.parse_args()

    manifest = _load_json(args.manifest)
    if not isinstance(manifest, list):
        raise ValueError(f"Expected list manifest in {args.manifest}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = [_row_for_entry(entry, args.runs_root) for entry in manifest]
    csv_path = args.output_dir / args.csv_name
    md_path = args.output_dir / args.markdown_name
    _write_csv(csv_path, rows)
    md_path.write_text(_markdown(rows), encoding="utf-8")


def _row_for_entry(entry: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    run_name = entry["run_name"]
    run_dir = runs_root / run_name
    ifeval_path = run_dir / "steps" / "eval_ifeval" / "tasks" / "ifeval.json"
    mmlu_path = _first_existing_task_path(
        run_dir,
        "eval_mmlu_pro",
        ("mmlu_pro.json", "leaderboard_mmlu_pro.json"),
    )
    ifeval = _task_metrics(ifeval_path)
    mmlu = _task_metrics(mmlu_path)
    return {
        "run_name": run_name,
        "variant": entry.get("calibration_view_variant") or "",
        "policy": entry.get("calibration_view_policy") or "single_scale",
        "hessian": entry.get("hessian_aggregation") or "token",
        "ifeval_prompt_strict": _metric(ifeval, "ifeval_prompt_strict"),
        "ifeval_inst_strict": _metric(ifeval, "ifeval_inst_strict"),
        "ifeval_prompt_loose": _metric(ifeval, "ifeval_prompt_loose"),
        "ifeval_inst_loose": _metric(ifeval, "ifeval_inst_loose"),
        "mmlu_pro_acc": _metric(mmlu, "mmlu_pro_acc"),
        "mmlu_pro_stderr": _metric(mmlu, "mmlu_pro_stderr"),
        "ifeval_path": str(ifeval_path),
        "mmlu_path": str(mmlu_path),
    }


def _first_existing_task_path(
    run_dir: Path,
    step_name: str,
    task_names: tuple[str, ...],
) -> Path:
    tasks_dir = run_dir / "steps" / step_name / "tasks"
    for task_name in task_names:
        path = tasks_dir / task_name
        if path.exists():
            return path
    return tasks_dir / task_names[0]


def _task_metrics(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = _load_json(path)
    metrics = payload.get("metrics") if isinstance(payload, dict) else None
    return metrics if isinstance(metrics, dict) else {}


def _metric(metrics: dict[str, Any], name: str) -> Any:
    for key in METRIC_ALIASES[name]:
        if key in metrics:
            return metrics[key]
    for key, value in metrics.items():
        key_lower = str(key).lower()
        if name == "mmlu_pro_acc" and key_lower.startswith("acc"):
            return value
        if name == "mmlu_pro_stderr" and "stderr" in key_lower:
            return value
    return None


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "variant",
        "policy",
        "hessian",
        "ifeval_prompt_strict",
        "ifeval_inst_strict",
        "ifeval_prompt_loose",
        "ifeval_inst_loose",
        "mmlu_pro_acc",
        "mmlu_pro_stderr",
        "run_name",
        "ifeval_path",
        "mmlu_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Calibration Selected Benchmarks",
        "",
        "| variant | policy | H agg | IFEval prompt strict | IFEval inst strict | IFEval prompt loose | IFEval inst loose | MMLU-Pro acc | MMLU-Pro stderr |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['variant']} | {row['policy']} | {row['hessian']} | "
            f"{_fmt(row['ifeval_prompt_strict'])} | "
            f"{_fmt(row['ifeval_inst_strict'])} | "
            f"{_fmt(row['ifeval_prompt_loose'])} | "
            f"{_fmt(row['ifeval_inst_loose'])} | "
            f"{_fmt(row['mmlu_pro_acc'])} | "
            f"{_fmt(row['mmlu_pro_stderr'])} |"
        )
    lines.extend(
        [
            "",
            "## Run Directories",
            "",
            "| variant | run |",
            "|---|---|",
        ]
    )
    for row in rows:
        lines.append(f"| {row['variant']} | `{row['run_name']}` |")
    lines.append("")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


if __name__ == "__main__":
    main()
