#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SLICE_ORDER = ("code", "general", "ifeval", "mcq", "synthetic")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize joint multiscale GPTQ KL runs.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("/workspace/logs"))
    parser.add_argument("--view-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--markdown-name", default="gptq_qep_q5q6_gs64_joint_multiscale_standard.md")
    parser.add_argument("--csv-name", default="gptq_qep_q5q6_gs64_joint_multiscale_standard.csv")
    parser.add_argument("--title", default="GPTQ+QEP q5/q6->q4 gs64 Joint Multiscale KL")
    parser.add_argument(
        "--calibration-note",
        default=(
            "one joint mixed-scale JSONL per dataset; A0-A4 use "
            "`22@5120 + 55@2048 + 110@1024`, A5/A6 are uncapped all-data views."
        ),
    )
    parser.add_argument(
        "--hessian-note",
        default=(
            "`token` means `X^T X / total_tokens`; `maca` means "
            "`mean_i(X_i^T X_i / L_i)`; `fisher_emp` weights tokens by "
            "`||g||^2 / d_out`; `fisher_true` weights by `1 - sum(p^2)`."
        ),
    )
    parser.add_argument(
        "--quant-note",
        default="GPTQ+QEP, q5/q6->q4 schedule, group size 64, `qep.alpha=0.5`.",
    )
    parser.add_argument("--eval-note", default="`distribution_proxy` profile `standard`.")
    args = parser.parse_args()

    manifest = _read_json(args.manifest)
    if not isinstance(manifest, list):
        raise ValueError(f"Expected list manifest in {args.manifest}")
    view_report = _read_json(args.view_report) if args.view_report and args.view_report.exists() else None

    rows = [_collect_row(item, runs_root=args.runs_root, view_report=view_report) for item in manifest]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / args.csv_name, rows)
    report_path = args.output_dir / args.markdown_name
    report_path.write_text(
        _render_markdown(
            title=args.title,
            rows=rows,
            manifest_path=args.manifest,
            view_report_path=args.view_report,
            calibration_note=args.calibration_note,
            hessian_note=args.hessian_note,
            quant_note=args.quant_note,
            eval_note=args.eval_note,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"report": str(report_path), "rows": rows}, indent=2))
    return 0


def _collect_row(
    item: dict[str, Any],
    *,
    runs_root: Path,
    view_report: Any,
) -> dict[str, Any]:
    run_name = str(item["run_name"])
    run_dir = runs_root / run_name
    result_path = run_dir / "steps" / "eval_dist_proxy" / "dist_proxy_results.json"
    if not result_path.exists():
        raise FileNotFoundError(f"Missing distribution proxy results: {result_path}")
    results = _read_json(result_path)
    overall = dict(results["overall"])
    by_slice = dict(results.get("by_slice") or {})
    variant = str(item["variant"])
    view_summary = ((view_report or {}).get("variants") or {}).get(variant) or {}
    row: dict[str, Any] = {
        "variant": variant,
        "hessian_aggregation": item.get("hessian_aggregation"),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "config_path": item.get("config_path"),
        "view_count": view_summary.get("view_count"),
        "scale_counts": view_summary.get("scale_counts"),
        "token_p50": view_summary.get("token_p50"),
        "token_p90": view_summary.get("token_p90"),
        "token_max": view_summary.get("token_max"),
        "kl_mean": overall.get("kl_mean"),
        "kl_p95": overall.get("kl_p95"),
        "top1_agree": overall.get("top1_agree"),
        "ear_mean": overall.get("ear_mean"),
        "bf16_path_nll_gap": overall.get("bf16_path_nll_gap"),
        "lcp_mean": overall.get("lcp_mean"),
    }
    for slice_name in SLICE_ORDER:
        row[f"{slice_name}_kl"] = (by_slice.get(slice_name) or {}).get("kl_mean")
    return row


def _read_json(path: Path | None) -> Any:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "variant",
        "hessian_aggregation",
        "view_count",
        "scale_counts",
        "token_p50",
        "token_p90",
        "token_max",
        "kl_mean",
        "kl_p95",
        "top1_agree",
        "ear_mean",
        "bf16_path_nll_gap",
        "lcp_mean",
        *(f"{slice_name}_kl" for slice_name in SLICE_ORDER),
        "run_name",
        "run_dir",
        "config_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value


def _render_markdown(
    *,
    title: str,
    rows: list[dict[str, Any]],
    manifest_path: Path,
    view_report_path: Path | None,
    calibration_note: str,
    hessian_note: str,
    quant_note: str,
    eval_note: str,
) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Manifest: `{manifest_path}`",
    ]
    if view_report_path is not None:
        lines.append(f"- View report: `{view_report_path}`")
    lines.extend(
        [
            f"- Calibration: {calibration_note}",
            f"- Hessian aggregation: {hessian_note}",
            f"- Quant: {quant_note}",
            f"- Eval: {eval_note}",
            "",
            "Lower is better for KL and NLL gap. Higher is better for Top1, EAR, and LCP.",
            "",
            "| variant | H agg | views | scales | token p50 | token p90 | token max | kl_mean | kl_p95 | top1 | ear | nll_gap | lcp | code_kl | general_kl | ifeval_kl | mcq_kl | synthetic_kl |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['variant']} | `{row.get('hessian_aggregation')}` | "
            f"{fmt(row.get('view_count'))} | "
            f"`{row.get('scale_counts')}` | {fmt(row.get('token_p50'))} | "
            f"{fmt(row.get('token_p90'))} | {fmt(row.get('token_max'))} | "
            f"{fmt(row.get('kl_mean'))} | {fmt(row.get('kl_p95'))} | "
            f"{fmt(row.get('top1_agree'))} | {fmt(row.get('ear_mean'))} | "
            f"{fmt(row.get('bf16_path_nll_gap'))} | {fmt(row.get('lcp_mean'))} | "
            f"{fmt(row.get('code_kl'))} | {fmt(row.get('general_kl'))} | "
            f"{fmt(row.get('ifeval_kl'))} | {fmt(row.get('mcq_kl'))} | "
            f"{fmt(row.get('synthetic_kl'))} |"
        )
    lines.extend(
        [
            "",
            "## Run Artifacts",
            "",
            "| variant | run dir |",
            "|---|---|",
        ]
    )
    for row in rows:
        lines.append(f"| {row['variant']} | `{row['run_dir']}` |")
    lines.append("")
    return "\n".join(lines)


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:.2f}"
        return f"{value:.4f}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
