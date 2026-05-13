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
    parser = argparse.ArgumentParser(
        description="Summarize GPT-5.5/Gemma4 multi-turn MaCa/Fisher ultrafast proxy runs."
    )
    parser.add_argument("--manifest", action="append", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("/workspace/logs"))
    parser.add_argument("--view-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--markdown-name", default="gpt55_multiturn_curvature_ultrafast22.md")
    parser.add_argument("--csv-name", default="gpt55_multiturn_curvature_ultrafast22.csv")
    args = parser.parse_args()

    manifests = [_read_json(path) for path in args.manifest]
    entries: list[dict[str, Any]] = []
    for manifest in manifests:
        if not isinstance(manifest, list):
            raise ValueError("Expected list manifest.")
        entries.extend(manifest)

    view_report = _read_json(args.view_report) if args.view_report and args.view_report.exists() else {}
    rows = [
        _collect_row(entry, runs_root=args.runs_root, view_report=view_report)
        for entry in entries
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / args.csv_name, rows)
    report = _render_markdown(
        rows=rows,
        manifests=args.manifest,
        view_report=args.view_report,
    )
    report_path = args.output_dir / args.markdown_name
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({"report": str(report_path), "rows": rows}, indent=2))
    return 0


def _collect_row(
    entry: dict[str, Any],
    *,
    runs_root: Path,
    view_report: dict[str, Any],
) -> dict[str, Any]:
    run_name = str(entry["run_name"])
    run_dir = runs_root / run_name
    result_path = run_dir / "steps" / "eval_dist_proxy" / "dist_proxy_results.json"
    if not result_path.exists():
        raise FileNotFoundError(f"Missing distribution proxy results: {result_path}")
    results = _read_json(result_path)
    overall = dict(results["overall"])
    by_slice = dict(results.get("by_slice") or {})
    variant = str(entry["variant"])
    view_summary = ((view_report or {}).get("variants") or {}).get(variant) or {}
    quant_meta = _load_quant_meta(run_dir)
    fisher_diag = ((quant_meta.get("gptq") or {}).get("fisher_weight_diagnostics") or {})
    row: dict[str, Any] = {
        "variant": variant,
        "policy": entry.get("calibration_view_policy") or _infer_policy(variant),
        "hessian": entry.get("hessian_slug") or entry.get("hessian_aggregation") or "token",
        "hessian_aggregation": entry.get("hessian_aggregation") or "token",
        "run_name": run_name,
        "run_dir": str(run_dir),
        "config_path": entry.get("config_path"),
        "view_count": view_summary.get("view_count"),
        "token_budget": _token_budget(view_summary),
        "token_p50": view_summary.get("token_p50"),
        "token_max": view_summary.get("token_max"),
        "kl_mean": overall.get("kl_mean"),
        "kl_p95": overall.get("kl_p95"),
        "top1_agree": overall.get("top1_agree"),
        "ear_mean": overall.get("ear_mean"),
        "bf16_path_nll_gap": overall.get("bf16_path_nll_gap"),
        "ifeval_top1": (by_slice.get("ifeval") or {}).get("top1_agree"),
        "fisher_min_neff_ratio": fisher_diag.get("min_neff_ratio"),
        "fisher_max_pareto_k": fisher_diag.get("max_pareto_k"),
        "fisher_max_top1_share": fisher_diag.get("max_top1_weight_share"),
    }
    for slice_name in SLICE_ORDER:
        row[f"{slice_name}_kl"] = (by_slice.get(slice_name) or {}).get("kl_mean")
    return row


def _load_quant_meta(run_dir: Path) -> dict[str, Any]:
    steps_dir = run_dir / "steps"
    if not steps_dir.exists():
        return {}
    for path in sorted(steps_dir.glob("*/meta.json")):
        try:
            payload = _read_json(path)
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("step_kind") == "quantize":
            return payload
    return {}


def _token_budget(view_summary: dict[str, Any]) -> Any:
    build_summary = view_summary.get("build_summary")
    if isinstance(build_summary, dict):
        scale_counts = build_summary.get("scale_counts")
        if isinstance(scale_counts, dict):
            total = 0
            for ctx_len, count in scale_counts.items():
                total += int(ctx_len) * int(count)
            return total
    if view_summary.get("token_budget") is not None:
        return view_summary.get("token_budget")
    view_count = view_summary.get("view_count")
    token_max = view_summary.get("token_max")
    if isinstance(view_count, int) and isinstance(token_max, int):
        return view_count * token_max
    return None


def _infer_policy(variant: str) -> str:
    if "multiscale" in variant:
        return "multiscale_budget112640"
    return "fixed5120"


def _read_json(path: Path | None) -> Any:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "policy",
        "variant",
        "hessian",
        "hessian_aggregation",
        "view_count",
        "token_budget",
        "token_p50",
        "token_max",
        "kl_mean",
        "kl_p95",
        "ifeval_kl",
        "ifeval_top1",
        "top1_agree",
        "ear_mean",
        "bf16_path_nll_gap",
        "mcq_kl",
        "fisher_min_neff_ratio",
        "fisher_max_pareto_k",
        "fisher_max_top1_share",
        "run_name",
        "run_dir",
        "config_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _render_markdown(
    *,
    rows: list[dict[str, Any]],
    manifests: list[Path],
    view_report: Path | None,
) -> str:
    lines = [
        "# GPT-5.5/Gemma4 Multi-Turn MaCa/Fisher Ultrafast22",
        "",
        f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Manifests: `{', '.join(str(path) for path in manifests)}`",
    ]
    if view_report is not None:
        lines.append(f"- View report: `{view_report}`")
    lines.extend(
        [
            "- Budget: fixed rows use 22x5120 where available; multiscale rows use the same 112640-token nominal budget.",
            "- `predvar_scalar` is the old closed-form scalar proxy, not MC Fisher.",
            "- `true_mc_clip0p999_mix0p1` is one-sample predictive MC Fisher with q=0.999 clipping and 10% token-baseline mix.",
            "",
            "| policy | variant | H | views | budget | KL mean | KL p95 | IFEval KL | IFEval top1 | top1 | EAR | NLL gap | MCQ KL | Fisher N_eff min | Fisher k max | Fisher top1 share |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['variant']} | `{row['hessian']}` | "
            f"{fmt(row.get('view_count'))} | {fmt(row.get('token_budget'))} | "
            f"{fmt(row.get('kl_mean'))} | {fmt(row.get('kl_p95'))} | "
            f"{fmt(row.get('ifeval_kl'))} | {fmt(row.get('ifeval_top1'))} | "
            f"{fmt(row.get('top1_agree'))} | {fmt(row.get('ear_mean'))} | "
            f"{fmt(row.get('bf16_path_nll_gap'))} | {fmt(row.get('mcq_kl'))} | "
            f"{fmt(row.get('fisher_min_neff_ratio'))} | "
            f"{fmt(row.get('fisher_max_pareto_k'))} | "
            f"{fmt(row.get('fisher_max_top1_share'))} |"
        )
    lines.extend(["", "## Run Directories", "", "| variant | H | run |", "|---|---|---|"])
    for row in rows:
        lines.append(f"| {row['variant']} | `{row['hessian']}` | `{row['run_name']}` |")
    lines.append("")
    return "\n".join(lines)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value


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
