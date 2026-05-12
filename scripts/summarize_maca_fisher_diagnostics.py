#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_STEP_DIR = Path(
    "/workspace/logs/gemma4_e4b_it_bf16_maca_fisher_a0_a1_a2_packed_per_scale/steps/diagnose_maca_fisher"
)
DEFAULT_OUTPUT_DIR = Path("/workspace/logs/calibration-data/maca_fisher_a0_a1_a2_packed_per_scale_diagnostics")

MODES = [
    ("A_baseline_tail", "token"),
    ("A_maca", "maca"),
    ("A_emp", "fisher_emp"),
    ("A_true_scalar", "fisher_true_scalar"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize MaCa/Fisher A diagnostics.")
    parser.add_argument("--step-dir", type=Path, default=DEFAULT_STEP_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--markdown-name", default="maca_fisher_a0_a1_a2_packed_per_scale.md")
    parser.add_argument("--title", default="MaCa/Fisher Packed Per-Scale Calibration Diagnostics")
    parser.add_argument(
        "--scales-note",
        default="`5120/2048/1024` with `22/55/110` windows.",
    )
    parser.add_argument("--extra-note", action="append", default=[])
    args = parser.parse_args()

    rows = [
        row
        for row in load_jsonl(args.step_dir / "output_grad_curvature.jsonl")
        if row.get("module_family") != "lm_head"
    ]
    if not rows:
        raise FileNotFoundError(f"No module output rows under {args.step_dir}")

    long_rows = mode_rows(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "maca_fisher_mode_summary.csv", aggregate_rows(long_rows))
    write_csv(args.output_dir / "maca_fisher_mode_rows.csv", long_rows)
    report_path = args.output_dir / args.markdown_name
    report_path.write_text(
        render_markdown(
            rows,
            long_rows,
            args.step_dir,
            title=args.title,
            scales_note=args.scales_note,
            extra_notes=args.extra_note,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "report": str(report_path),
                "module_rows": len(rows),
                "mode_rows": len(long_rows),
            },
            indent=2,
        )
    )
    return 0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mode_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        variant, ctx_len = parse_source(str(row.get("data_source") or ""))
        for mode_key, mode_name in MODES:
            out.append(
                {
                    "data_source": row.get("data_source"),
                    "variant": variant,
                    "ctx_len": ctx_len,
                    "mode": mode_name,
                    "mode_key": mode_key,
                    "layer_index": row.get("layer_index"),
                    "module_name": row.get("module_name"),
                    "module_short_name": row.get("module_short_name"),
                    "module_family": row.get("module_family"),
                    "rows_used": row.get("rows_used"),
                    "q4_weighted_damage": row.get(f"hessian_rel_error_q4_{mode_key}"),
                    "diag_cv": row.get(f"diag_cv_{mode_key}"),
                    "diag_erank_frac": row.get(f"diag_effective_rank_fraction_{mode_key}"),
                    "weighted_diag_cv": row.get(f"weighted_diag_cv_{mode_key}"),
                    "weighted_diag_erank_frac": row.get(f"weighted_diag_effective_rank_fraction_{mode_key}"),
                    "weighted_erank_frac_H": row.get(f"weighted_effective_rank_fraction_H_{mode_key}"),
                    "weighted_offdiag_energy": row.get(f"weighted_offdiag_energy_{mode_key}"),
                    "weighted_top5_jaccard": row.get(
                        f"weighted_top5pct_active_dim_jaccard_halves_{mode_key}"
                    ),
                    "weighted_trace_per_dim": row.get(f"weighted_trace_per_dim_{mode_key}"),
                    "weighted_positive_tokens": row.get(f"weighted_positive_weight_tokens_{mode_key}"),
                }
            )
    return out


def parse_source(source: str) -> tuple[str, int | None]:
    match = re.match(r"^(?P<variant>A[0-9]_.+)_(?P<ctx>5120|2048|1024)$", source)
    if not match:
        return source, None
    return match.group("variant"), int(match.group("ctx"))


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for keys, group_rows in grouped(rows, ("variant", "ctx_len", "mode")).items():
        variant, ctx_len, mode = keys
        out.append(summary_record(variant=variant, ctx_len=ctx_len, mode=mode, rows=group_rows))
    for keys, group_rows in grouped(rows, ("variant", "mode")).items():
        variant, mode = keys
        out.append(summary_record(variant=variant, ctx_len="all", mode=mode, rows=group_rows))
    out.sort(key=lambda row: (str(row["variant"]), _ctx_sort_key(row["ctx_len"]), str(row["mode"])))
    return out


def summary_record(*, variant: Any, ctx_len: Any, mode: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "variant": variant,
        "ctx_len": ctx_len,
        "mode": mode,
        "rows": len(rows),
        "q4_weighted_damage_mean": mean(rows, "q4_weighted_damage"),
        "diag_cv_mean": mean(rows, "diag_cv"),
        "weighted_diag_cv_mean": mean(rows, "weighted_diag_cv"),
        "weighted_erank_frac_H_mean": mean(rows, "weighted_erank_frac_H"),
        "weighted_offdiag_energy_mean": mean(rows, "weighted_offdiag_energy"),
        "weighted_top5_jaccard_mean": mean(rows, "weighted_top5_jaccard"),
        "weighted_trace_per_dim_mean": mean(rows, "weighted_trace_per_dim"),
        "weighted_positive_tokens_mean": mean(rows, "weighted_positive_tokens"),
    }


def render_markdown(
    module_rows: list[dict[str, Any]],
    long_rows: list[dict[str, Any]],
    step_dir: Path,
    *,
    title: str,
    scales_note: str,
    extra_notes: list[str],
) -> str:
    summary = aggregate_rows(long_rows)
    variants = sorted({str(row.get("variant")) for row in long_rows if row.get("variant")})
    source_text = ", ".join(f"`{variant}`" for variant in variants) if variants else "`unknown`"
    lines = [
        f"# {title}",
        "",
        f"- Step dir: `{step_dir}`",
        f"- Sources: {source_text}.",
        f"- Scales: {scales_note}",
        "- Modes: `token = X^T X / total tokens`, `maca = mean_i(X_i^T X_i / L_i)`, `fisher_emp = ||g||^2` weighted, `fisher_true_scalar = (1 - ||p||^2)` weighted.",
        "",
        "## q4 Weighted Damage",
        "",
        "`q4` here means a diagnostic groupwise 4-bit quantize/dequantize of the current layer weight, not QEP and not the production GPTQ solve.",
        "For a layer weight `W`, the diagnostic builds `Q4(W) = dequantize(quantize_4bit_groupwise(W))` with the configured group size and measures the relative weighted output perturbation on stored calibration activations:",
        "",
        "```text",
        "damage_q4 = sum_t a_t * ||x_t (W - Q4(W))^T||^2 / sum_t a_t * ||x_t W^T||^2",
        "```",
        "",
        "`a_t` is the mode-specific token weight: `1` for token, `1 / L_i` for MaCa, `||g_t||^2` for empirical Fisher, and `1 - ||p_t||^2` for the true-scalar Fisher proxy. Lower values mean that this q4 perturbation is less damaging under that weighting. This is a proxy diagnostic; GPTQ accumulation and quantization are not changed by this report.",
        "",
        "## By Source And Scale",
        "",
        "| variant | ctx | mode | rows | q4 weighted damage | diag cv | H erank frac | offdiag energy | top5 Jaccard | trace/dim |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [item for item in summary if item["ctx_len"] != "all"]:
        lines.append(summary_line(row))
    lines.extend(
        [
            "",
            "## Collapsed By Source",
            "",
            "| variant | mode | rows | q4 weighted damage | diag cv | H erank frac | offdiag energy | top5 Jaccard | trace/dim |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in [item for item in summary if item["ctx_len"] == "all"]:
        lines.append(
            f"| {row['variant']} | {row['mode']} | {row['rows']} | "
            f"{fmt(row['q4_weighted_damage_mean'])} | "
            f"{fmt(row['weighted_diag_cv_mean'])} | "
            f"{fmt(row['weighted_erank_frac_H_mean'])} | "
            f"{fmt(row['weighted_offdiag_energy_mean'])} | "
            f"{fmt(row['weighted_top5_jaccard_mean'])} | "
            f"{fmt(row['weighted_trace_per_dim_mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Family View",
            "",
            "| variant | ctx | family | mode | rows | q4 weighted damage | H erank frac | offdiag energy | top5 Jaccard |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for keys, rows in grouped(long_rows, ("variant", "ctx_len", "module_family", "mode")).items():
        variant, ctx_len, family, mode = keys
        lines.append(
            f"| {variant} | {ctx_len} | {family} | {mode} | {len(rows)} | "
            f"{fmt(mean(rows, 'q4_weighted_damage'))} | "
            f"{fmt(mean(rows, 'weighted_erank_frac_H'))} | "
            f"{fmt(mean(rows, 'weighted_offdiag_energy'))} | "
            f"{fmt(mean(rows, 'weighted_top5_jaccard'))} |"
        )
    lines.extend(
        [
            "",
            "## Largest Fisher Emp Damage",
            "",
            "| variant | ctx | layer | module | family | q4 fisher emp | q4 token | offdiag emp | top5 emp |",
            "|---|---:|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    token_by_site = {
        (
            row.get("data_source"),
            row.get("layer_index"),
            row.get("module_name"),
        ): row.get("q4_weighted_damage")
        for row in long_rows
        if row.get("mode") == "token"
    }
    fisher_rows = [row for row in long_rows if row.get("mode") == "fisher_emp"]
    for row in top_rows(fisher_rows, "q4_weighted_damage", limit=25):
        token_damage = token_by_site.get((row.get("data_source"), row.get("layer_index"), row.get("module_name")))
        lines.append(
            f"| {row.get('variant')} | {row.get('ctx_len')} | {row.get('layer_index')} | "
            f"`{row.get('module_short_name')}` | {row.get('module_family')} | "
            f"{fmt(row.get('q4_weighted_damage'))} | {fmt(token_damage)} | "
            f"{fmt(row.get('weighted_offdiag_energy'))} | {fmt(row.get('weighted_top5_jaccard'))} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- This is diagnostic-only: GPTQ accumulation and quantization are unchanged.",
            "- `q4 weighted damage` reuses the same groupwise q4 perturbation and changes only the activation Hessian weighting.",
            "- Weighted structure metrics are computed on the stored activation tail capped by `output_curvature_weighted_input_max_tokens`.",
            "- Prior 5120 KL anchors for the 22-window smoke were approximately A0 `0.0803`, A1 `0.0852`, A2 `0.0925`.",
        ]
    )
    for note in extra_notes:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def summary_line(row: dict[str, Any]) -> str:
    return (
        f"| {row['variant']} | {row['ctx_len']} | {row['mode']} | {row['rows']} | "
        f"{fmt(row['q4_weighted_damage_mean'])} | "
        f"{fmt(row['weighted_diag_cv_mean'])} | "
        f"{fmt(row['weighted_erank_frac_H_mean'])} | "
        f"{fmt(row['weighted_offdiag_energy_mean'])} | "
        f"{fmt(row['weighted_top5_jaccard_mean'])} | "
        f"{fmt(row['weighted_trace_per_dim_mean'])} |"
    )


def grouped(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    out: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[tuple(row.get(key) for key in keys)].append(row)
    return dict(sorted(out.items(), key=lambda item: tuple(str(part) for part in item[0])))


def top_rows(rows: list[dict[str, Any]], key: str, *, limit: int) -> list[dict[str, Any]]:
    usable = [row for row in rows if is_number(row.get(key))]
    usable.sort(key=lambda row: float(row[key]), reverse=True)
    return usable[:limit]


def mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if is_number(row.get(key))]
    if not values:
        return None
    return sum(values) / len(values)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:.2f}"
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _ctx_sort_key(value: Any) -> int:
    if value == "all":
        return 999999
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except Exception:
        return 999998


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
