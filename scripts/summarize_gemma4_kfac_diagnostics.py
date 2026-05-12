#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_STEP_DIRS = [
    Path("/workspace/logs/gemma4_e4b_it_bf16_kfac_bartowski_v5_64x512/steps/diagnose_kfac"),
    Path("/workspace/logs/gemma4_e4b_it_bf16_kfac_mlx_community_v5_64x512/steps/diagnose_kfac"),
    Path("/workspace/logs/gemma4_e4b_it_bf16_kfac_dist_proxy_mix/steps/diagnose_kfac"),
]
DEFAULT_OUTPUT_DIR = Path("/workspace/logs/gemma4_kfac_diagnostic_report_2026_05_11")

MODULE_TO_INPUT_SITE = {
    "q_proj": "attn_in",
    "k_proj": "attn_in",
    "v_proj": "attn_in",
    "o_proj": "o_proj_in",
    "gate_proj": "mlp_in",
    "up_proj": "mlp_in",
    "down_proj": "down_proj_in",
}
FEATURES = [
    "corr_offdiag_energy_G",
    "raw_offdiag_energy_G",
    "diag_cv_G",
    "effective_rank_fraction_G",
    "participation_rank_G",
    "corr_offdiag_energy_G_emp_norm",
    "effective_rank_fraction_G_emp_norm",
    "diag_cv_A_emp",
    "diag_cv_A_true_scalar",
    "diag_effective_rank_fraction_A_emp",
    "diag_effective_rank_fraction_A_true_scalar",
    "hessian_rel_error_q4_A_emp",
    "hessian_rel_error_q4_A_true_scalar",
    "input_offdiag_energy_A",
    "input_effective_rank_fraction_A",
    "kfac_offdiag_proxy",
]
SENSITIVITY_TARGETS = [
    "hessian_rel_error_q4",
    "diag_hessian_rel_error_q4",
    "hessian_rel_error_q4_A_baseline_tail",
    "hessian_rel_error_q4_A_maca",
    "hessian_rel_error_q4_A_emp",
    "hessian_rel_error_q4_A_true_scalar",
    "full_diag_H_error_gap_q4",
    "byte_efficiency_q4_to_q5",
    "is_xl_reference_high_bit",
]
GEOMETRY_TARGETS = [
    "input_top1pct_jaccard_A",
    "input_top5pct_jaccard_A",
    "input_top10pct_jaccard_A",
    "input_diag_cv_A",
    "input_effective_rank_fraction_A",
    "abs_weight_entropy_normalized",
    "row_norm_effective_rank_fraction",
    "group_scale_cv",
    "sym_asym_error_ratio",
    "assigned_bit_xl_reference",
]
TARGETS = SENSITIVITY_TARGETS + GEOMETRY_TARGETS


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Gemma4 output-side K-FAC diagnostics.")
    parser.add_argument("--step-dir", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-title", default="Gemma4 Output-Side K-FAC Diagnostics")
    parser.add_argument("--markdown-name", default="gemma4-kfac-output-curvature-diagnostics.md")
    args = parser.parse_args()

    step_dirs = args.step_dir or DEFAULT_STEP_DIRS
    runs = [DiagnosticRun(step_dir) for step_dir in step_dirs]
    joined = []
    for run in runs:
        joined.extend(join_run(run))

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "kfac_joined_features.csv", joined)
    corr_rows = correlation_rows(joined)
    write_csv(output_dir / "kfac_feature_correlations.csv", corr_rows)
    write_markdown(
        output_dir / args.markdown_name,
        joined,
        corr_rows,
        step_dirs,
        title=str(args.report_title),
    )
    print(json.dumps({"output_dir": str(output_dir), "rows": len(joined)}, indent=2))


class DiagnosticRun:
    def __init__(self, step_dir: Path) -> None:
        self.step_dir = step_dir
        self.tensor_rows = load_jsonl(step_dir / "tensor_features.jsonl")
        self.hessian_rows = load_jsonl(step_dir / "input_site_hessian.jsonl")
        self.output_rows = load_jsonl(step_dir / "output_grad_curvature.jsonl")
        if not self.output_rows:
            raise FileNotFoundError(f"No output_grad_curvature.jsonl rows under {step_dir}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def join_run(run: DiagnosticRun) -> list[dict[str, Any]]:
    tensor_by_key = {
        (row.get("data_source"), row.get("module_name")): row
        for row in run.tensor_rows
    }
    hessian_by_key = {
        (row.get("data_source"), int(row.get("layer_index")), row.get("site_family")): row
        for row in run.hessian_rows
        if row.get("layer_index") is not None
    }
    out: list[dict[str, Any]] = []
    for row in run.output_rows:
        merged = dict(row)
        source = row.get("data_source")
        module_name = row.get("module_name")
        tensor = tensor_by_key.get((source, module_name), {})
        for key in (
            "assigned_bit_ud_q4_k_xl_gguf",
            "assigned_bit_q4_k_m_gguf",
            "assigned_bit_gptq_qep_xl",
            "assigned_bit_q5_to_q4_gs64",
            "assigned_bit_q5_q6_to_q4_gs64",
            "hessian_rel_error_q4",
            "diag_hessian_rel_error_q4",
            "full_diag_H_error_gap_q4",
            "byte_efficiency_q4_to_q5",
            "byte_efficiency_q5_to_q6",
            "abs_weight_entropy_normalized",
            "row_norm_effective_rank_fraction",
            "group_scale_cv",
            "sym_asym_error_ratio",
        ):
            if key in tensor:
                merged[key] = tensor.get(key)
        assigned_bit = first_float(
            merged.get("assigned_bit_ud_q4_k_xl_gguf"),
            merged.get("assigned_bit_gptq_qep_xl"),
            merged.get("assigned_bit_q5_q6_to_q4_gs64"),
        )
        merged["assigned_bit_xl_reference"] = assigned_bit
        merged["is_xl_reference_high_bit"] = (
            1.0 if assigned_bit is not None and assigned_bit >= 5.0 else
            0.0 if assigned_bit is not None else
            None
        )
        site = MODULE_TO_INPUT_SITE.get(str(row.get("module_short_name") or ""))
        if site is not None and row.get("layer_index") is not None:
            hessian = hessian_by_key.get((source, int(row["layer_index"]), site), {})
            if hessian:
                input_offdiag = maybe_float(hessian.get("offdiag_energy"))
                merged["input_site_family_A"] = site
                merged["input_offdiag_energy_A"] = input_offdiag
                merged["input_effective_rank_fraction_A"] = hessian.get("effective_rank_fraction_H")
                merged["input_diag_cv_A"] = hessian.get("diag_cv")
                merged["input_top1pct_jaccard_A"] = hessian.get("top1pct_active_dim_jaccard_halves")
                merged["input_top5pct_jaccard_A"] = hessian.get("top5pct_active_dim_jaccard_halves")
                merged["input_top10pct_jaccard_A"] = hessian.get("top10pct_active_dim_jaccard_halves")
                if input_offdiag is not None:
                    diag_fraction_a = math.sqrt(max(0.0, 1.0 - input_offdiag * input_offdiag))
                    diag_fraction_g = maybe_float(merged.get("corr_diag_energy_fraction_G"))
                    if diag_fraction_g is not None:
                        diag_kfac_fraction = diag_fraction_a * diag_fraction_g
                        merged["diag_kfac_energy_fraction"] = diag_kfac_fraction
                        merged["kfac_offdiag_proxy"] = math.sqrt(
                            max(0.0, 1.0 - diag_kfac_fraction * diag_kfac_fraction)
                        )
        out.append(merged)
    return out


def correlation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for feature in FEATURES:
        for target in TARGETS:
            pairs = [
                (float(row[feature]), float(row[target]))
                for row in rows
                if is_number(row.get(feature)) and is_number(row.get(target))
            ]
            if len(pairs) < 3:
                continue
            out.append(
                {
                    "feature": feature,
                    "target": target,
                    "n": len(pairs),
                    "spearman": spearman(pairs),
                }
            )
    out.sort(key=lambda row: abs(float(row["spearman"])), reverse=True)
    return out


def spearman(pairs: list[tuple[float, float]]) -> float:
    xs = rank([x for x, _ in pairs])
    ys = rank([y for _, y in pairs])
    return pearson(xs, ys)


def rank(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        avg = 0.5 * (index + end - 1) + 1.0
        for original_index, _value in ordered[index:end]:
            ranks[original_index] = avg
        index = end
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    denom = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    if denom <= 0.0:
        return 0.0
    return sum(x * y for x, y in zip(dx, dy)) / denom


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})


def write_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    corr_rows: list[dict[str, Any]],
    step_dirs: list[Path],
    title: str,
) -> None:
    lines = [
        f"# {title}",
        "",
        "## Inputs",
        "",
    ]
    for step_dir in step_dirs:
        lines.append(f"- `{step_dir}`")
    lines.extend(
        [
            "",
            "## Dataset Summary",
            "",
            "| source | rows | mean corr offdiag G | mean K-FAC offdiag proxy |",
            "|---|---:|---:|---:|",
        ]
    )
    for source, source_rows in grouped(rows, "data_source").items():
        lines.append(
            f"| {source} | {len(source_rows)} | "
            f"{fmt(mean(source_rows, 'corr_offdiag_energy_G'))} | "
            f"{fmt(mean(source_rows, 'kfac_offdiag_proxy'))} |"
        )
    lines.extend(
        [
            "",
            "## Dataset Geometry Summary",
            "",
            "| source | rows | corr offdiag G | raw offdiag G | input offdiag A | K-FAC proxy | high-bit share |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for source, source_rows in grouped(rows, "data_source").items():
        lines.append(
            f"| {source} | {len(source_rows)} | "
            f"{fmt(mean(source_rows, 'corr_offdiag_energy_G'))} | "
            f"{fmt(mean(source_rows, 'raw_offdiag_energy_G'))} | "
            f"{fmt(mean(source_rows, 'input_offdiag_energy_A'))} | "
            f"{fmt(mean(source_rows, 'kfac_offdiag_proxy'))} | "
            f"{fmt(mean(source_rows, 'is_xl_reference_high_bit'))} |"
        )
    lines.extend(
        [
            "",
            "## Estimator Ablation Summary",
            "",
            "| source | rows | corr G | corr G norm | q4 baseline A | q4 MaCa A | q4 empirical-weighted A | q4 true-scalar A | erank A emp | erank A true | true output trace |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for source, source_rows in grouped(rows, "data_source").items():
        module_rows = [row for row in source_rows if row.get("module_family") != "lm_head"]
        true_rows = [row for row in source_rows if row.get("curvature_kind") == "true_fisher_output"]
        lines.append(
            f"| {source} | {len(module_rows)} | "
            f"{fmt(mean(module_rows, 'corr_offdiag_energy_G'))} | "
            f"{fmt(mean(module_rows, 'corr_offdiag_energy_G_emp_norm'))} | "
            f"{fmt(mean(module_rows, 'hessian_rel_error_q4_A_baseline_tail'))} | "
            f"{fmt(mean(module_rows, 'hessian_rel_error_q4_A_maca'))} | "
            f"{fmt(mean(module_rows, 'hessian_rel_error_q4_A_emp'))} | "
            f"{fmt(mean(module_rows, 'hessian_rel_error_q4_A_true_scalar'))} | "
            f"{fmt(mean(module_rows, 'diag_effective_rank_fraction_A_emp'))} | "
            f"{fmt(mean(module_rows, 'diag_effective_rank_fraction_A_true_scalar'))} | "
            f"{fmt(mean(true_rows, 'true_fisher_trace_mean'))} |"
        )
    lines.extend(
        [
            "",
            "## Family Summary",
            "",
            "| source | family | rows | high-bit share | corr G | raw G | erank G | input offdiag A | K-FAC proxy | q4 H error | full-vs-diag gap | top5 Jaccard A |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for source, source_rows in grouped(rows, "data_source").items():
        for family, family_rows in grouped(source_rows, "module_family").items():
            lines.append(
                f"| {source} | {family} | {len(family_rows)} | "
                f"{fmt(mean(family_rows, 'is_xl_reference_high_bit'))} | "
                f"{fmt(mean(family_rows, 'corr_offdiag_energy_G'))} | "
                f"{fmt(mean(family_rows, 'raw_offdiag_energy_G'))} | "
                f"{fmt(mean(family_rows, 'effective_rank_fraction_G'))} | "
                f"{fmt(mean(family_rows, 'input_offdiag_energy_A'))} | "
                f"{fmt(mean(family_rows, 'kfac_offdiag_proxy'))} | "
                f"{fmt(mean(family_rows, 'hessian_rel_error_q4'))} | "
                f"{fmt(mean(family_rows, 'full_diag_H_error_gap_q4'))} | "
                f"{fmt(mean(family_rows, 'input_top5pct_jaccard_A'))} |"
            )
    lines.extend(
        [
            "",
            "## Assigned Bit Summary",
            "",
            "| source | XL reference bit | rows | corr G | input offdiag A | K-FAC proxy | q4 H error | full-vs-diag gap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for source, source_rows in grouped(rows, "data_source").items():
        for bit, bit_rows in grouped_by_numeric(source_rows, "assigned_bit_xl_reference").items():
            lines.append(
                f"| {source} | {fmt(bit)} | {len(bit_rows)} | "
                f"{fmt(mean(bit_rows, 'corr_offdiag_energy_G'))} | "
                f"{fmt(mean(bit_rows, 'input_offdiag_energy_A'))} | "
                f"{fmt(mean(bit_rows, 'kfac_offdiag_proxy'))} | "
                f"{fmt(mean(bit_rows, 'hessian_rel_error_q4'))} | "
                f"{fmt(mean(bit_rows, 'full_diag_H_error_gap_q4'))} |"
            )
    lines.extend(
        [
            "",
            "## Top Corr Offdiag G",
            "",
            "| source | layer | module | family | rows | corr offdiag G | raw offdiag G | eff rank frac G |",
            "|---|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in top_rows(rows, "corr_offdiag_energy_G", limit=30):
        lines.append(
            f"| {row.get('data_source')} | {row.get('layer_index')} | "
            f"`{row.get('module_name')}` | {row.get('module_family')} | "
            f"{row.get('rows_used')} | {fmt(row.get('corr_offdiag_energy_G'))} | "
            f"{fmt(row.get('raw_offdiag_energy_G'))} | {fmt(row.get('effective_rank_fraction_G'))} |"
        )
    lines.extend(
        [
            "",
            "## Top K-FAC Offdiag Proxy",
            "",
            "| source | layer | module | family | input site | corr offdiag G | input offdiag A | K-FAC proxy | q4 H error |",
            "|---|---:|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in top_rows(rows, "kfac_offdiag_proxy", limit=30):
        lines.append(
            f"| {row.get('data_source')} | {row.get('layer_index')} | "
            f"`{row.get('module_name')}` | {row.get('module_family')} | "
            f"{row.get('input_site_family_A') or ''} | "
            f"{fmt(row.get('corr_offdiag_energy_G'))} | "
            f"{fmt(row.get('input_offdiag_energy_A'))} | "
            f"{fmt(row.get('kfac_offdiag_proxy'))} | "
            f"{fmt(row.get('hessian_rel_error_q4'))} |"
        )
    lines.extend(
        [
            "",
            "## Top Weighted-A q4 Damage",
            "",
            "| estimator | source | layer | module | family | q4 damage | baseline q4 | corr G | corr G norm |",
            "|---|---|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("hessian_rel_error_q4_A_emp", "A_emp"),
        ("hessian_rel_error_q4_A_true_scalar", "A_true_scalar"),
        ("hessian_rel_error_q4_A_maca", "A_maca"),
    ):
        for row in top_rows(rows, key, limit=10):
            lines.append(
                f"| {label} | {row.get('data_source')} | {row.get('layer_index')} | "
                f"`{row.get('module_name')}` | {row.get('module_family')} | "
                f"{fmt(row.get(key))} | "
                f"{fmt(row.get('hessian_rel_error_q4_A_baseline_tail'))} | "
                f"{fmt(row.get('corr_offdiag_energy_G'))} | "
                f"{fmt(row.get('corr_offdiag_energy_G_emp_norm'))} |"
            )
    lines.extend(
        [
            "",
            "## Top Full-vs-Diagonal Hessian Gap",
            "",
            "| source | layer | module | family | bit | full-vs-diag gap | q4 H error | corr G | input offdiag A | K-FAC proxy |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in top_rows(rows, "full_diag_H_error_gap_q4", limit=30):
        lines.append(
            f"| {row.get('data_source')} | {row.get('layer_index')} | "
            f"`{row.get('module_name')}` | {row.get('module_family')} | "
            f"{fmt(row.get('assigned_bit_xl_reference'))} | "
            f"{fmt(row.get('full_diag_H_error_gap_q4'))} | "
            f"{fmt(row.get('hessian_rel_error_q4'))} | "
            f"{fmt(row.get('corr_offdiag_energy_G'))} | "
            f"{fmt(row.get('input_offdiag_energy_A'))} | "
            f"{fmt(row.get('kfac_offdiag_proxy'))} |"
        )
    lines.extend(
        [
            "",
            "## Strongest Sensitivity Correlations",
            "",
            "| feature | target | n | spearman |",
            "|---|---|---:|---:|",
        ]
    )
    for row in filter_corr_rows(corr_rows, SENSITIVITY_TARGETS)[:40]:
        lines.append(
            f"| `{row['feature']}` | `{row['target']}` | {row['n']} | {fmt(row['spearman'])} |"
        )
    lines.extend(
        [
            "",
            "## Strongest Geometry Correlations",
            "",
            "| feature | target | n | spearman |",
            "|---|---|---:|---:|",
        ]
    )
    for row in filter_corr_rows(corr_rows, GEOMETRY_TARGETS)[:40]:
        lines.append(
            f"| `{row['feature']}` | `{row['target']}` | {row['n']} | {fmt(row['spearman'])} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `G` is collected from output gradients under next-token CE loss.",
            "- `corr_offdiag_energy_G` measures output-channel correlation after diagonal normalization.",
            "- `G_emp_norm` repeats the same output-gradient covariance after unit-normalising each per-token gradient vector.",
            "- `A_emp` weights each input token by `||g_emp||^2`; `A_true_scalar` weights it by `1 - ||p||^2`; `A_maca` gives each sequence equal mass.",
            "- `G_true` rows are closed-form output-layer True Fisher diagnostics over the final-token distribution, with a sampled vocabulary submatrix for spectrum/offdiag metrics.",
            "- `kfac_offdiag_proxy` combines input-side `A` offdiag with output-side `G` offdiag for modules that have a known input site.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def grouped(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key))].append(row)
    return dict(sorted(out.items()))


def grouped_by_numeric(rows: list[dict[str, Any]], key: str) -> dict[float, list[dict[str, Any]]]:
    out: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = maybe_float(row.get(key))
        if value is None:
            continue
        out[value].append(row)
    return dict(sorted(out.items()))


def filter_corr_rows(rows: list[dict[str, Any]], targets: list[str]) -> list[dict[str, Any]]:
    target_set = set(targets)
    return [row for row in rows if row.get("target") in target_set]


def top_rows(rows: list[dict[str, Any]], key: str, *, limit: int) -> list[dict[str, Any]]:
    usable = [row for row in rows if is_number(row.get(key))]
    usable.sort(key=lambda row: float(row[key]), reverse=True)
    return usable[:limit]


def mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if is_number(row.get(key))]
    if not values:
        return None
    return sum(values) / len(values)


def maybe_float(value: Any) -> float | None:
    if is_number(value):
        return float(value)
    return None


def first_float(*values: Any) -> float | None:
    for value in values:
        parsed = maybe_float(value)
        if parsed is not None:
            return parsed
    return None


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def fmt(value: Any) -> str:
    if not is_number(value):
        return ""
    return f"{float(value):.6g}"


if __name__ == "__main__":
    main()
