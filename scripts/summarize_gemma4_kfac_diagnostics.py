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
    "input_offdiag_energy_A",
    "kfac_offdiag_proxy",
]
TARGETS = [
    "hessian_rel_error_q4",
    "diag_hessian_rel_error_q4",
    "full_diag_H_error_gap_q4",
    "byte_efficiency_q4_to_q5",
    "is_ud_high_bit",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Gemma4 output-side K-FAC diagnostics.")
    parser.add_argument("--step-dir", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
    write_markdown(output_dir / "gemma4-kfac-output-curvature-diagnostics.md", joined, corr_rows, step_dirs)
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
            "hessian_rel_error_q4",
            "diag_hessian_rel_error_q4",
            "full_diag_H_error_gap_q4",
            "byte_efficiency_q4_to_q5",
            "byte_efficiency_q5_to_q6",
            "abs_weight_entropy_normalized",
            "row_norm_effective_rank_fraction",
        ):
            if key in tensor:
                merged[key] = tensor.get(key)
        assigned_bit = maybe_float(merged.get("assigned_bit_ud_q4_k_xl_gguf"))
        merged["is_ud_high_bit"] = (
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
) -> None:
    lines = [
        "# Gemma4 Output-Side K-FAC Diagnostics",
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
            "## Strongest Correlations",
            "",
            "| feature | target | n | spearman |",
            "|---|---|---:|---:|",
        ]
    )
    for row in corr_rows[:40]:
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
            "- `kfac_offdiag_proxy` combines input-side `A` offdiag with output-side `G` offdiag for modules that have a known input site.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def grouped(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key))].append(row)
    return dict(sorted(out.items()))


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


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def fmt(value: Any) -> str:
    if not is_number(value):
        return ""
    return f"{float(value):.6g}"


if __name__ == "__main__":
    main()
