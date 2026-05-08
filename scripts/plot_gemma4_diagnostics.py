#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


RUN_DATE = "2026-05-08"
DEFAULT_OUTPUT_DIR = Path("/workspace/logs/gemma4_diagnostic_dashboard_2026_05_08")
DEFAULT_GEMMA_RUN = Path(
    "/workspace/logs/gemma4_e4b_it_bf16_combined_diagnostics_bartowski_v5_64x512/steps/diagnose_combined"
)
DEFAULT_LLAMA_RUN = Path(
    "/workspace/logs/llama2_7b_bf16_combined_diagnostics_bartowski_v5_64x512/steps/diagnose_combined"
)

MODULE_ORDER = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "embed_tokens_per_layer",
    "per_layer_input_gate",
    "per_layer_projection",
    "per_layer_model_projection",
]
SITE_ORDER = ["attn_in", "o_proj_in", "mlp_in", "down_proj_in"]
FEATURES = [
    "effective_rank_H",
    "effective_rank_fraction_H",
    "energy_at_128",
    "energy_at_256",
    "energy_at_512",
    "diag_effective_rank_fraction",
    "diag_cv",
    "max_diag_over_median_diag",
    "offdiag_energy",
    "top1pct_active_dim_jaccard_halves",
    "top5pct_active_dim_jaccard_halves",
    "top10pct_active_dim_jaccard_halves",
    "row_norm_effective_rank_fraction",
    "abs_weight_entropy_normalized",
    "group_scale_cv",
    "sym_asym_error_ratio",
]
TARGETS = [
    "hessian_rel_error_q4",
    "diag_hessian_rel_error_q4",
    "full_diag_H_error_gap_q4",
    "byte_efficiency_q4_to_q5",
    "byte_efficiency_q5_to_q6",
    "is_ud_high_bit",
]
SCATTER_FEATURES = [
    ("effective_rank_H", "effective rank"),
    ("energy_at_256", "energy@256"),
    ("diag_effective_rank_fraction", "diag effective rank / dim"),
    ("top5pct_active_dim_jaccard_halves", "top5% Jaccard halves"),
]
FAMILY_COLORS = {
    "attention": "#2F6BFF",
    "FFN": "#D45500",
    "PLE": "#7A3DB8",
    "embeddings": "#2F8F57",
    "other": "#666666",
}


QUALITY_DISTRIBUTION = [
    {"name": "BF16", "kl": 0.0000, "kl_p95": 0.0000, "top1": 1.0000, "lcp": 50.45},
    {"name": "UD-Q4_K_XL", "kl": 0.0322, "kl_p95": 0.1555, "top1": 0.9392, "lcp": 15.41},
    {"name": "Llama-K imatrix", "kl": 0.0345, "kl_p95": 0.1658, "top1": 0.9378, "lcp": 14.64},
    {"name": "GPTQ+QEP XL", "kl": 0.0364, "kl_p95": 0.1691, "top1": 0.9356, "lcp": 14.40},
    {"name": "GPTQ+QEP q5->q4", "kl": 0.0414, "kl_p95": 0.1930, "top1": 0.9302, "lcp": 12.91},
    {"name": "Q4_K_M", "kl": 0.0430, "kl_p95": 0.2026, "top1": 0.9273, "lcp": 12.30},
    {"name": "GPTQ+QEP q5/q6->q4", "kl": 0.0763, "kl_p95": 0.3591, "top1": 0.9073, "lcp": 11.15},
]
QUALITY_TASKS = [
    {"name": "BF16", "ifeval_prompt": 82.07, "ifeval_inst": 86.93, "mmlu": 43.96},
    {"name": "UD-Q4_K_XL", "ifeval_prompt": 81.70, "ifeval_inst": 86.45, "mmlu": 43.12},
    {"name": "Q4_K_M", "ifeval_prompt": 79.30, "ifeval_inst": 85.01, "mmlu": 43.00},
    {"name": "Llama-K imatrix", "ifeval_prompt": 81.89, "ifeval_inst": 86.93, "mmlu": 42.94},
    {"name": "GPTQ+QEP XL", "ifeval_prompt": 81.70, "ifeval_inst": 86.45, "mmlu": 43.97},
    {"name": "GPTQ+QEP q5->q4", "ifeval_prompt": 81.89, "ifeval_inst": 86.69, "mmlu": 43.42},
    {"name": "llama-k q5->q4", "ifeval_prompt": 80.41, "ifeval_inst": 85.85, "mmlu": 42.72},
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gemma4 diagnostic dashboard plots.")
    parser.add_argument("--gemma-run", type=Path, default=DEFAULT_GEMMA_RUN)
    parser.add_argument("--llama-run", type=Path, default=DEFAULT_LLAMA_RUN)
    parser.add_argument("--logs-root", type=Path, default=Path("/workspace/logs"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    out_dir = args.output_dir
    assets_dir = out_dir / "assets" / "gemma4-diagnostic-dashboard-2026-05-08"
    assets_dir.mkdir(parents=True, exist_ok=True)

    gemma = DiagnosticRun("Gemma4 E4B-it", args.gemma_run)
    llama = DiagnosticRun("Llama-2-7B", args.llama_run)
    gemma_joined = join_tensor_and_hessian(gemma)
    llama_joined = join_tensor_and_hessian(llama)

    write_joined_csv(out_dir / "gemma_joined_tensor_site_features.csv", gemma_joined)
    write_joined_csv(out_dir / "llama_joined_tensor_site_features.csv", llama_joined)

    plot_paths: list[Path] = []
    corr_rows = correlation_rows(gemma_joined)
    write_matrix_csv(out_dir / "entropy_sensitivity_spearman.csv", corr_rows, FEATURES, TARGETS)
    plot_paths.append(plot_correlation_heatmap(assets_dir, corr_rows))
    plot_paths.append(plot_module_heatmap(assets_dir, gemma_joined))
    plot_paths.append(plot_byte_efficiency_heatmaps(assets_dir, gemma_joined))
    plot_paths.append(plot_scatter_grid(assets_dir, gemma_joined))
    plot_paths.append(plot_gemma_spectrum(assets_dir, gemma.hessian_rows))
    plot_paths.append(plot_gemma_vs_llama(assets_dir, gemma.hessian_rows, llama.hessian_rows))
    plot_paths.append(plot_offender_recurrence(assets_dir, args.logs_root))
    plot_paths.append(plot_quality_frontier(assets_dir))

    image_meta = collect_image_meta(plot_paths)
    (out_dir / "image_manifest.json").write_text(json.dumps(image_meta, indent=2), encoding="utf-8")
    write_markdown(out_dir / "gemma4-diagnostic-visual-dashboard-2026-05-08.md", image_meta)
    print(json.dumps({"output_dir": str(out_dir), "plots": len(plot_paths), "images": image_meta}, indent=2))


class DiagnosticRun:
    def __init__(self, label: str, step_dir: Path) -> None:
        self.label = label
        self.step_dir = step_dir
        self.tensor_rows = load_jsonl(step_dir / "tensor_features.jsonl")
        self.hessian_rows = load_jsonl(step_dir / "input_site_hessian.jsonl")
        if not self.tensor_rows:
            raise FileNotFoundError(f"No tensor rows found under {step_dir}")
        if not self.hessian_rows:
            raise FileNotFoundError(f"No hessian rows found under {step_dir}")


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


def join_tensor_and_hessian(run: DiagnosticRun) -> list[dict[str, Any]]:
    hessian_by_site = {}
    for row in run.hessian_rows:
        key = (row.get("data_source"), int(row.get("layer_index")), row.get("site_family"))
        hessian_by_site[key] = row

    out: list[dict[str, Any]] = []
    for row in run.tensor_rows:
        merged = dict(row)
        layer_index = row.get("damage_layer_index", row.get("layer_index"))
        site = row.get("damage_input_site") or site_from_module_short(str(row.get("module_short_name") or ""))
        if layer_index is not None and site:
            hessian = hessian_by_site.get((row.get("data_source"), int(layer_index), site), {})
            for key, value in hessian.items():
                if key in {"data_source", "layer_index"}:
                    continue
                merged[f"site_{key}"] = value
                if key not in merged:
                    merged[key] = value
        bit = as_float(row.get("assigned_bit_ud_q4_k_xl_gguf"))
        merged["is_ud_high_bit"] = 1.0 if bit is not None and bit >= 5 else 0.0 if bit is not None else None
        out.append(merged)
    return out


def site_from_module_short(short_name: str) -> str | None:
    if short_name in {"q_proj", "k_proj", "v_proj"}:
        return "attn_in"
    if short_name == "o_proj":
        return "o_proj_in"
    if short_name in {"gate_proj", "up_proj"}:
        return "mlp_in"
    if short_name == "down_proj":
        return "down_proj_in"
    return None


def write_joined_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "data_source",
        "module_name",
        "module_family",
        "module_short_name",
        "layer_index",
        "damage_input_site",
        "assigned_bit_ud_q4_k_xl_gguf",
        *FEATURES,
        *TARGETS,
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def write_matrix_csv(path: Path, rows: dict[str, dict[str, float | None]], row_keys: list[str], col_keys: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature", *col_keys])
        for key in row_keys:
            writer.writerow([key, *[rows.get(key, {}).get(col) for col in col_keys]])


def correlation_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for feature in FEATURES:
        out[feature] = {}
        for target in TARGETS:
            values = paired_values(rows, feature, target)
            out[feature][target] = spearman(values) if len(values) >= 8 else None
    return out


def paired_values(rows: list[dict[str, Any]], a: str, b: str) -> list[tuple[float, float]]:
    pairs = []
    for row in rows:
        av = as_float(row.get(a))
        bv = as_float(row.get(b))
        if av is not None and bv is not None and math.isfinite(av) and math.isfinite(bv):
            pairs.append((av, bv))
    return pairs


def spearman(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 2:
        return None
    x = np.array([item[0] for item in pairs], dtype=float)
    y = np.array([item[1] for item in pairs], dtype=float)
    xr = rankdata(x)
    yr = rankdata(y)
    if np.std(xr) <= 1e-12 or np.std(yr) <= 1e-12:
        return None
    return float(np.corrcoef(xr, yr)[0, 1])


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = rank
        start = end
    return ranks


def plot_correlation_heatmap(assets_dir: Path, corr: dict[str, dict[str, float | None]]) -> Path:
    matrix = np.array([[corr.get(feature, {}).get(target, np.nan) for target in TARGETS] for feature in FEATURES], dtype=float)
    labels_y = [pretty_metric(item) for item in FEATURES]
    labels_x = [pretty_metric(item) for item in TARGETS]
    path = assets_dir / "01_entropy_sensitivity_corr_heatmap.png"
    fig, ax = plt.subplots(figsize=(15, 11), constrained_layout=True)
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_title("Gemma4: entropy / geometry correlation with sensitivity (Spearman)", fontsize=15, pad=18)
    ax.set_xticks(np.arange(len(labels_x)), labels=labels_x, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(labels_y)), labels=labels_y)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, shrink=0.75, label="Spearman rho")
    savefig(fig, path)
    return path


def plot_module_heatmap(assets_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = assets_dir / "02_sensitivity_layer_module_heatmap.png"
    matrix, layers, cols = pivot_layer_module(rows, "hessian_rel_error_q4")
    matrix = np.where(matrix > 0, np.log10(matrix), np.nan)
    fig, ax = plt.subplots(figsize=(14, 11), constrained_layout=True)
    plot_heatmap(ax, matrix, cols, [str(layer) for layer in layers], "log10 q4 Hessian relative error", cmap="magma")
    ax.set_title("Gemma4 q4 sensitivity by layer and module (log scale)", fontsize=15, pad=16)
    savefig(fig, path)
    return path


def plot_byte_efficiency_heatmaps(assets_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = assets_dir / "03_byte_efficiency_heatmaps.png"
    fig, axes = plt.subplots(1, 2, figsize=(24, 10), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "byte_efficiency_q4_to_q5", "q4 -> q5 byte efficiency"),
        (axes[1], "byte_efficiency_q5_to_q6", "q5 -> q6 byte efficiency"),
    ]:
        matrix, layers, cols = pivot_layer_module(rows, metric)
        plot_heatmap(ax, matrix, cols, [str(layer) for layer in layers], title, cmap="viridis")
    savefig(fig, path)
    return path


def pivot_layer_module(rows: list[dict[str, Any]], metric: str) -> tuple[np.ndarray, list[int], list[str]]:
    usable = [
        row for row in rows
        if as_float(row.get(metric)) is not None and row.get("module_short_name") in MODULE_ORDER and row.get("layer_index") is not None
    ]
    layers = sorted({int(row["layer_index"]) for row in usable})
    cols = [col for col in MODULE_ORDER if any(row.get("module_short_name") == col for row in usable)]
    values: dict[tuple[int, str], list[float]] = defaultdict(list)
    for row in usable:
        value = as_float(row.get(metric))
        if value is not None:
            values[(int(row["layer_index"]), str(row["module_short_name"]))].append(value)
    matrix = np.full((len(layers), len(cols)), np.nan, dtype=float)
    for i, layer in enumerate(layers):
        for j, col in enumerate(cols):
            vals = values.get((layer, col), [])
            if vals:
                matrix[i, j] = float(np.median(vals))
    return matrix, layers, cols


def plot_scatter_grid(assets_dir: Path, rows: list[dict[str, Any]]) -> Path:
    path = assets_dir / "04_entropy_vs_sensitivity_scatter_grid.png"
    fig, axes = plt.subplots(2, 2, figsize=(18, 13), constrained_layout=True)
    for ax, (feature, label) in zip(axes.reshape(-1), SCATTER_FEATURES):
        for family, color in FAMILY_COLORS.items():
            subset = [row for row in rows if row.get("module_family") == family]
            x, y, high = scatter_values(subset, feature, "hessian_rel_error_q4")
            if len(x) == 0:
                continue
            ax.scatter(x, y, s=34, alpha=0.78, c=color, label=family, edgecolors="none")
            if np.any(high):
                ax.scatter(x[high], y[high], s=78, facecolors="none", edgecolors="black", linewidths=1.0)
        ax.set_xlabel(label)
        ax.set_ylabel("log10 q4 Hessian rel error")
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(loc="best", fontsize=9)
    fig.suptitle("Gemma4: entropy / stability features vs q4 sensitivity", fontsize=16)
    savefig(fig, path)
    return path


def scatter_values(rows: list[dict[str, Any]], feature: str, target: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[float] = []
    ys: list[float] = []
    high: list[bool] = []
    for row in rows:
        x = as_float(row.get(feature))
        y = as_float(row.get(target))
        if x is None or y is None:
            continue
        xs.append(x)
        ys.append(math.log10(max(y, 1.0e-12)))
        high.append(bool(row.get("is_ud_high_bit")))
    return np.array(xs, dtype=float), np.array(ys, dtype=float), np.array(high, dtype=bool)


def plot_gemma_spectrum(assets_dir: Path, hessian_rows: list[dict[str, Any]]) -> Path:
    path = assets_dir / "05_spectrum_by_layer_site.png"
    metrics = [
        ("energy_at_256", "energy@256"),
        ("energy_at_512", "energy@512"),
        ("effective_rank_H", "effective rank"),
        ("diag_effective_rank_fraction", "diag erank / dim"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(18, 13), constrained_layout=True)
    for ax, (metric, title) in zip(axes.reshape(-1), metrics):
        matrix, layers = pivot_layer_site(hessian_rows, metric)
        plot_heatmap(ax, matrix, SITE_ORDER, [str(layer) for layer in layers], title, cmap="viridis")
    fig.suptitle("Gemma4 Hessian spectrum and activation concentration by input site", fontsize=16)
    savefig(fig, path)
    return path


def pivot_layer_site(rows: list[dict[str, Any]], metric: str) -> tuple[np.ndarray, list[int]]:
    layers = sorted({int(row["layer_index"]) for row in rows if row.get("layer_index") is not None})
    matrix = np.full((len(layers), len(SITE_ORDER)), np.nan, dtype=float)
    for i, layer in enumerate(layers):
        for j, site in enumerate(SITE_ORDER):
            values = [
                as_float(row.get(metric))
                for row in rows
                if int(row.get("layer_index", -1)) == layer and row.get("site_family") == site
            ]
            values = [value for value in values if value is not None]
            if values:
                matrix[i, j] = float(np.median(values))
    return matrix, layers


def plot_gemma_vs_llama(assets_dir: Path, gemma_rows: list[dict[str, Any]], llama_rows: list[dict[str, Any]]) -> Path:
    path = assets_dir / "06_gemma_vs_llama_spectrum_side_by_side.png"
    metrics = [
        ("energy_at_256", "energy@256", False),
        ("effective_rank_H", "effective rank", False),
        ("diag_effective_rank_fraction", "diag erank / dim", False),
        ("top5pct_active_dim_jaccard_halves", "top5% Jaccard halves", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), constrained_layout=True)
    for ax, (metric, title, _log) in zip(axes.reshape(-1), metrics):
        x = np.arange(len(SITE_ORDER))
        width = 0.36
        gemma_vals = [median(row.get(metric) for row in gemma_rows if row.get("site_family") == site) for site in SITE_ORDER]
        llama_vals = [median(row.get(metric) for row in llama_rows if row.get("site_family") == site) for site in SITE_ORDER]
        ax.bar(x - width / 2, gemma_vals, width, label="Gemma4 E4B-it", color="#2F6BFF")
        ax.bar(x + width / 2, llama_vals, width, label="Llama-2-7B", color="#D45500")
        ax.set_xticks(x, SITE_ORDER, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0, 0].legend(loc="best")
    fig.suptitle("Gemma4 vs Llama-2: same bartowski v5 64x512 diagnostic source", fontsize=16)
    savefig(fig, path)
    return path


def plot_offender_recurrence(assets_dir: Path, logs_root: Path) -> Path:
    path = assets_dir / "07_offender_recurrence_across_datasets.png"
    candidates = [
        ("dist_proxy_mix", logs_root / "gemma4_e4b_it_bf16_internal_diagnostics_dist_proxy_mix/steps/diagnose_internal/tensor_features.jsonl"),
        ("mlx_community_v5", logs_root / "gemma4_e4b_it_bf16_internal_diagnostics_mlx_community_v5/steps/diagnose_internal/tensor_features.jsonl"),
        ("bartowski_v5", logs_root / "gemma4_e4b_it_bf16_internal_diagnostics_bartowski_v5/steps/diagnose_internal/tensor_features.jsonl"),
        ("combined_bartowski", DEFAULT_GEMMA_RUN / "tensor_features.jsonl"),
    ]
    ranks_by_dataset: dict[str, dict[str, int]] = {}
    names: set[str] = set()
    for label, file_path in candidates:
        rows = load_jsonl(file_path)
        ranked = sorted(
            [row for row in rows if as_float(row.get("hessian_rel_error_q4")) is not None],
            key=lambda row: float(row["hessian_rel_error_q4"]),
            reverse=True,
        )
        ranks = {short_module_name(row): rank + 1 for rank, row in enumerate(ranked[:40])}
        ranks_by_dataset[label] = ranks
        names.update(list(ranks)[:25])
    names_sorted = sorted(names, key=lambda name: min((ranks.get(name, 999) for ranks in ranks_by_dataset.values())))
    names_sorted = names_sorted[:28]
    datasets = list(ranks_by_dataset)
    matrix = np.full((len(names_sorted), len(datasets)), np.nan, dtype=float)
    for i, name in enumerate(names_sorted):
        for j, dataset in enumerate(datasets):
            rank = ranks_by_dataset[dataset].get(name)
            if rank is not None:
                matrix[i, j] = rank
    fig, ax = plt.subplots(figsize=(14, max(8, 0.34 * len(names_sorted) + 2)), constrained_layout=True)
    display = np.where(np.isfinite(matrix), 41.0 - matrix, np.nan)
    im = ax.imshow(display, cmap="YlOrRd", aspect="auto", vmin=1, vmax=40)
    ax.set_xticks(np.arange(len(datasets)), datasets, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(names_sorted)), names_sorted)
    ax.set_title("Recurring q4 sensitivity offenders across diagnostic datasets", fontsize=14, pad=15)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="top-40 recurrence score; text is rank")
    savefig(fig, path)
    return path


def plot_quality_frontier(assets_dir: Path) -> Path:
    path = assets_dir / "08_quality_frontier_summary.png"
    fig, axes = plt.subplots(2, 2, figsize=(20, 12), constrained_layout=True)
    dist_names = [item["name"] for item in QUALITY_DISTRIBUTION]
    x = np.arange(len(dist_names))
    axes[0, 0].bar(x - 0.18, [item["kl"] for item in QUALITY_DISTRIBUTION], 0.36, label="KL mean")
    axes[0, 0].bar(x + 0.18, [item["kl_p95"] for item in QUALITY_DISTRIBUTION], 0.36, label="KL p95")
    axes[0, 0].set_title("Distribution proxy KL")
    axes[0, 0].set_xticks(x, dist_names, rotation=35, ha="right")
    axes[0, 0].legend()
    axes[0, 0].grid(True, axis="y", alpha=0.25)

    axes[0, 1].bar(x, [item["top1"] for item in QUALITY_DISTRIBUTION], 0.48, label="Top-1 agree", color="#2F6BFF")
    ax_lcp = axes[0, 1].twinx()
    ax_lcp.plot(x, [item["lcp"] for item in QUALITY_DISTRIBUTION], color="#D45500", marker="o", linewidth=2.2, label="LCP mean")
    axes[0, 1].set_title("Greedy / token agreement")
    axes[0, 1].set_xticks(x, dist_names, rotation=35, ha="right")
    axes[0, 1].set_ylabel("Top-1 agreement")
    ax_lcp.set_ylabel("LCP mean")
    lines_a, labels_a = axes[0, 1].get_legend_handles_labels()
    lines_b, labels_b = ax_lcp.get_legend_handles_labels()
    axes[0, 1].legend(lines_a + lines_b, labels_a + labels_b, loc="best")
    axes[0, 1].grid(True, axis="y", alpha=0.25)

    task_names = [item["name"] for item in QUALITY_TASKS]
    tx = np.arange(len(task_names))
    axes[1, 0].bar(tx - 0.18, [item["ifeval_prompt"] for item in QUALITY_TASKS], 0.36, label="IFEval prompt strict")
    axes[1, 0].bar(tx + 0.18, [item["ifeval_inst"] for item in QUALITY_TASKS], 0.36, label="IFEval inst strict")
    axes[1, 0].set_title("Instruction following")
    axes[1, 0].set_xticks(tx, task_names, rotation=35, ha="right")
    axes[1, 0].legend()
    axes[1, 0].grid(True, axis="y", alpha=0.25)

    axes[1, 1].bar(tx, [item["mmlu"] for item in QUALITY_TASKS], 0.55, color="#2F8F57")
    axes[1, 1].set_title("MMLU-Pro accuracy")
    axes[1, 1].set_xticks(tx, task_names, rotation=35, ha="right")
    axes[1, 1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Current Gemma4 quality frontier summary", fontsize=16)
    savefig(fig, path)
    return path


def plot_heatmap(ax: Any, matrix: np.ndarray, xlabels: list[str], ylabels: list[str], label: str, *, cmap: str) -> None:
    masked = np.ma.masked_invalid(matrix)
    im = ax.imshow(masked, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(xlabels)), [pretty_metric(item) for item in xlabels], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(ylabels)), ylabels)
    ax.set_xlabel("module / site")
    ax.set_ylabel("layer")
    ax.grid(False)
    ax.figure.colorbar(im, ax=ax, shrink=0.78, label=label)


def short_module_name(row: dict[str, Any]) -> str:
    layer = row.get("layer_index")
    short = row.get("module_short_name") or row.get("module_name")
    if layer is None:
        return str(short)
    return f"L{int(layer)}.{short}"


def as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            parsed = float(value)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def median(values: Any) -> float:
    usable = [float(value) for value in values if as_float(value) is not None]
    if not usable:
        return float("nan")
    return float(np.median(np.array(usable, dtype=float)))


def pretty_metric(name: str) -> str:
    replacements = {
        "hessian_rel_error_q4": "q4 Hessian error",
        "diag_hessian_rel_error_q4": "q4 diag-H error",
        "full_diag_H_error_gap_q4": "full/diag gap",
        "byte_efficiency_q4_to_q5": "q4->q5 byte eff",
        "byte_efficiency_q5_to_q6": "q5->q6 byte eff",
        "is_ud_high_bit": "UD high-bit label",
        "effective_rank_H": "H effective rank",
        "effective_rank_fraction_H": "H erank/rank",
        "diag_effective_rank_fraction": "diag erank/dim",
        "top5pct_active_dim_jaccard_halves": "top5% Jaccard",
        "top1pct_active_dim_jaccard_halves": "top1% Jaccard",
        "top10pct_active_dim_jaccard_halves": "top10% Jaccard",
        "abs_weight_entropy_normalized": "abs weight entropy",
        "row_norm_effective_rank_fraction": "row norm erank/rows",
        "sym_asym_error_ratio": "sym/asym q4 error",
        "group_scale_cv": "group scale CV",
        "energy_at_128": "energy@128",
        "energy_at_256": "energy@256",
        "energy_at_512": "energy@512",
        "offdiag_energy": "offdiag energy",
        "diag_cv": "diag CV",
        "max_diag_over_median_diag": "max/median diag",
    }
    return replacements.get(name, name.replace("_", " "))


def savefig(fig: Any, path: Path) -> None:
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def collect_image_meta(paths: list[Path]) -> list[dict[str, Any]]:
    meta = []
    for path in paths:
        image = plt.imread(path)
        meta.append(
            {
                "file": path.name,
                "relative_path": f"assets/gemma4-diagnostic-dashboard-2026-05-08/{path.name}",
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
                "bytes": path.stat().st_size,
            }
        )
    return meta


def write_markdown(path: Path, image_meta: list[dict[str, Any]]) -> None:
    lines = [
        "---",
        "tags:",
        "  - gemma4",
        "  - diagnostics",
        "  - visualization",
        "date: 2026-05-08",
        "---",
        "",
        "# Gemma4 Diagnostic Visual Dashboard",
        "",
        "Clean dashboard generated from combined diagnostics where entropy, spectrum, Jaccard, and Hessian-damage sensitivity are measured on the same bartowski v5 `64x512` source.",
        "",
        "## Images",
        "",
    ]
    for item in image_meta:
        title = re.sub(r"^\d+_", "", item["file"]).replace("_", " ").replace(".png", "").title()
        lines.extend(
            [
                f"### {title}",
                "",
                f"![]({item['relative_path']})",
                "",
                f"`{item['width']}x{item['height']}`, `{item['bytes']}` bytes.",
                "",
            ]
        )
    lines.extend(
        [
            "## Notes",
            "",
            "- `topXpct_active_dim_jaccard_halves` is calibration half-split stability, not quantized-vs-bf16 drift.",
            "- Primary sensitivity label is `hessian_rel_error_q4`; byte-efficiency plots show where q5/q6 buys the most error reduction.",
            "- Quality frontier rows are copied from the current Gemma4 result tablebook and nightly full-eval summary.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
