#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_rowimportance_fisherdiag_calib_configs}"
CALIB_TEXT_FILE="${CALIB_TEXT_FILE:-/workspace/logs/calibration-data/merged_dedup_atomic.jsonl}"
FISHER_PROMPT_FILE="${FISHER_PROMPT_FILE:-/workspace/misc/gemma4_dist_proxy/standard.jsonl}"
SUPPORT_SEARCH_METHOD="${SUPPORT_SEARCH_METHOD:-omp}"
SUPPORT_TOP_M="${SUPPORT_TOP_M:-1}"
SUPPORT_SWAP_SWEEPS="${SUPPORT_SWAP_SWEEPS:-0}"
SUPPORT_SWAP_TOP_M="${SUPPORT_SWAP_TOP_M:-${SUPPORT_TOP_M}}"
DICT_REFIT_REFRESH_SUPPORT="${DICT_REFIT_REFRESH_SUPPORT:-false}"
DICT_REFIT_REFRESH_TOP_M="${DICT_REFIT_REFRESH_TOP_M:-${SUPPORT_TOP_M}}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
mkdir -p "$OUT_DIR"

python - "$OUT_DIR" "$CALIB_TEXT_FILE" "$FISHER_PROMPT_FILE" "$SUPPORT_SEARCH_METHOD" "$SUPPORT_TOP_M" "$SUPPORT_SWAP_SWEEPS" "$SUPPORT_SWAP_TOP_M" "$DICT_REFIT_REFRESH_SUPPORT" "$DICT_REFIT_REFRESH_TOP_M" "$RUN_SUFFIX" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])
calib_text_file = sys.argv[2]
fisher_prompt_file = sys.argv[3]
support_search_method = sys.argv[4]
support_top_m = int(sys.argv[5])
support_swap_sweeps = int(sys.argv[6])
support_swap_top_m = int(sys.argv[7])
dict_refit_refresh_support = sys.argv[8].strip().lower() in {"1", "true", "yes", "on"}
dict_refit_refresh_top_m = int(sys.argv[9])
run_suffix = sys.argv[10].strip()


def schedule(base: int, values: dict[int, int]) -> list[int]:
    out = [base] * 18
    for block, value in values.items():
        out[block - 1] = value
    return out


# Algorithmic candidate:
# Use empirical CE Fisher diag over the PLE output coordinates as H_diag for
# OMP/LS, while keeping the current best clean row-importance allocation.
TOP4 = [2, 3, 4, 6]
NEXT2 = [9, 12]
values = {block: 16 for block in TOP4}
values.update({block: 14 for block in NEXT2})

name = "r2_rowimpavg10p75_min4_s16top4_s14top2_fisherdiag05_calibrowfreq05_km30_seed123"
if run_suffix:
    name = f"{name}_{run_suffix}"
schedule_text = ", ".join(str(value) for value in schedule(12, values))
run_name = (
    "gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_"
    f"{name}_k16k_g1_l2_l2score_idx14_dist_proxy_light"
)
step_name = (
    "ple_sparse_v3_dcttail_"
    f"{name}_k16k_g1_l2_l2score_idx14"
)
path = out_dir / f"{run_name}.yaml"
path.write_text(
    f"""run:
  name: {run_name}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: ple_sparse_coding
    name: {step_name}
    use: {step_name}
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_light

load:
  gemma4_e2b_it_bf16:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto

ple_sparse_coding:
  {step_name}:
    target: model.language_model.embed_tokens_per_layer
    num_atoms: 16384
    num_sparse: 16
    num_sparse_by_support_block: [{schedule_text}]
    adaptive_sparse_budgeting: row_weight
    adaptive_sparse_min: 4
    adaptive_sparse_target_average: 10.75
    num_groups: 1
    support_block_layers: 2
    shared_support_score: l2
    support_search_method: {support_search_method}
    support_candidate_top_m: {support_top_m}
    support_swap_sweeps: {support_swap_sweeps}
    support_swap_top_m: {support_swap_top_m}
    index_storage_bits: auto
    kmeans_iters: 30
    kmeans_chunk: 2048
    omp_batch: 512
    dictionary_residual_refresh_fraction: 0.02
    dictionary_residual_refresh_iters: 2
    dictionary_residual_refresh_method: top_residual
    dictionary_residual_refresh_batch: 512
    dictionary_refit_iters: 1
    dictionary_refit_batch: 512
    dictionary_refit_refresh_support: {str(dict_refit_refresh_support).lower()}
    dictionary_refit_refresh_top_m: {dict_refit_refresh_top_m}
    row_weighting: calibration_text
    row_weight_text_file: {calib_text_file}
    row_weight_text_key: text
    row_weight_text_add_special_tokens: false
    row_weight_power: 0.5
    row_weight_clip: 30
    row_weight_smoothing: 1
    objective_weighting: empirical_fisher
    objective_weight_prompt_file: {fisher_prompt_file}
    objective_weight_profile: light
    objective_weight_max_records: 512
    objective_weight_max_batches: 32
    objective_weight_seq_len: 512
    objective_weight_batch_size: 1
    objective_weight_power: 0.5
    objective_weight_clip: 30
    prenorm: true
    fold_prenorm: true
    fixed_basis: none
    transform_domain: dct_tail
    dct_lowband_r: 2
    quant_4bit: true
    quantization_mode: symmetric
    symmetric_scale_iters: 2
    dict_group_size: 64
    coef_group_size: 16
    fixed_coef_group_size: 2
    reconstruction_sample_tokens: 2048
    save_payload: false
    verbose: true

eval:
  dist_proxy_light:
    method: distribution_proxy
    profile: light
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
""",
    encoding="utf-8",
)

manifest = out_dir / "run_order.txt"
manifest.write_text(str(path) + "\n", encoding="utf-8")
print(f"Generated row-importance fisher-diag sparse PLE config in {out_dir}")
PY

while IFS= read -r config; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done < "$OUT_DIR/run_order.txt"
