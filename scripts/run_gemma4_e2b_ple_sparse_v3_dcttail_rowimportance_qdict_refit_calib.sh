#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_rowimportance_qdict_refit_calib_configs}"
CALIB_TEXT_FILE="${CALIB_TEXT_FILE:-/workspace/logs/calibration-data/merged_dedup_atomic.jsonl}"
mkdir -p "$OUT_DIR"

python - "$OUT_DIR" "$CALIB_TEXT_FILE" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])
calib_text_file = sys.argv[2]


def schedule(base: int, values: dict[int, int]) -> list[int]:
    out = [base] * 18
    for block, value in values.items():
        out[block - 1] = value
    return out


# Algorithmic candidate:
# Same best clean row-importance codec, but refit sparse coefficients after
# simulating int4 dictionary quantization. The refit is prefix-aware for
# adaptive row_sparse_counts, so it optimizes the exact deploy-active support
# instead of the padded in-memory support.
TOP4 = [2, 3, 4, 6]
NEXT2 = [9, 12]
values = {block: 16 for block in TOP4}
values.update({block: 14 for block in NEXT2})

name = "r2_rowimpavg10p75_min4_s16top4_s14top2_qdictls_calibrowfreq05_km30_seed123"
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
    support_search_method: omp
    support_candidate_top_m: 1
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
    row_weighting: calibration_text
    row_weight_text_file: {calib_text_file}
    row_weight_text_key: text
    row_weight_text_add_special_tokens: false
    row_weight_power: 0.5
    row_weight_clip: 30
    row_weight_smoothing: 1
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
    coef_refit_after_dict_quant: true
    coef_refit_batch: 512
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
print(f"Generated row-importance qdict-refit sparse PLE config in {out_dir}")
PY

while IFS= read -r config; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done < "$OUT_DIR/run_order.txt"
