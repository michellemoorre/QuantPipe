#!/usr/bin/env bash
set -euo pipefail

CONFIGS=(
  configs/gemma4_e2b/it_bf16_ple_sparse_v3_dcttail_r4_k16k_s9_g1_l2_l2score_idx14_dictg32_consumer30_dist_proxy_light.yaml
  configs/gemma4_e2b/it_bf16_ple_sparse_v3_dcttail_r4_k16k_s10_g1_l2_l2score_idx14_consumer30_dist_proxy_light.yaml
  configs/gemma4_e2b/it_bf16_ple_sparse_v3_dcttail_r4_k16k_s10var_halfedge_g1_l2_l2score_idx14_dictg32_consumer30_dist_proxy_light.yaml
)

for config in "${CONFIGS[@]}"; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done
