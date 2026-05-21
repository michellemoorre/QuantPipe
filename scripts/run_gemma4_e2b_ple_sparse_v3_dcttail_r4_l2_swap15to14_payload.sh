#!/usr/bin/env bash
set -euo pipefail

bash scripts/run_thestage_pipeline.sh \
  configs/gemma4_e2b/it_bf16_ple_sparse_v3_dcttail_r4_k16k_swap15to14_g1_l2_l2score_idx14_dictg32_payload_dist_proxy_light.yaml \
  --force
