#!/usr/bin/env bash
set -euo pipefail

PROFILE="${PROFILE:-light}"
FORCE_ARG="${FORCE_ARG:---force}"

CONFIGS=(
  "configs/gemma4_e2b/it_bf16_ple_sparse_v2_dct4_k32k_s5_g1_dist_proxy_${PROFILE}.yaml"
  "configs/gemma4_e2b/it_bf16_ple_sparse_v2_dct4_k32k_s6_g1_dist_proxy_${PROFILE}.yaml"
  "configs/gemma4_e2b/it_bf16_ple_sparse_v2_dct4_k32k_s7_g1_dist_proxy_${PROFILE}.yaml"
  "configs/gemma4_e2b/it_bf16_ple_sparse_v2_dct4_k16k_s8_g1_dist_proxy_${PROFILE}.yaml"
  "configs/gemma4_e2b/it_bf16_ple_sparse_v2_dct4_k16k_s10_g1_dist_proxy_${PROFILE}.yaml"
)

for config in "${CONFIGS[@]}"; do
  if [ ! -f "${config}" ]; then
    echo "Missing config ${config}"
    exit 1
  fi
  bash scripts/run_gemma4_dist_proxy.sh "${config}" "${FORCE_ARG}"
done
