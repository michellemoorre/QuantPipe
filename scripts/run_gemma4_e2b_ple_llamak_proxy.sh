#!/usr/bin/env bash
set -euo pipefail

CONFIGS=(
  "configs/gemma4_e2b/it_bf16_ple_llamak_w2_gs64_dist_proxy_light.yaml"
  "configs/gemma4_e2b/it_bf16_ple_llamak_w3_gs64_dist_proxy_light.yaml"
  "configs/gemma4_e2b/it_bf16_ple_llamak_w4_gs64_dist_proxy_light.yaml"
)

for config in "${CONFIGS[@]}"; do
  echo "==> ${config}"
  bash scripts/run_gemma4_dist_proxy.sh "${config}" --force "$@"
done

