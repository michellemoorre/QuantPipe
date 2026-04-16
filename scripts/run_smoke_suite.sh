#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ "$#" -gt 0 ]; then
  CONFIGS=("$@")
else
  CONFIGS=(
    "configs/smoke/llama3_2_1b/rtn_w4a8.yaml"
    "configs/smoke/llama3_2_1b/quarot_w4a8.yaml"
    "configs/smoke/llama3_2_1b/spinquant_w4a8.yaml"
    "configs/smoke/llama3_2_1b/wanda_2_4_w4.yaml"
  )
fi

cd "${REPO_ROOT}"

for config in "${CONFIGS[@]}"; do
  echo "=== smoke: ${config} ==="
  bash scripts/run_thestage_pipeline.sh "${config}" --force
done
