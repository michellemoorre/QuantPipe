#!/usr/bin/env bash
set -euo pipefail

export GGUF_REPO="${GGUF_REPO:-unsloth/gemma-4-E2B-it-GGUF}"
export GGUF_REVISION="${GGUF_REVISION:-90f9618340396838ee7ff5b0ba2da27da62953d3}"
export HF_ID="${HF_ID:-google/gemma-4-E2B-it}"
export GGUF_FILES="${GGUF_FILES:-gemma-4-E2B-it-UD-IQ2_M.gguf,gemma-4-E2B-it-UD-IQ3_XXS.gguf}"
export CONVERT_DTYPE="${CONVERT_DTYPE:-bfloat16}"

bash scripts/run_gemma4_e2b_prepare_unsloth.sh

configs=(
  "configs/gemma4_e2b/it_gguf_ud_iq2_m_dist_proxy_light.yaml"
  "configs/gemma4_e2b/it_gguf_ud_iq3_xxs_dist_proxy_light.yaml"
)

for config in "${configs[@]}"; do
  echo "Running ${config}"
  bash scripts/run_gemma4_dist_proxy.sh "${config}" "$@"
done
