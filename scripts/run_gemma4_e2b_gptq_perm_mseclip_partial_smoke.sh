#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/workspace/logs/gptq_gauge_perm_smokes}"
PERM_KIND="${2:-down_col_norm_desc}"

RUN_SUITE=true \
GPTQ_MSE=true \
USE_PLE_AQLM=false \
LAYER_IDS=4,10,20,30 \
W_GROUPSIZE=64 \
VARIANT=gptq_qep_a05 \
GPTQ_GAUGE=ffn_perm \
GPTQ_GAUGE_PERM_KIND="${PERM_KIND}" \
bash scripts/run_gemma4_e2b_partial_block_quant_proxy.sh "${OUT_DIR}"

