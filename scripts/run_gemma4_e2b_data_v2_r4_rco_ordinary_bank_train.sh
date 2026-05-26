#!/usr/bin/env bash
set -euo pipefail

# True projected-Gumbel RCO over the MLX-friendly ordinary per-group bank:
#   w2 gs32, w3 gs64, w3 gs32, w4 gs64.
# Default budget is exactly the w3_gs64 option, so the run tests whether RCO can
# trade cheap w2 modules for high-value w4 modules without increasing size.

export W2_OPTION_NAME="${W2_OPTION_NAME:-w2_gs32}"
export K2_OPTION_NAME="${K2_OPTION_NAME:-w3_gs64}"
export K3_OPTION_NAME="${K3_OPTION_NAME:-w3_gs32}"
export W4_OPTION_NAME="${W4_OPTION_NAME:-w4_gs64}"

export W2_RUN="${W2_RUN:-gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w2gs32_mseclip_checkpoint_full_eval_data_r4_rco_ordinary_w2_gs32}"
export K2_RUN="${K2_RUN:-gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs64_mseclip_checkpoint_full_eval_data_r4_rco_ordinary_w3_gs64}"
export K3_RUN="${K3_RUN:-gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs32_mseclip_checkpoint_full_eval_data_r4_rco_ordinary_w3_gs32}"
export W4_RUN="${W4_RUN:-gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w4gs64_mseclip_checkpoint_full_eval_data_r4_rco_ordinary_w4_gs64}"

DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"

export K2_CHECKPOINT="${K2_CHECKPOINT:-${RUNS_ROOT}/${K2_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
export TEMPLATE_CHECKPOINT="${TEMPLATE_CHECKPOINT:-${K2_CHECKPOINT}}"
export RCO_TEMPLATE_OPTION="${RCO_TEMPLATE_OPTION:-${K2_OPTION_NAME}}"
export RCO_TARGET_OPTION="${RCO_TARGET_OPTION:-${K2_OPTION_NAME}}"
export RCO_REFERENCE_OPTION="${RCO_REFERENCE_OPTION:-${W4_OPTION_NAME}}"
export RCO_OPTION_DB="${RCO_OPTION_DB:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4/rco/gemma4_e2b_r4_ordinary_w2gs32_w3gs64_w3gs32_w4gs64_option_db.json}"

export RCO_W2_LOSS="${RCO_W2_LOSS:-1.9547}"
export RCO_K2_LOSS="${RCO_K2_LOSS:-0.5307}"
export RCO_K3_LOSS="${RCO_K3_LOSS:-0.3875}"
export RCO_W4_LOSS="${RCO_W4_LOSS:-0.1461}"

export RUN_NAME="${RUN_NAME:-gemma4_e2b_it_rco_ordinary_bank_chatkl_w3gs64_budget_data_r4}"
export RCO_DIST_PROXY_INTERVAL="${RCO_DIST_PROXY_INTERVAL:-500}"
export RCO_DIST_PROXY_TRAIN_PROMPTS="${RCO_DIST_PROXY_TRAIN_PROMPTS:-64}"
export RCO_DIST_PROXY_VAL_PROMPTS="${RCO_DIST_PROXY_VAL_PROMPTS:-64}"

exec bash scripts/run_gemma4_e2b_data_v2_r4_rco_chat_train.sh
