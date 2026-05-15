#!/usr/bin/env bash
set -euo pipefail

VARIANT_SPEC="${1:-U_random256_5120}"
if [ "$#" -gt 0 ]; then
  shift
fi

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export HF_ID="${HF_ID:-google/gemma-4-E2B-it}"
export GGUF_REPO="${GGUF_REPO:-unsloth/gemma-4-E2B-it-GGUF}"
export GGUF_REVISION="${GGUF_REVISION:-90f9618340396838ee7ff5b0ba2da27da62953d3}"
export SCHEDULE_POLICY="${SCHEDULE_POLICY:-q5_to_q4_keep_q6}"
export SCHEDULE_GROUP_SIZE="${SCHEDULE_GROUP_SIZE:-64}"

bash scripts/run_gemma4_e2b_prepare_unsloth.sh

SCHEDULE_DIR="${MISC_ROOT}/gemma4_gguf_hf/${GGUF_REPO//\//__}/${GGUF_REVISION}/schedules"
UD_SCHEDULE="${SCHEDULE_DIR}/gemma-4-E2B-it-UD-Q4_K_XL_${SCHEDULE_POLICY}_gs${SCHEDULE_GROUP_SIZE}.schedule.json"
if [ ! -f "${UD_SCHEDULE}" ]; then
  echo "Missing expected UD-Q4 schedule: ${UD_SCHEDULE}"
  exit 1
fi

COMMON_VIEW_DIR="${VIEW_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/views}"

VIEW_DIR="${COMMON_VIEW_DIR}" \
CONFIG_DIR="${GPTQ_CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/eval_configs/gptq_${HESSIAN_AGGREGATION:-token}_${EVAL_PROFILE:-light}}" \
SUMMARY_DIR="${GPTQ_SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/gptq_${HESSIAN_AGGREGATION:-token}_${EVAL_PROFILE:-light}}" \
BASE_CONFIG="${GPTQ_BASE_CONFIG:-configs/gemma4_e2b/it_bf16_gptq_qep_unsloth_schedule_dist_proxy_light.yaml}" \
RUN_PREFIX="${GPTQ_RUN_PREFIX:-gemma4_e2b_it_bf16_gptq_qep_ud_q4_k_xl}" \
QUANT_KEY_PREFIX="${GPTQ_KEY_PREFIX:-gptq_qep_e2b_ud_q4_k_xl}" \
EVAL_PROFILE="${EVAL_PROFILE:-light}" \
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}" \
WEIGHT_SCHEDULE_JSON="${UD_SCHEDULE}" \
WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-ud_q4_k_xl_q5_to_q4_keep_q6_gs64}" \
bash scripts/run_gemma4_explicit_gptq_proxy.sh "${VARIANT_SPEC}" "$@"

VIEW_DIR="${COMMON_VIEW_DIR}" \
CONFIG_DIR="${OBR_FULL_CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/eval_configs/obr_full_${PRUNE_SCORE:-schur}_${HESSIAN_AGGREGATION:-token}_${EVAL_PROFILE:-light}}" \
SUMMARY_DIR="${OBR_FULL_SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/obr_full_${PRUNE_SCORE:-schur}_${HESSIAN_AGGREGATION:-token}_${EVAL_PROFILE:-light}}" \
BASE_CONFIG="${OBR_BASE_CONFIG:-configs/gemma4_e2b/it_bf16_obr_qep_unsloth_schedule_checkpoint_dist_proxy_light.yaml}" \
RUN_PREFIX="${OBR_FULL_RUN_PREFIX:-gemma4_e2b_it_bf16_obr_fullproj_gptq_qep_ud_q4_k_xl}" \
OBR_KEY_PREFIX="${OBR_FULL_KEY_PREFIX:-obr_fullproj_4x8_e2b_ud_q4_k_xl}" \
QUANT_KEY_PREFIX="${OBR_FULL_QUANT_KEY_PREFIX:-gptq_qep_after_obr_fullproj_e2b_ud_q4_k_xl}" \
EVAL_PROFILE="${EVAL_PROFILE:-light}" \
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}" \
PRUNE_SCORE="${PRUNE_SCORE:-schur}" \
OBR_BACKEND_NAME="${OBR_BACKEND_NAME:-experimental_sparse_quantopt}" \
OBR_TARGET_PROFILE="all_layer_proj_except_embed_ple" \
WEIGHT_SCHEDULE_JSON="${UD_SCHEDULE}" \
WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-ud_q4_k_xl_q5_to_q4_keep_q6_gs64}" \
QUANT_NOTE="E2B OBR+QEP 4:8 on all decoder projection modules except PLE-protected modules; post-OBR GPTQ+QEP follows the Unsloth-derived UD-Q4_K_XL q5->q4 keep-q6 gs64 schedule." \
bash scripts/run_gemma4_full_obr_schur_q5_to_q4_proxy.sh "${VARIANT_SPEC}" "$@"

VIEW_DIR="${COMMON_VIEW_DIR}" \
CONFIG_DIR="${OBR_NODOWN_CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/eval_configs/obr_nodown_${PRUNE_SCORE:-schur}_${HESSIAN_AGGREGATION:-token}_${EVAL_PROFILE:-light}}" \
SUMMARY_DIR="${OBR_NODOWN_SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/obr_nodown_${PRUNE_SCORE:-schur}_${HESSIAN_AGGREGATION:-token}_${EVAL_PROFILE:-light}}" \
BASE_CONFIG="${OBR_BASE_CONFIG:-configs/gemma4_e2b/it_bf16_obr_qep_unsloth_schedule_checkpoint_dist_proxy_light.yaml}" \
RUN_PREFIX="${OBR_NODOWN_RUN_PREFIX:-gemma4_e2b_it_bf16_obr_nodown_gptq_qep_ud_q4_k_xl}" \
OBR_KEY_PREFIX="${OBR_NODOWN_KEY_PREFIX:-obr_nodown_4x8_e2b_ud_q4_k_xl}" \
QUANT_KEY_PREFIX="${OBR_NODOWN_QUANT_KEY_PREFIX:-gptq_qep_after_obr_nodown_e2b_ud_q4_k_xl}" \
EVAL_PROFILE="${EVAL_PROFILE:-light}" \
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}" \
PRUNE_SCORE="${PRUNE_SCORE:-schur}" \
OBR_BACKEND_NAME="${OBR_BACKEND_NAME:-experimental_sparse_quantopt}" \
OBR_TARGET_PROFILE="all_layer_proj_except_down_embed_ple" \
WEIGHT_SCHEDULE_JSON="${UD_SCHEDULE}" \
WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-ud_q4_k_xl_q5_to_q4_keep_q6_gs64}" \
QUANT_NOTE="E2B OBR+QEP 4:8 on decoder projections except down_proj and PLE-protected modules; post-OBR GPTQ+QEP follows the Unsloth-derived UD-Q4_K_XL q5->q4 keep-q6 gs64 schedule." \
bash scripts/run_gemma4_full_obr_schur_q5_to_q4_proxy.sh "${VARIANT_SPEC}" "$@"
