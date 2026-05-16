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
export EVAL_PROFILE="${EVAL_PROFILE:-standard}"
export HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}"
export PRUNE_SCORE="${PRUNE_SCORE:-schur}"

bash scripts/run_gemma4_e2b_prepare_unsloth.sh

SCHEDULE_DIR="${MISC_ROOT}/gemma4_gguf_hf/${GGUF_REPO//\//__}/${GGUF_REVISION}/schedules"
UD_SCHEDULE="${SCHEDULE_DIR}/gemma-4-E2B-it-UD-Q4_K_XL_${SCHEDULE_POLICY}_gs${SCHEDULE_GROUP_SIZE}.schedule.json"
if [ ! -f "${UD_SCHEDULE}" ]; then
  echo "Missing expected UD-Q4 schedule: ${UD_SCHEDULE}"
  exit 1
fi

COMMON_VIEW_DIR="${VIEW_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/views}"
TARGETS="${EOQ_TARGET_PROFILES:-fullproj}"

IFS=',' read -r -a TARGET_LIST <<< "${TARGETS}"
for raw_target in "${TARGET_LIST[@]}"; do
  target="$(echo "${raw_target}" | tr '[:upper:]' '[:lower:]' | tr '-' '_')"
  case "${target}" in
    full|fullproj|full_proj|all|all_layer_proj_except_embed_ple)
      target_profile="all_layer_proj_except_embed_ple"
      target_tag="fullproj"
      target_note="all decoder projection modules except PLE-protected modules"
      ;;
    nodown|no_down|no_downproj|all_layer_proj_except_down_embed_ple)
      target_profile="all_layer_proj_except_down_embed_ple"
      target_tag="nodown"
      target_note="decoder projection modules except mlp.down_proj and PLE-protected modules"
      ;;
    *)
      echo "Unsupported EOQ target profile alias: ${raw_target}"
      exit 1
      ;;
  esac

  VIEW_DIR="${COMMON_VIEW_DIR}" \
  CONFIG_DIR="${EOQ_CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/eval_configs/eoq_${target_tag}_symw4_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}" \
  SUMMARY_DIR="${EOQ_SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/eoq_${target_tag}_symw4_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}" \
  BASE_CONFIG="${EOQ_BASE_CONFIG:-configs/gemma4_e2b/it_bf16_eoq_fullproj_symw4_checkpoint_dist_proxy_light.yaml}" \
  RUN_PREFIX="${EOQ_RUN_PREFIX:-gemma4_e2b_it_bf16_eoq_${target_tag}_symw4_gptq_qep_ud_q4_k_xl}" \
  OBR_KEY_PREFIX="${EOQ_OBR_KEY_PREFIX:-eoq_${target_tag}_symw4_e2b_ud_q4_k_xl}" \
  QUANT_KEY_PREFIX="${EOQ_QUANT_KEY_PREFIX:-gptq_qep_after_eoq_${target_tag}_symw4_e2b_ud_q4_k_xl}" \
  EVAL_PROFILE="${EVAL_PROFILE}" \
  HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION}" \
  PRUNE_SCORE="${PRUNE_SCORE}" \
  OBR_TARGET_PROFILE="${target_profile}" \
  OBR_NO_WEIGHT_SCHEDULE=1 \
  WEIGHT_SCHEDULE_JSON="${UD_SCHEDULE}" \
  WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-ud_q4_k_xl_q5_to_q4_keep_q6_gs64}" \
  QUANT_NOTE="E2B EOQ-Joint-1 symmetric W4 4:8 on ${target_note}; EOQ intentionally ignores the affine GGUF schedule to preserve exact sparse zeros. Post-EOQ GPTQ+QEP follows the Unsloth-derived UD-Q4_K_XL q5->q4 keep-q6 gs64 schedule for remaining modules." \
  bash scripts/run_gemma4_full_obr_schur_q5_to_q4_proxy.sh "${VARIANT_SPEC}" "$@"
done
