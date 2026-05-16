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
export EVAL_PROFILE="${EVAL_PROFILE:-light}"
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

VIEW_DIR="${COMMON_VIEW_DIR}" \
CONFIG_DIR="${OBR_GSQ_CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/eval_configs/obr_gauge_pd_gsq_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}" \
SUMMARY_DIR="${OBR_GSQ_SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_ultimate_v0/obr_gauge_pd_gsq_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}" \
BASE_CONFIG="${OBR_GSQ_BASE_CONFIG:-configs/gemma4_e2b/it_bf16_obr_gauge_pd_gsq_sym_schedule_dist_proxy_light.yaml}" \
RUN_PREFIX="${OBR_GSQ_RUN_PREFIX:-gemma4_e2b_it_bf16_obr_gauge_pd_gsq_full}" \
OBR_KEY_PREFIX="${OBR_GSQ_KEY_PREFIX:-obr_gauge_pd_gsq_full_e2b}" \
QUANT_KEY_PREFIX="${OBR_GSQ_QUANT_KEY_PREFIX:-unused_after_obr_gauge_pd_gsq_full_e2b}" \
EVAL_PROFILE="${EVAL_PROFILE}" \
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION}" \
PRUNE_SCORE="${PRUNE_SCORE}" \
OBR_TARGET_PROFILE="all_layer_proj_except_embed_ple" \
OBR_BACKEND_NAME="${OBR_BACKEND_NAME:-pcg_hvp}" \
OBR_W_SYMMETRIC=true \
OBR_QEP_ALPHA="${OBR_QEP_ALPHA:-0.5}" \
OBR_ONLY=1 \
FORCE_WEIGHT_SCHEDULE_SYMMETRIC=1 \
WEIGHT_SCHEDULE_JSON="${UD_SCHEDULE}" \
WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-ud_q4_k_xl_sym_q5_to_q4_keep_q6_gs64}" \
SUMMARY_TITLE="Gemma4 E2B OBR Gauge-PD + sparse-GSQ Full-Projection ${PRUNE_SCORE} ${HESSIAN_AGGREGATION} ${EVAL_PROFILE} Proxy" \
HESSIAN_NOTE="OBR uses calibration Hessians from ${HESSIAN_AGGREGATION}; no post-OBR GPTQ step is present in this recipe." \
QUANT_NOTE="E2B OBR-only schedule-aware Gauge-PD + sparse-GSQ run: llama-k quantizes token and per-layer embeddings first; decoder projection modules use a symmetric Unsloth-derived UD-Q4_K_XL q5->q4 keep-q6 gs64 schedule, PCG-OBR+QEP Schur 4:8, then sparse-GSQ code-shift/scale polish with structural zeros frozen." \
bash scripts/run_gemma4_full_obr_schur_q5_to_q4_proxy.sh "${VARIANT_SPEC}" "$@"
