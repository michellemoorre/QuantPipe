#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"

DATA_ROOT="${DATA_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2}"
CONFIG_DIR="${1:-${DATA_ROOT}/final_compare_configs}"
CALIB_VIEW_FILE="${CALIB_VIEW_FILE:-${DATA_ROOT}/views/C_random512_5120.jsonl}"
DIST_PROXY_PROMPT_DIR="${DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}"

if [ ! -f "${CALIB_VIEW_FILE}" ]; then
  echo "Missing calibration view: ${CALIB_VIEW_FILE}"
  echo "Run bash scripts/run_gemma4_e2b_data_v2_build.sh first."
  exit 1
fi
if [ ! -f "${DIST_PROXY_PROMPT_DIR}/standard.jsonl" ]; then
  echo "Missing dist proxy standard prompts: ${DIST_PROXY_PROMPT_DIR}/standard.jsonl"
  echo "Run bash scripts/run_gemma4_e2b_data_v2_build.sh first."
  exit 1
fi

VARIANTS="${VARIANTS:-gptq_qep_a05}" \
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}" \
RUN_MODEL_TAG="${RUN_MODEL_TAG:-gemma4_e2b_it}" \
LOAD_KEY="${LOAD_KEY:-${RUN_MODEL_TAG:-gemma4_e2b_it}_bf16}" \
INCLUDE_PLE_ONLY="${INCLUDE_PLE_ONLY:-false}" \
INCLUDE_UNSLOTH_TINY="${INCLUDE_UNSLOTH_TINY:-true}" \
UNSLOTH_VARIANTS="${UNSLOTH_VARIANTS:-ud_iq2_m,ud_iq3_xxs}" \
INCLUDE_LM_EVAL="${INCLUDE_LM_EVAL:-false}" \
W_BITS="${W_BITS:-3}" \
W_GROUPSIZE="${W_GROUPSIZE:-64}" \
GPTQ_K_PARAM_QUANT="${GPTQ_K_PARAM_QUANT:-false}" \
GPTQ_K_PARAM_SIDE_BITS="${GPTQ_K_PARAM_SIDE_BITS:-6}" \
GPTQ_K_SUPERBLOCK_SIZE="${GPTQ_K_SUPERBLOCK_SIZE:-256}" \
GPTQ_MSE="${GPTQ_MSE:-true}" \
GPTQ_OBR_QUANT_CORRECTION="${GPTQ_OBR_QUANT_CORRECTION:-false}" \
GPTQ_OBR_ALPHA="${GPTQ_OBR_ALPHA:-0.5}" \
GPTQ_OBR_BETA="${GPTQ_OBR_BETA:-0.5}" \
GPTQ_OBR_SWEEPS="${GPTQ_OBR_SWEEPS:-1}" \
CALIB_VIEW_FILE="${CALIB_VIEW_FILE}" \
CALIB_N_SAMPLES="${CALIB_N_SAMPLES:-512}" \
EVAL_PROFILE="${EVAL_PROFILE:-e2b_standard}" \
DIST_PROXY_PROMPT_DIR="${DIST_PROXY_PROMPT_DIR}" \
PLE_OBJECTIVE_PROFILE="${PLE_OBJECTIVE_PROFILE:-e2b_smoke}" \
PLE_OBJECTIVE_PROMPT_FILE="${PLE_OBJECTIVE_PROMPT_FILE:-}" \
PLE_OBJECTIVE_TEXT_FILE="${PLE_OBJECTIVE_TEXT_FILE:-}" \
WEIGHT_SCHEDULE_JSON="${WEIGHT_SCHEDULE_JSON:-}" \
WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-}" \
bash scripts/run_gemma4_e2b_quant_init_full_eval_suite.sh "${CONFIG_DIR}"

echo "Generated final compare configs in ${CONFIG_DIR}"
echo "Queue each config separately with:"
echo "  thestage project run -cid <container_id> -t '<title>' --files-add <changed-files> 'bash scripts/run_thestage_pipeline.sh <config> --force'"
