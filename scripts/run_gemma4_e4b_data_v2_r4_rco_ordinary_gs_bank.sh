#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: bash scripts/run_gemma4_e4b_data_v2_r4_rco_ordinary_gs_bank.sh <w2_gs32|w3_gs32|w3_gs64|w3_gs128|w4_gs64|w4_gs128>}"

MODEL_ID="${MODEL_ID:-google/gemma-4-E4B-it}"
RUN_MODEL_TAG="${RUN_MODEL_TAG:-gemma4_e4b_it}"
LOAD_KEY="${LOAD_KEY:-gemma4_e4b_it_bf16}"
DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e4b_data_v2_r4}"
DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"
export TORSIONQUANT_DISABLE_TQDM="${TORSIONQUANT_DISABLE_TQDM:-1}"

bash scripts/prepare_gemma4_e4b_rco_data.sh

CONFIG_DIR="${CONFIG_DIR:-${DATA_ROOT}/rco_ordinary_gs_configs/${VARIANT}}"
CALIB_VIEW_FILE="${CALIB_VIEW_FILE:-${DATA_ROOT}/views/C_random512_5120.jsonl}"
DIST_PROXY_PROMPT_DIR="${DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}"
PLE_OBJECTIVE_PROMPT_FILE="${PLE_OBJECTIVE_PROMPT_FILE:-${DIST_PROXY_PROMPT_DIR}/smoke.jsonl}"

case "${VARIANT}" in
  w2_gs32)
    W_BITS_VALUE=2
    W_GROUPSIZE_VALUE=32
    ;;
  w3_gs32)
    W_BITS_VALUE=3
    W_GROUPSIZE_VALUE=32
    ;;
  w3_gs64)
    W_BITS_VALUE=3
    W_GROUPSIZE_VALUE=64
    ;;
  w3_gs128)
    W_BITS_VALUE=3
    W_GROUPSIZE_VALUE=128
    ;;
  w4_gs64)
    W_BITS_VALUE=4
    W_GROUPSIZE_VALUE=64
    ;;
  w4_gs128)
    W_BITS_VALUE=4
    W_GROUPSIZE_VALUE=128
    ;;
  *)
    echo "Unknown ordinary RCO bank variant: ${VARIANT}" >&2
    exit 2
    ;;
esac

COMMON_ENV=(
  "MODEL_ID=${MODEL_ID}"
  "RUN_MODEL_TAG=${RUN_MODEL_TAG}"
  "LOAD_KEY=${LOAD_KEY}"
  "DATA_ROOT=${DATA_ROOT}"
  "VARIANTS=gptq_qep_a05"
  "INCLUDE_PLE_ONLY=false"
  "INCLUDE_UNSLOTH_TINY=false"
  "INCLUDE_LM_EVAL=false"
  "SAVE_PAYLOAD=true"
  "GPTQ_K_PARAM_QUANT=false"
  "GPTQ_MSE=true"
  "GPTQ_OBR_QUANT_CORRECTION=false"
  "CALIB_N_SAMPLES=${CALIB_N_SAMPLES:-256}"
  "EVAL_PROFILE=standard"
  "DIST_PROXY_PROMPT_DIR=${DIST_PROXY_PROMPT_DIR}"
  "PLE_OBJECTIVE_PROFILE=standard"
  "PLE_OBJECTIVE_PROMPT_FILE=${PLE_OBJECTIVE_PROMPT_FILE}"
  "RUN_NAME_SUFFIX=_e4b_data_r4_rco_ordinary_${VARIANT}"
  "CALIB_VIEW_FILE=${CALIB_VIEW_FILE}"
)

echo "Generating E4B RCO ordinary-GS bank config:"
echo "  variant=${VARIANT}"
echo "  W_BITS=${W_BITS_VALUE}"
echo "  W_GROUPSIZE=${W_GROUPSIZE_VALUE}"
echo "  GPTQ_K_PARAM_QUANT=false"
echo "  INCLUDE_LM_EVAL=false"
echo "  calib_view=${CALIB_VIEW_FILE}"
echo "  dist_proxy=${DIST_PROXY_PROMPT_DIR}"
echo "  config_dir=${CONFIG_DIR}"

env \
  "${COMMON_ENV[@]}" \
  "W_BITS=${W_BITS_VALUE}" \
  "W_GROUPSIZE=${W_GROUPSIZE_VALUE}" \
  bash scripts/run_gemma4_e2b_data_v2_final_compare.sh "${CONFIG_DIR}"

CONFIG_PATH="$(sed -n '1p' "${CONFIG_DIR}/run_order.txt")"
if [ -z "${CONFIG_PATH}" ] || [ ! -f "${CONFIG_PATH}" ]; then
  echo "Expected exactly one generated config in ${CONFIG_DIR}/run_order.txt" >&2
  exit 1
fi
if [ "$(wc -l < "${CONFIG_DIR}/run_order.txt")" -ne 1 ]; then
  echo "Expected one config, got:" >&2
  cat "${CONFIG_DIR}/run_order.txt" >&2
  exit 1
fi
if ! grep -q "google/gemma-4-E4B-it" "${CONFIG_PATH}"; then
  echo "Generated config does not use E4B model id: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "qep:" "${CONFIG_PATH}"; then
  echo "Generated config does not enable QEP: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "mse: true" "${CONFIG_PATH}"; then
  echo "Generated config does not enable GPTQ mseclip: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "gptq_scale_quantization: false" "${CONFIG_PATH}"; then
  echo "Generated config is not ordinary per-group GPTQ: ${CONFIG_PATH}" >&2
  exit 1
fi
if grep -q "lm_eval_" "${CONFIG_PATH}"; then
  echo "Generated config unexpectedly includes lm-eval: ${CONFIG_PATH}" >&2
  exit 1
fi

echo "Running E4B RCO ordinary-GS bank variant ${VARIANT}:"
echo "  ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
