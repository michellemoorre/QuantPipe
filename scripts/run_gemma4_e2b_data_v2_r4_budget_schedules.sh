#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_budget_schedules.sh <b_udq2|c_assignment|k2_sideq4_gs32|k3_sideq4_gs16>}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export DATA_ROOT="/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4"
export CONFIG_DIR="${DATA_ROOT}/budget_schedule_configs_r4/${VARIANT}"
SCHEDULE_DIR="${CONFIG_DIR}/schedules"
mkdir -p "${SCHEDULE_DIR}"

"${PYTHON_BIN}" scripts/build_gemma4_e2b_budget_schedules.py \
  --out-dir "${SCHEDULE_DIR}" \
  --assignment-json "${ASSIGNMENT_JSON:-/workspace/misc/assignment.json}"

COMMON_ENV=(
  "VARIANTS=gptq_qep_a05"
  "INCLUDE_PLE_ONLY=false"
  "INCLUDE_UNSLOTH_TINY=false"
  "INCLUDE_LM_EVAL=${INCLUDE_LM_EVAL:-false}"
  "SAVE_PAYLOAD=true"
  "GPTQ_K_PARAM_QUANT=true"
  "GPTQ_MSE=true"
  "GPTQ_OBR_QUANT_CORRECTION=false"
  "GPTQ_K_SUPERBLOCK_SIZE=256"
  "CALIB_N_SAMPLES=512"
  "EVAL_PROFILE=e2b_standard"
  "DIST_PROXY_PROMPT_DIR=${DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}"
  "PLE_OBJECTIVE_PROFILE=e2b_smoke"
  "RUN_NAME_SUFFIX=_data_r4_${VARIANT}"
)

case "${VARIANT}" in
  b_udq2)
    export W_BITS=3
    export W_GROUPSIZE=32
    export GPTQ_K_PARAM_SIDE_BITS=6
    export WEIGHT_SCHEDULE_JSON="${SCHEDULE_DIR}/gemma4_e2b_budget_b_ud_q2_k_xl_w3default_g32.schedule.json"
    export WEIGHT_SCHEDULE_TAG="budget_b_ud_q2_k_xl"
    ;;
  c_assignment)
    export W_BITS=3
    export W_GROUPSIZE=32
    export GPTQ_K_PARAM_SIDE_BITS=6
    export WEIGHT_SCHEDULE_JSON="${SCHEDULE_DIR}/gemma4_e2b_budget_c_assignment_w3default_g32.schedule.json"
    export WEIGHT_SCHEDULE_TAG="budget_c_assignment"
    ;;
  k2_sideq4_gs32)
    export W_BITS=3
    export W_GROUPSIZE=32
    export GPTQ_K_PARAM_SIDE_BITS=4
    unset WEIGHT_SCHEDULE_JSON
    unset WEIGHT_SCHEDULE_TAG
    ;;
  k3_sideq4_gs16)
    export W_BITS=3
    export W_GROUPSIZE=16
    export GPTQ_K_PARAM_SIDE_BITS=4
    unset WEIGHT_SCHEDULE_JSON
    unset WEIGHT_SCHEDULE_TAG
    ;;
  *)
    echo "Unknown variant: ${VARIANT}" >&2
    exit 2
    ;;
esac

env "${COMMON_ENV[@]}" bash scripts/run_gemma4_e2b_data_v2_final_compare.sh "${CONFIG_DIR}"

CONFIG_PATH="$(sed -n '1p' "${CONFIG_DIR}/run_order.txt")"
if [ -z "${CONFIG_PATH}" ] || [ ! -f "${CONFIG_PATH}" ]; then
  echo "Expected exactly one generated config in ${CONFIG_DIR}/run_order.txt" >&2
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
if ! grep -q "gptq_scale_quantization: true" "${CONFIG_PATH}"; then
  echo "Generated config does not enable GPTQ k-param quantization: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "side_q_bits: ${GPTQ_K_PARAM_SIDE_BITS}" "${CONFIG_PATH}"; then
  echo "Generated config does not use expected side_q_bits=${GPTQ_K_PARAM_SIDE_BITS}: ${CONFIG_PATH}" >&2
  exit 1
fi

echo "Running E2B r4 budget schedule variant ${VARIANT}:"
echo "  ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
