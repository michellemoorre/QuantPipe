#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x /workspace/misc/.venv/bin/python ]; then
    PYTHON_BIN="/workspace/misc/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

RCO_RUN_NAME="${RCO_RUN_NAME:-gemma4_e2b_it_rco_gumbel_train_soft_dpinit_1p3gib_data_r4}"
RCO_ARTIFACT_DIR="${DATA_ROOT}/rco/artifacts/${RCO_RUN_NAME}"
RCO_ASSIGNMENT_JSON="${RCO_ASSIGNMENT_JSON:-${RCO_ARTIFACT_DIR}/rco_search/assignment.json}"

RUN_VARIANT="${RUN_VARIANT:-rco_schedule_requant_1p3gib}"
CONFIG_DIR="${CONFIG_DIR:-${DATA_ROOT}/rco_schedule_requant_configs/${RUN_VARIANT}}"
SCHEDULE_DIR="${CONFIG_DIR}/schedules"
SCHEDULE_JSON="${SCHEDULE_DIR}/gemma4_e2b_${RUN_VARIANT}.schedule.json"
mkdir -p "${SCHEDULE_DIR}"

echo "RCO schedule requant: build schedule from assignment"
"${PYTHON_BIN}" scripts/build_gemma4_e2b_rco_assignment_schedule.py \
  --assignment "${RCO_ASSIGNMENT_JSON}" \
  --default-option "${RCO_DEFAULT_OPTION:-w3_gs32_sideq4}" \
  --schedule-name "${RUN_VARIANT}" \
  --output "${SCHEDULE_JSON}"

VARIANTS=gptq_qep_a05 \
INCLUDE_PLE_ONLY=false \
INCLUDE_UNSLOTH_TINY=false \
INCLUDE_LM_EVAL="${INCLUDE_LM_EVAL:-false}" \
SAVE_PAYLOAD=true \
W_BITS=3 \
W_GROUPSIZE=32 \
GPTQ_K_PARAM_QUANT=true \
GPTQ_K_PARAM_SIDE_BITS=4 \
GPTQ_K_SUPERBLOCK_SIZE=256 \
GPTQ_MSE=true \
GPTQ_OBR_QUANT_CORRECTION=false \
CALIB_N_SAMPLES=512 \
EVAL_PROFILE=e2b_standard \
DIST_PROXY_PROMPT_DIR="${DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}" \
PLE_OBJECTIVE_PROFILE=e2b_smoke \
WEIGHT_SCHEDULE_JSON="${SCHEDULE_JSON}" \
WEIGHT_SCHEDULE_TAG="${RUN_VARIANT}" \
RUN_NAME_SUFFIX="_data_r4_${RUN_VARIANT}" \
bash scripts/run_gemma4_e2b_data_v2_final_compare.sh "${CONFIG_DIR}"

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
if ! grep -q "weight_schedule:" "${CONFIG_PATH}"; then
  echo "Generated config does not include an RCO weight schedule: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "gptq_scale_quantization: true" "${CONFIG_PATH}"; then
  echo "Generated config does not enable GPTQ k-param quantization: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "side_q_bits: 4" "${CONFIG_PATH}"; then
  echo "Generated config does not use side_q_bits=4: ${CONFIG_PATH}" >&2
  exit 1
fi

echo "Running fresh sequential GPTQ with RCO-derived schedule:"
echo "  assignment: ${RCO_ASSIGNMENT_JSON}"
echo "  schedule:   ${SCHEDULE_JSON}"
echo "  config:     ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
