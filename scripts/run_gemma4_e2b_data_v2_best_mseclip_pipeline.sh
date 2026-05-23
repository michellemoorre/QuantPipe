#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"

DATA_ROOT="${DATA_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2}"
CONFIG_DIR="${CONFIG_DIR:-${DATA_ROOT}/best_mseclip_configs}"
RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX:-}"
RUN_NAME="gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs32_kparams_mseclip_checkpoint_full_eval${RUN_NAME_SUFFIX}"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

VARIANTS=gptq_qep_a05 \
INCLUDE_PLE_ONLY=false \
INCLUDE_UNSLOTH_TINY=false \
INCLUDE_LM_EVAL=false \
RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX}" \
W_BITS=3 \
W_GROUPSIZE=32 \
GPTQ_K_PARAM_QUANT=true \
GPTQ_MSE=true \
GPTQ_OBR_QUANT_CORRECTION=false \
CALIB_N_SAMPLES=512 \
EVAL_PROFILE=e2b_standard \
PLE_OBJECTIVE_PROFILE=e2b_smoke \
bash scripts/run_gemma4_e2b_data_v2_final_compare.sh "${CONFIG_DIR}"

if [ ! -f "${CONFIG_PATH}" ]; then
  echo "Expected config was not generated: ${CONFIG_PATH}" >&2
  exit 1
fi

if ! grep -q "mse: true" "${CONFIG_PATH}"; then
  echo "Generated config does not enable GPTQ mseclip: ${CONFIG_PATH}" >&2
  exit 1
fi

if grep -q "obr_quant_correction" "${CONFIG_PATH}"; then
  echo "Generated config unexpectedly contains obr_quant_correction: ${CONFIG_PATH}" >&2
  exit 1
fi

if ! grep -q "block_size: 32" "${CONFIG_PATH}"; then
  echo "Generated config does not use weight groupsize 32: ${CONFIG_PATH}" >&2
  exit 1
fi

echo "Running corrected E2B best quant init config:"
echo "  ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
