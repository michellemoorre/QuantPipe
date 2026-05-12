#!/usr/bin/env bash
set -euo pipefail

VARIANT_SPEC="${1:-all}"
if [ "$#" -gt 0 ]; then
  shift
fi

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
EVAL_PROFILE="${EVAL_PROFILE:-ultrafast}"
CONFIG_DIR="${CONFIG_DIR:-/workspace/logs/calibration-data/eval_configs/gptq_${EVAL_PROFILE}22}"
VIEW_DIR="${VIEW_DIR:-/workspace/logs/calibration-data/views_smoke}"
N_SAMPLES="${N_SAMPLES:-22}"
CTX_LEN="${CTX_LEN:-5120}"
BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e4b/it_bf16_gptq_ud_q4_k_xl_text_bartowski_v5_calib141x5120_dist_proxy_fast.yaml}"
RUN_PREFIX="${RUN_PREFIX:-gemma4_e4b_it_bf16_gptq_ud_q4_k_xl}"
QUANT_KEY_PREFIX="${QUANT_KEY_PREFIX:-gptq_ud_q4_k_xl}"
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-}"

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

PYTHON="${WORKSPACE_VENV}/bin/python"
mkdir -p "${CONFIG_DIR}"

mapfile -t CONFIGS < <(
  IFS=',' read -r -a VARIANTS <<< "${VARIANT_SPEC}"
  GENERATOR_ARGS=()
  for variant in "${VARIANTS[@]}"; do
    GENERATOR_ARGS+=(--variant "${variant}")
  done
  if [ -n "${HESSIAN_AGGREGATION}" ]; then
    GENERATOR_ARGS+=(--hessian-aggregation "${HESSIAN_AGGREGATION}")
  fi
  "${PYTHON}" scripts/build_calibration_view_eval_configs.py \
    "${GENERATOR_ARGS[@]}" \
    --base-config "${BASE_CONFIG}" \
    --output-dir "${CONFIG_DIR}" \
    --view-dir "${VIEW_DIR}" \
    --n-samples "${N_SAMPLES}" \
    --ctx-len "${CTX_LEN}" \
    --eval-profile "${EVAL_PROFILE}" \
    --run-prefix "${RUN_PREFIX}" \
    --quant-key-prefix "${QUANT_KEY_PREFIX}"
)

if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "No configs were generated for variant ${VARIANT_SPEC}"
  exit 1
fi

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done
