#!/usr/bin/env bash
set -euo pipefail

VARIANT_SPEC="${1:-U_random128_5120,U_random256_5120,U_light_logdet128_5120}"
if [ "$#" -gt 0 ]; then
  shift
fi

REPO_ROOT="${REPO_ROOT:-}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"

if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi

if [ -z "${REPO_ROOT}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

cd "${REPO_ROOT}"

PYTHON="${WORKSPACE_VENV}/bin/python"
EVAL_PROFILE="${EVAL_PROFILE:-light}"
CTX_LEN="${CTX_LEN:-5120}"
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}"
WEIGHT_SCHEDULE_JSON="${WEIGHT_SCHEDULE_JSON:-}"
WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-}"
VIEW_DIR="${VIEW_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/views}"
CONFIG_DIR="${CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/eval_configs/gptq_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
SUMMARY_DIR="${SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/gptq_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e4b/it_bf16_gptq_ud_q4_k_xl_text_bartowski_v5_calib141x5120_dist_proxy_fast.yaml}"
RUN_PREFIX="${RUN_PREFIX:-gemma4_e4b_it_bf16_gptq_ultimate}"
QUANT_KEY_PREFIX="${QUANT_KEY_PREFIX:-gptq_ultimate}"

mkdir -p "${CONFIG_DIR}" "${SUMMARY_DIR}"

GENERATOR_ARGS=()
IFS=',' read -r -a VARIANTS <<< "${VARIANT_SPEC}"
for variant in "${VARIANTS[@]}"; do
  GENERATOR_ARGS+=(--variant "${variant}")
done
if [ -n "${WEIGHT_SCHEDULE_JSON}" ]; then
  GENERATOR_ARGS+=(--weight-schedule-json "${WEIGHT_SCHEDULE_JSON}")
fi
if [ -n "${WEIGHT_SCHEDULE_TAG}" ]; then
  GENERATOR_ARGS+=(--weight-schedule-tag "${WEIGHT_SCHEDULE_TAG}")
fi

mapfile -t CONFIGS < <(
  "${PYTHON}" scripts/build_explicit_calibration_eval_configs.py \
    --mode gptq \
    --variant-manifest "${VIEW_DIR}/variant_manifest.json" \
    --base-config "${BASE_CONFIG}" \
    --output-dir "${CONFIG_DIR}" \
    --view-dir "${VIEW_DIR}" \
    "${GENERATOR_ARGS[@]}" \
    --ctx-len "${CTX_LEN}" \
    --eval-profile "${EVAL_PROFILE}" \
    --run-prefix "${RUN_PREFIX}" \
    --quant-key-prefix "${QUANT_KEY_PREFIX}" \
    --hessian-aggregation "${HESSIAN_AGGREGATION}" \
    --manifest "${CONFIG_DIR}/manifest.json"
)

if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "No configs were generated for variants ${VARIANT_SPEC}"
  exit 1
fi

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done

"${PYTHON}" scripts/summarize_joint_multiscale_kl.py \
  --manifest "${CONFIG_DIR}/manifest.json" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --view-report "${VIEW_DIR}/calibration_view_report.json" \
  --output-dir "${SUMMARY_DIR}" \
  --title "Gemma4 Ultimate Calibration GPTQ ${HESSIAN_AGGREGATION} ${EVAL_PROFILE} Proxy" \
  --calibration-note "Explicit source-capped calibration views from ${VIEW_DIR}; variant selection is recorded in variant_manifest.json." \
  --hessian-note "GPTQ Hessian aggregation is ${HESSIAN_AGGREGATION}." \
  --quant-note "Plain GPTQ proxy using the configured Gemma4 mixed-bit schedule." \
  --eval-note "distribution_proxy profile ${EVAL_PROFILE}." \
  --markdown-name "gptq_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md" \
  --csv-name "gptq_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.csv"

sed -n '1,120p' "${SUMMARY_DIR}/gptq_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md"
