#!/usr/bin/env bash
set -euo pipefail

VARIANT_SPEC="${1:-all}"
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
EVAL_PROFILE="${EVAL_PROFILE:-standard}"
CTX_LEN="${CTX_LEN:-5120}"
MAX_WINDOWS="${MAX_WINDOWS:-22}"
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}"
VIEW_DIR="${VIEW_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/views_single_scale_all_data}"
CONFIG_DIR="${CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/eval_configs/gptq_qep_q5q6_gs64_single_scale_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
SUMMARY_DIR="${SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gptq_qep_q5q6_gs64_single_scale_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e4b/it_bf16_gptq_qep_ud_q4_k_xl_q5_q6_to_q4_text_bartowski_v5_calib141x5120_gs64_dist_proxy_standard.yaml}"
RUN_PREFIX="${RUN_PREFIX:-gemma4_e4b_it_bf16_gptq_qep_q5q6_gs64_single_scale_${HESSIAN_AGGREGATION}}"
QUANT_KEY_PREFIX="${QUANT_KEY_PREFIX:-gptq_qep_q5q6_gs64_single_scale_${HESSIAN_AGGREGATION}}"

mkdir -p "${VIEW_DIR}" "${CONFIG_DIR}" "${SUMMARY_DIR}"

"${PYTHON}" scripts/build_calibration_views.py \
  --atomic-dir "${TORSIONQUANT_RUNS_ROOT}/calibration-data" \
  --output-dir "${VIEW_DIR}" \
  --ctx-len "${CTX_LEN}" \
  --max-windows "${MAX_WINDOWS}" \
  --include-all-data

mapfile -t CONFIGS < <(
  IFS=',' read -r -a VARIANTS <<< "${VARIANT_SPEC}"
  GENERATOR_ARGS=()
  for variant in "${VARIANTS[@]}"; do
    GENERATOR_ARGS+=(--variant "${variant}")
  done
  "${PYTHON}" scripts/build_calibration_view_eval_configs.py \
    "${GENERATOR_ARGS[@]}" \
    --base-config "${BASE_CONFIG}" \
    --output-dir "${CONFIG_DIR}" \
    --view-dir "${VIEW_DIR}" \
    --n-samples "${MAX_WINDOWS}" \
    --ctx-len "${CTX_LEN}" \
    --eval-profile "${EVAL_PROFILE}" \
    --run-prefix "${RUN_PREFIX}" \
    --quant-key-prefix "${QUANT_KEY_PREFIX}" \
    --hessian-aggregation "${HESSIAN_AGGREGATION}" \
    --manifest "${CONFIG_DIR}/manifest.json"
)

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done

"${PYTHON}" scripts/summarize_joint_multiscale_kl.py \
  --manifest "${CONFIG_DIR}/manifest.json" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --view-report "${VIEW_DIR}/calibration_view_report.json" \
  --output-dir "${SUMMARY_DIR}" \
  --title "GPTQ+QEP q5/q6->q4 gs64 Single-Scale Calibration KL" \
  --markdown-name "gptq_qep_q5q6_gs64_single_scale_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md" \
  --csv-name "gptq_qep_q5q6_gs64_single_scale_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.csv"

sed -n '1,220p' "${SUMMARY_DIR}/gptq_qep_q5q6_gs64_single_scale_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md"
