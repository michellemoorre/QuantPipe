#!/usr/bin/env bash
set -euo pipefail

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

if [ -z "${SOURCE_CONFIGS:-}" ]; then
  echo "SOURCE_CONFIGS must be a comma-separated list of source KL configs"
  exit 1
fi

cd "${REPO_ROOT}"

PYTHON="${WORKSPACE_VENV}/bin/python"
CONFIG_DIR="${CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/eval_configs/calibration_selected_benchmarks}"
SUMMARY_DIR="${SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/calibration_selected_benchmarks}"
MANIFEST="${MANIFEST:-${CONFIG_DIR}/manifest.json}"
TEMPLATE_CONFIG="${TEMPLATE_CONFIG:-configs/gemma4_e4b/it_bf16_gptq_qep_ud_q4_k_xl_q5_to_q4_text_bartowski_v5_calib141x5120_gs64_ifeval_mmlu_pro_lm_eval_full_fixed.yaml}"

mkdir -p "${CONFIG_DIR}" "${SUMMARY_DIR}"

BUILD_ARGS=()
IFS=',' read -r -a SOURCE_CONFIG_ARRAY <<< "${SOURCE_CONFIGS}"
for source_config in "${SOURCE_CONFIG_ARRAY[@]}"; do
  BUILD_ARGS+=(--source-config "${source_config}")
done

mapfile -t CONFIGS < <(
  "${PYTHON}" scripts/build_calibration_benchmark_configs.py \
    "${BUILD_ARGS[@]}" \
    --template-config "${TEMPLATE_CONFIG}" \
    --output-dir "${CONFIG_DIR}" \
    --manifest "${MANIFEST}"
)

if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "No benchmark configs were generated"
  exit 1
fi

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done

"${PYTHON}" scripts/summarize_calibration_benchmarks.py \
  --manifest "${MANIFEST}" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --output-dir "${SUMMARY_DIR}"

sed -n '1,220p' "${SUMMARY_DIR}/calibration_selected_benchmarks.md"
