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

cd "${REPO_ROOT}"

if [ "${SMOKE:-0}" = "1" ]; then
  CONFIG_PATH="${CONFIG_PATH:-configs/diagnostics/gemma4_e4b_it_bf16_fisher_tail_old_bartowski_smoke.yaml}"
  REPORT_DIR="${REPORT_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/fisher_tail_old_bartowski_smoke}"
else
  CONFIG_PATH="${CONFIG_PATH:-configs/diagnostics/gemma4_e4b_it_bf16_fisher_tail_old_bartowski.yaml}"
  REPORT_DIR="${REPORT_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/fisher_tail_old_bartowski}"
fi

bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force

echo
echo "===== Fisher tail report ====="
sed -n '1,220p' "${REPORT_DIR}/fisher_tail_report.md"
