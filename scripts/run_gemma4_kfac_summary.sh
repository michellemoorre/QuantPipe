#!/usr/bin/env bash
set -euo pipefail

STEP_DIR="${1:-/workspace/logs/gemma4_e4b_it_bf16_kfac_calibration_a0_a1_a2_22x5120_focused/steps/diagnose_kfac}"
OUTPUT_DIR="${2:-/workspace/logs/calibration-data/kfac_a0_a1_a2_22x5120_focused}"

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
REPORT_TITLE="${REPORT_TITLE:-Gemma4 Calibration A0/A1/A2 K-FAC Diagnostics}"
MARKDOWN_NAME="${MARKDOWN_NAME:-gemma4-calibration-a0-a1-a2-kfac-diagnostics.md}"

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

"${WORKSPACE_VENV}/bin/python" scripts/summarize_gemma4_kfac_diagnostics.py \
  --step-dir "${STEP_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --report-title "${REPORT_TITLE}" \
  --markdown-name "${MARKDOWN_NAME}"
