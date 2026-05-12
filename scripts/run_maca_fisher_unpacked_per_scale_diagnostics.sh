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

VIEW_DIR="${VIEW_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/unpacked_per_scale_views_maca_fisher}"
DIAG_DIR="${DIAG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/maca_fisher_a0_a1_a2_unpacked_per_scale_diagnostics}"
CONFIG_PATH="${CONFIG_PATH:-configs/diagnostics/gemma4_e4b_it_bf16_maca_fisher_a0_a1_a2_unpacked_per_scale.yaml}"
STEP_DIR="${STEP_DIR:-${TORSIONQUANT_RUNS_ROOT}/gemma4_e4b_it_bf16_maca_fisher_a0_a1_a2_unpacked_per_scale/steps/diagnose_maca_fisher}"

"${WORKSPACE_VENV}/bin/python" scripts/build_calibration_unpacked_per_scale_views.py \
  --atomic-dir "${TORSIONQUANT_RUNS_ROOT}/calibration-data" \
  --output-dir "${VIEW_DIR}" \
  --scales "5120:22,2048:55,1024:110" \
  --selection-policy even_spread

bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force

"${WORKSPACE_VENV}/bin/python" scripts/summarize_maca_fisher_diagnostics.py \
  --step-dir "${STEP_DIR}" \
  --output-dir "${DIAG_DIR}" \
  --markdown-name maca_fisher_a0_a1_a2_unpacked_per_scale.md \
  --title "Unpacked Per-Scale MaCa/Fisher Calibration Diagnostics" \
  --scales-note "\`5120/2048/1024\` with \`22/55/110\` un-packed atomic-or-slice views." \
  --extra-note "A1/A2 unpacked per-scale views are not packed; one view is exactly one atomic sample or one long-atom slice." \
  --extra-note "\`output_curvature_weighted_input_valid_only=true\`, so padding and non-loss rows are excluded from weighted input diagnostics."

echo
echo "===== Unpacked per-scale MaCa/Fisher view report ====="
sed -n '1,160p' "${VIEW_DIR}/unpacked_per_scale_view_report.md"

echo
echo "===== Unpacked per-scale MaCa/Fisher diagnostics ====="
sed -n '1,220p' "${DIAG_DIR}/maca_fisher_a0_a1_a2_unpacked_per_scale.md"
