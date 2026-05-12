#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${1:-/workspace/logs/calibration-data/sample_dumps_a0_a1_a2_22x5120}"
if [ "$#" -gt 0 ]; then
  shift
fi

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
VIEW_DIR="${VIEW_DIR:-/workspace/logs/calibration-data/views_smoke}"
N_SAMPLES="${N_SAMPLES:-22}"
CTX_LEN="${CTX_LEN:-5120}"
TOKENIZER="${TOKENIZER:-google/gemma-4-E4B-it}"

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

"${WORKSPACE_VENV}/bin/python" scripts/dump_calibration_samples.py \
  --output-dir "${OUTPUT_DIR}" \
  --view-dir "${VIEW_DIR}" \
  --n-samples "${N_SAMPLES}" \
  --ctx-len "${CTX_LEN}" \
  --tokenizer "${TOKENIZER}" \
  "$@"
