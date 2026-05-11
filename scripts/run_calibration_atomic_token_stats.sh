#!/usr/bin/env bash
set -euo pipefail

RAW_DIR="${RAW_DIR:-/workspace/misc/calibration-data/raw}"
OUT_DIR="${OUT_DIR:-/workspace/logs/calibration-data}"
TOKENIZER="${TOKENIZER:-google/gemma-4-E4B-it}"
VIEW_CTX_LEN="${VIEW_CTX_LEN:-5120}"
VIEW_MAX_WINDOWS="${VIEW_MAX_WINDOWS:-32}"
VIEW_OUT_DIR="${VIEW_OUT_DIR:-${OUT_DIR}/views_smoke}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"

BARTOWSKI_URL="${BARTOWSKI_URL:-https://gist.githubusercontent.com/bartowski1182/82ae9b520227f57d79ba04add13d0d0d/raw/ce111d8971a07caebd8234ef336b2102d6c5fb85/calibration_datav5.txt}"
MLX_URL="${MLX_URL:-https://gist.githubusercontent.com/tristandruyen/9e207a95c7d75ddf37525d353e00659c/raw/571fda718462de863e5a0171078c175420c7649a/calibration_data_v5_rc.txt}"

mkdir -p "${RAW_DIR}" "${OUT_DIR}"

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

"${PYTHON}" - "${BARTOWSKI_URL}" "${RAW_DIR}/bartowski_calibration_datav5.txt" <<'PY'
from __future__ import annotations

import sys
import urllib.request

url, path = sys.argv[1], sys.argv[2]
urllib.request.urlretrieve(url, path)
PY

"${PYTHON}" - "${MLX_URL}" "${RAW_DIR}/mlx_calibration_data_v5_rc.txt" <<'PY'
from __future__ import annotations

import sys
import urllib.request

url, path = sys.argv[1], sys.argv[2]
urllib.request.urlretrieve(url, path)
PY

"${PYTHON}" scripts/build_calibration_atomic.py \
  --bartowski-raw "${RAW_DIR}/bartowski_calibration_datav5.txt" \
  --mlx-raw "${RAW_DIR}/mlx_calibration_data_v5_rc.txt" \
  --output-dir "${OUT_DIR}" \
  --tokenizer "${TOKENIZER}"

"${PYTHON}" scripts/build_calibration_views.py \
  --atomic-dir "${OUT_DIR}" \
  --output-dir "${VIEW_OUT_DIR}" \
  --tokenizer "${TOKENIZER}" \
  --ctx-len "${VIEW_CTX_LEN}" \
  --max-windows "${VIEW_MAX_WINDOWS}"
