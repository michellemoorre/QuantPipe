#!/usr/bin/env bash
set -euo pipefail

RAW_DIR="${RAW_DIR:-/workspace/misc/calibration-data/raw}"
OUT_DIR="${OUT_DIR:-/workspace/logs/calibration-data}"
TOKENIZER="${TOKENIZER:-google/gemma-4-E4B-it}"

BARTOWSKI_URL="${BARTOWSKI_URL:-https://gist.githubusercontent.com/bartowski1182/82ae9b520227f57d79ba04add13d0d0d/raw/ce111d8971a07caebd8234ef336b2102d6c5fb85/calibration_datav5.txt}"
MLX_URL="${MLX_URL:-https://gist.githubusercontent.com/tristandruyen/9e207a95c7d75ddf37525d353e00659c/raw/571fda718462de863e5a0171078c175420c7649a/calibration_data_v5_rc.txt}"

mkdir -p "${RAW_DIR}" "${OUT_DIR}"

python - "${BARTOWSKI_URL}" "${RAW_DIR}/bartowski_calibration_datav5.txt" <<'PY'
from __future__ import annotations

import sys
import urllib.request

url, path = sys.argv[1], sys.argv[2]
urllib.request.urlretrieve(url, path)
PY

python - "${MLX_URL}" "${RAW_DIR}/mlx_calibration_data_v5_rc.txt" <<'PY'
from __future__ import annotations

import sys
import urllib.request

url, path = sys.argv[1], sys.argv[2]
urllib.request.urlretrieve(url, path)
PY

python scripts/build_calibration_atomic.py \
  --bartowski-raw "${RAW_DIR}/bartowski_calibration_datav5.txt" \
  --mlx-raw "${RAW_DIR}/mlx_calibration_data_v5_rc.txt" \
  --output-dir "${OUT_DIR}" \
  --tokenizer "${TOKENIZER}"
