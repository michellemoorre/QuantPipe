#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e4b_data_v2_r4}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E4B-it}"
LEGACY_VIEW="${LEGACY_VIEW:-/workspace/logs/calibration-data/gemma4_ultimate_v0/views/U_random256_5120.jsonl}"
LEGACY_LOGDET_VIEW="${LEGACY_LOGDET_VIEW:-/workspace/logs/calibration-data/gemma4_ultimate_v0/views_logdet256d256/U_light_logdet256_5120.jsonl}"
GENERIC_TRAIN_ROOT="${GENERIC_TRAIN_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4/train}"

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x /workspace/misc/.venv/bin/python ]; then
    PYTHON_BIN="/workspace/misc/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

mkdir -p "${DATA_ROOT}/views" "${DATA_ROOT}/train" "${DATA_ROOT}/dist_proxy"

if [ ! -f "${LEGACY_VIEW}" ]; then
  echo "Missing E4B legacy calibration view: ${LEGACY_VIEW}" >&2
  exit 1
fi
ln -sfn "${LEGACY_VIEW}" "${DATA_ROOT}/views/C_random256_5120.jsonl"
ln -sfn "${LEGACY_VIEW}" "${DATA_ROOT}/views/C_random512_5120.jsonl"
ln -sfn "${LEGACY_VIEW}" "${DATA_ROOT}/views/U_random256_5120.jsonl"
ln -sfn "${LEGACY_VIEW}" "${DATA_ROOT}/views/U_random512_5120.jsonl"

if [ -f "${LEGACY_LOGDET_VIEW}" ]; then
  ln -sfn "${LEGACY_LOGDET_VIEW}" "${DATA_ROOT}/views/C_logdet256_5120.jsonl"
  ln -sfn "${LEGACY_LOGDET_VIEW}" "${DATA_ROOT}/views/U_light_logdet256_5120.jsonl"
fi

if [ -f "${GENERIC_TRAIN_ROOT}/T_train4096_2048.jsonl" ]; then
  ln -sfn "${GENERIC_TRAIN_ROOT}/T_train4096_2048.jsonl" "${DATA_ROOT}/train/T_train4096_2048.jsonl"
fi
if [ -f "${GENERIC_TRAIN_ROOT}/T_val512_2048.jsonl" ]; then
  ln -sfn "${GENERIC_TRAIN_ROOT}/T_val512_2048.jsonl" "${DATA_ROOT}/train/T_val512_2048.jsonl"
fi
if [ -f "${GENERIC_TRAIN_ROOT}/T_train1024_5120.jsonl" ]; then
  ln -sfn "${GENERIC_TRAIN_ROOT}/T_train1024_5120.jsonl" "${DATA_ROOT}/train/T_train1024_5120.jsonl"
fi
if [ -f "${GENERIC_TRAIN_ROOT}/T_val128_5120.jsonl" ]; then
  ln -sfn "${GENERIC_TRAIN_ROOT}/T_val128_5120.jsonl" "${DATA_ROOT}/train/T_val128_5120.jsonl"
fi

if [ ! -f "${DATA_ROOT}/dist_proxy/standard.jsonl" ] || [ ! -f "${DATA_ROOT}/dist_proxy/rco_train.jsonl" ]; then
  echo "Generating E4B dist-proxy prompt packs in ${DATA_ROOT}/dist_proxy"
  "${PYTHON_BIN}" scripts/build_gemma4_e2b_dist_proxy_prompts.py \
    --output-dir "${DATA_ROOT}/dist_proxy" \
    --model-id "${MODEL_ID}" \
    --profiles smoke standard rco_train rco_heldout \
    --skip-existing
fi

echo "Prepared E4B data root: ${DATA_ROOT}"
echo "  calib_view=${DATA_ROOT}/views/C_random512_5120.jsonl -> ${LEGACY_VIEW}"
echo "  dist_proxy=${DATA_ROOT}/dist_proxy"
if [ -f "${DATA_ROOT}/train/T_train4096_2048.jsonl" ]; then
  echo "  train=${DATA_ROOT}/train/T_train4096_2048.jsonl"
else
  echo "  train=missing T_train4096_2048.jsonl" >&2
fi
