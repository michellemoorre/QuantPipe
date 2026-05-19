#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/ple_diag/gemma4_e2b/mvp}"
BLOCK_SIZE="${BLOCK_SIZE:-2048}"
DEVICE="${DEVICE:-auto}"
DEPTH_RANKS="${DEPTH_RANKS:-1,2,4,8,12,16,24,35}"
SHARED_RANKS="${SHARED_RANKS:-64,128,256,512,1024}"
PER_LAYER_RANKS="${PER_LAYER_RANKS:-16,32,64,128,192,256}"
GAUGE_ALPHAS="${GAUGE_ALPHAS:-1.5,2.0}"
GAUGE_ITERS="${GAUGE_ITERS:-8}"
DIRECT_QUANT_BITS="${DIRECT_QUANT_BITS:-2,3,4}"
DIRECT_QUANT_GROUP_SIZES="${DIRECT_QUANT_GROUP_SIZES:-64,128,256}"
DIRECT_QUANT_MODES="${DIRECT_QUANT_MODES:-llama_k_symmetric}"
TOKEN_WEIGHTS_PATH="${TOKEN_WEIGHTS_PATH:-}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
REVISION="${REVISION:-}"
EXTRA_ARGS=()

if [ -n "${TOKEN_WEIGHTS_PATH}" ]; then
  EXTRA_ARGS+=(--token-weights-path "${TOKEN_WEIGHTS_PATH}")
fi
if [ -n "${CHECKPOINT_DIR}" ]; then
  EXTRA_ARGS+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [ -n "${REVISION}" ]; then
  EXTRA_ARGS+=(--revision "${REVISION}")
fi
if [ "${SKIP_SHARED:-0}" = "1" ]; then
  EXTRA_ARGS+=(--skip-shared)
fi
if [ "${NO_PLOTS:-0}" = "1" ]; then
  EXTRA_ARGS+=(--no-plots)
fi

"${PYTHON_BIN}" -m experiments.ple_structure_diag.run_ple_structure_diag \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --block-size "${BLOCK_SIZE}" \
  --device "${DEVICE}" \
  --depth-ranks "${DEPTH_RANKS}" \
  --shared-ranks "${SHARED_RANKS}" \
  --per-layer-ranks "${PER_LAYER_RANKS}" \
  --gauge-alphas "${GAUGE_ALPHAS}" \
  --gauge-iters "${GAUGE_ITERS}" \
  --direct-quant-bits "${DIRECT_QUANT_BITS}" \
  --direct-quant-group-sizes "${DIRECT_QUANT_GROUP_SIZES}" \
  --direct-quant-modes "${DIRECT_QUANT_MODES}" \
  "${EXTRA_ARGS[@]}"
