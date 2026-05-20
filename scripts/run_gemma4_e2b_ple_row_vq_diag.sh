#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/ple_diag/gemma4_e2b/row_vq_smoke}"
DEVICE="${DEVICE:-auto}"
LAYERS="${LAYERS:-0,4,12,20,34}"
SAMPLE_TOKENS="${SAMPLE_TOKENS:-32768}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
K_VALUES="${K_VALUES:-256,512,1024,2048,4096}"
KMEANS_ITERS="${KMEANS_ITERS:-15}"
ASSIGN_CHUNK_SIZE="${ASSIGN_CHUNK_SIZE:-4096}"
SCALAR_BITS="${SCALAR_BITS:-2,3,4}"
SCALAR_GROUP_SIZE="${SCALAR_GROUP_SIZE:-64}"
HOT_COUNTS="${HOT_COUNTS:-8192,32768,65536}"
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

"${PYTHON_BIN}" -m experiments.ple_structure_diag.run_ple_row_vq_diag \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --layers "${LAYERS}" \
  --sample-tokens "${SAMPLE_TOKENS}" \
  --val-fraction "${VAL_FRACTION}" \
  --k-values "${K_VALUES}" \
  --kmeans-iters "${KMEANS_ITERS}" \
  --assign-chunk-size "${ASSIGN_CHUNK_SIZE}" \
  --scalar-bits "${SCALAR_BITS}" \
  --scalar-group-size "${SCALAR_GROUP_SIZE}" \
  --hot-counts "${HOT_COUNTS}" \
  "${EXTRA_ARGS[@]}"
