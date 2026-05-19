#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/ple_diag/gemma4_e2b/intrinsic_dim}"
DEVICE="${DEVICE:-auto}"
SAMPLE_SIZE="${SAMPLE_SIZE:-10000}"
CHUNK_SIZE="${CHUNK_SIZE:-512}"
SEED="${SEED:-0}"
K_VALUES="${K_VALUES:-10,20,50}"
VARIANTS="${VARIANTS:-raw,residual,normalized}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
REVISION="${REVISION:-}"
EXTRA_ARGS=()

if [ -n "${CHECKPOINT_DIR}" ]; then
  EXTRA_ARGS+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [ -n "${REVISION}" ]; then
  EXTRA_ARGS+=(--revision "${REVISION}")
fi

"${PYTHON_BIN}" -m experiments.ple_structure_diag.run_ple_intrinsic_dim \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --sample-size "${SAMPLE_SIZE}" \
  --chunk-size "${CHUNK_SIZE}" \
  --seed "${SEED}" \
  --k-values "${K_VALUES}" \
  --variants "${VARIANTS}" \
  "${EXTRA_ARGS[@]}"
