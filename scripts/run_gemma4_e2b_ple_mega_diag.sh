#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/ple_diag/gemma4_e2b/mega_v0}"
DEVICE="${DEVICE:-auto}"
SEED="${SEED:-0}"
BLOCK_SIZE="${BLOCK_SIZE:-1024}"
SAMPLE_TOKENS="${SAMPLE_TOKENS:-20000}"
PHASES="${PHASES:-basic,intrinsic,layer,gaussian,transform,sparse,pq,mixed}"
BUDGETS_MB="${BUDGETS_MB:-50,100,200,300,500,587,881,1174}"
QBITS="${QBITS:-2,3,4,6}"
TRANSFORM_SAMPLE_VECTORS="${TRANSFORM_SAMPLE_VECTORS:-200000}"
SPARSE_SAMPLE_VECTORS="${SPARSE_SAMPLE_VECTORS:-200000}"
PQ_TRAIN_UNITS="${PQ_TRAIN_UNITS:-100000}"
PQ_VAL_UNITS="${PQ_VAL_UNITS:-50000}"
PQ_ITERS="${PQ_ITERS:-15}"
MIXED_SAMPLE_VECTORS="${MIXED_SAMPLE_VECTORS:-200000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
REVISION="${REVISION:-}"
EXTRA_ARGS=()

if [ -n "${CHECKPOINT_DIR}" ]; then
  EXTRA_ARGS+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [ -n "${REVISION}" ]; then
  EXTRA_ARGS+=(--revision "${REVISION}")
fi

"${PYTHON_BIN}" -m experiments.ple_structure_diag.run_ple_mega_diag \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --seed "${SEED}" \
  --block-size "${BLOCK_SIZE}" \
  --sample-tokens "${SAMPLE_TOKENS}" \
  --phases "${PHASES}" \
  --budgets-mb "${BUDGETS_MB}" \
  --qbits "${QBITS}" \
  --transform-sample-vectors "${TRANSFORM_SAMPLE_VECTORS}" \
  --sparse-sample-vectors "${SPARSE_SAMPLE_VECTORS}" \
  --pq-train-units "${PQ_TRAIN_UNITS}" \
  --pq-val-units "${PQ_VAL_UNITS}" \
  --pq-iters "${PQ_ITERS}" \
  --mixed-sample-vectors "${MIXED_SAMPLE_VECTORS}" \
  "${EXTRA_ARGS[@]}"
