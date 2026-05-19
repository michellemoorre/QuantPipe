#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/ple_diag/gemma4_e2b/frequency_codec_v0}"
BLOCK_SIZE="${BLOCK_SIZE:-2048}"
DEVICE="${DEVICE:-auto}"
VOCAB_LIMIT="${VOCAB_LIMIT:-0}"
TOKEN_WEIGHTS_PATH="${TOKEN_WEIGHTS_PATH:-}"
DCT_KS="${DCT_KS:-1,2,4,6,8,12,16,24,35}"
RESIDUAL_TRANSFORMS="${RESIDUAL_TRANSFORMS:-hadamard,dct_dim,haar,identity}"
TOP_MS="${TOP_MS:-1,2,4,8,16,32,64}"
TOPK_QUANTILE_SAMPLE="${TOPK_QUANTILE_SAMPLE:-262144}"
CANDIDATES="${CANDIDATES:-A,B,C,D,E,F}"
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
if [ "${SKIP_CANDIDATES:-0}" = "1" ]; then
  EXTRA_ARGS+=(--skip-candidates)
fi

"${PYTHON_BIN}" -m experiments.ple_structure_diag.run_ple_frequency_codec \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --block-size "${BLOCK_SIZE}" \
  --device "${DEVICE}" \
  --vocab-limit "${VOCAB_LIMIT}" \
  --dct-ks "${DCT_KS}" \
  --residual-transforms "${RESIDUAL_TRANSFORMS}" \
  --top-ms "${TOP_MS}" \
  --topk-quantile-sample "${TOPK_QUANTILE_SAMPLE}" \
  --candidates "${CANDIDATES}" \
  "${EXTRA_ARGS[@]}"
