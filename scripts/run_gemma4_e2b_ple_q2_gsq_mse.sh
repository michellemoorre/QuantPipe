#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/ple_diag/gemma4_e2b/q2_gsq_mse}"
DEVICE="${DEVICE:-auto}"
SAMPLE_TOKENS="${SAMPLE_TOKENS:-2048}"
SAMPLE_MODE="${SAMPLE_MODE:-random}"
SEED="${SEED:-0}"
GROUP_SIZE="${GROUP_SIZE:-64}"
ROW_BLOCK_SIZE="${ROW_BLOCK_SIZE:-256}"
STEPS="${STEPS:-80}"
LLOYD_ITERS="${LLOYD_ITERS:-20}"
LR_LOGITS="${LR_LOGITS:-0.05}"
LR_SCALES="${LR_SCALES:-0.02}"
BEST_SCALE_MODE="${BEST_SCALE_MODE:-refit}"
FINAL_SCALE_POLISH_STEPS="${FINAL_SCALE_POLISH_STEPS:-0}"
FINAL_SCALE_POLISH_LR="${FINAL_SCALE_POLISH_LR:-0.01}"
TAU_START="${TAU_START:-1.0}"
TAU_END="${TAU_END:-0.1}"
INIT_LOGIT_GAP="${INIT_LOGIT_GAP:-3.0}"
INIT_NOISE="${INIT_NOISE:-0.01}"
SCALE_BITS="${SCALE_BITS:-16}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
REVISION="${REVISION:-}"
EXTRA_ARGS=()

if [ -n "${CHECKPOINT_DIR}" ]; then
  EXTRA_ARGS+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [ -n "${REVISION}" ]; then
  EXTRA_ARGS+=(--revision "${REVISION}")
fi
if [ "${NO_STE:-0}" = "1" ]; then
  EXTRA_ARGS+=(--no-ste)
fi

"${PYTHON_BIN}" -m experiments.ple_structure_diag.run_ple_q2_gsq_mse \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --sample-tokens "${SAMPLE_TOKENS}" \
  --sample-mode "${SAMPLE_MODE}" \
  --seed "${SEED}" \
  --group-size "${GROUP_SIZE}" \
  --row-block-size "${ROW_BLOCK_SIZE}" \
  --steps "${STEPS}" \
  --lloyd-iters "${LLOYD_ITERS}" \
  --lr-logits "${LR_LOGITS}" \
  --lr-scales "${LR_SCALES}" \
  --best-scale-mode "${BEST_SCALE_MODE}" \
  --final-scale-polish-steps "${FINAL_SCALE_POLISH_STEPS}" \
  --final-scale-polish-lr "${FINAL_SCALE_POLISH_LR}" \
  --tau-start "${TAU_START}" \
  --tau-end "${TAU_END}" \
  --init-logit-gap "${INIT_LOGIT_GAP}" \
  --init-noise "${INIT_NOISE}" \
  --scale-bits "${SCALE_BITS}" \
  "${EXTRA_ARGS[@]}"
