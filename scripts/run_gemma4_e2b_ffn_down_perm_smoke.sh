#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/gptq_gauge/ffn_down_perm_smoke}"
LAYER="${LAYER:-10}"
DEVICE="${DEVICE:-cuda}"
BITS="${BITS:-3}"
GROUP_SIZE="${GROUP_SIZE:-64}"
MSE_GRID="${MSE_GRID:-40}"
POLISH_GRID="${POLISH_GRID:-12}"
SWAP_TRIALS="${SWAP_TRIALS:-256}"
WORST_GROUPS="${WORST_GROUPS:-12}"
SWAPS_PER_GROUP="${SWAPS_PER_GROUP:-24}"
SEED="${SEED:-0}"

"${PYTHON_BIN}" -m experiments.gptq_gauge.run_ffn_down_perm_smoke \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --layer "${LAYER}" \
  --device "${DEVICE}" \
  --bits "${BITS}" \
  --group-size "${GROUP_SIZE}" \
  --mse-grid "${MSE_GRID}" \
  --polish-grid "${POLISH_GRID}" \
  --swap-trials "${SWAP_TRIALS}" \
  --worst-groups "${WORST_GROUPS}" \
  --swaps-per-group "${SWAPS_PER_GROUP}" \
  --seed "${SEED}"

