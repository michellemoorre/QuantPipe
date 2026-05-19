#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/logs/ple_diag/gemma4_e2b/geometry_tests}"
BLOCK_SIZE="${BLOCK_SIZE:-2048}"
DEVICE="${DEVICE:-auto}"
TESTS="${TESTS:-procrustes,polar,gaussian}"
PROCRUSTES_ITERS="${PROCRUSTES_ITERS:-20}"
PROCRUSTES_TOL="${PROCRUSTES_TOL:-1e-4}"
PROCRUSTES_SHARED_RANKS="${PROCRUSTES_SHARED_RANKS:-128,512,1024}"
PROCRUSTES_PER_LAYER_RANKS="${PROCRUSTES_PER_LAYER_RANKS:-32,64}"
POLAR_RADII_RANKS="${POLAR_RADII_RANKS:-4,8,16,32}"
POLAR_DIRECTION_RANKS="${POLAR_DIRECTION_RANKS:-64,128,256}"
POLAR_GATE_THRESHOLD="${POLAR_GATE_THRESHOLD:-0.1}"
POLAR_FRECHET_ITERS="${POLAR_FRECHET_ITERS:-15}"
GAUSSIAN_RANKS="${GAUSSIAN_RANKS:-256,512,1024}"
GAUSSIAN_KNOTS="${GAUSSIAN_KNOTS:-256}"
GAUSSIAN_DIM_BLOCK="${GAUSSIAN_DIM_BLOCK:-8}"
GAUSSIAN_TOKEN_BLOCK="${GAUSSIAN_TOKEN_BLOCK:-512}"
GAUSSIAN_WORK_DIR="${GAUSSIAN_WORK_DIR:-}"
GAUSSIAN_EVAL_TOKEN_LIMIT="${GAUSSIAN_EVAL_TOKEN_LIMIT:-0}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
REVISION="${REVISION:-}"
EXTRA_ARGS=()

if [ -n "${CHECKPOINT_DIR}" ]; then
  EXTRA_ARGS+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [ -n "${REVISION}" ]; then
  EXTRA_ARGS+=(--revision "${REVISION}")
fi
if [ -n "${GAUSSIAN_WORK_DIR}" ]; then
  EXTRA_ARGS+=(--gaussian-work-dir "${GAUSSIAN_WORK_DIR}")
fi
if [ "${GAUSSIAN_REUSE_CACHE:-0}" = "1" ]; then
  EXTRA_ARGS+=(--gaussian-reuse-cache)
fi

"${PYTHON_BIN}" -m experiments.ple_structure_diag.run_ple_geometry_tests \
  --model-id "${MODEL_ID}" \
  --output-dir "${OUTPUT_DIR}" \
  --block-size "${BLOCK_SIZE}" \
  --device "${DEVICE}" \
  --tests "${TESTS}" \
  --procrustes-iters "${PROCRUSTES_ITERS}" \
  --procrustes-tol "${PROCRUSTES_TOL}" \
  --procrustes-shared-ranks "${PROCRUSTES_SHARED_RANKS}" \
  --procrustes-per-layer-ranks "${PROCRUSTES_PER_LAYER_RANKS}" \
  --polar-radii-ranks "${POLAR_RADII_RANKS}" \
  --polar-direction-ranks "${POLAR_DIRECTION_RANKS}" \
  --polar-gate-threshold "${POLAR_GATE_THRESHOLD}" \
  --polar-frechet-iters "${POLAR_FRECHET_ITERS}" \
  --gaussian-ranks "${GAUSSIAN_RANKS}" \
  --gaussian-knots "${GAUSSIAN_KNOTS}" \
  --gaussian-dim-block "${GAUSSIAN_DIM_BLOCK}" \
  --gaussian-token-block "${GAUSSIAN_TOKEN_BLOCK}" \
  --gaussian-eval-token-limit "${GAUSSIAN_EVAL_TOKEN_LIMIT}" \
  "${EXTRA_ARGS[@]}"
