#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/workspace/misc/.venv/bin/python}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/logs/ple_sparse_coding/gemma4_e2b}"
KMEANS_ITERS="${KMEANS_ITERS:-10}"
KMEANS_CHUNK="${KMEANS_CHUNK:-2048}"
OMP_BATCH="${OMP_BATCH:-512}"
EVAL_TEXTS="${EVAL_TEXTS:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-80}"
SEED="${SEED:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
EXTRA_ARGS=()

if [ "${SKIP_EVAL}" = "1" ]; then
  EXTRA_ARGS+=(--skip_eval)
fi

mkdir -p "${OUTPUT_ROOT}"

run_variant() {
  local tag="$1"
  local num_atoms="$2"
  local num_sparse="$3"
  local num_groups="$4"
  local dict_group_size="$5"
  local coef_group_size="$6"
  local save_dir="${OUTPUT_ROOT}/${tag}"

  echo "Running ${tag}"
  "${PYTHON_BIN}" experiments/ple_sparse_coding/sparse_coding_embeddings.py \
    --model_id "${MODEL_ID}" \
    --num_atoms "${num_atoms}" \
    --num_sparse "${num_sparse}" \
    --num_groups "${num_groups}" \
    --kmeans_iters "${KMEANS_ITERS}" \
    --kmeans_chunk "${KMEANS_CHUNK}" \
    --omp_batch "${OMP_BATCH}" \
    --quant_4bit \
    --dict_group_size "${dict_group_size}" \
    --coef_group_size "${coef_group_size}" \
    --seed "${SEED}" \
    --eval_texts "${EVAL_TEXTS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --exp_name "${tag}" \
    --save_dir "${save_dir}" \
    "${EXTRA_ARGS[@]}"
}

run_variant sparse_K32k_s4_G1_pn_aint4 32768 4 1 64 4
run_variant sparse_K8k_s2_G4_pn_aint4 8192 2 4 32 2

echo "Saved sparse PLE payloads under ${OUTPUT_ROOT}"
find "${OUTPUT_ROOT}" -maxdepth 2 -name sparse_ple.pt -print
