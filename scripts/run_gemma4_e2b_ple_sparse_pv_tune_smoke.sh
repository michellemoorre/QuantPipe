#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
PROMPT_DIR="${GEMMA4_DIST_PROXY_DIR:-${MISC_ROOT}/gemma4_dist_proxy}"

if [ -z "${REPO_ROOT}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"
export HF_HOME="${HF_HOME:-${MISC_ROOT}/cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

cd "${REPO_ROOT}"

if [ ! -f "${PROMPT_DIR}/standard.jsonl" ]; then
  mkdir -p "${PROMPT_DIR}"
  "${WORKSPACE_VENV}/bin/python" scripts/build_gemma4_dist_proxy_prompts.py \
    --output-dir "${PROMPT_DIR}" \
    --model-id "${GEMMA4_DIST_PROXY_MODEL_ID:-google/gemma-4-E4B-it}"
fi

OUT_DIR="${OUT_DIR:-/workspace/logs/ple_sparse_pv_tune_smoke}"
PAYLOAD="${PAYLOAD:-/workspace/logs/gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_r2_s12top6_km30_seed123_payload_k16k_g1_l2_l2score_idx14_dist_proxy_light/steps/ple_sparse_v3_dcttail_r2_s12top6_km30_seed123_payload_k16k_g1_l2_l2score_idx14/sparse_ple.active.pt}"
TRAIN_PROMPT_FILE="${TRAIN_PROMPT_FILE:-${PROMPT_DIR}/standard.jsonl}"
EXTRA_TRAIN_PROMPT_FILE="${EXTRA_TRAIN_PROMPT_FILE:-/workspace/misc/gemma4_dist_proxy_ple_smoke_fixed/broader256.jsonl}"
VAL_PROMPT_FILE="${VAL_PROMPT_FILE:-/workspace/misc/gemma4_dist_proxy_ple_smoke_fixed/random256.jsonl}"

train_args=(--train-prompt-file "${TRAIN_PROMPT_FILE}")
if [ -f "${EXTRA_TRAIN_PROMPT_FILE}" ]; then
  train_args+=(--train-prompt-file "${EXTRA_TRAIN_PROMPT_FILE}")
fi

val_args=(--val-prompt-file "${VAL_PROMPT_FILE}")
if [ ! -f "${VAL_PROMPT_FILE}" ]; then
  val_args=(--val-prompt-file "${PROMPT_DIR}/standard.jsonl" --val-offset "${VAL_OFFSET:-128}")
fi

"${WORKSPACE_VENV}/bin/python" experiments/ple_sparse_coding/pv_tune_smoke.py \
  --model-id "${MODEL_ID:-google/gemma-4-E2B-it}" \
  --payload "${PAYLOAD}" \
  "${train_args[@]}" \
  "${val_args[@]}" \
  --train-limit "${TRAIN_LIMIT:-32}" \
  --train-limit-per-file "${TRAIN_LIMIT_PER_FILE:-0}" \
  --val-limit "${VAL_LIMIT:-32}" \
  --train-offset "${TRAIN_OFFSET:-0}" \
  --max-length "${MAX_LENGTH:-512}" \
  --loss-positions "${LOSS_POSITIONS:-32}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --steps "${STEPS:-80}" \
  --lr "${LR:-0.0003}" \
  --weight-decay "${WEIGHT_DECAY:-0.0}" \
  --eval-every "${EVAL_EVERY:-20}" \
  --mode "${MODE:-coefs}" \
  --out-dir "${OUT_DIR}"
