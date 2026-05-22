#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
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

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"
export HF_HOME="${HF_HOME:-${MISC_ROOT}/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${MISC_ROOT}/cache/huggingface/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${MISC_ROOT}/cache/huggingface/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${MISC_ROOT}/cache/huggingface/transformers}"

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${WORKSPACE_VENV}/bin/python"
OUTPUT_ROOT="${OUTPUT_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
TOKENIZER_ID="${TOKENIZER_ID:-${MODEL_ID}}"
SEED="${SEED:-42}"
BOS_COUNT="${BOS_COUNT:-24}"
BOS_MAX_NEW_TOKENS="${BOS_MAX_NEW_TOKENS:-768}"
SYNTHETIC_DOMAIN_COUNT="${SYNTHETIC_DOMAIN_COUNT:-4096}"

mkdir -p "${OUTPUT_ROOT}/dist_proxy"
mkdir -p "${OUTPUT_ROOT}/views"
mkdir -p "${OUTPUT_ROOT}/train"

"${PYTHON}" scripts/build_gemma4_e2b_dist_proxy_prompts.py \
  --output-dir "${OUTPUT_ROOT}/dist_proxy" \
  --model-id "${MODEL_ID}" \
  --tokenizer-id "${TOKENIZER_ID}" \
  --seed "${SEED}"

"${PYTHON}" scripts/build_gemma4_ultimate_calibration_views.py \
  --output-dir "${OUTPUT_ROOT}/views" \
  --tokenizer "${TOKENIZER_ID}" \
  --model "${MODEL_ID}" \
  --ctx-len 5120 \
  --seed "${SEED}" \
  --source-view "gpt55_gemma4_multiturn=/workspace/logs/calibration-data/gpt55_gemma4_multiturn/v0/views/M0_gpt55_gemma4_multiturn_trace_only_5120.jsonl" \
  --hf-source "mmlu_pro=TIGER-Lab/MMLU-Pro,validation,128" \
  --hf-source "wildjailbreak=allenai/wildjailbreak,train,256" \
  --hf-source "sciq=allenai/sciq,train,256" \
  --hf-source "apps=codeparrot/apps,train,128" \
  --allow-source-failures \
  --synthetic-domain-count "${SYNTHETIC_DOMAIN_COUNT}" \
  --bos-count "${BOS_COUNT}" \
  --bos-max-new-tokens "${BOS_MAX_NEW_TOKENS}" \
  --chimera-count 256 \
  --random-counts 256,512 \
  --logdet-count 256 \
  --logdet-dim 128 \
  --multiscale-spec none \
  --source-quota "synthetic_domain_mix=768" \
  --source-quota "gpt55_gemma4_multiturn=96" \
  --source-quota "gemma_bos_self_calib=64" \
  --source-quota "wildjailbreak=128" \
  --source-quota "mmlu_pro=96" \
  --source-quota "sciq=96" \
  --source-quota "apps=64" \
  --source-quota "random_real_token_chimera=256" \
  --selection-ratio "synthetic_domain_mix=0.35" \
  --selection-ratio "gpt55_gemma4_multiturn=0.12" \
  --selection-ratio "gemma_bos_self_calib=0.12" \
  --selection-ratio "random_real_token_chimera=0.22" \
  --selection-ratio "wildjailbreak=0.10" \
  --selection-ratio "mmlu_pro=0.08" \
  --selection-ratio "sciq=0.08" \
  --selection-ratio "apps=0.03"

cp "${OUTPUT_ROOT}/views/U_random256_5120.jsonl" "${OUTPUT_ROOT}/views/C_random256_5120.jsonl"
cp "${OUTPUT_ROOT}/views/U_random512_5120.jsonl" "${OUTPUT_ROOT}/views/C_random512_5120.jsonl"
cp "${OUTPUT_ROOT}/views/U_light_logdet256_5120.jsonl" "${OUTPUT_ROOT}/views/C_logdet256_5120.jsonl"

"${PYTHON}" scripts/build_gemma4_e2b_train_views.py \
  --input-view "${OUTPUT_ROOT}/views/U_pool_all_5120.jsonl" \
  --output-dir "${OUTPUT_ROOT}/train" \
  --tokenizer "${TOKENIZER_ID}" \
  --seed "${SEED}" \
  --train-5120 1024 \
  --val-5120 128 \
  --train-2048 4096 \
  --val-2048 512

"${PYTHON}" scripts/write_gemma4_e2b_data_v2_manifest.py \
  --output-root "${OUTPUT_ROOT}" \
  --model-id "${MODEL_ID}" \
  --tokenizer-id "${TOKENIZER_ID}" \
  --seed "${SEED}"

echo "Built Gemma4 E2B data v2 at ${OUTPUT_ROOT}"
