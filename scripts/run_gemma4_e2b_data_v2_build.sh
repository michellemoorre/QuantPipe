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
log() {
  printf '[%s] [e2b-data-v2] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2
}

OUTPUT_ROOT="${OUTPUT_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2}"
MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
TOKENIZER_ID="${TOKENIZER_ID:-${MODEL_ID}}"
SEED="${SEED:-42}"
REBUILD_GPT55="${REBUILD_GPT55:-true}"
REBUILD_BOS="${REBUILD_BOS:-true}"
BOS_ROOT="${BOS_ROOT:-${OUTPUT_ROOT}/sources/bos_self_calib}"
BOS_VIEW_FILE="${BOS_VIEW_FILE:-${BOS_ROOT}/B0_gemma_bos_self_calib_5120.jsonl}"
BOS_TARGET_WINDOWS="${BOS_TARGET_WINDOWS:-64}"
BOS_MIN_WINDOWS="${BOS_MIN_WINDOWS:-48}"
BOS_GENERATION_COUNT="${BOS_GENERATION_COUNT:-112}"
BOS_MIN_NEW_TOKENS="${BOS_MIN_NEW_TOKENS:-3072}"
BOS_MAX_NEW_TOKENS="${BOS_MAX_NEW_TOKENS:-4096}"
GPT55_ROOT="${GPT55_ROOT:-${OUTPUT_ROOT}/sources/gpt55_multiturn}"
GPT55_VIEW_FILE="${GPT55_VIEW_FILE:-${GPT55_ROOT}/views/M0_gpt55_gemma4_multiturn_trace_only_5120.jsonl}"
GPT55_N_CANDIDATES="${GPT55_N_CANDIDATES:-96}"
GPT55_CANDIDATES_PER_BUCKET="${GPT55_CANDIDATES_PER_BUCKET:-8}"
GPT55_SELECT_PER_BUCKET="${GPT55_SELECT_PER_BUCKET:-6}"
SYNTHETIC_DOMAIN_COUNT="${SYNTHETIC_DOMAIN_COUNT:-4096}"

mkdir -p "${OUTPUT_ROOT}/dist_proxy"
mkdir -p "${OUTPUT_ROOT}/views"
mkdir -p "${OUTPUT_ROOT}/train"
mkdir -p "${OUTPUT_ROOT}/sources"

log "start output_root=${OUTPUT_ROOT} model=${MODEL_ID} tokenizer=${TOKENIZER_ID}"
log "stage=dist_proxy start"
"${PYTHON}" scripts/build_gemma4_e2b_dist_proxy_prompts.py \
  --output-dir "${OUTPUT_ROOT}/dist_proxy" \
  --model-id "${MODEL_ID}" \
  --tokenizer-id "${TOKENIZER_ID}" \
  --seed "${SEED}"
log "stage=dist_proxy done path=${OUTPUT_ROOT}/dist_proxy"

if [ "${REBUILD_BOS}" = "true" ]; then
  log "stage=bos start root=${BOS_ROOT} target_windows=${BOS_TARGET_WINDOWS} min_windows=${BOS_MIN_WINDOWS} generation_count=${BOS_GENERATION_COUNT} min_new_tokens=${BOS_MIN_NEW_TOKENS} max_new_tokens=${BOS_MAX_NEW_TOKENS}"
  "${PYTHON}" scripts/build_gemma4_bos_self_calibration_views.py \
    --output-dir "${BOS_ROOT}" \
    --model "${MODEL_ID}" \
    --tokenizer "${TOKENIZER_ID}" \
    --ctx-len 5120 \
    --target-windows "${BOS_TARGET_WINDOWS}" \
    --min-windows "${BOS_MIN_WINDOWS}" \
    --generation-count "${BOS_GENERATION_COUNT}" \
    --min-new-tokens "${BOS_MIN_NEW_TOKENS}" \
    --max-new-tokens "${BOS_MAX_NEW_TOKENS}" \
    --seed "${SEED}"
  log "stage=bos done view=${BOS_VIEW_FILE}"
else
  log "stage=bos skip view=${BOS_VIEW_FILE}"
fi

if [ "${REBUILD_GPT55}" = "true" ]; then
  log "stage=gpt55 start root=${GPT55_ROOT} n_candidates=${GPT55_N_CANDIDATES} candidates_per_bucket=${GPT55_CANDIDATES_PER_BUCKET} select_per_bucket=${GPT55_SELECT_PER_BUCKET}"
  EXP_DIR="${GPT55_ROOT}" \
  GEMMA_MODEL="${MODEL_ID}" \
  TOKENIZER="${TOKENIZER_ID}" \
  BASE_VIEW_FILE="${BOS_VIEW_FILE}" \
  N_CANDIDATES="${GPT55_N_CANDIDATES}" \
  CANDIDATES_PER_BUCKET="${GPT55_CANDIDATES_PER_BUCKET}" \
  SELECT_PER_BUCKET="${GPT55_SELECT_PER_BUCKET}" \
  MULTISCALE_SPEC=none \
  bash scripts/run_gpt55_multiturn_rich_v2.sh
  log "stage=gpt55 done view=${GPT55_VIEW_FILE}"
else
  log "stage=gpt55 skip view=${GPT55_VIEW_FILE}"
fi

log "stage=calibration_views start"
"${PYTHON}" scripts/build_gemma4_ultimate_calibration_views.py \
  --output-dir "${OUTPUT_ROOT}/views" \
  --tokenizer "${TOKENIZER_ID}" \
  --model "${MODEL_ID}" \
  --ctx-len 5120 \
  --seed "${SEED}" \
  --source-view "gpt55_gemma4_multiturn=${GPT55_VIEW_FILE}" \
  --source-view "gemma_bos_self_calib=${BOS_VIEW_FILE}" \
  --hf-source "mmlu_pro=TIGER-Lab/MMLU-Pro,validation,128" \
  --hf-source "wildjailbreak=allenai/wildjailbreak,train,256" \
  --hf-source "sciq=allenai/sciq,train,256" \
  --hf-source "apps=codeparrot/apps,train,128" \
  --allow-source-failures \
  --require-source gpt55_gemma4_multiturn \
  --require-source gemma_bos_self_calib \
  --synthetic-domain-count "${SYNTHETIC_DOMAIN_COUNT}" \
  --bos-count 0 \
  --chimera-count 256 \
  --random-counts 256,512 \
  --logdet-count 256 \
  --logdet-dim 128 \
  --multiscale-spec none \
  --source-quota "synthetic_domain_mix=768" \
  --source-quota "gpt55_gemma4_multiturn=96" \
  --source-quota "gemma_bos_self_calib=96" \
  --source-quota "wildjailbreak=128" \
  --source-quota "mmlu_pro=96" \
  --source-quota "sciq=96" \
  --source-quota "apps=64" \
  --source-quota "random_real_token_chimera=256" \
  --selection-ratio "synthetic_domain_mix=0.30" \
  --selection-ratio "gpt55_gemma4_multiturn=0.16" \
  --selection-ratio "gemma_bos_self_calib=0.16" \
  --selection-ratio "random_real_token_chimera=0.22" \
  --selection-ratio "wildjailbreak=0.10" \
  --selection-ratio "mmlu_pro=0.08" \
  --selection-ratio "sciq=0.08" \
  --selection-ratio "apps=0.03"
log "stage=calibration_views done report=${OUTPUT_ROOT}/views/calibration_view_report.md"

cp "${OUTPUT_ROOT}/views/U_random256_5120.jsonl" "${OUTPUT_ROOT}/views/C_random256_5120.jsonl"
cp "${OUTPUT_ROOT}/views/U_random512_5120.jsonl" "${OUTPUT_ROOT}/views/C_random512_5120.jsonl"
cp "${OUTPUT_ROOT}/views/U_light_logdet256_5120.jsonl" "${OUTPUT_ROOT}/views/C_logdet256_5120.jsonl"
log "stage=calibration_aliases done"

log "stage=train_views start"
"${PYTHON}" scripts/build_gemma4_e2b_train_views.py \
  --input-view "${OUTPUT_ROOT}/views/U_pool_all_5120.jsonl" \
  --output-dir "${OUTPUT_ROOT}/train" \
  --tokenizer "${TOKENIZER_ID}" \
  --seed "${SEED}" \
  --train-5120 1024 \
  --val-5120 128 \
  --train-2048 4096 \
  --val-2048 512
log "stage=train_views done manifest=${OUTPUT_ROOT}/train/train_view_manifest.json"

log "stage=manifest start"
"${PYTHON}" scripts/write_gemma4_e2b_data_v2_manifest.py \
  --output-root "${OUTPUT_ROOT}" \
  --model-id "${MODEL_ID}" \
  --tokenizer-id "${TOKENIZER_ID}" \
  --seed "${SEED}"
log "stage=manifest done path=${OUTPUT_ROOT}/manifest.json"

echo "Built Gemma4 E2B data v2 at ${OUTPUT_ROOT}"
