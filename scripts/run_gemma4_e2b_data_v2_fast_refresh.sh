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
  printf '[%s] [e2b-data-v2-fast-refresh] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2
}

MODEL_ID="${MODEL_ID:-google/gemma-4-E2B-it}"
TOKENIZER_ID="${TOKENIZER_ID:-${MODEL_ID}}"
SEED="${SEED:-43}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2_r3}"
SOURCE_ROOT="${SOURCE_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2}"
SYNTHETIC_DOMAIN_COUNT="${SYNTHETIC_DOMAIN_COUNT:-4096}"
CHIMERA_COUNT="${CHIMERA_COUNT:-512}"

BOS_VIEW_FILE="${BOS_VIEW_FILE:-${SOURCE_ROOT}/sources/bos_self_calib/B0_gemma_bos_self_calib_5120.jsonl}"
BOS_SOURCE_DIR="${BOS_SOURCE_DIR:-${SOURCE_ROOT}/sources/bos_self_calib}"
GPT55_VIEW_FILE="${GPT55_VIEW_FILE:-${SOURCE_ROOT}/sources/gpt55_multiturn/views/M0_gpt55_gemma4_multiturn_trace_only_5120.jsonl}"
GPT55_SOURCE_DIR="${GPT55_SOURCE_DIR:-${SOURCE_ROOT}/sources/gpt55_multiturn}"

mkdir -p "${OUTPUT_ROOT}/dist_proxy" "${OUTPUT_ROOT}/views" "${OUTPUT_ROOT}/train" "${OUTPUT_ROOT}/sources"

log "start output_root=${OUTPUT_ROOT} source_root=${SOURCE_ROOT} model=${MODEL_ID}"
log "stage=source_reuse start"
if [ -d "${BOS_SOURCE_DIR}" ]; then
  mkdir -p "${OUTPUT_ROOT}/sources/bos_self_calib"
  cp -a "${BOS_SOURCE_DIR}/." "${OUTPUT_ROOT}/sources/bos_self_calib/"
else
  log "source_reuse warning missing BOS_SOURCE_DIR=${BOS_SOURCE_DIR}"
fi
if [ -d "${GPT55_SOURCE_DIR}" ]; then
  mkdir -p "${OUTPUT_ROOT}/sources/gpt55_multiturn"
  cp -a "${GPT55_SOURCE_DIR}/." "${OUTPUT_ROOT}/sources/gpt55_multiturn/"
else
  log "source_reuse warning missing GPT55_SOURCE_DIR=${GPT55_SOURCE_DIR}"
fi
log "stage=source_reuse done"

log "stage=dist_proxy start"
"${PYTHON}" scripts/build_gemma4_e2b_dist_proxy_prompts.py \
  --output-dir "${OUTPUT_ROOT}/dist_proxy" \
  --model-id "${MODEL_ID}" \
  --tokenizer-id "${TOKENIZER_ID}" \
  --seed "${SEED}"
log "stage=dist_proxy done path=${OUTPUT_ROOT}/dist_proxy"

SOURCE_VIEW_ARGS=()
if [ -f "${GPT55_VIEW_FILE}" ]; then
  SOURCE_VIEW_ARGS+=(--source-view "gpt55_gemma4_multiturn=${GPT55_VIEW_FILE}")
else
  log "calibration warning missing GPT55_VIEW_FILE=${GPT55_VIEW_FILE}"
fi
if [ -f "${BOS_VIEW_FILE}" ]; then
  SOURCE_VIEW_ARGS+=(--source-view "gemma_bos_self_calib=${BOS_VIEW_FILE}")
else
  log "calibration warning missing BOS_VIEW_FILE=${BOS_VIEW_FILE}"
fi

log "stage=calibration_views start synthetic_domain_count=${SYNTHETIC_DOMAIN_COUNT} chimera_count=${CHIMERA_COUNT}"
"${PYTHON}" scripts/build_gemma4_ultimate_calibration_views.py \
  --output-dir "${OUTPUT_ROOT}/views" \
  --tokenizer "${TOKENIZER_ID}" \
  --model "${MODEL_ID}" \
  --ctx-len 5120 \
  --seed "${SEED}" \
  "${SOURCE_VIEW_ARGS[@]}" \
  --hf-source "mmlu_pro=TIGER-Lab/MMLU-Pro,validation,128" \
  --hf-source "wildjailbreak=allenai/wildjailbreak,train,512" \
  --hf-source "sciq=allenai/sciq,train,512" \
  --hf-source "apps=codeparrot/apps,train,256" \
  --hf-source "ultrachat=HuggingFaceH4/ultrachat_200k,train_sft,512" \
  --hf-source "openhermes=teknium/OpenHermes-2.5,train,512" \
  --allow-source-failures \
  --synthetic-domain-count "${SYNTHETIC_DOMAIN_COUNT}" \
  --bos-count 0 \
  --chimera-count "${CHIMERA_COUNT}" \
  --random-counts 256,512 \
  --logdet-count 256 \
  --logdet-dim 128 \
  --multiscale-spec none \
  --source-quota "synthetic_domain_mix=1024" \
  --source-quota "gpt55_gemma4_multiturn=96" \
  --source-quota "gemma_bos_self_calib=96" \
  --source-quota "ultrachat=512" \
  --source-quota "openhermes=512" \
  --source-quota "wildjailbreak=256" \
  --source-quota "mmlu_pro=96" \
  --source-quota "sciq=256" \
  --source-quota "apps=128" \
  --source-quota "random_real_token_chimera=512" \
  --selection-ratio "synthetic_domain_mix=0.24" \
  --selection-ratio "ultrachat=0.18" \
  --selection-ratio "openhermes=0.14" \
  --selection-ratio "random_real_token_chimera=0.14" \
  --selection-ratio "gpt55_gemma4_multiturn=0.08" \
  --selection-ratio "gemma_bos_self_calib=0.08" \
  --selection-ratio "wildjailbreak=0.07" \
  --selection-ratio "mmlu_pro=0.04" \
  --selection-ratio "sciq=0.04" \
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

echo "Built fast Gemma4 E2B data v2 refresh at ${OUTPUT_ROOT}"
