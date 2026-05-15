#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
LOGS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${WORKSPACE_ROOT}/logs}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

GGUF_REPO="${GGUF_REPO:-unsloth/gemma-4-E4B-it-GGUF}"
GGUF_FILE="${GGUF_FILE:-gemma-4-E4B-it-UD-Q4_K_XL.gguf}"
GGUF_REVISION="${GGUF_REVISION:-}"
HF_ID="${HF_ID:-google/gemma-4-E4B-it}"
RUN_NAME="${RUN_NAME:-gemma4_e4b_it_gguf_hf_lm_eval}"
LOAD_KEY="${LOAD_KEY:-gemma4_gguf_hf}"
GGUF_CACHE_ROOT="${GGUF_CACHE_ROOT:-${MISC_ROOT}/gemma4_gguf}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${MISC_ROOT}/gemma4_gguf_hf}"
OUTPUT_DIR="${OUTPUT_DIR:-${LOGS_ROOT}/${RUN_NAME}}"
HF_CLI="${HF_CLI:-${WORKSPACE_VENV}/bin/hf}"
CONVERT_DTYPE="${CONVERT_DTYPE:-bfloat16}"
LM_EVAL_TASKS="${LM_EVAL_TASKS:-hellaswag}"
LM_EVAL_NUM_FEWSHOT="${LM_EVAL_NUM_FEWSHOT:-0}"
# Default to a bounded smoke run, but allow callers to set LM_EVAL_LIMIT=""
# for a full benchmark.
LM_EVAL_LIMIT="${LM_EVAL_LIMIT-32}"
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-auto}"
LM_EVAL_MAX_BATCH_SIZE="${LM_EVAL_MAX_BATCH_SIZE:-16}"

if [ -z "${GGUF_REVISION}" ]; then
  echo "GGUF_REVISION must be set to an exact Hugging Face revision or commit."
  exit 1
fi
if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi
if [ ! -x "${HF_CLI}" ]; then
  HF_CLI="$(command -v hf || command -v huggingface-cli || true)"
fi
if [ -z "${HF_CLI}" ] || [ ! -x "${HF_CLI}" ]; then
  echo "Missing Hugging Face CLI. Expected ${WORKSPACE_VENV}/bin/hf or hf in PATH."
  exit 1
fi

MODEL_DIR="${GGUF_CACHE_ROOT}/${GGUF_REPO//\//__}/${GGUF_REVISION}"
MODEL_PATH="${MODEL_DIR}/${GGUF_FILE}"
CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${GGUF_REPO//\//__}/${GGUF_REVISION}"
CHECKPOINT_PATH="${CHECKPOINT_DIR}/${GGUF_FILE%.gguf}.${CONVERT_DTYPE}.pt"
CONFIG_PATH="${OUTPUT_DIR}/config.generated.yaml"

mkdir -p "${MODEL_DIR}" "${CHECKPOINT_DIR}" "${OUTPUT_DIR}"

if [ ! -f "${MODEL_PATH}" ]; then
  "${HF_CLI}" download \
    "${GGUF_REPO}" \
    "${GGUF_FILE}" \
    --revision "${GGUF_REVISION}" \
    --local-dir "${MODEL_DIR}"
fi

if [ ! -f "${CHECKPOINT_PATH}" ]; then
  "${WORKSPACE_VENV}/bin/python" scripts/convert_gemma4_gguf_to_hf_checkpoint.py \
    --gguf "${MODEL_PATH}" \
    --output "${CHECKPOINT_PATH}" \
    --hf-id "${HF_ID}" \
    --dtype "${CONVERT_DTYPE}" \
    --source-repo "${GGUF_REPO}" \
    --source-revision "${GGUF_REVISION}"
fi

{
  echo "run:"
  echo "  name: ${RUN_NAME}"
  echo "  seed: 42"
  echo
  echo "pipeline:"
  echo "  - step: load"
  echo "    name: load_model"
  echo "    use: ${LOAD_KEY}"
  echo "  - step: eval"
  echo "    name: eval_lm"
  echo "    use: lm_eval"
  echo
  echo "load:"
  echo "  ${LOAD_KEY}:"
  echo "    kind: hf_causal_lm"
  echo "    hf_id: ${HF_ID}"
  echo "    dtype: bfloat16"
  echo "    device: cuda"
  echo "    processor: auto"
  echo "    checkpoint:"
  echo "      path: ${CHECKPOINT_PATH}"
  echo "      key: state_dict"
  echo "      strict: false"
  echo
  echo "eval:"
  echo "  lm_eval:"
  echo "    method: lm_eval"
  echo "    tasks:"
  IFS=',' read -r -a task_array <<< "${LM_EVAL_TASKS}"
  for task in "${task_array[@]}"; do
    task="${task#"${task%%[![:space:]]*}"}"
    task="${task%"${task##*[![:space:]]}"}"
    if [ -n "${task}" ]; then
      echo "      - ${task}"
    fi
  done
  echo "    num_fewshot: ${LM_EVAL_NUM_FEWSHOT}"
  if [ -n "${LM_EVAL_LIMIT}" ]; then
    echo "    limit: ${LM_EVAL_LIMIT}"
  fi
  echo "    batch_size: ${LM_EVAL_BATCH_SIZE}"
  echo "    max_batch_size: ${LM_EVAL_MAX_BATCH_SIZE}"
  echo "    add_bos_token: true"
  echo "    apply_chat_template: true"
  echo "    fewshot_as_multiturn: false"
  echo "    enable_thinking: false"
} > "${CONFIG_PATH}"

bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
