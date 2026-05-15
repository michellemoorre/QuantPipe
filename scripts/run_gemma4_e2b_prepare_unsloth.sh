#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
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

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

HF_CLI="${HF_CLI:-${WORKSPACE_VENV}/bin/hf}"
if [ ! -x "${HF_CLI}" ]; then
  HF_CLI="$(command -v hf || command -v huggingface-cli || true)"
fi
if [ -z "${HF_CLI}" ] || [ ! -x "${HF_CLI}" ]; then
  echo "Missing Hugging Face CLI. Expected ${WORKSPACE_VENV}/bin/hf or hf in PATH."
  exit 1
fi

HF_ID="${HF_ID:-google/gemma-4-E2B-it}"
GGUF_REPO="${GGUF_REPO:-unsloth/gemma-4-E2B-it-GGUF}"
GGUF_REVISION="${GGUF_REVISION:-90f9618340396838ee7ff5b0ba2da27da62953d3}"
GGUF_FILES="${GGUF_FILES:-gemma-4-E2B-it-UD-Q4_K_XL.gguf,gemma-4-E2B-it-Q4_K_M.gguf}"
CONVERT_DTYPE="${CONVERT_DTYPE:-bfloat16}"
GGUF_CACHE_ROOT="${GGUF_CACHE_ROOT:-${MISC_ROOT}/gemma4_gguf}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${MISC_ROOT}/gemma4_gguf_hf}"
SCHEDULE_POLICY="${SCHEDULE_POLICY:-q5_to_q4_keep_q6}"
SCHEDULE_GROUP_SIZE="${SCHEDULE_GROUP_SIZE:-64}"

MODEL_DIR="${GGUF_CACHE_ROOT}/${GGUF_REPO//\//__}/${GGUF_REVISION}"
CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${GGUF_REPO//\//__}/${GGUF_REVISION}"
SCHEDULE_DIR="${CHECKPOINT_DIR}/schedules"
DOC_JSON="${DOC_JSON:-${SCHEDULE_DIR}/gemma4-e2b-gguf-weight-schedules.json}"

mkdir -p "${MODEL_DIR}" "${CHECKPOINT_DIR}" "${SCHEDULE_DIR}"

IFS=',' read -r -a FILES <<< "${GGUF_FILES}"
for raw_file in "${FILES[@]}"; do
  gguf_file="${raw_file#"${raw_file%%[![:space:]]*}"}"
  gguf_file="${gguf_file%"${gguf_file##*[![:space:]]}"}"
  if [ -z "${gguf_file}" ]; then
    continue
  fi

  model_path="${MODEL_DIR}/${gguf_file}"
  checkpoint_path="${CHECKPOINT_DIR}/${gguf_file%.gguf}.${CONVERT_DTYPE}.pt"
  metadata_path="${CHECKPOINT_DIR}/${gguf_file%.gguf}.${CONVERT_DTYPE}.metadata.json"
  schedule_name="${gguf_file%.gguf}_${SCHEDULE_POLICY}_gs${SCHEDULE_GROUP_SIZE}"
  schedule_path="${SCHEDULE_DIR}/${schedule_name}.schedule.json"

  if [ ! -f "${checkpoint_path}" ] || [ ! -f "${metadata_path}" ]; then
    if [ ! -f "${model_path}" ]; then
      "${HF_CLI}" download \
        "${GGUF_REPO}" \
        "${gguf_file}" \
        --revision "${GGUF_REVISION}" \
        --local-dir "${MODEL_DIR}"
    fi
    "${WORKSPACE_VENV}/bin/python" scripts/convert_gemma4_gguf_to_hf_checkpoint.py \
      --gguf "${model_path}" \
      --output "${checkpoint_path}" \
      --hf-id "${HF_ID}" \
      --dtype "${CONVERT_DTYPE}" \
      --metadata-json "${metadata_path}" \
      --source-repo "${GGUF_REPO}" \
      --source-revision "${GGUF_REVISION}"
  else
    echo "reusing checkpoint: ${checkpoint_path}"
    echo "reusing metadata:   ${metadata_path}"
  fi

  "${WORKSPACE_VENV}/bin/python" scripts/extract_gemma4_gguf_weight_schedule.py \
    --metadata-json "${metadata_path}" \
    --output "${schedule_path}" \
    --doc-json "${DOC_JSON}" \
    --schedule-name "${schedule_name}" \
    --source-repo "${GGUF_REPO}" \
    --source-revision "${GGUF_REVISION}" \
    --source-file "${gguf_file}" \
    --policy "${SCHEDULE_POLICY}" \
    --group-size "${SCHEDULE_GROUP_SIZE}"

  echo "checkpoint: ${checkpoint_path}"
  echo "metadata:   ${metadata_path}"
  echo "schedule:   ${schedule_path}"
done

echo "summary:    ${DOC_JSON}"
