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
RUN_NAME="${RUN_NAME:-gemma4_e4b_it_gguf_eval}"
LLAMA_CPP_ROOT="${LLAMA_CPP_ROOT:-${MISC_ROOT}/llama.cpp}"
LLAMA_CPP_BUILD_DIR="${LLAMA_CPP_BUILD_DIR:-${LLAMA_CPP_ROOT}/build-cuda}"
LLAMA_PERPLEXITY="${LLAMA_PERPLEXITY:-${LLAMA_CPP_BUILD_DIR}/bin/llama-perplexity}"
LLAMA_CLI="${LLAMA_CLI:-${LLAMA_CPP_BUILD_DIR}/bin/llama-cli}"
HF_CLI="${HF_CLI:-${WORKSPACE_VENV}/bin/hf}"
GGUF_CACHE_ROOT="${GGUF_CACHE_ROOT:-${MISC_ROOT}/gemma4_gguf}"
OUTPUT_DIR="${OUTPUT_DIR:-${LOGS_ROOT}/${RUN_NAME}}"
WIKITEXT_FILE="${WIKITEXT_FILE:-}"
PROMPT="${PROMPT:-What is the capital of France?}"
CHAT_TEMPLATE_KWARGS="${CHAT_TEMPLATE_KWARGS:-{\"enable_thinking\":false}}"
LLAMA_GPU_LAYERS="${LLAMA_GPU_LAYERS:-999}"
LLAMA_CTX_SIZE="${LLAMA_CTX_SIZE:-4096}"
LLAMA_N_PREDICT="${LLAMA_N_PREDICT:-256}"
LLAMA_TEMP="${LLAMA_TEMP:-1.0}"
LLAMA_TOP_P="${LLAMA_TOP_P:-0.95}"
LLAMA_TOP_K="${LLAMA_TOP_K:-64}"
LLAMA_PPL_CTX_SIZE="${LLAMA_PPL_CTX_SIZE:-2048}"
LLAMA_PPL_CHUNKS="${LLAMA_PPL_CHUNKS:-}"
LLAMA_PPL_STRIDE="${LLAMA_PPL_STRIDE:-}"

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
mkdir -p "${MODEL_DIR}" "${OUTPUT_DIR}"

if [ ! -f "${MODEL_PATH}" ]; then
  "${HF_CLI}" download \
    "${GGUF_REPO}" \
    "${GGUF_FILE}" \
    --revision "${GGUF_REVISION}" \
    --local-dir "${MODEL_DIR}"
fi

cat > "${OUTPUT_DIR}/meta.json" <<EOF
{
  "gguf_repo": "${GGUF_REPO}",
  "gguf_file": "${GGUF_FILE}",
  "gguf_revision": "${GGUF_REVISION}",
  "model_path": "${MODEL_PATH}",
  "llama_cpp_root": "${LLAMA_CPP_ROOT}",
  "llama_cpp_build_dir": "${LLAMA_CPP_BUILD_DIR}",
  "llama_gpu_layers": ${LLAMA_GPU_LAYERS},
  "llama_ctx_size": ${LLAMA_CTX_SIZE},
  "llama_ppl_ctx_size": ${LLAMA_PPL_CTX_SIZE},
  "llama_ppl_chunks": "${LLAMA_PPL_CHUNKS}",
  "llama_ppl_stride": "${LLAMA_PPL_STRIDE}",
  "chat_template_kwargs": ${CHAT_TEMPLATE_KWARGS}
}
EOF

if [ -n "${WIKITEXT_FILE}" ]; then
  if [ ! -x "${LLAMA_PERPLEXITY}" ]; then
    echo "Missing executable ${LLAMA_PERPLEXITY}"
    exit 1
  fi
  ppl_args=(
    --model "${MODEL_PATH}"
    --gpu-layers "${LLAMA_GPU_LAYERS}"
    --ctx-size "${LLAMA_PPL_CTX_SIZE}"
    --file "${WIKITEXT_FILE}"
  )
  if [ -n "${LLAMA_PPL_CHUNKS}" ]; then
    ppl_args+=(--chunks "${LLAMA_PPL_CHUNKS}")
  fi
  if [ -n "${LLAMA_PPL_STRIDE}" ]; then
    ppl_args+=(--ppl-stride "${LLAMA_PPL_STRIDE}")
  fi
  "${LLAMA_PERPLEXITY}" \
    "${ppl_args[@]}" \
    2>&1 | tee "${OUTPUT_DIR}/perplexity.log"
else
  echo "WIKITEXT_FILE is unset; skipping llama-perplexity." | tee "${OUTPUT_DIR}/perplexity.log"
fi

if [ ! -x "${LLAMA_CLI}" ]; then
  echo "Missing executable ${LLAMA_CLI}"
  exit 1
fi

"${LLAMA_CLI}" \
  --model "${MODEL_PATH}" \
  --gpu-layers "${LLAMA_GPU_LAYERS}" \
  --ctx-size "${LLAMA_CTX_SIZE}" \
  --conversation \
  --single-turn \
  --temp "${LLAMA_TEMP}" \
  --top-p "${LLAMA_TOP_P}" \
  --top-k "${LLAMA_TOP_K}" \
  --chat-template-kwargs "${CHAT_TEMPLATE_KWARGS}" \
  --prompt "${PROMPT}" \
  --n-predict "${LLAMA_N_PREDICT}" \
  --no-display-prompt \
  2>&1 | tee "${OUTPUT_DIR}/prompt_smoke.log"
