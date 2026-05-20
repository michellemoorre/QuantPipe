#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT_PATH="${1:?usage: $0 <checkpoint_path> <run_name> [tau2 extra args...]}"
RUN_NAME="${2:?usage: $0 <checkpoint_path> <run_name> [tau2 extra args...]}"
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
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
fi
if [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"
export HF_HOME="${HF_HOME:-${MISC_ROOT}/cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"

PYTHON="${WORKSPACE_VENV}/bin/python"
TAU2_REPO="${TAU2_REPO:-${MISC_ROOT}/tau2-bench}"
TAU2_UV_ENV="${TAU2_UV_ENV:-${TAU2_REPO}/.venv}"
TAU2_GIT_URL="${TAU2_GIT_URL:-https://github.com/sierra-research/tau2-bench}"
TAU2_RUNS_DIR="${TAU2_RUNS_DIR:-${TORSIONQUANT_RUNS_ROOT}/tau2_bench}"
SUMMARY_DIR="${SUMMARY_DIR:-${TAU2_RUNS_DIR}/summaries}"
DOMAIN="${DOMAIN:-telecom}"
NUM_TRIALS="${NUM_TRIALS:-1}"
NUM_TASKS="${NUM_TASKS-5}"
TASK_IDS="${TASK_IDS:-}"
TASK_SPLIT_NAME="${TASK_SPLIT_NAME:-base}"
MAX_STEPS="${MAX_STEPS:-200}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
SEED="${SEED:-300}"
PORT="${PORT:-8009}"
HOST="${HOST:-127.0.0.1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${RUN_NAME}}"
AGENT_LLM="${AGENT_LLM:-openai/${SERVED_MODEL_NAME}}"
USER_LLM="${USER_LLM:-gpt-4.1}"
AGENT_API_KEY="${AGENT_API_KEY:-EMPTY}"
AGENT_MAX_TOKENS="${AGENT_MAX_TOKENS:-1024}"
AGENT_TEMPERATURE="${AGENT_TEMPERATURE:-0.0}"
USER_LLM_ARGS="${USER_LLM_ARGS:-}"
VLLM_ARGS="${VLLM_ARGS:---dtype bfloat16 --trust-remote-code --max-model-len 8192 --gpu-memory-utilization 0.90}"
SERVER_BACKEND="${SERVER_BACKEND:-auto}"
HF_MODEL_ID="${HF_MODEL_ID:-google/gemma-4-E2B-it}"
SERVER_DTYPE="${SERVER_DTYPE:-bfloat16}"
SERVER_DEVICE="${SERVER_DEVICE:-cuda}"
SERVER_MAX_MODEL_LEN="${SERVER_MAX_MODEL_LEN:-8192}"
WAIT_FOR_SERVER_SECONDS="${WAIT_FOR_SERVER_SECONDS:-600}"
DRY_RUN="${DRY_RUN:-0}"
REQUIRE_OPENAI_API_KEY="${REQUIRE_OPENAI_API_KEY:-0}"
DEBUG_ENV_STATUS="${DEBUG_ENV_STATUS:-0}"

checkpoint_path_enabled() {
  case "${1:-}" in
    ""|"-"|none|None|NONE|null|Null|NULL|base|Base|BASE|bf16|BF16)
      return 1
      ;;
    *)
      return 0
      ;;
  esac
}

if [ ! -x "${PYTHON}" ]; then
  echo "Missing ${PYTHON}"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

if [ "${DEBUG_ENV_STATUS}" = "1" ]; then
  if [ -f "${WORKSPACE_ENV_PATH}" ]; then
    echo "workspace_env_path: ${WORKSPACE_ENV_PATH}"
    echo "workspace_env_exists: 1"
    echo "workspace_env_size: $(wc -c < "${WORKSPACE_ENV_PATH}")"
  else
    echo "workspace_env_path: ${WORKSPACE_ENV_PATH}"
    echo "workspace_env_exists: 0"
  fi
  echo "openai_api_key_present: $([ -n "${OPENAI_API_KEY:-}" ] && echo 1 || echo 0)"
  if [ -n "${OPENAI_API_KEY:-}" ]; then
    echo "openai_api_key_len: ${#OPENAI_API_KEY}"
  else
    echo "openai_api_key_len: 0"
  fi
fi

if [ "${REQUIRE_OPENAI_API_KEY}" = "1" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "OPENAI_API_KEY is required but is not present in the runtime environment."
  exit 1
fi

mkdir -p "${TAU2_RUNS_DIR}" "${SUMMARY_DIR}" "${MISC_ROOT}"

if [ ! -d "${TAU2_REPO}/.git" ]; then
  echo "Cloning tau2-bench into ${TAU2_REPO}"
  git clone "${TAU2_GIT_URL}" "${TAU2_REPO}"
fi

cd "${TAU2_REPO}"
if [ "${TAU2_SYNC:-1}" = "1" ]; then
  env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="${TAU2_UV_ENV}" uv sync
fi
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-${TAU2_REPO}/data}"

NUM_TASKS_LABEL="${NUM_TASKS:-all}"
if checkpoint_path_enabled "${CHECKPOINT_PATH}"; then
  CHECKPOINT_LABEL="${CHECKPOINT_PATH}"
else
  CHECKPOINT_LABEL="base HF model (${HF_MODEL_ID})"
fi
SAVE_TO="${SAVE_TO:-${RUN_NAME}_${DOMAIN}_n${NUM_TASKS_LABEL}_t${NUM_TRIALS}_seed${SEED}}"
RESULT_DIR="${TAU2_REPO}/data/simulations/${SAVE_TO}"
AGENT_API_BASE="${AGENT_API_BASE:-http://${HOST}:${PORT}/v1}"
AGENT_LLM_ARGS="$("${PYTHON}" - "${AGENT_API_BASE}" "${AGENT_API_KEY}" "${AGENT_TEMPERATURE}" "${AGENT_MAX_TOKENS}" <<'PY'
import json
import sys

api_base, api_key, temperature, max_tokens = sys.argv[1:5]
print(
    json.dumps(
        {
            "api_base": api_base,
            "api_key": api_key,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
    )
)
PY
)"

TAU2_CMD=(
  env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="${TAU2_UV_ENV}" uv run tau2 run
  --domain "${DOMAIN}"
  --agent-llm "${AGENT_LLM}"
  --agent-llm-args "${AGENT_LLM_ARGS}"
  --user-llm "${USER_LLM}"
  --num-trials "${NUM_TRIALS}"
  --task-split-name "${TASK_SPLIT_NAME}"
  --max-steps "${MAX_STEPS}"
  --max-concurrency "${MAX_CONCURRENCY}"
  --seed "${SEED}"
  --save-to "${SAVE_TO}"
  --auto-resume
)

if [ -n "${NUM_TASKS}" ]; then
  TAU2_CMD+=(--num-tasks "${NUM_TASKS}")
fi
if [ -n "${TASK_IDS}" ]; then
  TAU2_CMD+=(--task-ids "${TASK_IDS}")
fi
if [ -n "${USER_LLM_ARGS}" ]; then
  TAU2_CMD+=(--user-llm-args "${USER_LLM_ARGS}")
fi
if [ "${VERBOSE_LOGS:-0}" = "1" ]; then
  TAU2_CMD+=(--verbose-logs)
fi
if [ "${XML_PROMPT:-}" = "1" ]; then
  TAU2_CMD+=(--xml-prompt)
elif [ "${XML_PROMPT:-}" = "0" ]; then
  TAU2_CMD+=(--no-xml-prompt)
fi
TAU2_CMD+=("$@")

echo "tau2 repo: ${TAU2_REPO}"
echo "checkpoint: ${CHECKPOINT_LABEL}"
echo "run_name: ${RUN_NAME}"
echo "domain: ${DOMAIN}"
echo "save_to: ${SAVE_TO}"
echo "agent_llm: ${AGENT_LLM}"
echo "user_llm: ${USER_LLM}"
echo "agent_api_base: ${AGENT_API_BASE}"
echo "server_backend: ${SERVER_BACKEND}"
echo "tau2 command:"
printf '  %q' "${TAU2_CMD[@]}"
echo

if [ "${DRY_RUN}" = "1" ]; then
  echo "DRY_RUN=1; not starting model server or tau2."
  exit 0
fi

if [ "${SERVER_BACKEND}" = "auto" ]; then
  if ! checkpoint_path_enabled "${CHECKPOINT_PATH}"; then
    SERVER_BACKEND="transformers"
  elif [ -f "${CHECKPOINT_PATH}" ]; then
    SERVER_BACKEND="transformers"
  else
    SERVER_BACKEND="vllm"
  fi
  echo "resolved server_backend: ${SERVER_BACKEND}"
fi

if [ "${SKIP_VLLM:-0}" != "1" ] && [ "${SERVER_BACKEND}" = "vllm" ]; then
  if ! "${PYTHON}" -c "import vllm" >/dev/null 2>&1; then
    if [ "${INSTALL_VLLM:-0}" = "1" ]; then
      uv pip install --python "${PYTHON}" vllm
    else
      echo "vLLM is not installed in ${WORKSPACE_VENV}."
      echo "Re-run with INSTALL_VLLM=1, or provide your own OpenAI-compatible endpoint and set SKIP_VLLM=1."
      exit 1
    fi
  fi
fi

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ "${SKIP_VLLM:-0}" != "1" ]; then
  if [ "${SERVER_BACKEND}" = "transformers" ]; then
    echo "Starting transformers checkpoint OpenAI server..."
    SERVER_CMD=(
      "${PYTHON}" "${REPO_ROOT}/scripts/serve_hf_checkpoint_openai.py"
      --model-id "${HF_MODEL_ID}" \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host "${HOST}" \
      --port "${PORT}" \
      --dtype "${SERVER_DTYPE}" \
      --device "${SERVER_DEVICE}" \
      --max-model-len "${SERVER_MAX_MODEL_LEN}"
    )
    if checkpoint_path_enabled "${CHECKPOINT_PATH}"; then
      SERVER_CMD+=(--checkpoint-path "${CHECKPOINT_PATH}")
    fi
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${SERVER_CMD[@]}" &
    SERVER_PID="$!"
  elif [ "${SERVER_BACKEND}" = "vllm" ]; then
    echo "Starting vLLM OpenAI server..."
    # shellcheck disable=SC2086
    "${PYTHON}" -m vllm.entrypoints.openai.api_server \
      --model "${CHECKPOINT_PATH}" \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host "${HOST}" \
      --port "${PORT}" \
      ${VLLM_ARGS} &
    SERVER_PID="$!"
  else
    echo "Unsupported SERVER_BACKEND=${SERVER_BACKEND}; expected auto, transformers, or vllm."
    exit 1
  fi

  deadline=$((SECONDS + WAIT_FOR_SERVER_SECONDS))
  until curl -fsS "${AGENT_API_BASE}/models" >/dev/null 2>&1; do
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      echo "Timed out waiting for model server at ${AGENT_API_BASE}"
      exit 1
    fi
    sleep 5
  done
fi

"${TAU2_CMD[@]}"

"${PYTHON}" "${REPO_ROOT}/scripts/summarize_tau2_results.py" \
  --result-path "${RESULT_DIR}" \
  --output-dir "${SUMMARY_DIR}" \
  --run-name "${RUN_NAME}_${DOMAIN}" \
  --domain "${DOMAIN}"
