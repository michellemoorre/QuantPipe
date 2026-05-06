#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/run_gemma4_dist_proxy.sh <config_path> [extra run_pipeline args...]"
  exit 1
fi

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

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

cd "${REPO_ROOT}"

if [ ! -f "${PROMPT_DIR}/ultrafast.jsonl" ] \
  || [ ! -f "${PROMPT_DIR}/fast.jsonl" ] \
  || [ ! -f "${PROMPT_DIR}/standard.jsonl" ]; then
  mkdir -p "${PROMPT_DIR}"
  build_args=(
    scripts/build_gemma4_dist_proxy_prompts.py
    --output-dir "${PROMPT_DIR}"
    --model-id "${GEMMA4_DIST_PROXY_MODEL_ID:-google/gemma-4-E4B-it}"
  )
  if [ -n "${GEMMA4_DIST_PROXY_REVISION:-}" ]; then
    build_args+=(--revision "${GEMMA4_DIST_PROXY_REVISION}")
  fi
  "${WORKSPACE_VENV}/bin/python" "${build_args[@]}"
fi

bash scripts/run_thestage_pipeline.sh "$@"
