#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/run_thestage_pipeline.sh <config_path> [extra run_pipeline args...]"
  exit 1
fi

CONFIG_PATH="$1"
shift

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/torsionquant-logs}"
export WORKSPACE_VENV="${WORKSPACE_VENV:-/workspace/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/cache/uv}"

bash scripts/setup_thestage_container.sh

if [ -f /root/.env ]; then
  set -a
  # shellcheck disable=SC1091
  source /root/.env
  set +a
fi

mkdir -p "${TORSIONQUANT_RUNS_ROOT}"
mkdir -p "${HF_HOME:-/workspace/cache/huggingface}"
mkdir -p "${HUGGINGFACE_HUB_CACHE:-/workspace/cache/huggingface/hub}"
mkdir -p "${HF_DATASETS_CACHE:-/workspace/cache/huggingface/datasets}"
mkdir -p "${TRANSFORMERS_CACHE:-/workspace/cache/huggingface/transformers}"
mkdir -p "${UV_CACHE_DIR}"

"${WORKSPACE_VENV}/bin/python" scripts/run_pipeline.py --config "${CONFIG_PATH}" "$@"
