#!/usr/bin/env bash
set -euo pipefail

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f /workspace/misc/.local/.env ]; then
  set -a
  # shellcheck disable=SC1091
  source /workspace/misc/.local/.env
  set +a
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
export WORKSPACE_VENV="${WORKSPACE_VENV:-/workspace/misc/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/misc/cache/uv}"
export HF_HOME="${HF_HOME:-/workspace/misc/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/workspace/misc/cache/huggingface/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/workspace/misc/cache/huggingface/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/workspace/misc/cache/huggingface/transformers}"

"${WORKSPACE_VENV}/bin/python" .agents/probes/native_vs_qlip_rtn_probe.py
