#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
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

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

RUN_SMOKE=0
RUN_AGGRESSIVE_SMOKE=0
RUN_A=0
RUN_B=0
RUN_A_AGGRESSIVE=0
RUN_B_AGGRESSIVE=0
FORCE=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --smoke) RUN_SMOKE=1 ;;
    --aggressive-smoke) RUN_AGGRESSIVE_SMOKE=1 ;;
    --run-a) RUN_A=1 ;;
    --run-b) RUN_B=1 ;;
    --run-a-aggressive) RUN_A_AGGRESSIVE=1 ;;
    --run-b-aggressive) RUN_B_AGGRESSIVE=1 ;;
    --aggressive) RUN_AGGRESSIVE_SMOKE=1; RUN_A_AGGRESSIVE=1; RUN_B_AGGRESSIVE=1 ;;
    --all) RUN_SMOKE=1; RUN_A=1; RUN_B=1 ;;
    --force) FORCE=1 ;;
    *)
      echo "Unknown argument: $1"
      exit 2
      ;;
  esac
  shift
done

if [ "${RUN_SMOKE}" -eq 0 ] \
  && [ "${RUN_AGGRESSIVE_SMOKE}" -eq 0 ] \
  && [ "${RUN_A}" -eq 0 ] \
  && [ "${RUN_B}" -eq 0 ] \
  && [ "${RUN_A_AGGRESSIVE}" -eq 0 ] \
  && [ "${RUN_B_AGGRESSIVE}" -eq 0 ]; then
  RUN_SMOKE=1
  RUN_A=1
  RUN_B=1
fi

cd "${REPO_ROOT}"
mkdir -p "${TORSIONQUANT_RUNS_ROOT}"
mkdir -p "${HF_HOME:-${MISC_ROOT}/cache/huggingface}"
mkdir -p "${HUGGINGFACE_HUB_CACHE:-${MISC_ROOT}/cache/huggingface/hub}"
mkdir -p "${HF_DATASETS_CACHE:-${MISC_ROOT}/cache/huggingface/datasets}"
mkdir -p "${TRANSFORMERS_CACHE:-${MISC_ROOT}/cache/huggingface/transformers}"
mkdir -p "${UV_CACHE_DIR}"

run_one() {
  local config="$1"
  local force_args=()
  if [ "${FORCE}" -eq 1 ]; then
    force_args=(--force)
  fi
  "${WORKSPACE_VENV}/bin/python" \
    experiments/maskllm_lite_4x8/run_maskllm_lite.py \
    --config "${config}" \
    "${force_args[@]}"
}

if [ "${RUN_SMOKE}" -eq 1 ]; then
  run_one experiments/maskllm_lite_4x8/configs/e2b_smoke.yaml
fi
if [ "${RUN_AGGRESSIVE_SMOKE}" -eq 1 ]; then
  run_one experiments/maskllm_lite_4x8/configs/e2b_aggressive_smoke.yaml
fi
if [ "${RUN_A}" -eq 1 ]; then
  run_one experiments/maskllm_lite_4x8/configs/e2b_downproj.yaml
fi
if [ "${RUN_B}" -eq 1 ]; then
  run_one experiments/maskllm_lite_4x8/configs/e2b_all_mlp.yaml
fi
if [ "${RUN_A_AGGRESSIVE}" -eq 1 ]; then
  run_one experiments/maskllm_lite_4x8/configs/e2b_downproj_aggressive.yaml
fi
if [ "${RUN_B_AGGRESSIVE}" -eq 1 ]; then
  run_one experiments/maskllm_lite_4x8/configs/e2b_all_mlp_aggressive.yaml
fi
