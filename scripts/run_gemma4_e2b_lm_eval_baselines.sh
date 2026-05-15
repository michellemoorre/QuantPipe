#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"

if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi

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

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

cd "${REPO_ROOT}"

WAIT_FOR_GPU_IDLE="${WAIT_FOR_GPU_IDLE:-1}"
GPU_IDLE_POLL_SECONDS="${GPU_IDLE_POLL_SECONDS:-60}"
GPU_IDLE_REQUIRED_POLLS="${GPU_IDLE_REQUIRED_POLLS:-3}"

if [ "${WAIT_FOR_GPU_IDLE}" != "0" ] && command -v nvidia-smi >/dev/null 2>&1; then
  idle_polls=0
  while [ "${idle_polls}" -lt "${GPU_IDLE_REQUIRED_POLLS}" ]; do
    gpu_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | awk 'NF {print}' || true)"
    if [ -z "${gpu_pids}" ]; then
      idle_polls=$((idle_polls + 1))
      echo "GPU idle check ${idle_polls}/${GPU_IDLE_REQUIRED_POLLS}"
    else
      idle_polls=0
      echo "GPU busy; waiting ${GPU_IDLE_POLL_SECONDS}s"
    fi
    if [ "${idle_polls}" -lt "${GPU_IDLE_REQUIRED_POLLS}" ]; then
      sleep "${GPU_IDLE_POLL_SECONDS}"
    fi
  done
fi

CONFIGS=(
  "configs/gemma4_e2b/it_bf16_ifeval_mmlu_pro_lm_eval_full_fixed.yaml"
  "configs/gemma4_e2b/it_gguf_ud_q4_k_xl_ifeval_mmlu_pro_lm_eval_full_fixed.yaml"
  "configs/gemma4_e2b/it_gguf_q4_k_m_ifeval_mmlu_pro_lm_eval_full_fixed.yaml"
)

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done

SUMMARY_DIR="${SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/gemma4_e2b_lm_eval_baselines}"
MANIFEST="${SUMMARY_DIR}/manifest.json"
mkdir -p "${SUMMARY_DIR}"

printf '%s\n' \
  '[' \
  '  {"run_name": "gemma4_e2b_it_bf16_ifeval_mmlu_pro_lm_eval_full_fixed", "calibration_view_variant": "bf16", "calibration_view_policy": "native_hf"},' \
  '  {"run_name": "gemma4_e2b_it_gguf_ud_q4_k_xl_ifeval_mmlu_pro_lm_eval_full_fixed", "calibration_view_variant": "unsloth_ud_q4_k_xl", "calibration_view_policy": "gguf_as_hf"},' \
  '  {"run_name": "gemma4_e2b_it_gguf_q4_k_m_ifeval_mmlu_pro_lm_eval_full_fixed", "calibration_view_variant": "unsloth_q4_k_m", "calibration_view_policy": "gguf_as_hf"}' \
  ']' > "${MANIFEST}"

"${WORKSPACE_VENV}/bin/python" scripts/summarize_calibration_benchmarks.py \
  --manifest "${MANIFEST}" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --output-dir "${SUMMARY_DIR}" \
  --markdown-name "gemma4_e2b_lm_eval_baselines.md" \
  --csv-name "gemma4_e2b_lm_eval_baselines.csv"

sed -n '1,120p' "${SUMMARY_DIR}/gemma4_e2b_lm_eval_baselines.md"
