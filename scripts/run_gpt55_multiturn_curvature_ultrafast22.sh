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

PYTHON="${WORKSPACE_VENV}/bin/python"
EXP_DIR="${EXP_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gpt55_gemma4_multiturn/v0}"
SELECTED_TRACES="${SELECTED_TRACES:-${EXP_DIR}/selected32/gemma4_multiturn_trace_selected32.jsonl}"
VIEW_DIR="${VIEW_DIR:-${EXP_DIR}/views}"
BASE_VIEW_FILE="${BASE_VIEW_FILE:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/views_smoke/A4_merged_source_balanced_5120.jsonl}"
CONFIG_ROOT="${CONFIG_ROOT:-${EXP_DIR}/eval_configs/gptq_ultrafast22_curvature}"
SUMMARY_DIR="${SUMMARY_DIR:-${EXP_DIR}/summaries/gptq_ultrafast22_curvature}"
BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e4b/it_bf16_gptq_ud_q4_k_xl_text_bartowski_v5_calib141x5120_dist_proxy_fast.yaml}"
EVAL_PROFILE="${EVAL_PROFILE:-ultrafast}"
CTX_LEN="${CTX_LEN:-5120}"
N_SAMPLES="${N_SAMPLES:-22}"
MULTISCALE_SPEC="${MULTISCALE_SPEC:-512:14,1024:12,2048:13,5120:13}"
RUN_PREFIX="${RUN_PREFIX:-gemma4_e4b_it_bf16_gptq_ud_q4_k_xl_gpt55mt}"
QUANT_KEY_PREFIX="${QUANT_KEY_PREFIX:-gptq_ud_q4_k_xl_gpt55mt}"
FIXED_VARIANTS="${FIXED_VARIANTS:-M1}"
MULTISCALE_VARIANTS="${MULTISCALE_VARIANTS:-M1_a4_plus_gpt55_gemma4_multiturn_multiscale_budget112640}"
FIXED_HESSIANS="${FIXED_HESSIANS:-token,maca,fisher_true_mc,predictive_variance_scalar}"
MULTISCALE_HESSIANS="${MULTISCALE_HESSIANS:-token,maca,fisher_true_mc}"
RUN_CONFIGS="${RUN_CONFIGS:-1}"

mkdir -p "${VIEW_DIR}" "${CONFIG_ROOT}" "${SUMMARY_DIR}"

"${PYTHON}" scripts/build_gemma4_multiturn_trace_calibration_views.py \
  --selected-traces "${SELECTED_TRACES}" \
  --output-dir "${VIEW_DIR}" \
  --base-view-file "${BASE_VIEW_FILE}" \
  --ctx-len "${CTX_LEN}" \
  --mixed-total-windows "${N_SAMPLES}" \
  --multiscale-spec "${MULTISCALE_SPEC}"

MANIFESTS=()

generate_configs() {
  local variants="$1"
  local hessian="$2"
  local bucket="$3"
  local config_dir="${CONFIG_ROOT}/${bucket}_${hessian}"
  local manifest="${config_dir}/manifest.json"
  mkdir -p "${config_dir}"
  IFS=',' read -r -a variant_array <<< "${variants}"
  local args=()
  for variant in "${variant_array[@]}"; do
    args+=(--variant "${variant}")
  done
  args+=(--hessian-aggregation "${hessian}")
  if [ "${hessian}" = "fisher_true_mc" ] || [ "${hessian}" = "fisher_emp" ] || [ "${hessian}" = "fisher_emp_maca" ]; then
    args+=(--fisher-clip-quantile 0.999 --fisher-mix-with-token 0.10 --fisher-mc-samples 1 --fisher-seed 42)
  fi
  "${PYTHON}" scripts/build_calibration_view_eval_configs.py \
    "${args[@]}" \
    --base-config "${BASE_CONFIG}" \
    --output-dir "${config_dir}" \
    --view-dir "${VIEW_DIR}" \
    --n-samples "${N_SAMPLES}" \
    --ctx-len "${CTX_LEN}" \
    --eval-profile "${EVAL_PROFILE}" \
    --run-prefix "${RUN_PREFIX}" \
    --quant-key-prefix "${QUANT_KEY_PREFIX}" \
    --manifest "${manifest}"
  MANIFESTS+=("${manifest}")
}

IFS=',' read -r -a fixed_hessians <<< "${FIXED_HESSIANS}"
for hessian in "${fixed_hessians[@]}"; do
  generate_configs "${FIXED_VARIANTS}" "${hessian}" "fixed"
done

IFS=',' read -r -a multiscale_hessians <<< "${MULTISCALE_HESSIANS}"
for hessian in "${multiscale_hessians[@]}"; do
  generate_configs "${MULTISCALE_VARIANTS}" "${hessian}" "multiscale"
done

if [ "${RUN_CONFIGS}" = "1" ]; then
  for manifest in "${MANIFESTS[@]}"; do
    while IFS= read -r config_path; do
      [ -n "${config_path}" ] || continue
      echo "Running ${config_path}"
      bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
    done < <("${PYTHON}" - "${manifest}" <<'PY'
import json
import sys
from pathlib import Path

for item in json.loads(Path(sys.argv[1]).read_text()):
    print(item["config_path"])
PY
)
  done

  summary_args=()
  for manifest in "${MANIFESTS[@]}"; do
    summary_args+=(--manifest "${manifest}")
  done
  "${PYTHON}" scripts/summarize_gpt55_multiturn_curvature_eval.py \
    "${summary_args[@]}" \
    --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
    --view-report "${VIEW_DIR}/gemma4_multiturn_trace_calibration_view_report.json" \
    --output-dir "${SUMMARY_DIR}" \
    --markdown-name "gpt55_multiturn_curvature_ultrafast22.md" \
    --csv-name "gpt55_multiturn_curvature_ultrafast22.csv"

  sed -n '1,220p' "${SUMMARY_DIR}/gpt55_multiturn_curvature_ultrafast22.md"
else
  printf '%s\n' "${MANIFESTS[@]}"
fi
