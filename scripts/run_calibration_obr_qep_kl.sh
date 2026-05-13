#!/usr/bin/env bash
set -euo pipefail

VARIANT_SPEC="${1:-all}"
if [ "$#" -gt 0 ]; then
  shift
fi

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
EVAL_PROFILE="${EVAL_PROFILE:-standard}"
CTX_LEN="${CTX_LEN:-5120}"
MAX_WINDOWS="${MAX_WINDOWS:-22}"
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}"
PRUNE_SCORE="${PRUNE_SCORE:-wanda}"
VIEW_FAMILY="${VIEW_FAMILY:-single_scale}"
SCALES="${SCALES:-5120:22,2048:55,1024:110}"
if [ "${VIEW_FAMILY}" = "joint_multiscale" ]; then
  DEFAULT_VIEW_DIR="${TORSIONQUANT_RUNS_ROOT}/calibration-data/joint_multiscale_views_gptq_qep_q5q6_gs64"
  VIEW_REPORT_NAME="joint_multiscale_view_report.json"
else
  DEFAULT_VIEW_DIR="${TORSIONQUANT_RUNS_ROOT}/calibration-data/views_single_scale_all_data"
  VIEW_REPORT_NAME="calibration_view_report.json"
fi
VIEW_DIR="${VIEW_DIR:-${DEFAULT_VIEW_DIR}}"
CONFIG_DIR="${CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/eval_configs/obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_${VIEW_FAMILY}_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
SUMMARY_DIR="${SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_${VIEW_FAMILY}_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e4b/it_bf16_obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_checkpoint_dist_proxy_standard.yaml}"
RUN_PREFIX="${RUN_PREFIX:-gemma4_e4b_it_bf16_obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_${VIEW_FAMILY}}"
OBR_KEY_PREFIX="${OBR_KEY_PREFIX:-obr_qep_q4_attention_qsafe_${VIEW_FAMILY}}"
QUANT_KEY_PREFIX="${QUANT_KEY_PREFIX:-gptq_qep_q5_to_q4_gs64_after_obr_${VIEW_FAMILY}}"
RAW_DIR="${RAW_DIR:-${MISC_ROOT}/calibration-data/raw}"
BARTOWSKI_RAW="${BARTOWSKI_RAW:-${RAW_DIR}/bartowski_calibration_datav5.txt}"

mkdir -p "${VIEW_DIR}" "${CONFIG_DIR}" "${SUMMARY_DIR}"

if [ "${VIEW_FAMILY}" = "joint_multiscale" ]; then
  "${PYTHON}" scripts/build_calibration_joint_multiscale_views.py \
    --atomic-dir "${TORSIONQUANT_RUNS_ROOT}/calibration-data" \
    --output-dir "${VIEW_DIR}" \
    --bartowski-raw "${BARTOWSKI_RAW}" \
    --scales "${SCALES}" \
    --selection-policy highest_fill \
    --atomic-view-policy packed \
    --reuse-atoms-across-scales
else
  "${PYTHON}" scripts/build_calibration_views.py \
    --atomic-dir "${TORSIONQUANT_RUNS_ROOT}/calibration-data" \
    --output-dir "${VIEW_DIR}" \
    --ctx-len "${CTX_LEN}" \
    --max-windows "${MAX_WINDOWS}" \
    --include-all-data
fi

mapfile -t CONFIGS < <(
  IFS=',' read -r -a VARIANTS <<< "${VARIANT_SPEC}"
  GENERATOR_ARGS=()
  for variant in "${VARIANTS[@]}"; do
    GENERATOR_ARGS+=(--variant "${variant}")
  done
  "${PYTHON}" scripts/build_calibration_obr_eval_configs.py \
    "${GENERATOR_ARGS[@]}" \
    --base-config "${BASE_CONFIG}" \
    --output-dir "${CONFIG_DIR}" \
    --view-dir "${VIEW_DIR}" \
    --view-family "${VIEW_FAMILY}" \
    --n-samples "${MAX_WINDOWS}" \
    --ctx-len "${CTX_LEN}" \
    --eval-profile "${EVAL_PROFILE}" \
    --run-prefix "${RUN_PREFIX}" \
    --obr-key-prefix "${OBR_KEY_PREFIX}" \
    --quant-key-prefix "${QUANT_KEY_PREFIX}" \
    --hessian-aggregation "${HESSIAN_AGGREGATION}" \
    --prune-score "${PRUNE_SCORE}" \
    --manifest "${CONFIG_DIR}/manifest.json"
)

if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "No configs were generated for variant ${VARIANT_SPEC}"
  exit 1
fi

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done

"${PYTHON}" scripts/summarize_joint_multiscale_kl.py \
  --manifest "${CONFIG_DIR}/manifest.json" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --view-report "${VIEW_DIR}/${VIEW_REPORT_NAME}" \
  --output-dir "${SUMMARY_DIR}" \
  --title "OBR+QEP q4 attention qsafe (${PRUNE_SCORE}) + GPTQ+QEP q5->q4 gs64 ${VIEW_FAMILY} Calibration KL" \
  --calibration-note "${VIEW_FAMILY} calibration views; single-scale variants are capped by MAX_WINDOWS unless the selected variant is an all-data view, joint variants use their generated multiscale view files." \
  --hessian-note "post-OBR GPTQ aggregation is ${HESSIAN_AGGREGATION}; OBR pruning score is ${PRUNE_SCORE}." \
  --quant-note "OBR+QEP q4 attention qsafe followed by GPTQ+QEP q5->q4, group size 64." \
  --eval-note "distribution_proxy profile ${EVAL_PROFILE}." \
  --markdown-name "obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_${VIEW_FAMILY}_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md" \
  --csv-name "obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_${VIEW_FAMILY}_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.csv"

sed -n '1,220p' "${SUMMARY_DIR}/obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_${VIEW_FAMILY}_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md"
