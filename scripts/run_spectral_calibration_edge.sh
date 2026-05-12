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
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}"
CANDIDATE_ROWS="${CANDIDATE_ROWS:-256}"
SCORE_LIMIT="${SCORE_LIMIT:-}"
EXP_DIR="${EXP_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/spectral_edge/candidates_${CANDIDATE_ROWS}}"
CONFIG_DIR="${CONFIG_DIR:-${EXP_DIR}/eval_configs_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
SUMMARY_DIR="${SUMMARY_DIR:-${EXP_DIR}/summary_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"

mkdir -p "${EXP_DIR}" "${CONFIG_DIR}" "${SUMMARY_DIR}"

"${PYTHON}" experiments/spectral_calibration/build_candidates.py \
  --atomic-dir "${TORSIONQUANT_RUNS_ROOT}/calibration-data" \
  --output-dir "${EXP_DIR}" \
  --candidate-rows "${CANDIDATE_ROWS}"

score_args=(
  --candidate-rows "${EXP_DIR}/candidate_rows.jsonl"
  --output "${EXP_DIR}/candidate_scores.pt"
)
if [ -n "${SCORE_LIMIT}" ]; then
  score_args+=(--limit "${SCORE_LIMIT}")
fi
"${PYTHON}" experiments/spectral_calibration/score_candidates.py "${score_args[@]}"

"${PYTHON}" experiments/spectral_calibration/select_rows.py \
  --candidate-rows "${EXP_DIR}/candidate_rows.jsonl" \
  --scores "${EXP_DIR}/candidate_scores.pt" \
  --output-dir "${EXP_DIR}/views"

mapfile -t CONFIGS < <(
  IFS=',' read -r -a VARIANTS <<< "${VARIANT_SPEC}"
  GENERATOR_ARGS=()
  for variant in "${VARIANTS[@]}"; do
    GENERATOR_ARGS+=(--variant "${variant}")
  done
  "${PYTHON}" experiments/spectral_calibration/build_eval_configs.py \
    "${GENERATOR_ARGS[@]}" \
    --view-dir "${EXP_DIR}/views" \
    --output-dir "${CONFIG_DIR}" \
    --eval-profile "${EVAL_PROFILE}" \
    --hessian-aggregation "${HESSIAN_AGGREGATION}" \
    --manifest "${CONFIG_DIR}/manifest.json"
)

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done

"${PYTHON}" scripts/summarize_joint_multiscale_kl.py \
  --manifest "${CONFIG_DIR}/manifest.json" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --view-report "${EXP_DIR}/selection_report.json" \
  --output-dir "${SUMMARY_DIR}" \
  --title "GPTQ+QEP q5/q6->q4 gs64 Spectral Edge KL" \
  --markdown-name "spectral_edge_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md" \
  --csv-name "spectral_edge_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.csv"

sed -n '1,220p' "${SUMMARY_DIR}/spectral_edge_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md"
