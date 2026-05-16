#!/usr/bin/env bash
set -euo pipefail

VARIANT_SPEC="${1:-U_random256_5120}"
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
EVAL_PROFILE="${EVAL_PROFILE:-light}"
CTX_LEN="${CTX_LEN:-5120}"
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-token}"
PRUNE_SCORE="${PRUNE_SCORE:-schur}"
OBR_SPARSITY_RATIO="${OBR_SPARSITY_RATIO:-}"
OBR_PRUNE_N="${OBR_PRUNE_N:-}"
OBR_PRUNE_M="${OBR_PRUNE_M:-}"
OBR_TARGET_PROFILE="${OBR_TARGET_PROFILE:-all_layer_proj_except_embed_ple}"
OBR_BACKEND_NAME="${OBR_BACKEND_NAME:-}"
OBR_W_SYMMETRIC="${OBR_W_SYMMETRIC:-}"
OBR_QEP_ALPHA="${OBR_QEP_ALPHA:-}"
OBR_NO_WEIGHT_SCHEDULE="${OBR_NO_WEIGHT_SCHEDULE:-}"
OBR_ONLY="${OBR_ONLY:-}"
WEIGHT_SCHEDULE_JSON="${WEIGHT_SCHEDULE_JSON:-}"
WEIGHT_SCHEDULE_TAG="${WEIGHT_SCHEDULE_TAG:-}"
FORCE_WEIGHT_SCHEDULE_SYMMETRIC="${FORCE_WEIGHT_SCHEDULE_SYMMETRIC:-}"
VIEW_DIR="${VIEW_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/views}"
CONFIG_DIR="${CONFIG_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/eval_configs/obr_full_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
SUMMARY_DIR="${SUMMARY_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_ultimate_v0/obr_full_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}}"
BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e4b/it_bf16_obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_checkpoint_dist_proxy_standard.yaml}"
RUN_PREFIX="${RUN_PREFIX:-gemma4_e4b_it_bf16_obr_fullproj_gptq_qep_q5_to_q4_gs64_ultimate}"
OBR_KEY_PREFIX="${OBR_KEY_PREFIX:-obr_fullproj_4x8_ultimate}"
QUANT_KEY_PREFIX="${QUANT_KEY_PREFIX:-gptq_qep_q5_to_q4_gs64_after_obr_fullproj_ultimate}"
QUANT_NOTE="${QUANT_NOTE:-OBR+QEP q4 4:8 on all decoder projection modules except PLE-protected modules; post-OBR GPTQ+QEP uses q5->q4 gs64 and skips OBR-targeted layer projections while quantizing embeddings.}"

mkdir -p "${CONFIG_DIR}" "${SUMMARY_DIR}"

GENERATOR_ARGS=()
IFS=',' read -r -a VARIANTS <<< "${VARIANT_SPEC}"
for variant in "${VARIANTS[@]}"; do
  GENERATOR_ARGS+=(--variant "${variant}")
done
if [ -n "${OBR_BACKEND_NAME}" ]; then
  GENERATOR_ARGS+=(--obr-backend-name "${OBR_BACKEND_NAME}")
fi
if [ -n "${OBR_W_SYMMETRIC}" ]; then
  GENERATOR_ARGS+=(--obr-w-symmetric "${OBR_W_SYMMETRIC}")
fi
if [ -n "${OBR_QEP_ALPHA}" ]; then
  GENERATOR_ARGS+=(--obr-qep-alpha "${OBR_QEP_ALPHA}")
fi
if [ -n "${OBR_SPARSITY_RATIO}" ]; then
  GENERATOR_ARGS+=(--obr-sparsity-ratio "${OBR_SPARSITY_RATIO}")
fi
if [ -n "${OBR_PRUNE_N}" ]; then
  GENERATOR_ARGS+=(--obr-prune-n "${OBR_PRUNE_N}")
fi
if [ -n "${OBR_PRUNE_M}" ]; then
  GENERATOR_ARGS+=(--obr-prune-m "${OBR_PRUNE_M}")
fi
if [ -n "${WEIGHT_SCHEDULE_JSON}" ]; then
  GENERATOR_ARGS+=(--weight-schedule-json "${WEIGHT_SCHEDULE_JSON}")
fi
if [ -n "${WEIGHT_SCHEDULE_TAG}" ]; then
  GENERATOR_ARGS+=(--weight-schedule-tag "${WEIGHT_SCHEDULE_TAG}")
fi
if [ -n "${FORCE_WEIGHT_SCHEDULE_SYMMETRIC}" ]; then
  GENERATOR_ARGS+=(--force-weight-schedule-symmetric)
fi
if [ -n "${OBR_NO_WEIGHT_SCHEDULE}" ]; then
  GENERATOR_ARGS+=(--obr-no-weight-schedule)
fi
if [ -n "${OBR_ONLY}" ]; then
  GENERATOR_ARGS+=(--obr-only)
fi

mapfile -t CONFIGS < <(
  "${PYTHON}" scripts/build_explicit_calibration_eval_configs.py \
    --mode obr \
    --variant-manifest "${VIEW_DIR}/variant_manifest.json" \
    --base-config "${BASE_CONFIG}" \
    --output-dir "${CONFIG_DIR}" \
    --view-dir "${VIEW_DIR}" \
    "${GENERATOR_ARGS[@]}" \
    --ctx-len "${CTX_LEN}" \
    --eval-profile "${EVAL_PROFILE}" \
    --run-prefix "${RUN_PREFIX}" \
    --obr-key-prefix "${OBR_KEY_PREFIX}" \
    --quant-key-prefix "${QUANT_KEY_PREFIX}" \
    --hessian-aggregation "${HESSIAN_AGGREGATION}" \
    --prune-score "${PRUNE_SCORE}" \
    --obr-target-profile "${OBR_TARGET_PROFILE}" \
    --manifest "${CONFIG_DIR}/manifest.json"
)

if [ "${#CONFIGS[@]}" -eq 0 ]; then
  echo "No configs were generated for variants ${VARIANT_SPEC}"
  exit 1
fi

for config_path in "${CONFIGS[@]}"; do
  echo "Running ${config_path}"
  bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
done

"${PYTHON}" scripts/summarize_joint_multiscale_kl.py \
  --manifest "${CONFIG_DIR}/manifest.json" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --view-report "${VIEW_DIR}/calibration_view_report.json" \
  --output-dir "${SUMMARY_DIR}" \
  --title "${SUMMARY_TITLE:-Gemma4 Ultimate Full-Projection OBR ${PRUNE_SCORE} + GPTQ ${HESSIAN_AGGREGATION} ${EVAL_PROFILE} Proxy}" \
  --calibration-note "Explicit calibration view variant(s) from ${VIEW_DIR}; default target is current best/newest full ultimate mix U_random256_5120." \
  --hessian-note "${HESSIAN_NOTE:-Post-OBR GPTQ Hessian aggregation is ${HESSIAN_AGGREGATION}; OBR pruning score is ${PRUNE_SCORE}.}" \
  --quant-note "${QUANT_NOTE}" \
  --eval-note "distribution_proxy profile ${EVAL_PROFILE}." \
  --markdown-name "obr_full_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md" \
  --csv-name "obr_full_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.csv"

sed -n '1,120p' "${SUMMARY_DIR}/obr_full_${PRUNE_SCORE}_${HESSIAN_AGGREGATION}_${EVAL_PROFILE}.md"
