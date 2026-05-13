#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:-A5}"
shift || true

PRUNE_SCORES="${PRUNE_SCORES:-wanda schur}"
VIEW_FAMILY="${VIEW_FAMILY:-joint_multiscale}"
HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION:-maca}"
EVAL_PROFILE="${EVAL_PROFILE:-standard}"

for PRUNE_SCORE in ${PRUNE_SCORES}; do
  echo "[run_best_maca_obr_qep_prune_scores] variant=${VARIANT} prune_score=${PRUNE_SCORE} view_family=${VIEW_FAMILY} hessian=${HESSIAN_AGGREGATION} eval=${EVAL_PROFILE}"
  VIEW_FAMILY="${VIEW_FAMILY}" \
    HESSIAN_AGGREGATION="${HESSIAN_AGGREGATION}" \
    PRUNE_SCORE="${PRUNE_SCORE}" \
    EVAL_PROFILE="${EVAL_PROFILE}" \
    bash scripts/run_calibration_obr_qep_kl.sh "${VARIANT}" "$@"
done
