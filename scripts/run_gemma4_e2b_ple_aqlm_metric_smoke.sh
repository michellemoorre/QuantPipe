#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
OUT_DIR="${OUT_DIR:-${WORKSPACE_ROOT}/logs/ple_aqlm_metric_smoke}"

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  exit 1
fi

mkdir -p "${OUT_DIR}"

SPARSE_PAYLOAD_DEFAULT="/workspace/logs/gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_r2_s12top6_km30_seed123_payload_k16k_g1_l2_l2score_idx14_dist_proxy_light/steps/ple_sparse_v3_dcttail_r2_s12top6_km30_seed123_payload_k16k_g1_l2_l2score_idx14/sparse_ple.active.pt"
SPARSE_PAYLOAD="${SPARSE_PAYLOAD:-${SPARSE_PAYLOAD_DEFAULT}}"

payload_args=()
if [ -f "${SPARSE_PAYLOAD}" ]; then
  payload_args+=(--sparse-payload "r2_s12top6=${SPARSE_PAYLOAD}")
else
  echo "Sparse payload baseline not found: ${SPARSE_PAYLOAD}"
fi

objective_args=()
if [ -n "${OBJECTIVE_WEIGHT_FILE:-}" ]; then
  objective_args+=(--objective-weight-file "${OBJECTIVE_WEIGHT_FILE}")
fi

"${WORKSPACE_VENV}/bin/python" experiments/ple_sparse_coding/aqlm_metric_smoke.py \
  --model-id "${MODEL_ID:-google/gemma-4-E2B-it}" \
  --layers "${LAYERS:-2,4,9,12}" \
  --metrics "${METRICS:-identity,consumer_diag}" \
  "${objective_args[@]}" \
  --objective-weight-clip "${OBJECTIVE_WEIGHT_CLIP:-30}" \
  --objective-weight-power "${OBJECTIVE_WEIGHT_POWER:-1.0}" \
  --train-tokens "${TRAIN_TOKENS:-16384}" \
  --val-tokens "${VAL_TOKENS:-4096}" \
  --lowband-r "${LOWBAND_R:-2}" \
  --num-codes "${NUM_CODES:-256}" \
  --stages "${STAGES:-8,12,16}" \
  --beam-sizes "${BEAM_SIZES:-4}" \
  --kmeans-iters "${KMEANS_ITERS:-6}" \
  --kmeans-chunk "${KMEANS_CHUNK:-4096}" \
  --assign-chunk "${ASSIGN_CHUNK:-2048}" \
  --group-size "${GROUP_SIZE:-0}" \
  --seed "${SEED:-123}" \
  --device "${DEVICE:-cuda}" \
  --dtype "${DTYPE:-bfloat16}" \
  --refit-iters "${REFIT_ITERS:-0}" \
  --normalized-tail \
  --out-dir "${OUT_DIR}" \
  --sparse-payload-mib "${SPARSE_PAYLOAD_MIB:-249.0}" \
  "${payload_args[@]}"
