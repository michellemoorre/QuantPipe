#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
OUT_DIR="${OUT_DIR:-${WORKSPACE_ROOT}/logs/ple_aqlm_lite_smoke}"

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

"${WORKSPACE_VENV}/bin/python" experiments/ple_sparse_coding/aqlm_lite_smoke.py \
  --model-id "${MODEL_ID:-google/gemma-4-E2B-it}" \
  --layers "${LAYERS:-2,4,9,12}" \
  --train-tokens "${TRAIN_TOKENS:-32768}" \
  --val-tokens "${VAL_TOKENS:-8192}" \
  --lowband-r "${LOWBAND_R:-2}" \
  --num-codes "${NUM_CODES:-256}" \
  --stages "${STAGES:-4,8,12,16}" \
  --kmeans-iters "${KMEANS_ITERS:-8}" \
  --kmeans-chunk "${KMEANS_CHUNK:-4096}" \
  --assign-chunk "${ASSIGN_CHUNK:-4096}" \
  --seed "${SEED:-123}" \
  --device "${DEVICE:-cuda}" \
  --dtype "${DTYPE:-bfloat16}" \
  --raw-tail \
  --normalized-tail \
  --no-stage-gain \
  --refine-iters "${REFINE_ITERS:-0}" \
  --out-dir "${OUT_DIR}" \
  --sparse-payload-mib "${SPARSE_PAYLOAD_MIB:-249.0}" \
  "${payload_args[@]}"
