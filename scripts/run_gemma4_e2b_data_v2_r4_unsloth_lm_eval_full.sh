#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_unsloth_lm_eval_full.sh <variant>}"

case "${VARIANT}" in
  ud_iq2_m|ud_iq3_xxs|ud_q2_k_xl|q3_k_s|q4_k_m|ud_q4_k_xl)
    ;;
  *)
    echo "Unsupported unsloth variant: ${VARIANT}" >&2
    exit 2
    ;;
esac

DATA_ROOT="/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4"
CONFIG_DIR="${DATA_ROOT}/unsloth_lm_eval_full_configs_r4"
RUN_NAME_SUFFIX="_data_r4_lm_eval_full"

case "${VARIANT}" in
  ud_iq2_m) TAG="unsloth_ud_iq2_m" ;;
  ud_iq3_xxs) TAG="unsloth_ud_iq3_xxs" ;;
  ud_q2_k_xl) TAG="unsloth_ud_q2_k_xl" ;;
  q3_k_s) TAG="unsloth_q3_k_s" ;;
  q4_k_m) TAG="unsloth_q4_k_m" ;;
  ud_q4_k_xl) TAG="unsloth_ud_q4_k_xl" ;;
esac

INCLUDE_OURS=false \
INCLUDE_PLE_ONLY=false \
INCLUDE_UNSLOTH_TINY=true \
UNSLOTH_VARIANTS="${VARIANT}" \
INCLUDE_LM_EVAL=true \
RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX}" \
EVAL_PROFILE=e2b_standard \
DIST_PROXY_PROMPT_DIR="${DATA_ROOT}/dist_proxy" \
bash scripts/run_gemma4_e2b_quant_init_full_eval_suite.sh "${CONFIG_DIR}"

CONFIG_PATH="${CONFIG_DIR}/gemma4_e2b_it_${TAG}_full_eval${RUN_NAME_SUFFIX}.yaml"
if [ ! -f "${CONFIG_PATH}" ]; then
  echo "Expected generated config does not exist: ${CONFIG_PATH}" >&2
  exit 1
fi

if ! grep -q "mmlu_pro" "${CONFIG_PATH}"; then
  echo "Generated config does not include generative mmlu_pro: ${CONFIG_PATH}" >&2
  exit 1
fi
if grep -q "leaderboard_mmlu_pro" "${CONFIG_PATH}"; then
  echo "Generated config unexpectedly uses legacy leaderboard_mmlu_pro: ${CONFIG_PATH}" >&2
  exit 1
fi
if ! grep -q "ifeval" "${CONFIG_PATH}"; then
  echo "Generated config does not include ifeval: ${CONFIG_PATH}" >&2
  exit 1
fi

echo "Running Unsloth ${VARIANT} full lm-eval + dist-proxy:"
echo "  ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
