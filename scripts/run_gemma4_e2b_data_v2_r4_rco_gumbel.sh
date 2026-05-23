#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x /workspace/misc/.venv/bin/python ]; then
    PYTHON_BIN="/workspace/misc/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

RCO_ROOT="${DATA_ROOT}/rco"
RCO_TARGET_TOTAL_BYTES="${RCO_TARGET_TOTAL_BYTES:-1395864371}"  # 1.3 GiB.
RUN_NAME="${RUN_NAME:-gemma4_e2b_it_rco_gumbel_1p3gibbudget_data_r4}"
ARTIFACT_DIR="${RCO_ROOT}/artifacts/${RUN_NAME}"
CONFIG_DIR="${RCO_ROOT}/configs"
mkdir -p "${RCO_ROOT}" "${ARTIFACT_DIR}/rco_materialize/hybrid_checkpoint" "${CONFIG_DIR}"

W2_RUN="gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w2gs16_kparamsq4_mseclip_checkpoint_full_eval_data_r4_rco_w2_samepipe"
K2_RUN="gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs32_kparamsq4_mseclip_checkpoint_full_eval_data_r4_k2_sideq4_gs32"
K3_RUN="gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs16_kparamsq4_mseclip_checkpoint_full_eval_data_r4_k3_sideq4_gs16"
W4_RUN="gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w4gs16_kparamsq4_mseclip_checkpoint_full_eval_data_r4_rco_w4_samepipe"
TEMPLATE_RUN="${TEMPLATE_RUN:-gemma4_e2b_it_k3_release_text_core_dist_proxy_data_r4}"

W2_CHECKPOINT="${W2_CHECKPOINT:-${RUNS_ROOT}/${W2_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
K2_CHECKPOINT="${K2_CHECKPOINT:-${RUNS_ROOT}/${K2_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
K3_CHECKPOINT="${K3_CHECKPOINT:-${RUNS_ROOT}/${K3_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
W4_CHECKPOINT="${W4_CHECKPOINT:-${RUNS_ROOT}/${W4_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
TEMPLATE_CHECKPOINT="${TEMPLATE_CHECKPOINT:-${RUNS_ROOT}/${TEMPLATE_RUN}/steps/save_release_text_core/hybrid_checkpoint/hybrid_checkpoint.gguf}"

OPTION_DB="${RCO_ROOT}/gemma4_e2b_r4_w2_k2_k3_w4_option_db.json"
ASSIGNMENT_JSON="${ARTIFACT_DIR}/rco_search/assignment.json"
MATERIALIZED_CHECKPOINT="${ARTIFACT_DIR}/rco_materialize/hybrid_checkpoint/hybrid_checkpoint.gguf"
MATERIALIZE_SUMMARY="${ARTIFACT_DIR}/rco_materialize/summary.json"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

echo "RCO Gumbel: build option DB"
"${PYTHON_BIN}" scripts/build_gemma4_e2b_rco_option_db.py \
  --option "w2_gs16_sideq4=${W2_CHECKPOINT}" \
  --option "w3_gs32_sideq4=${K2_CHECKPOINT}" \
  --option "w3_gs16_sideq4=${K3_CHECKPOINT}" \
  --option "w4_gs16_sideq4=${W4_CHECKPOINT}" \
  --template-option "w3_gs16_sideq4" \
  --template-checkpoint "${TEMPLATE_CHECKPOINT}" \
  --output "${OPTION_DB}"

TARGET_ARGS=()
if [ -n "${RCO_TARGET_OPTION:-}" ]; then
  TARGET_ARGS=(--target-option "${RCO_TARGET_OPTION}")
elif [ -n "${RCO_TARGET_VARIABLE_BYTES:-}" ]; then
  TARGET_ARGS=(--target-variable-bytes "${RCO_TARGET_VARIABLE_BYTES}")
elif [ -n "${RCO_TARGET_TOTAL_BYTES:-}" ]; then
  TARGET_ARGS=(--target-total-bytes "${RCO_TARGET_TOTAL_BYTES}")
fi

mkdir -p "$(dirname "${ASSIGNMENT_JSON}")"
echo "RCO Gumbel: optimize logits"
"${PYTHON_BIN}" scripts/optimize_gemma4_e2b_rco_gumbel_assignment.py \
  --option-db "${OPTION_DB}" \
  "${TARGET_ARGS[@]}" \
  --reference-option "${RCO_REFERENCE_OPTION:-w4_gs16_sideq4}" \
  --train-data "${RCO_TRAIN_DATA:-${DATA_ROOT}/train/T_train4096_2048.jsonl}" \
  --train-samples "${RCO_TRAIN_SAMPLES:-128}" \
  --seq-len "${RCO_SEQ_LEN:-512}" \
  --batch-size "${RCO_BATCH_SIZE:-1}" \
  --steps "${RCO_STEPS:-300}" \
  --lr "${RCO_LR:-0.05}" \
  --tau-init "${RCO_TAU_INIT:-1.0}" \
  --tau-min "${RCO_TAU_MIN:-0.05}" \
  --batches-per-step "${RCO_BATCHES_PER_STEP:-1}" \
  --log-interval "${RCO_LOG_INTERVAL:-10}" \
  --output "${ASSIGNMENT_JSON}"

echo "RCO Gumbel: materialize checkpoint"
"${PYTHON_BIN}" scripts/materialize_gemma4_e2b_rco_assignment.py \
  --option-db "${OPTION_DB}" \
  --assignment "${ASSIGNMENT_JSON}" \
  --output "${MATERIALIZED_CHECKPOINT}" \
  --summary-json "${MATERIALIZE_SUMMARY}"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}
  seed: 123

pipeline:
  - step: load
    name: load_rco_checkpoint
    use: gemma4_e2b_rco_checkpoint
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_e2b_standard

load:
  gemma4_e2b_rco_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${MATERIALIZED_CHECKPOINT}
      strict: true

eval:
  dist_proxy_e2b_standard:
    method: distribution_proxy
    profile: e2b_standard
    data:
      prompt_dir: ${DATA_ROOT}/dist_proxy
      enable_thinking: false
    teacher_cache:
      enabled: true
      dir: ${DATA_ROOT}/dist_proxy/teacher_cache
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
YAML

echo "RCO option DB: ${OPTION_DB}"
echo "RCO assignment: ${ASSIGNMENT_JSON}"
echo "RCO checkpoint: ${MATERIALIZED_CHECKPOINT}"
echo "RCO eval config: ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
