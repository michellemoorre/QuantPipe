#!/usr/bin/env bash
set -euo pipefail

# True projected-Gumbel RCO over E4B ordinary per-group banks.
# PLE and tied input/lm-head payloads are fixed from the template checkpoint.

MODEL_ID="${MODEL_ID:-google/gemma-4-E4B-it}"
RUN_MODEL_TAG="${RUN_MODEL_TAG:-gemma4_e4b_it}"
LOAD_KEY="${LOAD_KEY:-gemma4_e4b_it_bf16}"
DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e4b_data_v2_r4}"
DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"
export TORSIONQUANT_DISABLE_TQDM="${TORSIONQUANT_DISABLE_TQDM:-1}"
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x /workspace/misc/.venv/bin/python ]; then
    PYTHON_BIN="/workspace/misc/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi

bash scripts/prepare_gemma4_e4b_rco_data.sh

RCO_ROOT="${DATA_ROOT}/rco"
RUN_NAME="${RUN_NAME:-gemma4_e4b_it_rco_ordinary_all_bank_chatkl_w3gs64_budget_data_r4}"
ARTIFACT_DIR="${RCO_ROOT}/artifacts/${RUN_NAME}"
CONFIG_DIR="${RCO_ROOT}/configs"
mkdir -p \
  "${RCO_ROOT}" \
  "${ARTIFACT_DIR}/rco_search/checkpoints" \
  "${ARTIFACT_DIR}/rco_materialize/hybrid_checkpoint" \
  "${CONFIG_DIR}"

W2_GS32_RUN="${W2_GS32_RUN:-gemma4_e4b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w2gs32_mseclip_checkpoint_full_eval_e4b_data_r4_rco_ordinary_w2_gs32}"
W3_GS128_RUN="${W3_GS128_RUN:-gemma4_e4b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs128_mseclip_checkpoint_full_eval_e4b_data_r4_rco_ordinary_w3_gs128}"
W3_GS64_RUN="${W3_GS64_RUN:-gemma4_e4b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs64_mseclip_checkpoint_full_eval_e4b_data_r4_rco_ordinary_w3_gs64}"
W3_GS32_RUN="${W3_GS32_RUN:-gemma4_e4b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs32_mseclip_checkpoint_full_eval_e4b_data_r4_rco_ordinary_w3_gs32}"
W4_GS128_RUN="${W4_GS128_RUN:-gemma4_e4b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w4gs128_mseclip_checkpoint_full_eval_e4b_data_r4_rco_ordinary_w4_gs128}"
W4_GS64_RUN="${W4_GS64_RUN:-gemma4_e4b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w4gs64_mseclip_checkpoint_full_eval_e4b_data_r4_rco_ordinary_w4_gs64}"

W2_GS32_CHECKPOINT="${W2_GS32_CHECKPOINT:-${RUNS_ROOT}/${W2_GS32_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
W3_GS128_CHECKPOINT="${W3_GS128_CHECKPOINT:-${RUNS_ROOT}/${W3_GS128_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
W3_GS64_CHECKPOINT="${W3_GS64_CHECKPOINT:-${RUNS_ROOT}/${W3_GS64_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
W3_GS32_CHECKPOINT="${W3_GS32_CHECKPOINT:-${RUNS_ROOT}/${W3_GS32_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
W4_GS128_CHECKPOINT="${W4_GS128_CHECKPOINT:-${RUNS_ROOT}/${W4_GS128_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"
W4_GS64_CHECKPOINT="${W4_GS64_CHECKPOINT:-${RUNS_ROOT}/${W4_GS64_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"

TEMPLATE_OPTION="${RCO_TEMPLATE_OPTION:-w3_gs64}"
TEMPLATE_CHECKPOINT="${TEMPLATE_CHECKPOINT:-${W3_GS64_CHECKPOINT}}"
TARGET_OPTION="${RCO_TARGET_OPTION:-w3_gs64}"
REFERENCE_OPTION="${RCO_REFERENCE_OPTION:-w4_gs64}"

OPTION_DB="${RCO_OPTION_DB:-${RCO_ROOT}/gemma4_e4b_r4_ordinary_all_w2gs32_w3gs128_w3gs64_w3gs32_w4gs128_w4gs64_option_db.json}"
INIT_ASSIGNMENT_JSON="${ARTIFACT_DIR}/rco_search/init_dp_assignment.json"
ASSIGNMENT_JSON="${ARTIFACT_DIR}/rco_search/assignment.json"
CHECKPOINT_DIR="${ARTIFACT_DIR}/rco_search/checkpoints"
DIST_PROXY_DIR="${ARTIFACT_DIR}/rco_search/dist_proxy"
MATERIALIZED_CHECKPOINT="${ARTIFACT_DIR}/rco_materialize/hybrid_checkpoint/hybrid_checkpoint.gguf"
MATERIALIZE_SUMMARY="${ARTIFACT_DIR}/rco_materialize/summary.json"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"
WARM_CACHE_CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}_warm_rco_proxy_cache.yaml"

echo "E4B RCO all-bank: build option DB"
RCO_EXCLUDE_MODULE_ARGS=()
RCO_EXCLUDE_MODULES="${RCO_EXCLUDE_MODULES:-model.language_model.embed_tokens,model.language_model.embed_tokens_per_layer}"
if [ -n "${RCO_EXCLUDE_MODULES}" ]; then
  IFS=',' read -r -a RCO_EXCLUDE_MODULE_LIST <<< "${RCO_EXCLUDE_MODULES}"
  for module_name in "${RCO_EXCLUDE_MODULE_LIST[@]}"; do
    if [ -n "${module_name}" ]; then
      RCO_EXCLUDE_MODULE_ARGS+=(--exclude-module "${module_name}")
    fi
  done
fi
"${PYTHON_BIN}" scripts/build_gemma4_e2b_rco_option_db.py \
  --option "w2_gs32=${W2_GS32_CHECKPOINT}" \
  --option "w3_gs128=${W3_GS128_CHECKPOINT}" \
  --option "w3_gs64=${W3_GS64_CHECKPOINT}" \
  --option "w3_gs32=${W3_GS32_CHECKPOINT}" \
  --option "w4_gs128=${W4_GS128_CHECKPOINT}" \
  --option "w4_gs64=${W4_GS64_CHECKPOINT}" \
  --template-option "${TEMPLATE_OPTION}" \
  --template-checkpoint "${TEMPLATE_CHECKPOINT}" \
  "${RCO_EXCLUDE_MODULE_ARGS[@]}" \
  --output "${OPTION_DB}"

TARGET_ARGS=()
if [ -n "${RCO_TARGET_VARIABLE_BYTES:-}" ]; then
  TARGET_ARGS=(--target-variable-bytes "${RCO_TARGET_VARIABLE_BYTES}")
elif [ -n "${RCO_TARGET_TOTAL_BYTES:-}" ]; then
  TARGET_ARGS=(--target-total-bytes "${RCO_TARGET_TOTAL_BYTES}")
else
  TARGET_ARGS=(--target-option "${TARGET_OPTION}")
fi

TRAIN_FORMAT="${RCO_TRAIN_FORMAT:-chat_template}"
TRAIN_CHAT_ARGS=(--train-format "${TRAIN_FORMAT}")
if [ "${TRAIN_FORMAT}" = "chat_template" ]; then
  TRAIN_CHAT_ARGS+=(
    --train-chat-role "${RCO_TRAIN_CHAT_ROLE:-user}"
    --train-chat-content-format "${RCO_TRAIN_CHAT_CONTENT_FORMAT:-text}"
    --train-chat-parse-role-prefixes
    --no-train-chat-enable-thinking
  )
  if [ "${RCO_TRAIN_CHAT_PRESERVE_BAKED:-1}" = "1" ]; then
    TRAIN_CHAT_ARGS+=(--train-chat-preserve-baked)
  else
    TRAIN_CHAT_ARGS+=(--no-train-chat-preserve-baked)
  fi
fi

echo "E4B RCO all-bank: build DP init assignment"
"${PYTHON_BIN}" scripts/search_gemma4_e2b_rco_assignment.py \
  --option-db "${OPTION_DB}" \
  "${TARGET_ARGS[@]}" \
  --option-loss "w2_gs32=${RCO_W2_GS32_LOSS:-1.9547}" \
  --option-loss "w3_gs128=${RCO_W3_GS128_LOSS:-0.7000}" \
  --option-loss "w3_gs64=${RCO_W3_GS64_LOSS:-0.5307}" \
  --option-loss "w3_gs32=${RCO_W3_GS32_LOSS:-0.3875}" \
  --option-loss "w4_gs128=${RCO_W4_GS128_LOSS:-0.2200}" \
  --option-loss "w4_gs64=${RCO_W4_GS64_LOSS:-0.1461}" \
  --byte-granularity "${RCO_BYTE_GRANULARITY:-65536}" \
  --output "${INIT_ASSIGNMENT_JSON}"

if [ "${RCO_WARM_DIST_PROXY_CACHE:-1}" = "1" ]; then
cat > "${WARM_CACHE_CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}_warm_rco_proxy_cache
  seed: 123

pipeline:
  - step: load
    name: load_bf16
    use: ${LOAD_KEY}
  - step: eval
    name: eval_rco_train_proxy
    use: dist_proxy_rco_train
  - step: eval
    name: eval_rco_heldout_proxy
    use: dist_proxy_rco_heldout

load:
  ${LOAD_KEY}:
    kind: hf_causal_lm
    hf_id: ${MODEL_ID}
    dtype: bfloat16
    device: cuda
    processor: auto

eval:
  dist_proxy_rco_train:
    method: distribution_proxy
    profile: e2b_rco_train
    data:
      prompt_dir: ${RCO_DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}
      enable_thinking: false
    teacher_cache:
      enabled: true
      dir: ${RCO_DIST_PROXY_TEACHER_CACHE_DIR:-${DATA_ROOT}/dist_proxy/teacher_cache}
    teacher:
      hf_id: ${MODEL_ID}
      dtype: bfloat16
      device: cuda
  dist_proxy_rco_heldout:
    method: distribution_proxy
    profile: e2b_rco_heldout
    data:
      prompt_dir: ${RCO_DIST_PROXY_VAL_PROMPT_DIR:-${RCO_DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}}
      enable_thinking: false
    teacher_cache:
      enabled: true
      dir: ${RCO_DIST_PROXY_VAL_TEACHER_CACHE_DIR:-${RCO_DIST_PROXY_TEACHER_CACHE_DIR:-${DATA_ROOT}/dist_proxy/teacher_cache}}
    teacher:
      hf_id: ${MODEL_ID}
      dtype: bfloat16
      device: cuda
YAML

echo "E4B RCO all-bank: warm RCO proxy teacher caches"
bash scripts/run_thestage_pipeline.sh "${WARM_CACHE_CONFIG_PATH}" --force
fi

echo "E4B RCO all-bank: optimize logits with projected Gumbel"
"${PYTHON_BIN}" scripts/optimize_gemma4_e2b_rco_gumbel_assignment.py \
  --model "${MODEL_ID}" \
  --option-db "${OPTION_DB}" \
  "${TARGET_ARGS[@]}" \
  --reference-option "${REFERENCE_OPTION}" \
  --init-assignment "${INIT_ASSIGNMENT_JSON}" \
  --init-strength "${RCO_INIT_STRENGTH:-2.5}" \
  --train-objective "${RCO_TRAIN_OBJECTIVE:-plain_kl}" \
  --train-data "${RCO_TRAIN_DATA:-${DATA_ROOT}/train/T_train4096_2048.jsonl}" \
  --train-samples "${RCO_TRAIN_SAMPLES:-512}" \
  --val-data "${RCO_VAL_DATA:-${DATA_ROOT}/train/T_val512_2048.jsonl}" \
  --val-samples "${RCO_VAL_SAMPLES:-128}" \
  --seq-len "${RCO_SEQ_LEN:-512}" \
  "${TRAIN_CHAT_ARGS[@]}" \
  --batch-size "${RCO_BATCH_SIZE:-1}" \
  --steps "${RCO_STEPS:-1000}" \
  --lr "${RCO_LR:-0.02}" \
  --tau-init "${RCO_TAU_INIT:-0.7}" \
  --tau-min "${RCO_TAU_MIN:-0.05}" \
  --batches-per-step "${RCO_BATCHES_PER_STEP:-2}" \
  --val-interval "${RCO_VAL_INTERVAL:-50}" \
  --val-max-batches "${RCO_VAL_MAX_BATCHES:-32}" \
  --dist-proxy-profile "${RCO_DIST_PROXY_PROFILE:-e2b_rco_train}" \
  --dist-proxy-prompt-dir "${RCO_DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}" \
  --dist-proxy-cache-dir "${RCO_DIST_PROXY_TEACHER_CACHE_DIR:-${DATA_ROOT}/dist_proxy/teacher_cache}" \
  --dist-proxy-val-profile "${RCO_DIST_PROXY_VAL_PROFILE:-e2b_rco_heldout}" \
  --dist-proxy-val-prompt-dir "${RCO_DIST_PROXY_VAL_PROMPT_DIR:-${RCO_DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}}" \
  --dist-proxy-val-cache-dir "${RCO_DIST_PROXY_VAL_TEACHER_CACHE_DIR:-${RCO_DIST_PROXY_TEACHER_CACHE_DIR:-${DATA_ROOT}/dist_proxy/teacher_cache}}" \
  --dist-proxy-interval "${RCO_DIST_PROXY_INTERVAL:-500}" \
  --dist-proxy-limit "${RCO_DIST_PROXY_LIMIT:-0}" \
  --dist-proxy-train-prompts "${RCO_DIST_PROXY_TRAIN_PROMPTS:-64}" \
  --dist-proxy-val-prompts "${RCO_DIST_PROXY_VAL_PROMPTS:-64}" \
  --dist-proxy-output-dir "${DIST_PROXY_DIR}" \
  --save-interval "${RCO_SAVE_INTERVAL:-50}" \
  --log-interval "${RCO_LOG_INTERVAL:-10}" \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output "${ASSIGNMENT_JSON}"

echo "E4B RCO all-bank: materialize checkpoint"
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
    use: ${RUN_MODEL_TAG}_rco_checkpoint
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_standard

load:
  ${RUN_MODEL_TAG}_rco_checkpoint:
    kind: hf_causal_lm
    hf_id: ${MODEL_ID}
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${MATERIALIZED_CHECKPOINT}
      strict: true

eval:
  dist_proxy_standard:
    method: distribution_proxy
    profile: standard
    data:
      prompt_dir: ${DATA_ROOT}/dist_proxy
      enable_thinking: false
    teacher_cache:
      enabled: true
      require_hit: true
      dir: ${DATA_ROOT}/dist_proxy/teacher_cache
    teacher:
      hf_id: ${MODEL_ID}
      dtype: bfloat16
      device: cuda
YAML

echo "E4B RCO all-bank option DB: ${OPTION_DB}"
echo "E4B RCO all-bank init assignment: ${INIT_ASSIGNMENT_JSON}"
echo "E4B RCO all-bank assignment: ${ASSIGNMENT_JSON}"
echo "E4B RCO all-bank checkpoints: ${CHECKPOINT_DIR}"
echo "E4B RCO all-bank checkpoint: ${MATERIALIZED_CHECKPOINT}"
echo "E4B RCO all-bank eval config: ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
