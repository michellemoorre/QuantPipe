#!/usr/bin/env bash
set -euo pipefail

CANDIDATE="${1:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_tied_embed_aqlm_head_hessian.sh <k128_m4|k512_m3|k1024_m3> [rho]}"
RHO="${2:-0.0}"

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"

DATA_ROOT="${DATA_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2_r4}"
CONFIG_DIR="${CONFIG_DIR:-${DATA_ROOT}/tied_embed_aqlm_head_hessian_configs_r4}"
DIST_PROXY_PROMPT_DIR="${DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}"
OBJECTIVE_TEXT_FILE="${OBJECTIVE_TEXT_FILE:-${DATA_ROOT}/train/T_train1024_5120.jsonl}"
mkdir -p "${CONFIG_DIR}"

case "${CANDIDATE}" in
  k128_m4)
    NUM_CODES="128"
    STAGES="4"
    ;;
  k512_m3)
    NUM_CODES="512"
    STAGES="3"
    ;;
  k1024_m3)
    NUM_CODES="1024"
    STAGES="3"
    ;;
  *)
    echo "Unknown candidate: ${CANDIDATE}" >&2
    echo "Expected one of: k128_m4, k512_m3, k1024_m3" >&2
    exit 2
    ;;
esac

if [ ! -f "${DIST_PROXY_PROMPT_DIR}/standard.jsonl" ]; then
  echo "Missing dist proxy standard prompts: ${DIST_PROXY_PROMPT_DIR}/standard.jsonl" >&2
  exit 1
fi
if [ ! -f "${OBJECTIVE_TEXT_FILE}" ]; then
  echo "Missing objective text/input-id file: ${OBJECTIVE_TEXT_FILE}" >&2
  exit 1
fi

RHO_TAG="${RHO//./p}"
RUN_NAME="gemma4_e2b_it_bf16_tied_embed_aqlm_headh_g8_${CANDIDATE}_rho${RHO_TAG}_dist_proxy_data_r4"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: ple_aqlm_coding
    name: tied_embed_aqlm_headh_g8_${CANDIDATE}_rho${RHO_TAG}
    use: tied_embed_aqlm_headh_g8_${CANDIDATE}_rho${RHO_TAG}
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_e2b_standard

load:
  gemma4_e2b_it_bf16:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto

ple_aqlm_coding:
  tied_embed_aqlm_headh_g8_${CANDIDATE}_rho${RHO_TAG}:
    target: model.language_model.embed_tokens
    num_layers: 1
    group_size: 8
    num_codes: ${NUM_CODES}
    stages: ${STAGES}
    assignment: greedy
    beam_size: 1
    train_tokens: 0
    train_token_source: random
    aqlm_refit_iters: 1
    kmeans_iters: 4
    kmeans_chunk: 4096
    assign_chunk: 4096
    compute_dtype: bfloat16
    embed_scale: 1.0
    materialize_for_eval: true
    materialize_token_chunk: 4096
    tie_lm_head_module: lm_head
    row_weighting: none
    objective_weighting: tied_embed_empirical_mix
    tied_input_metric_weight: 0.0
    tied_head_metric_weight: 1.0
    objective_weight_clip: 30
    objective_weight_power: 1.0
    objective_metric_shrinkage: ${RHO}
    objective_metric_eig_floor: 0.0
    objective_metric_eig_ceil: 0.0
    objective_metric_identity_mix: 0.0
    objective_weight_text_file: ${OBJECTIVE_TEXT_FILE}
    objective_weight_profile: r4_train
    objective_weight_max_records: 512
    objective_weight_max_batches: 8
    objective_weight_seq_len: 512
    objective_weight_batch_size: 1
    reconstruction_sample_tokens: 2048
    save_payload: true
    verbose: false

eval:
  dist_proxy_e2b_standard:
    method: distribution_proxy
    profile: e2b_standard
    data:
      prompt_dir: ${DIST_PROXY_PROMPT_DIR}
      enable_thinking: false
    teacher_cache:
      enabled: true
      require_hit: true
      dir: ${DIST_PROXY_PROMPT_DIR}/teacher_cache
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
YAML

cat <<EOF
Running tied embed/head AQLM head-Hessian candidate ${CANDIDATE}:
  K=${NUM_CODES} stages=${STAGES} group_size=8 rho=${RHO}
  metric=head-only XTX at lm_head input, input metric disabled
  objective_text_file=${OBJECTIVE_TEXT_FILE}
  config=${CONFIG_PATH}
EOF
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
