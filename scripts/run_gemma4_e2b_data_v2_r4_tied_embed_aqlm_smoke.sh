#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_tied_embed_aqlm_smoke.sh <input3_head1|equal|input1_head3>}"

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"

DATA_ROOT="${DATA_ROOT:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gemma4_e2b_data_v2_r4}"
CONFIG_DIR="${CONFIG_DIR:-${DATA_ROOT}/tied_embed_aqlm_configs_r4}"
CALIB_VIEW_FILE="${CALIB_VIEW_FILE:-${DATA_ROOT}/views/C_random512_5120.jsonl}"
DIST_PROXY_PROMPT_DIR="${DIST_PROXY_PROMPT_DIR:-${DATA_ROOT}/dist_proxy}"
mkdir -p "${CONFIG_DIR}"

case "${VARIANT}" in
  input3_head1)
    INPUT_WEIGHT="3.0"
    HEAD_WEIGHT="1.0"
    ;;
  equal)
    INPUT_WEIGHT="1.0"
    HEAD_WEIGHT="1.0"
    ;;
  input1_head3)
    INPUT_WEIGHT="1.0"
    HEAD_WEIGHT="3.0"
    ;;
  *)
    echo "Unknown variant: ${VARIANT}" >&2
    exit 2
    ;;
esac

if [ ! -f "${CALIB_VIEW_FILE}" ]; then
  echo "Missing calibration view: ${CALIB_VIEW_FILE}" >&2
  exit 1
fi
if [ ! -f "${DIST_PROXY_PROMPT_DIR}/standard.jsonl" ]; then
  echo "Missing dist proxy standard prompts: ${DIST_PROXY_PROMPT_DIR}/standard.jsonl" >&2
  exit 1
fi

RUN_NAME="gemma4_e2b_it_bf16_tied_embed_aqlm_g8_k128_m1_${VARIANT}_dist_proxy_data_r4"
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
    name: tied_embed_aqlm_g8_k128_m1_${VARIANT}
    use: tied_embed_aqlm_g8_k128_m1_${VARIANT}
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
  tied_embed_aqlm_g8_k128_m1_${VARIANT}:
    target: model.language_model.embed_tokens
    num_layers: 1
    group_size: 8
    num_codes: 128
    stages: 1
    assignment: greedy
    beam_size: 1
    train_tokens: 0
    train_token_source: positive_weight
    aqlm_refit_iters: 1
    kmeans_iters: 4
    kmeans_chunk: 4096
    assign_chunk: 4096
    compute_dtype: bfloat16
    embed_scale: 1.0
    materialize_for_eval: true
    materialize_token_chunk: 4096
    tie_lm_head_module: lm_head
    row_weighting: calibration_view
    row_weight_view_file: ${CALIB_VIEW_FILE}
    row_weight_max_records: 512
    row_weight_power: 1.0
    row_weight_clip: 30
    row_weight_smoothing: 0.0
    objective_weighting: tied_embed_empirical_mix
    tied_input_metric_weight: ${INPUT_WEIGHT}
    tied_head_metric_weight: ${HEAD_WEIGHT}
    objective_weight_clip: 30
    objective_weight_power: 1.0
    objective_metric_shrinkage: 0.25
    objective_metric_eig_floor: 0.0
    objective_metric_eig_ceil: 0.0
    objective_metric_identity_mix: 0.0
    objective_weight_profile: e2b_smoke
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

echo "Running tied embed AQLM smoke ${VARIANT}:"
echo "  input_metric_weight=${INPUT_WEIGHT}"
echo "  head_metric_weight=${HEAD_WEIGHT}"
echo "  ${CONFIG_PATH}"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
