#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"

BASE_RUN="${BASE_RUN:-gemma4_e2b_it_k3_release_text_core_dist_proxy_data_r4}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${RUNS_ROOT}/${BASE_RUN}/steps/save_release_text_core/hybrid_checkpoint/hybrid_checkpoint.gguf}"

KLFT_LR="${KLFT_LR:-1.0e-5}"
KLFT_EPOCHS="${KLFT_EPOCHS:-64}"
KLFT_MAX_STEPS="${KLFT_MAX_STEPS:-3000}"
KLFT_CHECKPOINT_EVERY="${KLFT_CHECKPOINT_EVERY:-1000}"
KLFT_DIST_PROXY_EVERY="${KLFT_DIST_PROXY_EVERY:-1000}"
KLFT_EVAL_EVERY="${KLFT_EVAL_EVERY:-500}"
KLFT_EVAL_MAX_BATCHES="${KLFT_EVAL_MAX_BATCHES:-16}"
KLFT_RUN_TAG="${KLFT_RUN_TAG:-release_lr1e5_dp1k_max3k}"

RUN_NAME="${RUN_NAME:-gemma4_e2b_it_k3_release_bf16_only_klft_data_r4_s4096_${KLFT_RUN_TAG}}"
CONFIG_DIR="${DATA_ROOT}/klft_configs_r4"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

mkdir -p "${CONFIG_DIR}"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}
  seed: 123

pipeline:
  - step: load
    name: load_k3_release_checkpoint
    use: gemma4_e2b_k3_release_checkpoint
  - step: optimize
    name: bf16_tail_klft
    use: bf16_tail_klft
  - step: materialize
    name: save_release_text_core
    use: save_release_text_core
  - step: load
    name: load_tuned_release_text_core_checkpoint
    use: gemma4_e2b_tuned_release_text_core_checkpoint
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_e2b_standard

load:
  gemma4_e2b_k3_release_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${BASE_CHECKPOINT}
      strict: true
  gemma4_e2b_tuned_release_text_core_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${RUNS_ROOT}/${RUN_NAME}/steps/save_release_text_core/hybrid_checkpoint/hybrid_checkpoint.gguf
      strict: true

optimize:
  bf16_tail_klft:
    loss: teacher_kl
    teacher_temperature: 1.0
    freeze_non_trainable: true
    parameter_patterns:
      - "per_layer_model_projection.weight"
      - "per_layer_projection_norm.weight"
      - "per_layer_input_gate.weight"
      - ".per_layer_projection.weight"
      - "post_per_layer_input_norm.weight"
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
      processor: none
    optimizer:
      name: adamw
      lr: ${KLFT_LR}
      weight_decay: 0.0
    scheduler:
      name: cosine
      min_lr_scale: 0.1
    epochs: ${KLFT_EPOCHS}
    max_steps: ${KLFT_MAX_STEPS}
    grad_clip_norm: 1.0
    l2_to_init: 1.0e-4
    log_every: 50
    eval_every: ${KLFT_EVAL_EVERY}
    eval_max_batches: ${KLFT_EVAL_MAX_BATCHES}
    checkpoint_every: ${KLFT_CHECKPOINT_EVERY}
    dist_proxy_eval:
      every: ${KLFT_DIST_PROXY_EVERY}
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
    data:
      dataset: json
      split: train
      data_files:
        - ${DATA_ROOT}/train/T_train4096_2048.jsonl
      n_samples: 4096
      seq_len: 2048
      sample_mode: row_views
      format: plain
    validation_data:
      dataset: json
      split: train
      data_files:
        - ${DATA_ROOT}/train/T_val512_2048.jsonl
      n_samples: 512
      seq_len: 2048
      sample_mode: row_views
      format: plain

materialize:
  save_release_text_core:
    save_packed_checkpoint: true
    packed_checkpoint_format: gguf
    exclude_tied_lm_head: false
    exclude_dense_state_keys:
      - lm_head.weight
    exclude_dense_state_prefixes:
      - model.audio_tower.
      - model.vision_tower.
      - model.embed_audio.
      - model.embed_vision.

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

echo "Base release checkpoint:"
echo "  ${BASE_CHECKPOINT}"
echo "KLFT config:"
echo "  ${CONFIG_PATH}"
echo "Run name:"
echo "  ${RUN_NAME}"

exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
