#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4"
DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"

CONFIG_DIR="${DATA_ROOT}/best_mseclip_configs_r4"
mkdir -p "${CONFIG_DIR}"

BASE_RUN="gemma4_e2b_it_best_quant_compact_text_repack_dist_proxy_data_r4"
RUN_NAME="gemma4_e2b_it_quant_ple_tail_packed_scales_klft_data_r4_s4096_lr2e7_dp1k_max4k"
BASE_CHECKPOINT="${RUNS_ROOT}/${BASE_RUN}/steps/save_compact_text/hybrid_checkpoint/hybrid_checkpoint.gguf"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}
  seed: 123

pipeline:
  - step: load
    name: load_best_quant_gguf_checkpoint
    use: gemma4_e2b_best_quant_gguf_checkpoint
  - step: packed_scale_training
    name: embed_lm_head_packed_scales
    use: embed_lm_head_packed_scales
  - step: optimize
    name: ple_tail_packed_scales_klft
    use: ple_tail_packed_scales_klft
  - step: materialize
    name: save_checkpoint
    use: save_hybrid_gguf
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_e2b_standard

load:
  gemma4_e2b_best_quant_gguf_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${BASE_CHECKPOINT}
      strict: true

packed_scale_training:
  embed_lm_head_packed_scales:
    input_module: model.language_model.embed_tokens
    lm_head_module: lm_head
    payload_module: model.language_model.embed_tokens
    packed_checkpoint_path: auto
    train_scale_d: true
    train_min_d: true
    storage_dtype: bfloat16
    drop_lm_head_payload: true
    lr: 2.0e-7
    weight_decay: 0.0

optimize:
  ple_tail_packed_scales_klft:
    loss: teacher_kl
    teacher_temperature: 1.0
    freeze_non_trainable: true
    parameter_patterns:
      - "per_layer_model_projection.weight"
      - "per_layer_projection_norm.weight"
      - "per_layer_input_gate.weight"
      - ".per_layer_projection.weight"
      - "post_per_layer_input_norm.weight"
    manager_param_groups:
      - packed_scale_training
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
      processor: none
    optimizer:
      name: adamw
      lr: 2.0e-7
      weight_decay: 0.0
    scheduler:
      name: cosine
      min_lr_scale: 0.1
    epochs: 64
    max_steps: 4000
    grad_clip_norm: 1.0
    l2_to_init: 1.0e-4
    log_every: 50
    eval_every: 500
    eval_max_batches: 16
    checkpoint_every: 1000
    dist_proxy_eval:
      every: 1000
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
  save_hybrid_gguf:
    save_packed_checkpoint: true
    packed_checkpoint_format: gguf
    exclude_tied_lm_head: true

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

exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
