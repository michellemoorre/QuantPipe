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
KLFT_LR="${KLFT_LR:-2.0e-7}"
KLFT_EPOCHS="${KLFT_EPOCHS:-64}"
KLFT_MAX_STEPS="${KLFT_MAX_STEPS:-4000}"
KLFT_CHECKPOINT_EVERY="${KLFT_CHECKPOINT_EVERY:-1000}"
KLFT_DIST_PROXY_EVERY="${KLFT_DIST_PROXY_EVERY:-1000}"
KLFT_RUN_TAG="${KLFT_RUN_TAG:-lr2e7_dp1k_max4k}"

RUN_NAME="gemma4_e2b_it_ple_tail_bf16_only_klft_data_r4_s4096_${KLFT_RUN_TAG}"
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
  - step: optimize
    name: ple_tail_bf16_only_klft
    use: ple_tail_bf16_only_klft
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

optimize:
  ple_tail_bf16_only_klft:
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
    eval_every: 500
    eval_max_batches: 16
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
