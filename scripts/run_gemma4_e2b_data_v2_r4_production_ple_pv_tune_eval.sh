#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"
export TORSIONQUANT_DISABLE_TQDM="${TORSIONQUANT_DISABLE_TQDM:-1}"

BASE_RUN="${BASE_RUN:-gemma4_e2b_it_rco_honest_chatkl_requant_1p3gib_compact_text_core}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${RUNS_ROOT}/${BASE_RUN}/steps/save_compact_text/hybrid_checkpoint/hybrid_checkpoint.gguf}"

PV_LR="${PV_LR:-1.0e-5}"
PV_EPOCHS="${PV_EPOCHS:-32}"
PV_MAX_STEPS="${PV_MAX_STEPS:-500}"
PV_L2="${PV_L2:-1.0e-4}"
PV_CHECKPOINT_EVERY="${PV_CHECKPOINT_EVERY:-250}"
PV_DIST_PROXY_EVERY="${PV_DIST_PROXY_EVERY:-250}"
PV_EVAL_EVERY="${PV_EVAL_EVERY:-100}"
PV_EVAL_MAX_BATCHES="${PV_EVAL_MAX_BATCHES:-16}"
PV_RUN_TAG="${PV_RUN_TAG:-lr1e5_l2_1e4_s500_dp250}"

RUN_NAME="${RUN_NAME:-gemma4_e2b_it_rco_honest_chatkl_requant_1p3gib_ple_pv_tune_data_r4_${PV_RUN_TAG}}"
CONFIG_DIR="${DATA_ROOT}/ple_pv_tune_configs_r4"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

mkdir -p "${CONFIG_DIR}"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}
  seed: 123

pipeline:
  - step: load
    name: load_production_checkpoint
    use: gemma4_e2b_production_checkpoint
  - step: ple_aqlm_pv_tune
    name: tune_ple_aqlm_codebooks
    use: tune_ple_aqlm_codebooks
  - step: materialize
    name: save_pv_text_core
    use: save_pv_text_core
  - step: load
    name: load_pv_text_core_checkpoint
    use: gemma4_e2b_pv_text_core_checkpoint
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_e2b_standard
  - step: eval
    name: eval_ifeval
    use: lm_eval_ifeval
  - step: eval
    name: eval_mmlu_pro
    use: lm_eval_mmlu_pro

load:
  gemma4_e2b_production_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${BASE_CHECKPOINT}
      strict: true
  gemma4_e2b_pv_text_core_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${RUNS_ROOT}/${RUN_NAME}/steps/save_pv_text_core/hybrid_checkpoint/hybrid_checkpoint.gguf
      strict: true

ple_aqlm_pv_tune:
  tune_ple_aqlm_codebooks:
    target: model.language_model.embed_tokens_per_layer
    teacher_temperature: 1.0
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
      processor: none
    optimizer:
      name: adamw
      lr: ${PV_LR}
      weight_decay: 0.0
    max_steps: ${PV_MAX_STEPS}
    epochs: ${PV_EPOCHS}
    grad_clip_norm: 1.0
    l2_to_init: ${PV_L2}
    final_codebook_dtype: compute_dtype
    log_every: 25
    eval_every: ${PV_EVAL_EVERY}
    eval_max_batches: ${PV_EVAL_MAX_BATCHES}
    checkpoint_every: ${PV_CHECKPOINT_EVERY}
    dist_proxy_eval:
      every: ${PV_DIST_PROXY_EVERY}
      profile: e2b_standard
      data:
        prompt_dir: ${DATA_ROOT}/dist_proxy
        enable_thinking: false
      teacher_cache:
        enabled: true
        require_hit: true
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
  save_pv_text_core:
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
      require_hit: true
      dir: ${DATA_ROOT}/dist_proxy/teacher_cache
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda

  lm_eval_ifeval:
    method: lm_eval
    tasks:
      - ifeval
    batch_size: auto
    max_batch_size: 16
    add_bos_token: true
    apply_chat_template: true
    fewshot_as_multiturn: true
    enable_thinking: false
    gen_kwargs:
      until:
        - "<end_of_turn>"
        - "<turn|>"
        - "<eos>"
      max_gen_toks: 768
      do_sample: false

  lm_eval_mmlu_pro:
    method: lm_eval
    tasks:
      - leaderboard_mmlu_pro
    batch_size: auto
    max_batch_size: 8
    max_length: 8192
    add_bos_token: true
    apply_chat_template: true
    fewshot_as_multiturn: true
    enable_thinking: false
YAML

echo "Production checkpoint:"
echo "  ${BASE_CHECKPOINT}"
echo "PLE PV-tune config:"
echo "  ${CONFIG_PATH}"
echo "Run name:"
echo "  ${RUN_NAME}"

exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
