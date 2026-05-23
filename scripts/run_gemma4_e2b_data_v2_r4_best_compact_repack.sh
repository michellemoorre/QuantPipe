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

SOURCE_RUN="gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs32_kparams_mseclip_checkpoint_full_eval_data_r4"
COMPACT_RUN="gemma4_e2b_it_best_quant_compact_text_repack_dist_proxy_data_r4"
SOURCE_CHECKPOINT="${RUNS_ROOT}/${SOURCE_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf"
COMPACT_CHECKPOINT="${RUNS_ROOT}/${COMPACT_RUN}/steps/save_compact_text/hybrid_checkpoint/hybrid_checkpoint.gguf"
CONFIG_PATH="${CONFIG_DIR}/${COMPACT_RUN}.yaml"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${COMPACT_RUN}
  seed: 123

pipeline:
  - step: load
    name: load_full_hybrid_checkpoint
    use: gemma4_e2b_full_hybrid_checkpoint
  - step: materialize
    name: save_compact_text
    use: save_compact_text_hybrid_gguf
  - step: load
    name: load_compact_text_checkpoint
    use: gemma4_e2b_compact_text_checkpoint
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_e2b_standard

load:
  gemma4_e2b_full_hybrid_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${SOURCE_CHECKPOINT}
      strict: true
  gemma4_e2b_compact_text_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${COMPACT_CHECKPOINT}
      strict: true

materialize:
  save_compact_text_hybrid_gguf:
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

exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
