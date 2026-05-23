#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"

SOURCE_RUN="gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_w3gs16_kparamsq4_mseclip_checkpoint_full_eval_data_r4_k3_sideq4_gs16"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${RUNS_ROOT}/${SOURCE_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"

RELEASE_RUN="${RELEASE_RUN:-gemma4_e2b_it_k3_release_text_core_dist_proxy_data_r4}"
RELEASE_DIR="${RUNS_ROOT}/${RELEASE_RUN}"
RELEASE_CHECKPOINT="${RELEASE_CHECKPOINT:-${RELEASE_DIR}/steps/save_release_text_core/hybrid_checkpoint/hybrid_checkpoint.gguf}"
CONFIG_DIR="${DATA_ROOT}/release_pack_configs_r4"
CONFIG_PATH="${CONFIG_DIR}/${RELEASE_RUN}.yaml"

mkdir -p "${CONFIG_DIR}"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RELEASE_RUN}
  seed: 123

pipeline:
  - step: load
    name: load_k3_full_checkpoint
    use: gemma4_e2b_k3_full_checkpoint
  - step: materialize
    name: save_release_text_core
    use: save_release_text_core
  - step: load
    name: load_release_text_core_checkpoint
    use: gemma4_e2b_release_text_core_checkpoint
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_e2b_standard

load:
  gemma4_e2b_k3_full_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${SOURCE_CHECKPOINT}
      strict: true
  gemma4_e2b_release_text_core_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${RELEASE_CHECKPOINT}
      strict: true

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

echo "Release checkpoint:"
echo "  ${RELEASE_CHECKPOINT}"
echo "Eval config:"
echo "  ${CONFIG_PATH}"

exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
