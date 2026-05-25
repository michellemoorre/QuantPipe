#!/usr/bin/env bash
set -euo pipefail

DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail/logs ] || [ -w /mount/mikhail/logs ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
CONFIG_DIR="${DATA_ROOT}/release_pack_configs_r4"
mkdir -p "${CONFIG_DIR}"

SOURCE_RUN="${SOURCE_RUN:-gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_gptq_qep_a05_rco_honest_chatkl_requant_1p3gib_w3gs32_kparamsq4_mseclip_checkpoint_full_eval_data_r4_rco_honest_chatkl_requant_1p3gib}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${RUNS_ROOT}/${SOURCE_RUN}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf}"

REPACK_RUN="${REPACK_RUN:-gemma4_e2b_it_rco_honest_chatkl_requant_1p3gib_compact_text_core}"
REPACK_DIR="${RUNS_ROOT}/${REPACK_RUN}"
REPACK_CHECKPOINT="${REPACK_CHECKPOINT:-${REPACK_DIR}/steps/save_compact_text/hybrid_checkpoint/hybrid_checkpoint.gguf}"
CONFIG_PATH="${CONFIG_DIR}/${REPACK_RUN}.yaml"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${REPACK_RUN}
  seed: 123

pipeline:
  - step: load
    name: load_source_checkpoint
    use: gemma4_e2b_source_checkpoint
  - step: materialize
    name: save_compact_text
    use: save_compact_text

load:
  gemma4_e2b_source_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${SOURCE_CHECKPOINT}
      strict: true

materialize:
  save_compact_text:
    save_packed_checkpoint: true
    packed_checkpoint_format: gguf
    exclude_tied_lm_head: true
    exclude_dense_state_keys:
      - lm_head.weight
    exclude_dense_state_prefixes:
      - model.audio_tower.
      - model.vision_tower.
      - model.embed_audio.
      - model.embed_vision.
YAML

echo "Source checkpoint:"
echo "  ${SOURCE_CHECKPOINT}"
echo "Compact text-core checkpoint:"
echo "  ${REPACK_CHECKPOINT}"
echo "Repack config:"
echo "  ${CONFIG_PATH}"

bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force

if [ -f "${REPACK_CHECKPOINT}" ]; then
  echo "Compact text-core GGUF written:"
  ls -lh "${REPACK_CHECKPOINT}" || true
  du -h "${REPACK_CHECKPOINT}" || true
fi
