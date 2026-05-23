#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 <adapter_state.pt|checkpoint_dir> [tag]" >&2
  exit 2
fi

DATA_ROOT="/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4"
DEFAULT_RUNS_ROOT="/workspace/logs"
if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"

ADAPTER_INPUT="$1"
if [[ "${ADAPTER_INPUT}" == */adapter_state.pt ]]; then
  ADAPTER_STATE="${ADAPTER_INPUT}"
  DEFAULT_TAG="$(basename "$(dirname "${ADAPTER_INPUT}")")"
else
  ADAPTER_STATE="${ADAPTER_INPUT%/}/adapter_state.pt"
  DEFAULT_TAG="$(basename "${ADAPTER_INPUT%/}")"
fi
TAG="${2:-${DEFAULT_TAG}}"
TAG="${TAG//[^A-Za-z0-9_.-]/_}"

CONFIG_DIR="${DATA_ROOT}/best_mseclip_configs_r4"
mkdir -p "${CONFIG_DIR}"

BASE_RUN="gemma4_e2b_it_best_quant_compact_text_repack_dist_proxy_data_r4"
RUN_NAME="gemma4_e2b_it_quant_ple_tail_packed_scales_klft_${TAG}_materialized_dist_proxy_data_r4"
BASE_CHECKPOINT="${RUNS_ROOT}/${BASE_RUN}/steps/save_compact_text/hybrid_checkpoint/hybrid_checkpoint.gguf"
SAVED_CHECKPOINT="${RUNS_ROOT}/${RUN_NAME}/steps/save_checkpoint/hybrid_checkpoint/hybrid_checkpoint.gguf"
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
  - step: materialize
    name: save_checkpoint
    use: save_hybrid_gguf_from_adapter
  - step: load
    name: reload_saved_checkpoint
    use: gemma4_e2b_saved_quant_gguf_checkpoint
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
  gemma4_e2b_saved_quant_gguf_checkpoint:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: ${SAVED_CHECKPOINT}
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

materialize:
  save_hybrid_gguf_from_adapter:
    adapter_state_path: ${ADAPTER_STATE}
    adapter_state_strict: true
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
