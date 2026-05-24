#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_embed_head_llamak_ablation.sh <input|head|tied> <2|3|4>}"
BIT="${2:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_embed_head_llamak_ablation.sh <input|head|tied> <2|3|4>}"
case "${TARGET}" in
  input|head|tied) ;;
  *)
    echo "Unsupported target: ${TARGET}. Expected input, head, or tied." >&2
    exit 2
    ;;
esac
case "${BIT}" in
  2|3|4) ;;
  *)
    echo "Unsupported bit width: ${BIT}. Expected 2, 3, or 4." >&2
    exit 2
    ;;
esac

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
CONFIG_DIR="${DATA_ROOT}/embed_head_llamak_ablation_configs_r4"
RUN_NAME="gemma4_e2b_it_bf16_${TARGET}_llamak_w${BIT}gs16_kparamsq4_dist_proxy_data_r4"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"
mkdir -p "${CONFIG_DIR}"

if [ "${TARGET}" = "head" ]; then
  INCLUDE_PATTERNS='      - "lm_head"'
  EXTRA_PATTERNS=''
  EXCLUDE_LM_HEAD="false"
else
  INCLUDE_PATTERNS='      - "model.language_model.embed_tokens"'
  EXTRA_PATTERNS='    extra_weight_module_patterns:
      - "model.language_model.embed_tokens"'
  EXCLUDE_LM_HEAD="true"
fi

TIE_STEP=""
if [ "${TARGET}" = "tied" ]; then
  TIE_STEP='  - step: transform
    name: tie_lm_head_to_quantized_input_embeddings
    use: tie_lm_head_to_quantized_input_embeddings'
fi

TIE_CONFIG=""
if [ "${TARGET}" = "tied" ]; then
  TIE_CONFIG='  tie_lm_head_to_quantized_input_embeddings:
    method: tie_lm_head_to_input_embeddings'
fi

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: transform
    name: detach_lm_head
    use: detach_lm_head
  - step: quantize
    name: ${TARGET}_llamak_w${BIT}gs16_kparamsq4
    use: ${TARGET}_llamak_w${BIT}gs16_kparamsq4
${TIE_STEP}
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

transform:
  detach_lm_head:
    method: detach_lm_head
${TIE_CONFIG}

quantize:
  ${TARGET}_llamak_w${BIT}gs16_kparamsq4:
    backend: torch
    method: llama_k
    include_module_patterns:
${INCLUDE_PATTERNS}
${EXTRA_PATTERNS}
    exclude_lm_head: ${EXCLUDE_LM_HEAD}
    weights:
      type: int
      n_bit: ${BIT}
      symmetric: false
      granularity:
        type: block
        axis: 0
        block_size: 16
    imatrix:
      enabled: false
    k_quant:
      weight_mode: llama
      n_steps: 16
      row_chunk_size: 128
      scale_quantization: true
      superblock_size: 256
      side_q_bits: 4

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
      require_hit: true
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
YAML

echo "Running ${TARGET} llama-k W${BIT} smoke:"
echo "  config=${CONFIG_PATH}"
echo "  group_size=16 side_q_bits=4 superblock_size=256"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
