#!/usr/bin/env bash
set -euo pipefail

BIT="${1:?Usage: bash scripts/run_gemma4_e2b_data_v2_r4_tied_embed_llamak_bits.sh <2|3|4>}"
case "${BIT}" in
  2|3|4) ;;
  *)
    echo "Unsupported bit width: ${BIT}. Expected 2, 3, or 4." >&2
    exit 2
    ;;
esac

DATA_ROOT="${DATA_ROOT:-/workspace/logs/calibration-data/gemma4_e2b_data_v2_r4}"
RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-/workspace/logs}"
CONFIG_DIR="${DATA_ROOT}/tied_embed_llamak_configs_r4"
RUN_NAME="gemma4_e2b_it_bf16_tied_embed_llamak_w${BIT}gs16_kparamsq4_dist_proxy_data_r4"
CONFIG_PATH="${CONFIG_DIR}/${RUN_NAME}.yaml"

export TORSIONQUANT_RUNS_ROOT="${RUNS_ROOT}"
mkdir -p "${CONFIG_DIR}"

cat > "${CONFIG_PATH}" <<YAML
run:
  name: ${RUN_NAME}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: quantize
    name: tied_embed_llamak_w${BIT}gs16_kparamsq4
    use: tied_embed_llamak_w${BIT}gs16_kparamsq4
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

quantize:
  tied_embed_llamak_w${BIT}gs16_kparamsq4:
    backend: torch
    method: llama_k
    include_module_patterns:
      - "model.language_model.embed_tokens"
    extra_weight_module_patterns:
      - "model.language_model.embed_tokens"
    exclude_lm_head: true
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

echo "Running tied embed/lm_head llama-k W${BIT} smoke:"
echo "  config=${CONFIG_PATH}"
echo "  group_size=16 side_q_bits=4 superblock_size=256"
exec bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
