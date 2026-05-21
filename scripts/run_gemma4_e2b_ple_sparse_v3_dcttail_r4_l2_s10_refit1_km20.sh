#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_s10_refit1_km20_config}"
mkdir -p "$OUT_DIR"

CONFIG="$OUT_DIR/gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_r4_k16k_s10_refit1_km20_g1_l2_l2score_idx14_dist_proxy_light.yaml"

cat > "$CONFIG" <<'YAML'
run:
  name: gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_r4_k16k_s10_refit1_km20_g1_l2_l2score_idx14_dist_proxy_light
  seed: 42

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: ple_sparse_coding
    name: ple_sparse_v3_dcttail_r4_k16k_s10_refit1_km20_g1_l2_l2score_idx14
    use: ple_sparse_v3_dcttail_r4_k16k_s10_refit1_km20_g1_l2_l2score_idx14
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_light

load:
  gemma4_e2b_it_bf16:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto

ple_sparse_coding:
  ple_sparse_v3_dcttail_r4_k16k_s10_refit1_km20_g1_l2_l2score_idx14:
    target: model.language_model.embed_tokens_per_layer
    num_atoms: 16384
    num_sparse: 10
    num_sparse_by_support_block: [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    num_groups: 1
    support_block_layers: 2
    shared_support_score: l2
    index_storage_bits: auto
    kmeans_iters: 20
    kmeans_chunk: 2048
    omp_batch: 512
    dictionary_refit_iters: 1
    dictionary_refit_batch: 512
    prenorm: true
    fold_prenorm: true
    fixed_basis: none
    transform_domain: dct_tail
    dct_lowband_r: 4
    quant_4bit: true
    quantization_mode: symmetric
    symmetric_scale_iters: 2
    dict_group_size: 64
    coef_group_size: 10
    fixed_coef_group_size: 4
    reconstruction_sample_tokens: 2048
    save_payload: false
    verbose: true

eval:
  dist_proxy_light:
    method: distribution_proxy
    profile: light
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
YAML

bash scripts/run_thestage_pipeline.sh "$CONFIG" --force
