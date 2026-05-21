#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_seed_quality_configs}"
mkdir -p "$OUT_DIR"

python - "$OUT_DIR" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])

S10 = [10] * 18

configs = {
    # Exploit seed sensitivity found by seed123.
    "s10_refit1_km20_seed7": {
        "seed": 7,
        "kmeans_iters": 20,
        "support_top_m": 1,
    },
    "s10_refit1_km20_seed17": {
        "seed": 17,
        "kmeans_iters": 20,
        "support_top_m": 1,
    },
    "s10_refit1_km20_seed73": {
        "seed": 73,
        "kmeans_iters": 20,
        "support_top_m": 1,
    },
    "s10_refit1_km20_seed151": {
        "seed": 151,
        "kmeans_iters": 20,
        "support_top_m": 1,
    },
    "s10_refit1_km20_seed211": {
        "seed": 211,
        "kmeans_iters": 20,
        "support_top_m": 1,
    },
    # Reuse the best known seed with more dictionary-training iterations.
    "s10_refit1_km30_seed123": {
        "seed": 123,
        "kmeans_iters": 30,
        "support_top_m": 1,
    },
    "s10_refit1_km40_seed123": {
        "seed": 123,
        "kmeans_iters": 40,
        "support_top_m": 1,
    },
    # Small exact support-candidate refit. topM16 was bad; topM2 is a softer probe.
    "s10_refit1_km20_seed123_topm2": {
        "seed": 123,
        "kmeans_iters": 20,
        "support_top_m": 2,
    },
}

for name, cfg in configs.items():
    schedule_text = ", ".join(str(value) for value in S10)
    run_name = (
        "gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_r4_k16k_"
        f"{name}_g1_l2_l2score_idx14_dist_proxy_light"
    )
    step_name = (
        "ple_sparse_v3_dcttail_r4_k16k_"
        f"{name}_g1_l2_l2score_idx14"
    )
    path = out_dir / f"{run_name}.yaml"
    path.write_text(
        f"""run:
  name: {run_name}
  seed: {cfg["seed"]}

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: ple_sparse_coding
    name: {step_name}
    use: {step_name}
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
  {step_name}:
    target: model.language_model.embed_tokens_per_layer
    num_atoms: 16384
    num_sparse: 10
    num_sparse_by_support_block: [{schedule_text}]
    num_groups: 1
    support_block_layers: 2
    shared_support_score: l2
    support_candidate_top_m: {cfg["support_top_m"]}
    index_storage_bits: auto
    kmeans_iters: {cfg["kmeans_iters"]}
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
""",
        encoding="utf-8",
    )

print(f"Generated {len(configs)} seed-quality configs in {out_dir}")
PY

for config in "$OUT_DIR"/*.yaml; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done
