#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_top9kl_swap_configs}"
mkdir -p "$OUT_DIR"

python - "$OUT_DIR" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])

# Local interaction checks around the measured top9kl schedule:
# top9kl = selected support blocks {2,3,4,6,9,10,11,12,15}.
# Each schedule keeps exactly nine upgraded blocks, so storage stays in the
# same strict-sub-250 MiB class as top9kl.
schedules = {
    "swap15to18": [9, 10, 10, 10, 9, 10, 9, 9, 10, 10, 10, 10, 9, 9, 9, 9, 9, 10],
    "swap15to01": [10, 10, 10, 10, 9, 10, 9, 9, 10, 10, 10, 10, 9, 9, 9, 9, 9, 9],
    "swap15to14": [9, 10, 10, 10, 9, 10, 9, 9, 10, 10, 10, 10, 9, 10, 9, 9, 9, 9],
    "swap12to01": [10, 10, 10, 10, 9, 10, 9, 9, 10, 10, 10, 9, 9, 9, 10, 9, 9, 9],
    "swap12_15to01_18": [10, 10, 10, 10, 9, 10, 9, 9, 10, 10, 10, 9, 9, 9, 9, 9, 9, 10],
    "swap03_15to01_18": [10, 10, 9, 10, 9, 10, 9, 9, 10, 10, 10, 10, 9, 9, 9, 9, 9, 10],
}

for name, schedule in schedules.items():
    schedule_text = ", ".join(str(value) for value in schedule)
    run_name = (
        "gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_r4_k16k_"
        f"{name}_g1_l2_l2score_idx14_dictg32_dist_proxy_light"
    )
    step_name = (
        "ple_sparse_v3_dcttail_r4_k16k_"
        f"{name}_g1_l2_l2score_idx14_dictg32"
    )
    path = out_dir / f"{run_name}.yaml"
    path.write_text(
        f"""run:
  name: {run_name}
  seed: 42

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
    index_storage_bits: auto
    kmeans_iters: 10
    kmeans_chunk: 2048
    omp_batch: 512
    prenorm: true
    fold_prenorm: true
    fixed_basis: none
    transform_domain: dct_tail
    dct_lowband_r: 4
    quant_4bit: true
    quantization_mode: symmetric
    symmetric_scale_iters: 2
    dict_group_size: 32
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

print(f"Generated {len(schedules)} top9kl-swap configs in {out_dir}")
PY

for config in "$OUT_DIR"/*.yaml; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done
