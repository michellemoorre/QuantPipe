#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_lowband_support_trade_configs}"
mkdir -p "$OUT_DIR"

python - "$OUT_DIR" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])


def schedule_with_extra(blocks: list[int]) -> list[int]:
    values = [10] * 18
    for block in blocks:
        values[block - 1] = 11
    return values


TOP6_KL = [2, 3, 4, 6, 9, 12]
TOP8_KL = [2, 3, 4, 6, 9, 10, 11, 12]
TOP12_KL = [1, 2, 3, 4, 6, 9, 10, 11, 12, 14, 15, 18]
ALL_BLOCKS = list(range(1, 19))

configs = [
    # r3 saves one lowband q4 coefficient per token-layer; spend it on the
    # historically strongest support blocks.
    ("r3_s11top6_km30_seed123", {
        "dct_lowband_r": 3,
        "fixed_coef_group_size": 3,
        "schedule": schedule_with_extra(TOP6_KL),
        "dict_group_size": 64,
    }),
    # Coarser dictionary scales buy enough storage for a slightly wider r3 top-block schedule.
    ("r3_s11top8_dictg128_km30_seed123", {
        "dct_lowband_r": 3,
        "fixed_coef_group_size": 3,
        "schedule": schedule_with_extra(TOP8_KL),
        "dict_group_size": 128,
    }),
    # r2 frees enough fixed-lowband budget for a broad selected s11 schedule.
    ("r2_s11top12_km30_seed123", {
        "dct_lowband_r": 2,
        "fixed_coef_group_size": 2,
        "schedule": schedule_with_extra(TOP12_KL),
        "dict_group_size": 64,
    }),
    # Extreme control: mostly sparse tail, one lowband coefficient, all blocks at s11.
    ("r1_s11all_km30_seed123", {
        "dct_lowband_r": 1,
        "fixed_coef_group_size": 1,
        "schedule": schedule_with_extra(ALL_BLOCKS),
        "dict_group_size": 64,
    }),
]

run_list = []
for name, cfg in configs:
    schedule_text = ", ".join(str(value) for value in cfg["schedule"])
    run_name = (
        "gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_"
        f"{name}_k16k_g1_l2_l2score_idx14_dist_proxy_light"
    )
    step_name = (
        "ple_sparse_v3_dcttail_"
        f"{name}_k16k_g1_l2_l2score_idx14"
    )
    path = out_dir / f"{run_name}.yaml"
    run_list.append(path)
    path.write_text(
        f"""run:
  name: {run_name}
  seed: 123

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
    num_sparse: 11
    num_sparse_by_support_block: [{schedule_text}]
    num_groups: 1
    support_block_layers: 2
    shared_support_score: l2
    support_candidate_top_m: 1
    index_storage_bits: auto
    kmeans_iters: 30
    kmeans_chunk: 2048
    omp_batch: 512
    dictionary_refit_iters: 1
    dictionary_refit_batch: 512
    prenorm: true
    fold_prenorm: true
    fixed_basis: none
    transform_domain: dct_tail
    dct_lowband_r: {cfg["dct_lowband_r"]}
    quant_4bit: true
    quantization_mode: symmetric
    symmetric_scale_iters: 2
    dict_group_size: {cfg["dict_group_size"]}
    coef_group_size: 11
    fixed_coef_group_size: {cfg["fixed_coef_group_size"]}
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

manifest = out_dir / "run_order.txt"
manifest.write_text("\n".join(str(path) for path in run_list) + "\n", encoding="utf-8")
print(f"Generated {len(configs)} lowband/support trade configs in {out_dir}")
PY

while IFS= read -r config; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done < "$OUT_DIR/run_order.txt"
