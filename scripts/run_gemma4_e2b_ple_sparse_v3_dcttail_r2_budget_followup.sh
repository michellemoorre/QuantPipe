#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_r2_budget_followup_configs}"
mkdir -p "$OUT_DIR"

python - "$OUT_DIR" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])


def schedule(base: int, bumps: dict[int, int]) -> list[int]:
    values = [base] * 18
    for block, value in bumps.items():
        values[block - 1] = value
    return values


TOP6 = [2, 3, 4, 6, 9, 12]
TOP10 = [2, 3, 4, 6, 9, 10, 11, 12, 15, 18]
TOP12 = [1, 2, 3, 4, 6, 9, 10, 11, 12, 14, 15, 18]

configs = [
    # Same candidate as the promising r2_s11top12 point, but coarser dict scales
    # should recover ~2.3 MiB and get the format under strict 250 MiB.
    ("r2_s11top12_dictg128_km30_seed123", {
        "num_sparse": 11,
        "coef_group_size": 11,
        "schedule": schedule(10, {block: 11 for block in TOP12}),
        "dict_group_size": 128,
    }),
    # Reduce two weakest top12 blocks while keeping fine dict scales.
    ("r2_s11top10_km30_seed123", {
        "num_sparse": 11,
        "coef_group_size": 11,
        "schedule": schedule(10, {block: 11 for block in TOP10}),
        "dict_group_size": 64,
    }),
    # Same support layout as above plus coarse dict scales as a smaller control.
    ("r2_s11top10_dictg128_km30_seed123", {
        "num_sparse": 11,
        "coef_group_size": 11,
        "schedule": schedule(10, {block: 11 for block in TOP10}),
        "dict_group_size": 128,
    }),
    # Same total extra support as top12(+1), but concentrated as +2 in the
    # strongest blocks. This is cheaper in q4 packing because s=12 remains one
    # extra packed byte only for six layer-pairs instead of twelve.
    ("r2_s12top6_km30_seed123", {
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6}),
        "dict_group_size": 64,
    }),
    ("r2_s12top6_dictg128_km30_seed123", {
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6}),
        "dict_group_size": 128,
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
    num_sparse: {cfg["num_sparse"]}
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
    dct_lowband_r: 2
    quant_4bit: true
    quantization_mode: symmetric
    symmetric_scale_iters: 2
    dict_group_size: {cfg["dict_group_size"]}
    coef_group_size: {cfg["coef_group_size"]}
    fixed_coef_group_size: 2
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
print(f"Generated {len(configs)} r2 budget follow-up configs in {out_dir}")
PY

while IFS= read -r config; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done < "$OUT_DIR/run_order.txt"
