#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/ple_sparse_r2_quality_followup_configs}"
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

configs = [
    # One extra +2 block is still strict <250 MiB with active coefficient payload packing.
    ("r2_s12top7add10_km30_seed123", {
        "seed": 123,
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6 + [10]}),
        "dict_group_size": 64,
        "support_candidate_top_m": 1,
    }),
    ("r2_s12top7add11_km30_seed123", {
        "seed": 123,
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6 + [11]}),
        "dict_group_size": 64,
        "support_candidate_top_m": 1,
    }),
    ("r2_s12top7add15_km30_seed123", {
        "seed": 123,
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6 + [15]}),
        "dict_group_size": 64,
        "support_candidate_top_m": 1,
    }),
    ("r2_s12top7add18_km30_seed123", {
        "seed": 123,
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6 + [18]}),
        "dict_group_size": 64,
        "support_candidate_top_m": 1,
    }),
    # Seed controls: previous sweeps showed seed can move KL at nearly fixed relMSE.
    ("r2_s11top10_km30_seed777", {
        "seed": 777,
        "num_sparse": 11,
        "coef_group_size": 11,
        "schedule": schedule(10, {block: 11 for block in TOP10}),
        "dict_group_size": 64,
        "support_candidate_top_m": 1,
    }),
    ("r2_s12top6_km30_seed777", {
        "seed": 777,
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6}),
        "dict_group_size": 64,
        "support_candidate_top_m": 1,
    }),
    # Exact candidate rescoring controls. These are slower but test whether
    # local greedy support selection is the remaining bottleneck.
    ("r2_s11top10_km30_seed123_topm2", {
        "seed": 123,
        "num_sparse": 11,
        "coef_group_size": 11,
        "schedule": schedule(10, {block: 11 for block in TOP10}),
        "dict_group_size": 64,
        "support_candidate_top_m": 2,
    }),
    ("r2_s12top6_km30_seed123_topm2", {
        "seed": 123,
        "num_sparse": 12,
        "coef_group_size": 12,
        "schedule": schedule(10, {block: 12 for block in TOP6}),
        "dict_group_size": 64,
        "support_candidate_top_m": 2,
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
    num_sparse: {cfg["num_sparse"]}
    num_sparse_by_support_block: [{schedule_text}]
    num_groups: 1
    support_block_layers: 2
    shared_support_score: l2
    support_candidate_top_m: {cfg["support_candidate_top_m"]}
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
print(f"Generated {len(configs)} r2 quality follow-up configs in {out_dir}")
PY

while IFS= read -r config; do
  bash scripts/run_thestage_pipeline.sh "$config" --force
done < "$OUT_DIR/run_order.txt"
