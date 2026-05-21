#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/gemma4_e2b_quant_init_configs}"
mkdir -p "$OUT_DIR"

VARIANTS_VALUE="${VARIANTS:-gptq,gptq_qep_a04,gptq_qep_a05,gptaq,gptaq_rescomp}"
PROFILE_VALUE="${PROFILE:-light}"
SAVE_PAYLOAD_VALUE="${SAVE_PAYLOAD:-true}"
FORCE_VALUE="${FORCE:-true}"
RUN_SUITE_VALUE="${RUN_SUITE:-false}"

python - "$OUT_DIR" "$VARIANTS_VALUE" "$PROFILE_VALUE" "$SAVE_PAYLOAD_VALUE" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])
variants = [item.strip() for item in sys.argv[2].split(",") if item.strip()]
profile = sys.argv[3]
save_payload = sys.argv[4].strip().lower() in {"1", "true", "yes", "y"}

variant_configs = {
    "gptq": {
        "tag": "gptq",
        "gptq_extra": "",
    },
    "gptq_qep_a04": {
        "tag": "gptq_qep_a04",
        "gptq_extra": "      qep:\n        alpha: 0.4\n        reference: layer_fp\n",
    },
    "gptq_qep_a05": {
        "tag": "gptq_qep_a05",
        "gptq_extra": "      qep:\n        alpha: 0.5\n        reference: layer_fp\n",
    },
    "gptaq": {
        "tag": "gptaq",
        "gptq_extra": "      variant: gptaq\n      gptaq_alpha: 0.25\n",
    },
    "gptaq_rescomp": {
        "tag": "gptaq_rescomp",
        "gptq_extra": (
            "      variant: gptaq_rescomp\n"
            "      gptaq_alpha: 0.25\n"
            "      rescomp_alpha: 0.25\n"
        ),
    },
}

unknown = sorted(set(variants).difference(variant_configs))
if unknown:
    raise SystemExit(f"Unknown variants: {unknown}")

paths: list[Path] = []
for variant in variants:
    item = variant_configs[variant]
    tag = item["tag"]
    run_name = f"gemma4_e2b_it_bf16_ple_aqlm_robust_rho025_{tag}_q4gs64_checkpoint_dist_proxy_{profile}"
    ple_step = "ple_aqlm_robust_rho025_g8_k128_m1"
    quant_step = f"{tag}_q4gs64"
    path = out_dir / f"{run_name}.yaml"
    paths.append(path)
    path.write_text(
        f"""run:
  name: {run_name}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
  - step: ple_aqlm_coding
    name: {ple_step}
    use: {ple_step}
  - step: quantize
    name: {quant_step}
    use: {quant_step}
  - step: materialize
    name: save_checkpoint
    use: save_model_state
  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_{profile}

load:
  gemma4_e2b_it_bf16:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto

ple_aqlm_coding:
  {ple_step}:
    target: model.language_model.embed_tokens_per_layer
    group_size: 8
    num_codes: 128
    stages: 1
    assignment: greedy
    beam_size: 1
    train_tokens: 0
    train_token_source: positive_weight
    aqlm_refit_iters: 1
    kmeans_iters: 4
    kmeans_chunk: 4096
    assign_chunk: 4096
    row_weighting: calibration_view
    row_weight_view_file: /workspace/logs/calibration-data/gemma4_ultimate_v0/views/U_random256_5120.jsonl
    row_weight_max_records: 256
    row_weight_power: 1.0
    row_weight_clip: 30
    row_weight_smoothing: 0.0
    objective_weighting: robust_empirical_fisher_group
    objective_weight_clip: 30
    objective_weight_power: 1.0
    objective_metric_shrinkage: 0.25
    objective_metric_eig_floor: 0.0
    objective_metric_eig_ceil: 0.0
    objective_metric_identity_mix: 0.0
    objective_weight_shards: 8
    objective_weight_trim_fraction: 0.125
    objective_weight_trace_normalize: true
    objective_weight_shard_eig_floor: 0.05
    objective_weight_shard_eig_ceil: 10
    objective_weight_profile: light
    objective_weight_max_records: 256
    objective_weight_max_batches: 8
    objective_weight_seq_len: 512
    objective_weight_batch_size: 1
    objective_weight_samples: 1
    objective_weight_temperature: 1.0
    objective_weight_seed: 123
    materialize_for_eval: true
    materialize_token_chunk: 4096
    pv_tune: false
    reconstruction_sample_tokens: 2048
    save_payload: {str(save_payload).lower()}
    verbose: false

quantize:
  {quant_step}:
    backend: torch
    method: gptq
    exclude_lm_head: true
    include_module_patterns:
      - "model.language_model.*"
    extra_weight_module_patterns:
      - "model.language_model.embed_tokens"
    exclude_module_patterns:
      - "model.language_model.embed_tokens_per_layer"
      - "model.language_model.per_layer_model_projection"
      - "model.language_model.per_layer_projection_norm"
      - "model.language_model.layers.*.per_layer_input_gate"
      - "model.language_model.layers.*.per_layer_projection"
      - "model.language_model.layers.*.post_per_layer_input_norm"
    protected_module_patterns:
      - "model.language_model.embed_tokens_per_layer"
      - "model.language_model.per_layer_model_projection"
      - "model.language_model.per_layer_projection_norm"
      - "model.language_model.layers.*.per_layer_input_gate"
      - "model.language_model.layers.*.per_layer_projection"
      - "model.language_model.layers.*.post_per_layer_input_norm"
    require_protected_module_match: true
    weights:
      type: int
      n_bit: 4
      symmetric: false
      granularity:
        type: block
        axis: 0
        block_size: 64
    gptq:
      blocksize: 128
      percdamp: 0.01
      mse: false
      hessian_device: module
      cache_device: cpu
      rtn_row_chunk_size: 128
      sequential_groups: true
      fallback_rtn_backend: llama_k
{item["gptq_extra"]}    k_quant:
      weight_mode: llama
      n_steps: 16
      scale_quantization: true
      superblock_size: 256
      row_chunk_size: 128
    data:
      dataset: text
      split: train
      data_files:
        - https://gist.githubusercontent.com/bartowski1182/82ae9b520227f57d79ba04add13d0d0d/raw/calibration_datav5.txt
      n_samples: 141
      seq_len: 5120
      sample_mode: joined_chunks
      format: plain

materialize:
  save_model_state:
    save_model_state: true

eval:
  dist_proxy_{profile}:
    method: distribution_proxy
    profile: {profile}
    teacher:
      hf_id: google/gemma-4-E2B-it
      dtype: bfloat16
      device: cuda
""",
        encoding="utf-8",
    )

(out_dir / "run_order.txt").write_text("\n".join(str(path) for path in paths) + "\n", encoding="utf-8")
print(f"Generated {len(paths)} configs in {out_dir}")
for path in paths:
    print(path)
PY

if [ "${RUN_SUITE_VALUE}" != "true" ]; then
  echo "Config generation only. Set RUN_SUITE=true to execute the generated configs."
  exit 0
fi

while IFS= read -r config; do
  if [ "${FORCE_VALUE}" = "true" ]; then
    bash scripts/run_thestage_pipeline.sh "$config" --force
  else
    bash scripts/run_thestage_pipeline.sh "$config"
  fi
done < "$OUT_DIR/run_order.txt"
