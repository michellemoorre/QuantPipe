#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/gemma4_e2b_partial_block_quant_configs}"
mkdir -p "$OUT_DIR"

RUN_SUITE_VALUE="${RUN_SUITE:-false}"
FORCE_VALUE="${FORCE:-true}"
VARIANT_VALUE="${VARIANT:-gptq_qep_a05}"
LAYER_IDS_VALUE="${LAYER_IDS:-0,1,2,3}"
SAVE_PAYLOAD_VALUE="${SAVE_PAYLOAD:-false}"
W_BITS_VALUE="${W_BITS:-3}"
W_GROUPSIZE_VALUE="${W_GROUPSIZE:-32}"
GPTQ_MSE_VALUE="${GPTQ_MSE:-${GPTQ_W_CLIP:-false}}"
GPTQ_K_PARAM_QUANT_VALUE="${GPTQ_K_PARAM_QUANT:-true}"
GPTQ_OBR_ORDER_VALUE="${GPTQ_OBR_ORDER:-false}"
GPTQ_OBR_ORDER_ALPHA_VALUE="${GPTQ_OBR_ORDER_ALPHA:-0.5}"
GPTQ_OBR_ORDER_SELECTION_VALUE="${GPTQ_OBR_ORDER_SELECTION:-hessian_error}"
GPTQ_OBR_ORDER_DIRECTION_VALUE="${GPTQ_OBR_ORDER_DIRECTION:-high_first}"
GPTQ_OBR_QUANT_CORRECTION_VALUE="${GPTQ_OBR_QUANT_CORRECTION:-false}"
GPTQ_OBR_ALPHA_VALUE="${GPTQ_OBR_ALPHA:-0.5}"
GPTQ_OBR_BETA_VALUE="${GPTQ_OBR_BETA:-0.5}"
GPTQ_OBR_SWEEPS_VALUE="${GPTQ_OBR_SWEEPS:-1}"
GPTQ_OBR_SELECTION_VALUE="${GPTQ_OBR_SELECTION:-hessian_error}"
GPTQ_OBR_SIGN_VALUE="${GPTQ_OBR_SIGN:-auto}"
GPTQ_GAUGE_VALUE="${GPTQ_GAUGE:-none}"
GPTQ_GAUGE_BETA_VALUE="${GPTQ_GAUGE_BETA:-0.5}"
GPTQ_GAUGE_CLIP_VALUE="${GPTQ_GAUGE_CLIP:-2.0}"
GPTQ_GAUGE_NORMALIZE_VALUE="${GPTQ_GAUGE_NORMALIZE:-group_median}"
GPTQ_GAUGE_GROUPSIZE_VALUE="${GPTQ_GAUGE_GROUPSIZE:-${W_GROUPSIZE_VALUE}}"
GPTQ_GAUGE_PERM_KIND_VALUE="${GPTQ_GAUGE_PERM_KIND:-down_col_norm_balanced}"
GPTQ_GAUGE_NORM_MODE_VALUE="${GPTQ_GAUGE_NORM_MODE:-reverse}"
QUANTIZE_TOKEN_EMBED_VALUE="${QUANTIZE_TOKEN_EMBED:-false}"
MATERIALIZE_VALUE="${MATERIALIZE:-false}"
USE_PLE_AQLM_VALUE="${USE_PLE_AQLM:-true}"

python - "$OUT_DIR" "$VARIANT_VALUE" "$LAYER_IDS_VALUE" "$SAVE_PAYLOAD_VALUE" "$W_BITS_VALUE" "$W_GROUPSIZE_VALUE" "$GPTQ_K_PARAM_QUANT_VALUE" "$GPTQ_OBR_ORDER_VALUE" "$GPTQ_OBR_ORDER_ALPHA_VALUE" "$GPTQ_OBR_ORDER_SELECTION_VALUE" "$GPTQ_OBR_ORDER_DIRECTION_VALUE" "$GPTQ_OBR_QUANT_CORRECTION_VALUE" "$GPTQ_OBR_ALPHA_VALUE" "$GPTQ_OBR_BETA_VALUE" "$GPTQ_OBR_SWEEPS_VALUE" "$GPTQ_OBR_SELECTION_VALUE" "$GPTQ_OBR_SIGN_VALUE" "$GPTQ_GAUGE_VALUE" "$GPTQ_GAUGE_BETA_VALUE" "$GPTQ_GAUGE_CLIP_VALUE" "$GPTQ_GAUGE_NORMALIZE_VALUE" "$GPTQ_GAUGE_GROUPSIZE_VALUE" "$GPTQ_GAUGE_PERM_KIND_VALUE" "$GPTQ_GAUGE_NORM_MODE_VALUE" "$QUANTIZE_TOKEN_EMBED_VALUE" "$MATERIALIZE_VALUE" "$USE_PLE_AQLM_VALUE" "$GPTQ_MSE_VALUE" <<'PY'
from __future__ import annotations

from pathlib import Path
import sys

out_dir = Path(sys.argv[1])
variant = sys.argv[2].strip()
layer_ids = [int(item.strip()) for item in sys.argv[3].split(",") if item.strip()]
save_payload = sys.argv[4].strip().lower() in {"1", "true", "yes", "y"}
w_bits = int(sys.argv[5])
w_groupsize = int(sys.argv[6])
gptq_k_param_quant = sys.argv[7].strip().lower() in {"1", "true", "yes", "y"}
gptq_obr_order = sys.argv[8].strip().lower() in {"1", "true", "yes", "y"}
gptq_obr_order_alpha = float(sys.argv[9])
gptq_obr_order_selection = sys.argv[10].strip()
gptq_obr_order_direction = sys.argv[11].strip()
gptq_obr_quant_correction = sys.argv[12].strip().lower() in {"1", "true", "yes", "y"}
gptq_obr_alpha = float(sys.argv[13])
gptq_obr_beta = float(sys.argv[14])
gptq_obr_sweeps = int(sys.argv[15])
gptq_obr_selection = sys.argv[16].strip()
gptq_obr_sign = sys.argv[17].strip()
gptq_gauge = sys.argv[18].strip().lower()
gptq_gauge_beta = float(sys.argv[19])
gptq_gauge_clip = float(sys.argv[20])
gptq_gauge_normalize = sys.argv[21].strip()
gptq_gauge_groupsize = int(sys.argv[22])
gptq_gauge_perm_kind = sys.argv[23].strip()
gptq_gauge_norm_mode = sys.argv[24].strip()
quantize_token_embed = sys.argv[25].strip().lower() in {"1", "true", "yes", "y"}
materialize = sys.argv[26].strip().lower() in {"1", "true", "yes", "y"}
use_ple_aqlm = sys.argv[27].strip().lower() in {"1", "true", "yes", "y"}
gptq_mse = sys.argv[28].strip().lower() in {"1", "true", "yes", "y"}

if not layer_ids:
    raise SystemExit("LAYER_IDS must contain at least one layer index")
if any(layer_id < 0 or layer_id >= 35 for layer_id in layer_ids):
    raise SystemExit(f"LAYER_IDS must be within [0, 34], got {layer_ids}")
if (w_bits < 2 or w_bits > 8) and w_bits != 16:
    raise SystemExit(f"W_BITS must be in [2, 8] or exactly 16, got {w_bits}")
if w_groupsize <= 0:
    raise SystemExit(f"W_GROUPSIZE must be positive, got {w_groupsize}")

variant_configs = {
    "gptq": {
        "tag": "gptq",
        "gptq_extra": "",
    },
    "gptq_qep_a05": {
        "tag": "gptq_qep_a05",
        "gptq_extra": "      qep:\n        alpha: 0.5\n        reference: layer_fp\n",
    },
}
if variant not in variant_configs:
    raise SystemExit(f"Unknown VARIANT={variant!r}; choices: {sorted(variant_configs)}")

layer_tag = "l" + "-".join(str(layer_id) for layer_id in layer_ids)
w_tag = f"w{w_bits}gs{w_groupsize}"
if gptq_k_param_quant:
    w_tag += "_kparams"
if gptq_mse:
    w_tag += "_mseclip"
if gptq_obr_order:
    w_tag += f"_obrorder_a{gptq_obr_order_alpha:g}_{gptq_obr_order_direction}"
if gptq_obr_quant_correction:
    w_tag += f"_obrcorr_a{gptq_obr_alpha:g}_b{gptq_obr_beta:g}_s{gptq_obr_sweeps}"

gauge_tokens = {
    part.strip()
    for item in gptq_gauge.replace("+", ",").split(",")
    for part in [item.strip()]
    if part.strip()
}
if gauge_tokens & {"", "none", "false", "0", "off"}:
    gauge_tokens -= {"", "none", "false", "0", "off"}
aliases = {
    "ffn_perm_scale": {"ffn_perm", "ffn_scale"},
    "ffn_all": {"ffn_perm", "ffn_scale"},
    "reverse_sq_mlp": {"sq_mlp"},
    "reverse_sq_attn": {"sq_attn"},
    "reverse_sq_all": {"sq_all"},
    "sq_mlp": {"sq_mlp"},
    "sq_attn": {"sq_attn"},
    "sq_all": {"sq_all"},
}
expanded_gauge_tokens = set()
for token in gauge_tokens:
    expanded_gauge_tokens.update(aliases.get(token, {token}))
gauge_tokens = expanded_gauge_tokens
unknown_gauge_tokens = gauge_tokens - {"ffn_perm", "ffn_scale", "sq_mlp", "sq_attn", "sq_all"}
if unknown_gauge_tokens:
    raise SystemExit(
        "Unknown GPTQ_GAUGE tokens: "
        + ", ".join(sorted(unknown_gauge_tokens))
        + ". Use none, ffn_perm, ffn_scale, ffn_perm_scale, reverse_sq_mlp, "
        + "reverse_sq_attn, reverse_sq_all, or comma/+ combinations."
    )
if gauge_tokens:
    gauge_tag_parts = []
    if "ffn_perm" in gauge_tokens:
        gauge_tag_parts.append("ffnperm")
    if "ffn_scale" in gauge_tokens:
        gauge_tag_parts.append(f"ffnscale_b{gptq_gauge_beta:g}_c{gptq_gauge_clip:g}")
    if "sq_all" in gauge_tokens:
        gauge_tag_parts.append(f"rsqall_b{gptq_gauge_beta:g}_c{gptq_gauge_clip:g}")
    else:
        if "sq_mlp" in gauge_tokens:
            gauge_tag_parts.append(f"rsqmlp_b{gptq_gauge_beta:g}_c{gptq_gauge_clip:g}")
        if "sq_attn" in gauge_tokens:
            gauge_tag_parts.append(f"rsqattn_b{gptq_gauge_beta:g}_c{gptq_gauge_clip:g}")
    w_tag += "_gauge_" + "_".join(gauge_tag_parts)

item = variant_configs[variant]
tag = item["tag"]
ple_tag = "ple_aqlm_robust_rho025" if use_ple_aqlm else "bf16_ple"
run_name = f"gemma4_e2b_partial_{layer_tag}_{ple_tag}_{tag}_{w_tag}_dist_proxy"
quant_step = f"{tag}_{w_tag}"
path = out_dir / f"{run_name}.yaml"

include_patterns = "\n".join(
    f'      - "model.language_model.layers.{layer_id}.*"' for layer_id in layer_ids
)
extra_embed = ""
if quantize_token_embed:
    extra_embed = """    extra_weight_module_patterns:
      - "model.language_model.embed_tokens"
"""
materialize_step = ""
materialize_config = ""
if materialize:
    materialize_step = """  - step: materialize
    name: save_checkpoint
    use: save_model_state
"""
    materialize_config = """
materialize:
  save_model_state:
    save_model_state: true
"""

ple_pipeline_step = ""
ple_config = ""
if use_ple_aqlm:
    ple_pipeline_step = """  - step: ple_aqlm_coding
    name: ple_aqlm_robust_rho025_g8_k128_m1
    use: ple_aqlm_robust_rho025_g8_k128_m1
"""
    ple_config = f"""
ple_aqlm_coding:
  ple_aqlm_robust_rho025_g8_k128_m1:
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
"""

obr_order_block = ""
if gptq_obr_order:
    obr_order_block = f"""      obr_quant_order:
        enabled: true
        alpha: {gptq_obr_order_alpha}
        selection: {gptq_obr_order_selection}
        direction: {gptq_obr_order_direction}
"""

obr_quant_correction_block = ""
if gptq_obr_quant_correction:
    obr_quant_correction_block = f"""      obr_quant_correction:
        enabled: true
        alpha: {gptq_obr_alpha}
        beta: {gptq_obr_beta}
        sweeps: {gptq_obr_sweeps}
        selection: {gptq_obr_selection}
        sign: {gptq_obr_sign}
        accept_only_improved: true
"""

gauge_block = ""
if gauge_tokens:
    gauge_sections = ""
    if "ffn_perm" in gauge_tokens:
        gauge_sections += f"""        ffn_hidden_permutation:
          kind: {gptq_gauge_perm_kind}
          block_size: {gptq_gauge_groupsize}
"""
    if "ffn_scale" in gauge_tokens:
        gauge_sections += f"""        ffn_hidden_scale:
          kind: down_col_norm
          beta: {gptq_gauge_beta}
          clip: {gptq_gauge_clip}
          normalize: {gptq_gauge_normalize}
          group_size: {gptq_gauge_groupsize}
"""
    if "sq_all" in gauge_tokens:
        norm_sites = "all"
    else:
        norm_sites = ",".join(
            site
            for token, site in (("sq_attn", "attn"), ("sq_mlp", "mlp"))
            if token in gauge_tokens
        )
    if norm_sites:
        gauge_sections += f"""        norm_input_scale:
          sites: {norm_sites}
          mode: {gptq_gauge_norm_mode}
          beta: {gptq_gauge_beta}
          clip: {gptq_gauge_clip}
          normalize: {gptq_gauge_normalize}
          group_size: {gptq_gauge_groupsize}
"""
    gauge_block = f"""      gauge:
        enabled: true
{gauge_sections}"""

path.write_text(
    f"""run:
  name: {run_name}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: gemma4_e2b_it_bf16
{ple_pipeline_step}  - step: quantize
    name: {quant_step}
    use: {quant_step}
{materialize_step}  - step: eval
    name: eval_dist_proxy
    use: dist_proxy_light

load:
  gemma4_e2b_it_bf16:
    kind: hf_causal_lm
    hf_id: google/gemma-4-E2B-it
    dtype: bfloat16
    device: cuda
    processor: auto
{ple_config}

quantize:
  {quant_step}:
    backend: torch
    method: gptq
    exclude_lm_head: true
    include_module_patterns:
{include_patterns}
{extra_embed}    exclude_module_patterns:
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
      n_bit: {w_bits}
      symmetric: false
      granularity:
        type: block
        axis: 0
        block_size: {w_groupsize}
    gptq:
      blocksize: 128
      percdamp: 0.01
      mse: {str(gptq_mse).lower()}
      hessian_device: module
      cache_device: cpu
      rtn_row_chunk_size: 128
      sequential_groups: true
      fallback_rtn_backend: llama_k
{item["gptq_extra"]}{obr_order_block}{obr_quant_correction_block}{gauge_block}    k_quant:
      weight_mode: llama
      n_steps: 16
      scale_quantization: true
      superblock_size: 256
      gptq_scale_quantization: {str(gptq_k_param_quant).lower()}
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
{materialize_config}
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
print(path)
PY

CONFIG_PATH="$(find "$OUT_DIR" -maxdepth 1 -name 'gemma4_e2b_partial_*.yaml' -print | sort | tail -n 1)"
echo "Generated config: ${CONFIG_PATH}"

if [ "${RUN_SUITE_VALUE}" != "true" ]; then
  echo "Config generation only. Set RUN_SUITE=true to execute it."
  exit 0
fi

if [ "${FORCE_VALUE}" = "true" ]; then
  bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}" --force
else
  bash scripts/run_thestage_pipeline.sh "${CONFIG_PATH}"
fi
