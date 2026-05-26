#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/gemma4_e2b_quant_init_full_eval_configs}"
mkdir -p "$OUT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_SUITE_VALUE="${RUN_SUITE:-false}"
FORCE_VALUE="${FORCE:-true}"
INCLUDE_OURS_VALUE="${INCLUDE_OURS:-true}"
if [ "${INCLUDE_OURS_VALUE}" = "false" ]; then
  VARIANTS_VALUE="${VARIANTS:-}"
else
  VARIANTS_VALUE="${VARIANTS:-gptq,gptq_qep_a04,gptq_qep_a05,gptaq,gptaq_rescomp}"
fi
INCLUDE_PLE_ONLY_VALUE="${INCLUDE_PLE_ONLY:-true}"
INCLUDE_UNSLOTH_TINY_VALUE="${INCLUDE_UNSLOTH_TINY:-true}"
UNSLOTH_VARIANTS_VALUE="${UNSLOTH_VARIANTS:-ud_iq2_m,ud_iq3_xxs}"
SAVE_PAYLOAD_VALUE="${SAVE_PAYLOAD:-true}"
W_BITS_VALUE="${W_BITS:-3}"
W_GROUPSIZE_VALUE="${W_GROUPSIZE:-64}"
GPTQ_K_PARAM_QUANT_VALUE="${GPTQ_K_PARAM_QUANT:-false}"
GPTQ_K_PARAM_SIDE_BITS_VALUE="${GPTQ_K_PARAM_SIDE_BITS:-6}"
GPTQ_K_SUPERBLOCK_SIZE_VALUE="${GPTQ_K_SUPERBLOCK_SIZE:-256}"
GPTQ_MSE_VALUE="${GPTQ_MSE:-${GPTQ_W_CLIP:-false}}"
GPTQ_OBR_QUANT_CORRECTION_VALUE="${GPTQ_OBR_QUANT_CORRECTION:-false}"
GPTQ_OBR_ALPHA_VALUE="${GPTQ_OBR_ALPHA:-0.5}"
GPTQ_OBR_BETA_VALUE="${GPTQ_OBR_BETA:-0.5}"
GPTQ_OBR_SWEEPS_VALUE="${GPTQ_OBR_SWEEPS:-1}"
GPTQ_OBR_SELECTION_VALUE="${GPTQ_OBR_SELECTION:-hessian_error}"
GPTQ_OBR_SIGN_VALUE="${GPTQ_OBR_SIGN:-auto}"
INCLUDE_LM_EVAL_VALUE="${INCLUDE_LM_EVAL:-true}"
MODEL_ID_VALUE="${MODEL_ID:-google/gemma-4-E2B-it}"
RUN_MODEL_TAG_VALUE="${RUN_MODEL_TAG:-gemma4_e2b_it}"
LOAD_KEY_VALUE="${LOAD_KEY:-${RUN_MODEL_TAG_VALUE}_bf16}"
CALIB_VIEW_FILE_VALUE="${CALIB_VIEW_FILE:-/workspace/logs/calibration-data/gemma4_ultimate_v0/views/U_random256_5120.jsonl}"
CALIB_N_SAMPLES_VALUE="${CALIB_N_SAMPLES:-256}"
EVAL_PROFILE_VALUE="${EVAL_PROFILE:-light}"
DIST_PROXY_PROMPT_DIR_VALUE="${DIST_PROXY_PROMPT_DIR:-}"
PLE_OBJECTIVE_PROFILE_VALUE="${PLE_OBJECTIVE_PROFILE:-light}"
PLE_OBJECTIVE_PROMPT_FILE_VALUE="${PLE_OBJECTIVE_PROMPT_FILE:-}"
PLE_OBJECTIVE_TEXT_FILE_VALUE="${PLE_OBJECTIVE_TEXT_FILE:-}"
RUN_NAME_SUFFIX_VALUE="${RUN_NAME_SUFFIX:-}"
WEIGHT_SCHEDULE_JSON_VALUE="${WEIGHT_SCHEDULE_JSON:-}"
WEIGHT_SCHEDULE_TAG_VALUE="${WEIGHT_SCHEDULE_TAG:-}"

"${PYTHON_BIN}" - "$OUT_DIR" "$VARIANTS_VALUE" "$INCLUDE_PLE_ONLY_VALUE" "$INCLUDE_UNSLOTH_TINY_VALUE" "$UNSLOTH_VARIANTS_VALUE" "$SAVE_PAYLOAD_VALUE" "$W_BITS_VALUE" "$INCLUDE_LM_EVAL_VALUE" "$W_GROUPSIZE_VALUE" "$GPTQ_K_PARAM_QUANT_VALUE" "$GPTQ_MSE_VALUE" "$GPTQ_OBR_QUANT_CORRECTION_VALUE" "$GPTQ_OBR_ALPHA_VALUE" "$GPTQ_OBR_BETA_VALUE" "$GPTQ_OBR_SWEEPS_VALUE" "$GPTQ_OBR_SELECTION_VALUE" "$GPTQ_OBR_SIGN_VALUE" "$CALIB_VIEW_FILE_VALUE" "$CALIB_N_SAMPLES_VALUE" "$EVAL_PROFILE_VALUE" "$DIST_PROXY_PROMPT_DIR_VALUE" "$PLE_OBJECTIVE_PROFILE_VALUE" "$RUN_NAME_SUFFIX_VALUE" "$GPTQ_K_PARAM_SIDE_BITS_VALUE" "$GPTQ_K_SUPERBLOCK_SIZE_VALUE" "$WEIGHT_SCHEDULE_JSON_VALUE" "$WEIGHT_SCHEDULE_TAG_VALUE" "$MODEL_ID_VALUE" "$RUN_MODEL_TAG_VALUE" "$LOAD_KEY_VALUE" "$PLE_OBJECTIVE_PROMPT_FILE_VALUE" "$PLE_OBJECTIVE_TEXT_FILE_VALUE" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import sys

out_dir = Path(sys.argv[1])
variants = [item.strip() for item in sys.argv[2].split(",") if item.strip()]
include_ple_only = sys.argv[3].strip().lower() in {"1", "true", "yes", "y"}
include_unsloth_tiny = sys.argv[4].strip().lower() in {"1", "true", "yes", "y"}
unsloth_variants = [item.strip() for item in sys.argv[5].split(",") if item.strip()]
save_payload = sys.argv[6].strip().lower() in {"1", "true", "yes", "y"}
w_bits = int(sys.argv[7])
include_lm_eval = sys.argv[8].strip().lower() in {"1", "true", "yes", "y"}
w_groupsize = int(sys.argv[9])
gptq_k_param_quant = sys.argv[10].strip().lower() in {"1", "true", "yes", "y"}
gptq_mse = sys.argv[11].strip().lower() in {"1", "true", "yes", "y"}
gptq_obr_quant_correction = sys.argv[12].strip().lower() in {"1", "true", "yes", "y"}
gptq_obr_alpha = float(sys.argv[13])
gptq_obr_beta = float(sys.argv[14])
gptq_obr_sweeps = int(sys.argv[15])
gptq_obr_selection = sys.argv[16].strip()
gptq_obr_sign = sys.argv[17].strip()
calib_view_file = sys.argv[18].strip()
calib_n_samples = int(sys.argv[19])
eval_profile = sys.argv[20].strip()
dist_proxy_prompt_dir = sys.argv[21].strip()
ple_objective_profile = sys.argv[22].strip()
run_name_suffix = sys.argv[23].strip()
gptq_k_param_side_bits = int(sys.argv[24])
gptq_k_superblock_size = int(sys.argv[25])
weight_schedule_json = sys.argv[26].strip()
weight_schedule_tag = sys.argv[27].strip()
model_id = sys.argv[28].strip()
run_model_tag = sys.argv[29].strip()
load_key = sys.argv[30].strip()
ple_objective_prompt_file = sys.argv[31].strip()
ple_objective_text_file = sys.argv[32].strip()
if not model_id:
    raise SystemExit("MODEL_ID must not be empty")
if not run_model_tag:
    raise SystemExit("RUN_MODEL_TAG must not be empty")
if not load_key:
    raise SystemExit("LOAD_KEY must not be empty")
if w_bits < 2 or w_bits > 8:
    raise SystemExit(f"W_BITS must be in [2, 8], got {w_bits}")
if w_groupsize <= 0:
    raise SystemExit(f"W_GROUPSIZE must be positive, got {w_groupsize}")
if gptq_k_param_side_bits < 1 or gptq_k_param_side_bits > 8:
    raise SystemExit(f"GPTQ_K_PARAM_SIDE_BITS must be in [1, 8], got {gptq_k_param_side_bits}")
if gptq_k_superblock_size <= 0:
    raise SystemExit(f"GPTQ_K_SUPERBLOCK_SIZE must be positive, got {gptq_k_superblock_size}")
w_tag = f"w{w_bits}gs{w_groupsize}"
schedule_override = None
schedule_slug = ""
if weight_schedule_json:
    schedule_path = Path(weight_schedule_json)
    schedule_override = None  # assigned after helper definitions
    schedule_slug = "".join(
        char if char.isalnum() else "_"
        for char in (weight_schedule_tag or schedule_path.stem).lower()
    ).strip("_")
    if schedule_slug:
        w_tag = f"{schedule_slug}_{w_tag}"
if gptq_k_param_quant:
    w_tag += "_kparams"
    if gptq_k_param_side_bits != 6:
        w_tag += f"q{gptq_k_param_side_bits}"
if gptq_k_superblock_size != 256:
    w_tag += f"_sb{gptq_k_superblock_size}"
if gptq_mse:
    w_tag += "_mseclip"
if gptq_obr_quant_correction:
    w_tag += f"_obrcorr_a{gptq_obr_alpha:g}_b{gptq_obr_beta:g}_s{gptq_obr_sweeps}"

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

unsloth_configs = {
    "ud_iq2_m": {
        "tag": "unsloth_ud_iq2_m",
        "load_name": "gemma4_e2b_it_gguf_ud_iq2_m_hf",
        "checkpoint_path": "/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E2B-it-GGUF/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-UD-IQ2_M.bfloat16.pt",
    },
    "ud_iq3_xxs": {
        "tag": "unsloth_ud_iq3_xxs",
        "load_name": "gemma4_e2b_it_gguf_ud_iq3_xxs_hf",
        "checkpoint_path": "/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E2B-it-GGUF/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-UD-IQ3_XXS.bfloat16.pt",
    },
    "ud_q2_k_xl": {
        "tag": "unsloth_ud_q2_k_xl",
        "load_name": "gemma4_e2b_it_gguf_ud_q2_k_xl_hf",
        "checkpoint_path": "/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E2B-it-GGUF/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-UD-Q2_K_XL.bfloat16.pt",
    },
    "q3_k_s": {
        "tag": "unsloth_q3_k_s",
        "load_name": "gemma4_e2b_it_gguf_q3_k_s_hf",
        "checkpoint_path": "/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E2B-it-GGUF/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-Q3_K_S.bfloat16.pt",
    },
    "q4_k_m": {
        "tag": "unsloth_q4_k_m",
        "load_name": "gemma4_e2b_it_gguf_q4_k_m_hf",
        "checkpoint_path": "/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E2B-it-GGUF/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-Q4_K_M.bfloat16.pt",
    },
    "ud_q4_k_xl": {
        "tag": "unsloth_ud_q4_k_xl",
        "load_name": "gemma4_e2b_it_gguf_ud_q4_k_xl_hf",
        "checkpoint_path": "/workspace/misc/gemma4_gguf_hf/unsloth__gemma-4-E2B-it-GGUF/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-UD-Q4_K_XL.bfloat16.pt",
    },
}

unknown_variants = sorted(set(variants).difference(variant_configs))
if unknown_variants:
    raise SystemExit(f"Unknown quant variants: {unknown_variants}")
unknown_unsloth = sorted(set(unsloth_variants).difference(unsloth_configs))
if unknown_unsloth:
    raise SystemExit(f"Unknown unsloth variants: {unknown_unsloth}")


def _slugify(value: str) -> str:
    result = []
    for char in value.lower():
        if char.isalnum():
            result.append(char)
        elif result and result[-1] != "_":
            result.append("_")
    return "".join(result).strip("_")


def _load_weight_schedule_json(
    path: Path,
    *,
    tag: str,
    default_n_bit: int,
    default_group_size: int,
    default_symmetric: bool = False,
) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    modules = loaded.get("modules") if isinstance(loaded, dict) else None
    if not isinstance(modules, dict):
        raise ValueError(f"Expected {{'modules': {{...}}}} in {path}")

    grouped: dict[tuple[int, bool, int], list[str]] = {}
    for module_name, spec in modules.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid schedule entry for {module_name}: {spec!r}")
        n_bit = int(spec["n_bit"])
        symmetric = bool(spec.get("symmetric", default_symmetric))
        group_size = int(spec.get("group_size", default_group_size))
        if n_bit == default_n_bit and symmetric == default_symmetric and group_size == default_group_size:
            continue
        grouped.setdefault((n_bit, symmetric, group_size), []).append(str(module_name))

    groups: list[dict[str, object]] = []
    for (n_bit, symmetric, group_size), module_names in sorted(grouped.items()):
        groups.append(
            {
                "name": f"{_slugify(tag)}_w{n_bit}_g{group_size}",
                "weights": {
                    "n_bit": n_bit,
                    "symmetric": symmetric,
                    "granularity": {
                        "type": "block",
                        "axis": 0,
                        "block_size": group_size,
                    },
                },
                "match": {
                    "modules": sorted(module_names),
                },
            }
        )

    return {
        "source": "json",
        "file": str(path),
        "variant": _slugify(tag),
        "default": {
            "weights": {
                "n_bit": default_n_bit,
                "symmetric": default_symmetric,
                "granularity": {
                    "type": "block",
                    "axis": 0,
                    "block_size": default_group_size,
                },
            },
        },
        "groups": groups,
    }


def _yaml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


def _yaml_dump(value: object, *, indent: int) -> str:
    prefix = " " * indent
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.append(_yaml_dump(item, indent=indent + 2))
            else:
                lines.append(f"{prefix}{key}: {_yaml_scalar(item)}")
        return "\n".join(lines)
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                lines.append(f"{prefix}-")
                lines.append(_yaml_dump(item, indent=indent + 2))
            elif isinstance(item, list):
                lines.append(f"{prefix}-")
                lines.append(_yaml_dump(item, indent=indent + 2))
            else:
                lines.append(f"{prefix}- {_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{prefix}{_yaml_scalar(value)}"


if weight_schedule_json:
    weight_schedule_path = Path(weight_schedule_json)
    schedule_tag = weight_schedule_tag or weight_schedule_path.stem
    schedule_override = _load_weight_schedule_json(
        weight_schedule_path,
        tag=schedule_tag,
        default_n_bit=w_bits,
        default_group_size=w_groupsize,
        default_symmetric=False,
    )


eval_key = f"dist_proxy_{eval_profile.replace('-', '_').replace('/', '_')}"


def dist_proxy_eval() -> str:
    data_block = ""
    teacher_cache_block = ""
    if dist_proxy_prompt_dir:
        data_block = f"""    data:
      prompt_dir: {dist_proxy_prompt_dir}
      enable_thinking: false
"""
        teacher_cache_block = f"""    teacher_cache:
      enabled: true
      dir: {dist_proxy_prompt_dir}/teacher_cache
"""
    return f"""  {eval_key}:
    method: distribution_proxy
    profile: {eval_profile}
{data_block}{teacher_cache_block}    teacher:
      hf_id: {model_id}
      dtype: bfloat16
      device: cuda
"""


def lm_eval_full() -> str:
    return """  lm_eval_ifeval:
    method: lm_eval
    tasks:
      - ifeval
    batch_size: auto
    max_batch_size: 16
    add_bos_token: true
    apply_chat_template: true
    fewshot_as_multiturn: true
    enable_thinking: false
    gen_kwargs:
      until:
        - "<end_of_turn>"
        - "<turn|>"
        - "<eos>"
      max_gen_toks: 768
      do_sample: false

  lm_eval_mmlu_pro:
    method: lm_eval
    tasks:
      - mmlu_pro
    batch_size: auto
    max_batch_size: 4
    max_length: 8192
    add_bos_token: true
    apply_chat_template: true
    fewshot_as_multiturn: true
    enable_thinking: true
"""


def eval_pipeline_steps() -> str:
    text = f"""  - step: eval
    name: eval_dist_proxy
    use: {eval_key}
"""
    if include_lm_eval:
        text += """  - step: eval
    name: eval_ifeval
    use: lm_eval_ifeval
  - step: eval
    name: eval_mmlu_pro
    use: lm_eval_mmlu_pro
"""
    return text


def eval_config_block() -> str:
    text = dist_proxy_eval()
    if include_lm_eval:
        text += lm_eval_full()
    return text


def weight_schedule_config_block() -> str:
    if schedule_override is None:
        return ""
    return "    weight_schedule:\n" + _yaml_dump(schedule_override, indent=6) + "\n"


def obr_quant_correction_block() -> str:
    if not gptq_obr_quant_correction:
        return ""
    return f"""      obr_quant_correction:
        enabled: true
        alpha: {gptq_obr_alpha}
        beta: {gptq_obr_beta}
        sweeps: {gptq_obr_sweeps}
        selection: {gptq_obr_selection}
        sign: {gptq_obr_sign}
        accept_only_improved: true
"""


def ple_aqlm_block() -> str:
    prompt_file_line = (
        f"    objective_weight_prompt_file: {ple_objective_prompt_file}\n"
        if ple_objective_prompt_file
        else ""
    )
    text_file_line = (
        f"    objective_weight_text_file: {ple_objective_text_file}\n"
        if ple_objective_text_file
        else ""
    )
    return f"""ple_aqlm_coding:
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
    row_weight_view_file: {calib_view_file}
    row_weight_max_records: {calib_n_samples}
    row_weight_power: 1.0
    row_weight_clip: 30
    row_weight_smoothing: 0.0
    objective_weighting: robust_empirical_fisher_group
{prompt_file_line}{text_file_line}    objective_weight_profile: {ple_objective_profile}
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
    objective_weight_max_records: {calib_n_samples}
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


def write_config(path: Path, text: str, *, kind: str, tag: str, run_name: str, checkpoint_path: str | None = None) -> None:
    path.write_text(text, encoding="utf-8")
    manifest.append(
        {
            "kind": kind,
            "tag": tag,
            "run_name": run_name,
            "config_path": str(path),
            "checkpoint_path": checkpoint_path,
        }
    )
    paths.append(path)


paths: list[Path] = []
manifest: list[dict[str, str | None]] = []

for variant in variants:
    item = variant_configs[variant]
    tag = item["tag"]
    run_name = f"{run_model_tag}_bf16_ple_aqlm_robust_rho025_{tag}_{w_tag}_checkpoint_full_eval{run_name_suffix}"
    quant_step = f"{tag}_{w_tag}"
    checkpoint_path = f"${{TORSIONQUANT_RUNS_ROOT:-/workspace/logs}}/{run_name}/steps/save_checkpoint/model_state_dict.pt"
    path = out_dir / f"{run_name}.yaml"
    write_config(
        path,
        f"""run:
  name: {run_name}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: {load_key}
  - step: ple_aqlm_coding
    name: ple_aqlm_robust_rho025_g8_k128_m1
    use: ple_aqlm_robust_rho025_g8_k128_m1
  - step: quantize
    name: {quant_step}
    use: {quant_step}
  - step: materialize
    name: save_checkpoint
    use: save_model_state
{eval_pipeline_steps()}

load:
  {load_key}:
    kind: hf_causal_lm
    hf_id: {model_id}
    dtype: bfloat16
    device: cuda
    processor: auto

{ple_aqlm_block()}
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
      n_bit: {w_bits}
      symmetric: false
      granularity:
        type: block
        axis: 0
        block_size: {w_groupsize}
{weight_schedule_config_block()}    gptq:
      blocksize: 128
      percdamp: 0.01
      mse: {str(gptq_mse).lower()}
      save_packed_checkpoint: true
      hessian_device: module
      cache_device: cpu
      rtn_row_chunk_size: 128
      sequential_groups: true
      fallback_rtn_backend: llama_k
{item["gptq_extra"]}{obr_quant_correction_block()}    k_quant:
      weight_mode: llama
      n_steps: 16
      scale_quantization: true
      superblock_size: {gptq_k_superblock_size}
      side_q_bits: {gptq_k_param_side_bits}
      gptq_scale_quantization: {str(gptq_k_param_quant).lower()}
      row_chunk_size: 128
    data:
      dataset: json
      split: train
      data_files:
        - {calib_view_file}
      n_samples: {calib_n_samples}
      seq_len: 5120
      sample_mode: row_views
      format: plain

materialize:
  save_model_state:
    save_model_state: true
    save_packed_checkpoint: true
    exclude_tied_lm_head: true
    exclude_dense_state_keys:
      - lm_head.weight
    exclude_dense_state_prefixes:
      - model.audio_tower.
      - model.vision_tower.
      - model.embed_audio.
      - model.embed_vision.

eval:
{eval_config_block()}""",
        kind="ours_quant_init_full",
        tag=tag,
        run_name=run_name,
        checkpoint_path=checkpoint_path,
    )

if include_ple_only:
    run_name = f"{run_model_tag}_bf16_ple_aqlm_robust_rho025_ple_only_full_eval{run_name_suffix}"
    path = out_dir / f"{run_name}.yaml"
    write_config(
        path,
        f"""run:
  name: {run_name}
  seed: 123

pipeline:
  - step: load
    name: load_model
    use: {load_key}
  - step: ple_aqlm_coding
    name: ple_aqlm_robust_rho025_g8_k128_m1
    use: ple_aqlm_robust_rho025_g8_k128_m1
{eval_pipeline_steps()}

load:
  {load_key}:
    kind: hf_causal_lm
    hf_id: {model_id}
    dtype: bfloat16
    device: cuda
    processor: auto

{ple_aqlm_block()}
eval:
{eval_config_block()}""",
        kind="ple_only_full",
        tag="ple_aqlm_robust_rho025",
        run_name=run_name,
    )

if include_unsloth_tiny:
    for variant in unsloth_variants:
        item = unsloth_configs[variant]
        tag = item["tag"]
        run_name = f"{run_model_tag}_{tag}_full_eval{run_name_suffix}"
        load_name = item["load_name"]
        path = out_dir / f"{run_name}.yaml"
        write_config(
            path,
            f"""run:
  name: {run_name}
  seed: 42

pipeline:
  - step: load
    name: load_model
    use: {load_name}
{eval_pipeline_steps()}

load:
  {load_name}:
    kind: hf_causal_lm
    hf_id: {model_id}
    dtype: bfloat16
    device: cuda
    processor: auto
    checkpoint:
      path: {item["checkpoint_path"]}
      key: state_dict
      strict: false

eval:
{eval_config_block()}""",
            kind="unsloth_tiny_full",
            tag=tag,
            run_name=run_name,
            checkpoint_path=item["checkpoint_path"],
        )

(out_dir / "run_order.txt").write_text("\n".join(str(path) for path in paths) + "\n", encoding="utf-8")
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
eval_label = "full-eval" if include_lm_eval else "dist-proxy-only"
schedule_text = f", WEIGHT_SCHEDULE={schedule_slug}" if schedule_slug else ""
print(f"Generated {len(paths)} {eval_label} configs in {out_dir} with W_BITS={w_bits}, W_GROUPSIZE={w_groupsize}, GPTQ_K_PARAM_QUANT={gptq_k_param_quant}, GPTQ_K_PARAM_SIDE_BITS={gptq_k_param_side_bits}, GPTQ_K_SUPERBLOCK_SIZE={gptq_k_superblock_size}, GPTQ_MSE={gptq_mse}, GPTQ_OBR_QUANT_CORRECTION={gptq_obr_quant_correction}{schedule_text} ({w_tag})")
for row in manifest:
    print(f"{row['kind']}: {row['run_name']} -> {row['config_path']}")
PY

if [ "${RUN_SUITE_VALUE}" != "true" ]; then
  echo "Config generation only. Set RUN_SUITE=true to execute the generated configs."
  exit 0
fi

echo "RUN_SUITE=true is deprecated for this generator."
echo "Queue each config in $OUT_DIR/run_order.txt as a separate TheStage task instead."
exit 2
