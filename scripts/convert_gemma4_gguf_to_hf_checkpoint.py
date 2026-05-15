#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


GLOBAL_TENSOR_MAP = {
    "token_embd.weight": "model.language_model.embed_tokens.weight",
    "output_norm.weight": "model.language_model.norm.weight",
    "per_layer_token_embd.weight": "model.language_model.embed_tokens_per_layer.weight",
    "per_layer_model_proj.weight": "model.language_model.per_layer_model_projection.weight",
    "per_layer_proj_norm.weight": "model.language_model.per_layer_projection_norm.weight",
}

LAYER_TENSOR_MAP = {
    "layer_output_scale.weight": "layer_scalar",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "inp_gate.weight": "per_layer_input_gate.weight",
    "proj.weight": "per_layer_projection.weight",
    "post_norm.weight": "post_per_layer_input_norm.weight",
}

IGNORED_TENSORS = {
    # Transformers reconstructs rotary buffers from config; this is not a
    # state_dict parameter for Gemma4ForConditionalGeneration.
    "rope_freqs.weight",
}

HF_SHARED_KV_SUFFIXES = {
    "attn_k.weight",
    "attn_v.weight",
    "attn_k_norm.weight",
}


def gguf_to_hf_name(name: str) -> str | None:
    if name in IGNORED_TENSORS:
        return None
    if name in GLOBAL_TENSOR_MAP:
        return GLOBAL_TENSOR_MAP[name]

    match = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if match is None:
        raise KeyError(f"No Gemma4 GGUF->HF tensor mapping for {name!r}")

    layer_index, suffix = match.groups()
    hf_suffix = LAYER_TENSOR_MAP.get(suffix)
    if hf_suffix is None:
        raise KeyError(f"No Gemma4 GGUF->HF layer tensor mapping for {name!r}")
    return f"model.language_model.layers.{layer_index}.{hf_suffix}"


def is_hf_shared_kv_tensor(name: str) -> bool:
    match = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if match is None:
        return False
    return match.group(2) in HF_SHARED_KV_SUFFIXES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a Gemma4 text GGUF file into a torch HF state_dict checkpoint.",
    )
    parser.add_argument("--gguf", required=True, help="Path to the source GGUF file.")
    parser.add_argument(
        "--output",
        required=True,
        help="Output .pt checkpoint path. The payload contains state_dict and metadata.",
    )
    parser.add_argument(
        "--hf-id",
        default="google/gemma-4-E4B-it",
        help="HF model id used for state_dict shape validation.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float16", "float32"),
        help="Dtype used for dequantized checkpoint tensors.",
    )
    parser.add_argument(
        "--no-lm-head",
        action="store_true",
        help="Do not add lm_head.weight as a tied alias of embed_tokens.weight.",
    )
    parser.add_argument(
        "--allow-transpose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Transpose a tensor when that is the only way to match the HF shape.",
    )
    parser.add_argument(
        "--metadata-json",
        default=None,
        help="Optional sidecar JSON path for conversion metadata.",
    )
    parser.add_argument(
        "--source-repo",
        default=None,
        help="Optional source Hugging Face repo recorded in metadata.",
    )
    parser.add_argument(
        "--source-revision",
        default=None,
        help="Optional exact source revision recorded in metadata.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import gguf
        import torch
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "Conversion requires gguf, torch, accelerate, and transformers in the runtime env."
        ) from exc

    gguf_path = Path(args.gguf)
    output_path = Path(args.output)
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF file does not exist: {gguf_path}")

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    config = AutoConfig.from_pretrained(args.hf_id)
    with init_empty_weights():
        reference_model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    expected_shapes = {
        key: tuple(value.shape)
        for key, value in reference_model.state_dict().items()
    }
    del reference_model

    reader = gguf.GGUFReader(gguf_path)
    state_dict: dict[str, Any] = {}
    converted: list[dict[str, Any]] = []
    skipped: list[dict[str, str | None]] = []

    for tensor in reader.tensors:
        hf_name = gguf_to_hf_name(tensor.name)
        if hf_name is None:
            skipped.append(
                {
                    "gguf_name": tensor.name,
                    "hf_name": None,
                    "reason": "not_in_hf_state_dict",
                }
            )
            continue
        if hf_name not in expected_shapes:
            if is_hf_shared_kv_tensor(tensor.name):
                skipped.append(
                    {
                        "gguf_name": tensor.name,
                        "hf_name": hf_name,
                        "reason": "hf_shared_kv_layer",
                    }
                )
                continue
            raise KeyError(f"Mapped tensor {tensor.name!r} to unknown HF key {hf_name!r}")

        array = gguf.dequantize(tensor.data, tensor.tensor_type)
        expected_shape = expected_shapes[hf_name]
        transposed = False
        if tuple(array.shape) != expected_shape:
            if args.allow_transpose and array.ndim == 2 and tuple(array.T.shape) == expected_shape:
                array = array.T
                transposed = True
            else:
                raise ValueError(
                    f"Shape mismatch for {tensor.name!r} -> {hf_name!r}: "
                    f"GGUF dequantized shape {tuple(array.shape)} vs HF {expected_shape}"
                )

        value = torch.from_numpy(array.copy()).to(dtype=dtype).contiguous()
        state_dict[hf_name] = value
        converted.append(
            {
                "gguf_name": tensor.name,
                "hf_name": hf_name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "gguf_tensor_type": str(tensor.tensor_type).split(".")[-1],
                "transposed": transposed,
            }
        )

        if (
            not args.no_lm_head
            and hf_name == "model.language_model.embed_tokens.weight"
            and "lm_head.weight" in expected_shapes
        ):
            if tuple(value.shape) != expected_shapes["lm_head.weight"]:
                raise ValueError(
                    "Cannot tie lm_head.weight to embed_tokens: "
                    f"{tuple(value.shape)} vs {expected_shapes['lm_head.weight']}"
                )
            state_dict["lm_head.weight"] = value
            converted.append(
                {
                    "gguf_name": tensor.name,
                    "hf_name": "lm_head.weight",
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "gguf_tensor_type": str(tensor.tensor_type).split(".")[-1],
                    "tied_to": "model.language_model.embed_tokens.weight",
                    "transposed": False,
                }
            )

    missing_text_keys = sorted(
        key
        for key in expected_shapes
        if key.startswith("model.language_model.") or key == "lm_head.weight"
    )
    missing_text_keys = [key for key in missing_text_keys if key not in state_dict]

    metadata = {
        "source_gguf": str(gguf_path),
        "source_repo": args.source_repo,
        "source_revision": args.source_revision,
        "hf_id": args.hf_id,
        "dtype": args.dtype,
        "tensor_count": len(reader.tensors),
        "converted_count": len(converted),
        "skipped": skipped,
        "missing_text_keys": missing_text_keys,
        "converted": converted,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state_dict, "metadata": metadata}, output_path)

    metadata_path = Path(args.metadata_json) if args.metadata_json else output_path.with_suffix(".metadata.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote checkpoint: {output_path}")
    print(f"wrote metadata:   {metadata_path}")
    print(f"converted tensors: {len(converted)}; skipped: {len(skipped)}")
    skipped_by_reason: dict[str, int] = {}
    for item in skipped:
        reason = str(item.get("reason"))
        skipped_by_reason[reason] = skipped_by_reason.get(reason, 0) + 1
    if skipped_by_reason:
        print(f"skipped by reason: {skipped_by_reason}")
    if missing_text_keys:
        print(f"missing text keys: {len(missing_text_keys)}")
        for key in missing_text_keys[:20]:
            print(f"  missing: {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
