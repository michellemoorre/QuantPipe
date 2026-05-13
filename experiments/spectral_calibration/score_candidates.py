#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.selectors import get_named_module  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Score spectral calibration candidate rows.")
    parser.add_argument("--candidate-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default="google/gemma-4-E4B-it")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--target-layers", default="19:mlp_in,33:mlp_in")
    parser.add_argument("--heldout-layers", default="8:mlp_in,23:mlp_in,36:mlp_in")
    parser.add_argument("--sketch-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    import torch
    import transformers
    from huggingface_hub import get_token as hf_get_token

    rows = _read_jsonl(args.candidate_rows)
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No candidate rows to score.")

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or hf_get_token()
    )
    dtype = getattr(torch, args.dtype)
    processor = transformers.AutoProcessor.from_pretrained(args.model_id, token=token)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id, token=token)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        token=token,
    )
    model.eval().to(args.device)

    layer_specs = _parse_layer_specs(args.target_layers) + _parse_layer_specs(args.heldout_layers)
    layer_specs = list(dict.fromkeys(layer_specs))
    hooks, stores, projections = _attach_hooks(
        model=model,
        layer_specs=layer_specs,
        sketch_dim=args.sketch_dim,
        seed=args.seed,
        device=args.device,
    )
    score_rows: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for index, row in enumerate(rows):
                for store in stores.values():
                    store.clear()
                encoded = tokenizer(
                    str(row["text"]),
                    add_special_tokens=False,
                    truncation=True,
                    max_length=int(row.get("ctx_len") or 5120),
                    return_tensors="pt",
                )
                encoded = {key: value.to(args.device) for key, value in encoded.items()}
                model(**encoded)
                layer_scores: dict[str, Any] = {}
                for layer_key, chunks in stores.items():
                    if not chunks:
                        continue
                    y = torch.cat(chunks, dim=0).to(dtype=torch.float32)
                    c = y.t().matmul(y) / max(int(y.shape[0]), 1)
                    trace = torch.trace(c).clamp_min(1.0e-30)
                    c = c / trace
                    layer_scores[layer_key] = c.cpu()
                score_rows.append(
                    {
                        "row_id": row["view_id"],
                        "row_index": index,
                        "generator": row.get("generator"),
                        "source_counts": row.get("source_counts"),
                        "scores": layer_scores,
                    }
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        for hook in hooks:
            hook.remove()

    payload = {
        "candidate_rows": str(args.candidate_rows),
        "model_id": args.model_id,
        "target_layers": [_layer_key(*item) for item in _parse_layer_specs(args.target_layers)],
        "heldout_layers": [_layer_key(*item) for item in _parse_layer_specs(args.heldout_layers)],
        "sketch_dim": args.sketch_dim,
        "seed": args.seed,
        "row_count": len(score_rows),
        "rows": score_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=2))
    return 0


def _parse_layer_specs(raw: str) -> list[tuple[int, str]]:
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        layer, site = item.split(":", 1)
        out.append((int(layer), site))
    return out


def _attach_hooks(
    *,
    model: Any,
    layer_specs: list[tuple[int, str]],
    sketch_dim: int,
    seed: int,
    device: str,
) -> tuple[list[Any], dict[str, list[Any]], dict[str, Any]]:
    import torch

    site_suffix = {
        "mlp_in": "mlp.gate_proj",
        "attn_in": "self_attn.q_proj",
        "o_proj_in": "self_attn.o_proj",
        "down_proj_in": "mlp.down_proj",
    }
    hooks = []
    stores: dict[str, list[Any]] = {}
    projections: dict[str, Any] = {}
    for layer_index, site in layer_specs:
        suffix = site_suffix[site]
        module = _resolve_module(model, layer_index=layer_index, suffix=suffix)
        in_dim = int(module.weight.shape[1])
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + layer_index * 1009 + sum(ord(ch) for ch in site))
        projection = torch.randn(in_dim, sketch_dim, generator=gen, dtype=torch.float32)
        projection = projection / math.sqrt(max(in_dim, 1))
        key = _layer_key(layer_index, site)
        stores[key] = []
        projections[key] = projection.to(device=device)

        def make_hook(layer_key: str):
            def hook(_module: Any, inputs: tuple[Any, ...]) -> None:
                if not inputs:
                    return
                x = inputs[0]
                if not isinstance(x, torch.Tensor):
                    return
                flat = x.detach().reshape(-1, x.shape[-1]).to(dtype=torch.float32)
                stores[layer_key].append(flat.matmul(projections[layer_key]).cpu())

            return hook

        hooks.append(module.register_forward_pre_hook(make_hook(key)))
    return hooks, stores, projections


def _resolve_module(model: Any, *, layer_index: int, suffix: str) -> Any:
    names = (
        f"model.language_model.layers.{layer_index}.{suffix}",
        f"language_model.layers.{layer_index}.{suffix}",
        f"model.layers.{layer_index}.{suffix}",
        f"layers.{layer_index}.{suffix}",
    )
    for name in names:
        try:
            return get_named_module(model, name)
        except AttributeError:
            continue
    raise AttributeError(f"Could not resolve layer {layer_index} site {suffix}.")


def _layer_key(layer_index: int, site: str) -> str:
    return f"layers.{int(layer_index)}.{site}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
