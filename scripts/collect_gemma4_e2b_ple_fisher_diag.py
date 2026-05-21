#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect empirical CE Fisher diag for Gemma4 E2B PLE output.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--input-ids-key", default="input_ids")
    parser.add_argument("--output", required=True)
    parser.add_argument("--json-summary", default=None)
    parser.add_argument("--max-records", type=int, default=512)
    parser.add_argument("--max-batches", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--add-special-tokens", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    token = _resolve_hf_token()
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype, token=token)
    model.eval().to(args.device)
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    ple_module = _find_ple_module(model)
    text_config = getattr(model.config, "text_config", model.config)
    ple_dim = int(getattr(text_config, "per_layer_input_size", getattr(text_config, "hidden_size", 256)))
    num_layers = int(getattr(text_config, "num_hidden_layers", 35))
    packed_dim = num_layers * ple_dim

    captured: list[torch.Tensor] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> torch.Tensor:
        if not torch.is_tensor(output):
            raise TypeError(f"Expected tensor PLE output, got {type(output).__name__}")
        tracked = output.detach().requires_grad_(True)
        tracked.retain_grad()
        captured.append(tracked)
        return tracked

    handle = ple_module.register_forward_hook(hook)
    text_path = Path(args.text_file)
    token_ids = _load_existing_input_ids(
        path=text_path,
        input_ids_key=args.input_ids_key,
        max_records=args.max_records,
    )
    if not token_ids:
        tokenizer = _load_tokenizer(args.model_id, token=token)
        token_ids = _load_token_ids(
            path=text_path,
            text_key=args.text_key,
            input_ids_key=args.input_ids_key,
            tokenizer=tokenizer,
            max_records=args.max_records,
            add_special_tokens=bool(args.add_special_tokens),
        )
    batches = list(_iter_token_batches(token_ids, seq_len=args.seq_len, batch_size=args.batch_size))
    if args.max_batches > 0:
        batches = batches[: args.max_batches]
    if not batches:
        raise RuntimeError("No calibration batches were built for PLE Fisher collection.")

    diag = torch.zeros(num_layers, ple_dim, dtype=torch.float64)
    token_count = 0
    loss_sum = 0.0

    try:
        for batch_index, input_ids_cpu in enumerate(batches, 1):
            input_ids = input_ids_cpu.to(args.device)
            attention_mask = torch.ones_like(input_ids, device=args.device)
            captured.clear()
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits = out.logits.float()
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    reduction="mean",
                )
                loss.backward()
            if not captured or captured[-1].grad is None:
                raise RuntimeError("PLE output gradient was not captured.")
            grad = captured[-1].grad.detach().float()
            if int(grad.shape[-1]) != packed_dim:
                raise RuntimeError(f"Unexpected PLE grad width {int(grad.shape[-1])}, expected {packed_dim}.")
            grad = grad.reshape(-1, num_layers, ple_dim)
            diag += grad.square().sum(dim=0).double().cpu()
            token_count += int(grad.shape[0])
            loss_sum += float(loss.detach().cpu().item())
            print(
                f"PLE_FISHER batch={batch_index}/{len(batches)} "
                f"tokens={token_count} loss={float(loss.detach().cpu().item()):.6f}",
                flush=True,
            )
            del input_ids, attention_mask, out, logits, shift_logits, shift_labels, loss, grad
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        handle.remove()

    raw_diag = (diag / max(token_count, 1)).float().clamp_min(1.0e-30)
    weights = raw_diag / raw_diag.mean(dim=1, keepdim=True).clamp_min(1.0e-30)
    stats = _stats(weights)
    stats.update(
        {
            "model_id": args.model_id,
            "text_file": str(args.text_file),
            "text_key": args.text_key,
            "input_ids_key": args.input_ids_key,
            "max_records": int(args.max_records),
            "max_batches": int(args.max_batches),
            "seq_len": int(args.seq_len),
            "batch_size": int(args.batch_size),
            "tokens": int(token_count),
            "mean_loss": float(loss_sum / max(len(batches), 1)),
            "shape": [int(num_layers), int(ple_dim)],
        }
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weights": weights.cpu(),
            "ple_fisher_diag": raw_diag.cpu(),
            "stats": stats,
        },
        output,
    )
    summary_path = Path(args.json_summary) if args.json_summary else output.with_suffix(".json")
    summary_path.write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    print(f"PLE_FISHER wrote {output}")
    print(f"PLE_FISHER summary {summary_path}")


def _resolve_hf_token() -> str | None:
    for name in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value
    return None


def _load_tokenizer(model_id: str, *, token: str | None) -> Any:
    from transformers import AutoProcessor, AutoTokenizer

    try:
        processor = AutoProcessor.from_pretrained(model_id, token=token)
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None:
            return tokenizer
    except Exception:
        pass

    try:
        return AutoTokenizer.from_pretrained(model_id, token=token)
    except Exception as exc:
        if "PyPreTokenizerTypeWrapper" in str(exc):
            return AutoTokenizer.from_pretrained(model_id, token=token, use_fast=False)
        return _load_tokenizer_json(model_id, token=token)


def _load_tokenizer_json(model_id: str, *, token: str | None) -> Any:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer_path = hf_hub_download(repo_id=model_id, filename="tokenizer.json", token=token)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    return _TokenizerJsonAdapter(tokenizer)


class _TokenizerJsonAdapter:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.token_to_id("<eos>")

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids}


def _load_existing_input_ids(*, path: Path, input_ids_key: str, max_records: int) -> list[int]:
    if not path.exists():
        raise FileNotFoundError(path)
    ids: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if max_records > 0 and line_index >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            input_ids = record.get(input_ids_key)
            if isinstance(input_ids, list) and input_ids and all(isinstance(item, int) for item in input_ids):
                ids.extend(int(value) for value in input_ids)
    return ids


def _find_ple_module(model: Any) -> Any:
    for module in model.modules():
        if hasattr(module, "embed_tokens_per_layer"):
            return module.embed_tokens_per_layer
    raise RuntimeError("Could not find module attribute embed_tokens_per_layer.")


def _load_token_ids(
    *,
    path: Path,
    text_key: str,
    input_ids_key: str,
    tokenizer: Any,
    max_records: int,
    add_special_tokens: bool,
) -> list[int]:
    if not path.exists():
        raise FileNotFoundError(path)
    ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    with path.open("r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if max_records > 0 and line_index >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            input_ids = record.get(input_ids_key)
            if isinstance(input_ids, list) and input_ids and all(isinstance(item, int) for item in input_ids):
                ids.extend(int(value) for value in input_ids)
                continue
            text = str(record.get(text_key) or "")
            if not text:
                continue
            encoded = tokenizer(text, add_special_tokens=add_special_tokens)
            item_ids = encoded.get("input_ids", [])
            if item_ids and isinstance(item_ids[0], list):
                item_ids = item_ids[0]
            ids.extend(int(value) for value in item_ids)
            if eos is not None and not add_special_tokens:
                ids.append(int(eos))
    return ids


def _iter_token_batches(token_ids: list[int], *, seq_len: int, batch_size: int) -> Iterable[torch.Tensor]:
    seq_len = int(seq_len)
    batch_size = int(batch_size)
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    chunks = []
    for start in range(0, max(0, len(token_ids) - seq_len + 1), seq_len):
        chunks.append(torch.tensor(token_ids[start : start + seq_len], dtype=torch.long))
        if len(chunks) == batch_size:
            yield torch.stack(chunks, dim=0)
            chunks = []


def _stats(weights: torch.Tensor) -> dict[str, float]:
    flat = weights.float().reshape(-1)
    return {
        "min": float(flat.min().item()),
        "max": float(flat.max().item()),
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "p50": float(flat.quantile(0.50).item()),
        "p90": float(flat.quantile(0.90).item()),
        "p99": float(flat.quantile(0.99).item()),
    }


if __name__ == "__main__":
    main()
