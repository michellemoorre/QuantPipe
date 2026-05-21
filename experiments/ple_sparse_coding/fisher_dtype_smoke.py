#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.steps.load import _load_hf_model, _resolve_hf_tokens
from pipeline.steps.ple_sparse_coding import (
    _find_ple_module_for_fisher,
    _iter_objective_token_batches,
    _load_objective_token_ids,
    _normalize_objective_metric_or_weights,
)


DEFAULT_MODEL_ID = "google/gemma-4-E2B-it"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare native vs fp32 PLE Fisher hook dtypes.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--profile", default="light")
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--input-ids-key", default="input_ids")
    parser.add_argument("--max-records", type=int, default=64)
    parser.add_argument("--max-batches", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--num-groups", type=int, default=32)
    parser.add_argument("--clip", type=float, default=0.0)
    parser.add_argument("--power", type=float, default=1.0)
    parser.add_argument("--metric-shrinkage", type=float, default=0.25)
    parser.add_argument("--metric-eig-floor", type=float, default=0.0)
    parser.add_argument("--metric-eig-ceil", type=float, default=0.0)
    parser.add_argument("--out-dir", default="/workspace/logs/ple_fisher_dtype_smoke")
    return parser.parse_args()


def load_model(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import transformers
    from huggingface_hub import get_token as hf_get_token
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, str(args.dtype))
    tokens = _resolve_hf_tokens({}, env=os.environ, cached_token=hf_get_token())
    model_inputs, model, _used_token = _load_hf_model(
        hf_id=str(args.model_id),
        dtype=dtype,
        tokens=tokens,
        auto_tokenizer_cls=AutoTokenizer,
        auto_processor_cls=getattr(transformers, "AutoProcessor", None),
        processor_mode="auto",
        model_loader_cls=AutoModelForCausalLM,
    )
    model.eval()
    model.to(str(args.device))
    return model, model_inputs["tokenizer"], model_inputs.get("processor")


def load_batches(args: argparse.Namespace, tokenizer: Any, processor: Any) -> tuple[list[Any], dict[str, Any]]:
    token_ids, source_snapshot = _load_objective_token_ids(
        tokenizer=tokenizer,
        processor=processor,
        prompt_file=args.prompt_file,
        text_file=args.text_file,
        profile=str(args.profile),
        text_key=str(args.text_key),
        input_ids_key=str(args.input_ids_key),
        max_records=int(args.max_records),
        text_add_special_tokens=False,
        torch=torch,
    )
    batches = list(
        _iter_objective_token_batches(
            token_ids,
            seq_len=int(args.seq_len),
            batch_size=int(args.batch_size),
            torch=torch,
        )
    )
    if int(args.max_batches) > 0:
        batches = batches[: int(args.max_batches)]
    if not batches:
        raise RuntimeError("No calibration batches were built for Fisher dtype smoke.")
    return batches, source_snapshot


def collect_empirical_group_fisher(
    *,
    model: Any,
    batches: list[Any],
    args: argparse.Namespace,
    hook_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    import torch.nn.functional as F

    if int(args.ple_dim) % int(args.num_groups) != 0:
        raise ValueError(f"ple_dim={args.ple_dim} must be divisible by num_groups={args.num_groups}")
    ple_module = _find_ple_module_for_fisher(model)
    packed_dim = int(args.num_layers) * int(args.ple_dim)
    subdim = int(args.ple_dim) // int(args.num_groups)
    captured: list[Any] = []
    dtype_events: list[dict[str, str]] = []

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if not torch.is_tensor(output):
            raise TypeError(f"Expected tensor PLE output, got {type(output).__name__}")
        if hook_mode == "native":
            tracked = output.detach().requires_grad_(True)
            returned = tracked
        elif hook_mode == "fp32_leaf":
            tracked = output.detach().float().requires_grad_(True)
            returned = tracked.to(dtype=output.dtype)
        else:
            raise ValueError(f"Unsupported hook mode: {hook_mode}")
        tracked.retain_grad()
        captured.append(tracked)
        if len(dtype_events) < 3:
            dtype_events.append(
                {
                    "output": str(output.dtype),
                    "tracked": str(tracked.dtype),
                    "returned": str(returned.dtype),
                }
            )
        return returned

    was_training = bool(getattr(model, "training", False))
    old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)

    fisher = torch.zeros(
        int(args.num_layers),
        int(args.num_groups),
        subdim,
        subdim,
        dtype=torch.float64,
    )
    token_count = 0
    loss_sum = 0.0
    grad_dtypes: list[str] = []
    t0 = time.perf_counter()
    handle = ple_module.register_forward_hook(hook)
    try:
        for batch_index, input_ids_cpu in enumerate(batches, 1):
            input_ids = input_ids_cpu.to(str(args.device))
            attention_mask = torch.ones_like(input_ids, device=str(args.device))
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
                raise RuntimeError(f"PLE output gradient was not captured for hook_mode={hook_mode}")
            grad_raw = captured[-1].grad.detach()
            if len(grad_dtypes) < 3:
                grad_dtypes.append(str(grad_raw.dtype))
            grad = grad_raw.float()
            if int(grad.shape[-1]) != packed_dim:
                raise RuntimeError(f"Unexpected PLE grad width {int(grad.shape[-1])}, expected {packed_dim}")
            grad = grad.reshape(-1, int(args.num_layers), int(args.num_groups), subdim)
            fisher += torch.einsum("tlgd,tlge->lgde", grad, grad).double().cpu()
            token_count += int(grad.shape[0])
            loss_sum += float(loss.detach().cpu().item())
            print(
                f"[{hook_mode}] batch={batch_index}/{len(batches)} "
                f"tokens={token_count} loss={float(loss.detach().cpu().item()):.6f} "
                f"grad_dtype={grad_dtypes[-1]}",
                flush=True,
            )
            del input_ids, attention_mask, out, logits, shift_logits, shift_labels, loss, grad_raw, grad
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        handle.remove()
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()

    raw = (fisher / max(token_count, 1)).float()
    raw = 0.5 * (raw + raw.transpose(-1, -2))
    return raw.contiguous(), {
        "hook_mode": hook_mode,
        "seconds": time.perf_counter() - t0,
        "batches": int(len(batches)),
        "tokens": int(token_count),
        "mean_loss": float(loss_sum / max(len(batches), 1)),
        "dtype_events": dtype_events,
        "grad_dtypes": grad_dtypes,
    }


def tensor_stats(tensor: torch.Tensor) -> dict[str, float]:
    tensor = tensor.float().cpu()
    diag = tensor.diagonal(dim1=-2, dim2=-1)
    eigvals = torch.linalg.eigvalsh(tensor).reshape(-1, tensor.shape[-1])
    offdiag = tensor - torch.diag_embed(diag)
    return {
        "diag_min": float(diag.min().item()),
        "diag_max": float(diag.max().item()),
        "diag_mean": float(diag.mean().item()),
        "diag_std": float(diag.std(unbiased=False).item()),
        "eig_min": float(eigvals.min().item()),
        "eig_max": float(eigvals.max().item()),
        "eig_mean": float(eigvals.mean().item()),
        "offdiag_abs_mean": float(offdiag.abs().mean().item()),
        "trace_mean": float(diag.sum(dim=-1).mean().item()),
    }


def compare_tensors(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    ref = reference.double().cpu()
    cand = candidate.double().cpu()
    diff = cand - ref
    diag_ref = ref.diagonal(dim1=-2, dim2=-1).abs()
    diag_diff = diff.diagonal(dim1=-2, dim2=-1).abs()
    diag_rel = diag_diff / diag_ref.clamp_min(1.0e-30)
    eig_ref = torch.linalg.eigvalsh(ref.float()).double().reshape(-1, ref.shape[-1]).abs()
    eig_cand = torch.linalg.eigvalsh(cand.float()).double().reshape(-1, cand.shape[-1])
    eig_rel = (eig_cand - torch.linalg.eigvalsh(ref.float()).double().reshape(-1, ref.shape[-1])).abs()
    eig_rel = eig_rel / eig_ref.clamp_min(1.0e-30)
    return {
        "rel_fro_to_reference": float(diff.norm().item() / ref.norm().clamp_min(1.0e-30).item()),
        "rel_fro_to_candidate": float(diff.norm().item() / cand.norm().clamp_min(1.0e-30).item()),
        "cosine": float((ref.reshape(-1) @ cand.reshape(-1)).item() / (ref.norm() * cand.norm()).clamp_min(1.0e-30).item()),
        "max_abs": float(diff.abs().max().item()),
        "mean_abs": float(diff.abs().mean().item()),
        "diag_rel_mean": float(diag_rel.mean().item()),
        "diag_rel_p99": float(torch.quantile(diag_rel.reshape(-1).float(), 0.99).item()),
        "diag_rel_max": float(diag_rel.max().item()),
        "eig_rel_mean": float(eig_rel.mean().item()),
        "eig_rel_p99": float(torch.quantile(eig_rel.reshape(-1).float(), 0.99).item()),
        "eig_rel_max": float(eig_rel.max().item()),
    }


def write_summary(out_dir: Path, payload: dict[str, Any]) -> None:
    cmp_raw = payload["comparison"]["raw"]
    cmp_norm = payload["comparison"]["normalized"]
    native = payload["runs"]["native"]
    fp32 = payload["runs"]["fp32_leaf"]
    lines = [
        "# PLE Fisher Dtype Smoke",
        "",
        "## Setup",
        "",
        f"- model: `{payload['model_id']}`",
        f"- batches: `{native['batches']}`",
        f"- tokens: `{native['tokens']}`",
        f"- seq_len: `{payload['seq_len']}`",
        f"- group metric: `{payload['num_layers']} x {payload['num_groups']} x {payload['subdim']} x {payload['subdim']}`",
        f"- normalization: shrinkage={payload['normalization']['metric_shrinkage']}, "
        f"clip={payload['normalization']['clip']}, power={payload['normalization']['power']}, "
        f"eig_floor={payload['normalization']['metric_eig_floor']}, eig_ceil={payload['normalization']['metric_eig_ceil']}",
        "",
        "## Dtypes",
        "",
        "| mode | output | tracked | returned | grad |",
        "| --- | --- | --- | --- | --- |",
        "| native | "
        + " | ".join(
            [
                native["dtype_events"][0]["output"],
                native["dtype_events"][0]["tracked"],
                native["dtype_events"][0]["returned"],
                native["grad_dtypes"][0],
            ]
        )
        + " |",
        "| fp32_leaf | "
        + " | ".join(
            [
                fp32["dtype_events"][0]["output"],
                fp32["dtype_events"][0]["tracked"],
                fp32["dtype_events"][0]["returned"],
                fp32["grad_dtypes"][0],
            ]
        )
        + " |",
        "",
        "## Comparison",
        "",
        "| tensor | rel_fro | cosine | mean_abs | max_abs | diag_rel_p99 | eig_rel_p99 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| raw Fisher | {cmp_raw['rel_fro_to_reference']:.6e} | {cmp_raw['cosine']:.9f} | "
        f"{cmp_raw['mean_abs']:.6e} | {cmp_raw['max_abs']:.6e} | "
        f"{cmp_raw['diag_rel_p99']:.6e} | {cmp_raw['eig_rel_p99']:.6e} |",
        f"| normalized metric | {cmp_norm['rel_fro_to_reference']:.6e} | {cmp_norm['cosine']:.9f} | "
        f"{cmp_norm['mean_abs']:.6e} | {cmp_norm['max_abs']:.6e} | "
        f"{cmp_norm['diag_rel_p99']:.6e} | {cmp_norm['eig_rel_p99']:.6e} |",
        "",
        "## Raw Stats",
        "",
        "| mode | diag_mean | diag_std | eig_min | eig_max | offdiag_abs_mean | trace_mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in ("native", "fp32_leaf"):
        stats = payload["stats"][mode]["raw"]
        lines.append(
            f"| {mode} | {stats['diag_mean']:.6e} | {stats['diag_std']:.6e} | "
            f"{stats['eig_min']:.6e} | {stats['eig_max']:.6e} | "
            f"{stats['offdiag_abs_mean']:.6e} | {stats['trace_mean']:.6e} |"
        )
    lines.append("")
    out_dir.joinpath("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model, tokenizer, processor = load_model(args)
    batches, source_snapshot = load_batches(args, tokenizer, processor)
    print(f"Loaded {len(batches)} batches from {source_snapshot}", flush=True)

    native_raw, native_run = collect_empirical_group_fisher(
        model=model,
        batches=batches,
        args=args,
        hook_mode="native",
    )
    fp32_raw, fp32_run = collect_empirical_group_fisher(
        model=model,
        batches=batches,
        args=args,
        hook_mode="fp32_leaf",
    )
    native_norm = _normalize_objective_metric_or_weights(
        native_raw,
        clip=float(args.clip),
        power=float(args.power),
        metric_shrinkage=float(args.metric_shrinkage),
        metric_eig_floor=float(args.metric_eig_floor),
        metric_eig_ceil=float(args.metric_eig_ceil),
        torch=torch,
    )
    fp32_norm = _normalize_objective_metric_or_weights(
        fp32_raw,
        clip=float(args.clip),
        power=float(args.power),
        metric_shrinkage=float(args.metric_shrinkage),
        metric_eig_floor=float(args.metric_eig_floor),
        metric_eig_ceil=float(args.metric_eig_ceil),
        torch=torch,
    )

    payload = {
        "model_id": str(args.model_id),
        "dtype": str(args.dtype),
        "device": str(args.device),
        "seq_len": int(args.seq_len),
        "batch_size": int(args.batch_size),
        "max_records": int(args.max_records),
        "num_layers": int(args.num_layers),
        "ple_dim": int(args.ple_dim),
        "num_groups": int(args.num_groups),
        "subdim": int(args.ple_dim) // int(args.num_groups),
        "source": source_snapshot,
        "normalization": {
            "clip": float(args.clip),
            "power": float(args.power),
            "metric_shrinkage": float(args.metric_shrinkage),
            "metric_eig_floor": float(args.metric_eig_floor),
            "metric_eig_ceil": float(args.metric_eig_ceil),
        },
        "runs": {
            "native": native_run,
            "fp32_leaf": fp32_run,
        },
        "stats": {
            "native": {
                "raw": tensor_stats(native_raw),
                "normalized": tensor_stats(native_norm),
            },
            "fp32_leaf": {
                "raw": tensor_stats(fp32_raw),
                "normalized": tensor_stats(fp32_norm),
            },
        },
        "comparison": {
            "raw": compare_tensors(native_raw, fp32_raw),
            "normalized": compare_tensors(native_norm, fp32_norm),
        },
    }
    out_dir.joinpath("metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_summary(out_dir, payload)
    print(out_dir.joinpath("summary.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
