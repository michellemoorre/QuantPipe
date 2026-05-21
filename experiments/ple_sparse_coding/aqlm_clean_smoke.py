#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ple_sparse_coding.aqlm_metric_smoke import (
    build_metric_map,
    find_ple_weight,
    parse_ints,
    parse_names,
    raw_relative_mse,
    reconstruct_beam_metric,
    reconstruct_greedy_metric,
    stable_name_offset,
    train_residual_codebooks_metric,
    weighted_relative_mse,
)
from experiments.ple_sparse_coding.codec import load_sparse_ple_payload


DEFAULT_MODEL_ID = "google/gemma-4-E2B-it"
DEFAULT_LAYERS = (2, 4, 9, 12)


@dataclass
class CleanAQLMResult:
    layer: int
    variant: str
    metric: str
    group_size: int
    groups: int
    stages: int
    num_codes: int
    beam_size: int
    train_tokens: int
    val_tokens: int
    raw_full_rel_mse: float
    metric_full_rel_mse: float
    seconds: float
    est_total_mib_fp16_codebook: float | None


def make_group_slices(width: int, group_size: int) -> list[slice]:
    if group_size <= 0 or group_size >= width:
        return [slice(0, width)]
    if width % group_size != 0:
        raise ValueError(f"group_size={group_size} must divide width={width}")
    return [slice(start, start + group_size) for start in range(0, width, group_size)]


def estimate_aqlm_storage_mib(
    *,
    vocab_size: int,
    num_layers: int,
    ple_dim: int,
    group_size: int,
    num_codes: int,
    stages: int,
) -> float:
    groups = len(make_group_slices(ple_dim, group_size))
    code_dim = ple_dim // groups
    assignment_bits = math.ceil(math.log2(num_codes))
    assign_bytes = vocab_size * num_layers * groups * stages * assignment_bits / 8.0
    codebook_bytes = num_layers * groups * stages * num_codes * code_dim * 2.0
    return (assign_bytes + codebook_bytes) / (1024.0 * 1024.0)


def evaluate_sparse_payload(
    *,
    payload_name: str,
    payload_module: torch.nn.Module,
    payload_mib: float,
    val_ids: torch.Tensor,
    layer: int,
    x_val: torch.Tensor,
    coord_weight: torch.Tensor,
    num_layers: int,
    ple_dim: int,
    assign_chunk: int,
    metric_name: str,
) -> CleanAQLMResult:
    t0 = time.perf_counter()
    parts = []
    for start in range(0, val_ids.numel(), assign_chunk):
        stop = min(start + assign_chunk, val_ids.numel())
        out = payload_module(val_ids[start:stop].view(1, -1))
        parts.append(out.reshape(stop - start, num_layers, ple_dim)[:, layer].float())
    sparse_val = torch.cat(parts, dim=0) / float(payload_module.embed_scale)
    err = x_val - sparse_val
    return CleanAQLMResult(
        layer=layer,
        variant=f"sparse_payload:{payload_name}",
        metric=metric_name,
        group_size=0,
        groups=0,
        stages=0,
        num_codes=0,
        beam_size=0,
        train_tokens=0,
        val_tokens=int(val_ids.numel()),
        raw_full_rel_mse=raw_relative_mse(err, x_val),
        metric_full_rel_mse=weighted_relative_mse(err, x_val, coord_weight),
        seconds=time.perf_counter() - t0,
        est_total_mib_fp16_codebook=float(payload_mib),
    )


def run_layer_metric(
    weight: torch.Tensor,
    *,
    layer: int,
    metric_name: str,
    coord_weight_cpu: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    group_size: int,
    stages_grid: list[int],
    num_codes: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    beam_sizes: list[int],
    seed: int,
    refit_iters: int,
    sparse_payloads: list[tuple[str, torch.nn.Module, float]],
    num_layers: int,
    ple_dim: int,
) -> list[CleanAQLMResult]:
    start_col = layer * ple_dim
    stop_col = start_col + ple_dim
    x_train = weight.index_select(0, train_ids)[:, start_col:stop_col].float()
    x_val = weight.index_select(0, val_ids)[:, start_col:stop_col].float()

    coord_weight = coord_weight_cpu.to(device=x_val.device, dtype=torch.float32)
    coord_weight = coord_weight / coord_weight.mean().clamp_min(1.0e-8)
    sqrt_weight = coord_weight.sqrt().to(device=x_val.device, dtype=torch.float32)
    x_train_metric = x_train * sqrt_weight
    x_val_metric = x_val * sqrt_weight

    results: list[CleanAQLMResult] = []
    for payload_name, payload_module, payload_mib in sparse_payloads:
        results.append(
            evaluate_sparse_payload(
                payload_name=payload_name,
                payload_module=payload_module,
                payload_mib=payload_mib,
                val_ids=val_ids,
                layer=layer,
                x_val=x_val,
                coord_weight=coord_weight,
                num_layers=num_layers,
                ple_dim=ple_dim,
                assign_chunk=assign_chunk,
                metric_name=metric_name,
            )
        )

    group_slices = make_group_slices(ple_dim, group_size)
    max_stages = max(stages_grid)
    seed_base = seed + 100_003 * layer + 41 * stable_name_offset(metric_name)
    t0 = time.perf_counter()
    codebooks_by_group: list[list[torch.Tensor]] = []
    for group_idx, group_slice in enumerate(group_slices):
        codebooks_by_group.append(
            train_residual_codebooks_metric(
                x_train_metric[:, group_slice],
                num_codes=num_codes,
                stages=max_stages,
                kmeans_iters=kmeans_iters,
                kmeans_chunk=kmeans_chunk,
                assign_chunk=assign_chunk,
                seed=seed_base + 7001 * group_idx,
                refit_iters=refit_iters,
            )
        )
    train_seconds = time.perf_counter() - t0

    for stages in stages_grid:
        greedy_metric_hat = torch.empty_like(x_val_metric)
        for group_slice, group_codebooks in zip(group_slices, codebooks_by_group):
            greedy_metric_hat[:, group_slice] = reconstruct_greedy_metric(
                x_val_metric[:, group_slice],
                group_codebooks[:stages],
                chunk=assign_chunk,
            )
        for variant_name, beam_size, metric_hat, extra_seconds in [("greedy", 1, greedy_metric_hat, 0.0)]:
            x_hat = metric_hat / sqrt_weight
            err = x_val - x_hat
            results.append(
                CleanAQLMResult(
                    layer=layer,
                    variant=f"clean_aqlm_{variant_name}",
                    metric=metric_name,
                    group_size=int(group_size),
                    groups=len(group_slices),
                    stages=stages,
                    num_codes=num_codes,
                    beam_size=beam_size,
                    train_tokens=int(train_ids.numel()),
                    val_tokens=int(val_ids.numel()),
                    raw_full_rel_mse=raw_relative_mse(err, x_val),
                    metric_full_rel_mse=weighted_relative_mse(err, x_val, coord_weight),
                    seconds=train_seconds + extra_seconds,
                    est_total_mib_fp16_codebook=estimate_aqlm_storage_mib(
                        vocab_size=weight.shape[0],
                        num_layers=num_layers,
                        ple_dim=ple_dim,
                        group_size=group_size,
                        num_codes=num_codes,
                        stages=stages,
                    ),
                )
            )
        for beam_size in beam_sizes:
            if beam_size <= 1:
                continue
            t_beam = time.perf_counter()
            beam_metric_hat = torch.empty_like(x_val_metric)
            for group_slice, group_codebooks in zip(group_slices, codebooks_by_group):
                beam_metric_hat[:, group_slice] = reconstruct_beam_metric(
                    x_val_metric[:, group_slice],
                    group_codebooks[:stages],
                    beam_size=beam_size,
                    chunk=assign_chunk,
                )
            beam_seconds = time.perf_counter() - t_beam
            x_hat = beam_metric_hat / sqrt_weight
            err = x_val - x_hat
            results.append(
                CleanAQLMResult(
                    layer=layer,
                    variant=f"clean_aqlm_beam{beam_size}",
                    metric=metric_name,
                    group_size=int(group_size),
                    groups=len(group_slices),
                    stages=stages,
                    num_codes=num_codes,
                    beam_size=beam_size,
                    train_tokens=int(train_ids.numel()),
                    val_tokens=int(val_ids.numel()),
                    raw_full_rel_mse=raw_relative_mse(err, x_val),
                    metric_full_rel_mse=weighted_relative_mse(err, x_val, coord_weight),
                    seconds=train_seconds + beam_seconds,
                    est_total_mib_fp16_codebook=estimate_aqlm_storage_mib(
                        vocab_size=weight.shape[0],
                        num_layers=num_layers,
                        ple_dim=ple_dim,
                        group_size=group_size,
                        num_codes=num_codes,
                        stages=stages,
                    ),
                )
            )
    return results


def write_reports(results: list[CleanAQLMResult], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    by_key: dict[tuple[str, str, int, int, int], list[CleanAQLMResult]] = {}
    for result in results:
        by_key.setdefault(
            (result.metric, result.variant, result.group_size, result.num_codes, result.stages),
            [],
        ).append(result)
    summary_rows = []
    for (metric, variant, group_size, num_codes, stages), group in sorted(by_key.items()):
        summary_rows.append(
            {
                "metric": metric,
                "variant": variant,
                "group_size": group_size,
                "num_codes": num_codes,
                "stages": stages,
                "layers": len(group),
                "mean_raw_full_rel_mse": sum(item.raw_full_rel_mse for item in group) / len(group),
                "mean_metric_full_rel_mse": sum(item.metric_full_rel_mse for item in group) / len(group),
                "est_total_mib_fp16_codebook": group[0].est_total_mib_fp16_codebook,
            }
        )
    payload = {
        "args": vars(args),
        "note": "Clean AQLM smoke: raw 256D PLE rows, raw coordinate groups, no DCT, no prenorm, no row gain, no sparse sidecar.",
        "summary": summary_rows,
        "per_layer": rows,
    }
    (out_dir / "ple_aqlm_clean_smoke.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# PLE Clean AQLM Smoke",
        "",
        "Clean setup: raw `E[v,l,:]` in `R^256`, split into raw coordinate groups, additive codebooks per group.",
        "No DCT, no lowband, no row gain, no mu/sigma, no sparse OMP in the AQLM candidate.",
        "",
        "## Summary",
        "",
        "| metric | variant | group | K | stages | layers | raw full relMSE | metric full relMSE | est MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary_rows, key=lambda item: (item["metric"], item["mean_metric_full_rel_mse"])):
        mib = row["est_total_mib_fp16_codebook"]
        lines.append(
            "| {metric} | {variant} | {group_size} | {num_codes} | {stages} | {layers} | "
            "{mean_raw_full_rel_mse:.6f} | {mean_metric_full_rel_mse:.6f} | {mib} |".format(
                **row,
                mib="n/a" if mib is None else f"{mib:.1f}",
            )
        )
    lines.extend(
        [
            "",
            "## Per Layer",
            "",
            "| layer | metric | variant | group | K | stages | raw full | metric full | seconds |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for result in sorted(results, key=lambda item: (item.layer, item.metric, item.variant, item.group_size, item.num_codes, item.stages)):
        lines.append(
            f"| {result.layer} | {result.metric} | {result.variant} | {result.group_size} | "
            f"{result.num_codes} | {result.stages} | {result.raw_full_rel_mse:.6f} | "
            f"{result.metric_full_rel_mse:.6f} | {result.seconds:.1f} |"
        )
    (out_dir / "ple_aqlm_clean_smoke.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean AQLM-style codebook smoke for Gemma4 PLE.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--layers", default=",".join(str(v) for v in DEFAULT_LAYERS))
    parser.add_argument("--metrics", default="identity")
    parser.add_argument("--objective-weight-file", default=None)
    parser.add_argument("--objective-weight-clip", type=float, default=30.0)
    parser.add_argument("--objective-weight-power", type=float, default=1.0)
    parser.add_argument("--train-tokens", type=int, default=16384)
    parser.add_argument("--val-tokens", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--num-codes", type=int, default=256)
    parser.add_argument("--stages", default="1")
    parser.add_argument("--beam-sizes", default="")
    parser.add_argument("--kmeans-iters", type=int, default=6)
    parser.add_argument("--kmeans-chunk", type=int, default=4096)
    parser.add_argument("--assign-chunk", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--refit-iters", type=int, default=0)
    parser.add_argument(
        "--sparse-payload",
        action="append",
        default=[],
        help="Optional NAME=PATH sparse_ple payload baseline to evaluate on the same val rows.",
    )
    parser.add_argument("--sparse-payload-mib", type=float, default=None)
    parser.add_argument("--out-dir", default="/workspace/logs/ple_aqlm_clean_smoke")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    layers = parse_ints(args.layers, DEFAULT_LAYERS)
    metric_names = parse_names(args.metrics, ("identity",))
    stages_grid = parse_ints(args.stages, (1,))
    beam_sizes = parse_ints(args.beam_sizes, ())

    from transformers import AutoModelForCausalLM

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype, token=token)
    model.to(device)
    model.eval()
    weight = find_ple_weight(model).detach()
    vocab_size, packed_dim = weight.shape
    if packed_dim % 256 != 0:
        raise RuntimeError(f"Unexpected PLE packed dim {packed_dim}; expected multiple of 256")
    num_layers = packed_dim // 256
    ple_dim = 256
    if ple_dim % int(args.group_size) != 0:
        raise ValueError(f"--group-size={args.group_size} must divide ple_dim={ple_dim}")

    metrics = build_metric_map(
        model,
        metric_names=metric_names,
        objective_weight_file=Path(args.objective_weight_file) if args.objective_weight_file else None,
        num_layers=num_layers,
        ple_dim=ple_dim,
        clip=float(args.objective_weight_clip),
        power=float(args.objective_weight_power),
    )
    if not metrics:
        raise RuntimeError("No metrics selected.")

    needed = args.train_tokens + args.val_tokens
    if needed > vocab_size:
        raise ValueError(f"train+val token count {needed} exceeds vocab size {vocab_size}")
    perm = torch.randperm(vocab_size, generator=torch.Generator(device="cpu").manual_seed(args.seed))
    train_ids = perm[: args.train_tokens].to(device=device)
    val_ids = perm[args.train_tokens : needed].to(device=device)

    sparse_payloads: list[tuple[str, torch.nn.Module, float]] = []
    for item in args.sparse_payload:
        if "=" in item:
            name, raw_path = item.split("=", 1)
        else:
            raw_path = item
            name = Path(raw_path).stem
        payload_module = load_sparse_ple_payload(Path(raw_path), compute_dtype=dtype).to(device)
        payload_module.eval()
        payload_mib = (
            float(args.sparse_payload_mib)
            if args.sparse_payload_mib is not None
            else sum(payload_module.storage_bytes().values()) / (1024.0 * 1024.0)
        )
        sparse_payloads.append((name, payload_module, payload_mib))

    all_results: list[CleanAQLMResult] = []
    with torch.no_grad():
        for metric_name, coord_weights in metrics.items():
            print(f"=== metric {metric_name} ===", flush=True)
            for layer in layers:
                print(f"=== layer {layer} ===", flush=True)
                all_results.extend(
                    run_layer_metric(
                        weight,
                        layer=layer,
                        metric_name=metric_name,
                        coord_weight_cpu=coord_weights[layer],
                        train_ids=train_ids,
                        val_ids=val_ids,
                        group_size=int(args.group_size),
                        stages_grid=stages_grid,
                        num_codes=int(args.num_codes),
                        kmeans_iters=int(args.kmeans_iters),
                        kmeans_chunk=int(args.kmeans_chunk),
                        assign_chunk=int(args.assign_chunk),
                        beam_sizes=beam_sizes,
                        seed=int(args.seed),
                        refit_iters=int(args.refit_iters),
                        sparse_payloads=sparse_payloads,
                        num_layers=num_layers,
                        ple_dim=ple_dim,
                    )
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    write_reports(all_results, Path(args.out_dir), args)
    print(f"Wrote reports to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
