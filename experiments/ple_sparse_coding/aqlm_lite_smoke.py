#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Iterable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ple_sparse_coding.codec import gpu_kmeans, load_sparse_ple_payload, make_dct_basis


DEFAULT_MODEL_ID = "google/gemma-4-E2B-it"
DEFAULT_LAYERS = (2, 3, 4, 6, 9, 12)


@dataclass
class AQResult:
    layer: int
    variant: str
    stages: int
    num_codes: int
    train_tokens: int
    val_tokens: int
    normalized_tail: bool
    stage_gain: bool
    refine_iters: int
    full_rel_mse: float
    tail_rel_mse: float
    lowband_rel_mse: float
    seconds: float
    est_total_mib_bf16_lowband: float
    est_total_mib_q4_lowband: float
    est_total_mib_q4_lowband_q8_gain: float | None


def parse_ints(raw: str | None, default: Iterable[int]) -> list[int]:
    if raw is None or raw.strip() == "":
        return list(default)
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def find_ple_weight(model: torch.nn.Module) -> torch.Tensor:
    for module in model.modules():
        if hasattr(module, "embed_tokens_per_layer"):
            emb = module.embed_tokens_per_layer
            if not hasattr(emb, "weight"):
                raise RuntimeError("embed_tokens_per_layer exists but does not expose weight")
            return emb.weight
    raise RuntimeError("Could not find embed_tokens_per_layer.weight")


def assign_nearest(x: torch.Tensor, centers: torch.Tensor, chunk: int) -> torch.Tensor:
    labels = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    center_norms = centers.square().sum(dim=1)
    for start in range(0, x.shape[0], chunk):
        stop = min(start + chunk, x.shape[0])
        xb = x[start:stop]
        distances = xb.square().sum(dim=1, keepdim=True) + center_norms.unsqueeze(0) - 2.0 * (xb @ centers.T)
        labels[start:stop] = distances.argmin(dim=1)
    return labels


def reconstruct_greedy(
    x: torch.Tensor,
    codebooks: list[torch.Tensor],
    gains: list[float],
    *,
    chunk: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    residual = x
    recon = torch.zeros_like(x)
    labels_out: list[torch.Tensor] = []
    for centers, gain in zip(codebooks, gains):
        scaled = centers * float(gain)
        labels = assign_nearest(residual, scaled, chunk)
        contribution = scaled[labels]
        recon = recon + contribution
        residual = residual - contribution
        labels_out.append(labels)
    return recon, labels_out


def update_centers_from_assignments(
    targets: torch.Tensor,
    labels: torch.Tensor,
    old_centers: torch.Tensor,
) -> torch.Tensor:
    centers = torch.zeros_like(old_centers)
    counts = torch.zeros(old_centers.shape[0], dtype=targets.dtype, device=targets.device)
    centers.index_add_(0, labels, targets)
    counts.index_add_(0, labels, torch.ones_like(labels, dtype=targets.dtype))
    nonempty = counts > 0
    centers[nonempty] = centers[nonempty] / counts[nonempty, None]
    centers[~nonempty] = old_centers[~nonempty]
    return centers


def train_rvq(
    train: torch.Tensor,
    *,
    num_codes: int,
    stages: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    seed: int,
    stage_gain: bool,
    refine_iters: int,
) -> tuple[list[torch.Tensor], list[float]]:
    codebooks: list[torch.Tensor] = []
    gains: list[float] = []
    residual = train
    for stage_idx in range(stages):
        centers, labels = gpu_kmeans(
            residual,
            num_codes=num_codes,
            n_iter=kmeans_iters,
            chunk=kmeans_chunk,
            seed=seed + 1009 * stage_idx,
        )
        gain = 1.0
        if stage_gain:
            chosen = centers[labels]
            denom = chosen.square().sum().clamp_min(1.0e-12)
            gain = float((residual * chosen).sum().div(denom).item())
            centers = centers * gain
            gain = 1.0
        codebooks.append(centers.contiguous())
        gains.append(gain)
        residual = residual - centers[labels]

    if refine_iters <= 0:
        return codebooks, gains

    recon, labels_by_stage = reconstruct_greedy(train, codebooks, gains, chunk=assign_chunk)
    for _ in range(refine_iters):
        for stage_idx in range(stages):
            centers = codebooks[stage_idx]
            gain = float(gains[stage_idx])
            labels = labels_by_stage[stage_idx]
            old_contribution = centers[labels] * gain
            target = train - recon + old_contribution
            if gain != 1.0:
                target = target / gain
            centers = update_centers_from_assignments(target, labels, centers)
            if stage_gain:
                chosen = centers[labels]
                denom = chosen.square().sum().clamp_min(1.0e-12)
                gain = float((target * chosen).sum().div(denom).item())
                gains[stage_idx] = gain
            codebooks[stage_idx] = centers.contiguous()

            new_scaled = centers * float(gains[stage_idx])
            target_residual = train - recon + old_contribution
            new_labels = assign_nearest(target_residual, new_scaled, assign_chunk)
            new_contribution = new_scaled[new_labels]
            recon = recon - old_contribution + new_contribution
            labels_by_stage[stage_idx] = new_labels
    return codebooks, gains


def relative_mse(num: torch.Tensor, den: torch.Tensor) -> float:
    return float(num.float().square().sum().div(den.float().square().sum().clamp_min(1.0e-12)).item())


def estimate_storage_mib(
    *,
    vocab_size: int,
    num_layers: int,
    ple_dim: int,
    lowband_r: int,
    tail_dim: int,
    num_codes: int,
    stages: int,
    normalized_tail: bool,
) -> tuple[float, float, float | None]:
    assignment_bits = math.ceil(math.log2(num_codes))
    assign_bytes = vocab_size * num_layers * stages * assignment_bits / 8.0
    codebook_bytes = num_layers * stages * num_codes * tail_dim * 2.0
    lowband_bf16_bytes = vocab_size * num_layers * lowband_r * 2.0
    lowband_q4_bytes = vocab_size * num_layers * lowband_r * 4.0 / 8.0
    gain_bf16_bytes = vocab_size * num_layers * 2.0 if normalized_tail else 0.0
    gain_q8_bytes = vocab_size * num_layers if normalized_tail else 0.0
    mib = 1024.0 * 1024.0
    bf16_lowband = (assign_bytes + codebook_bytes + lowband_bf16_bytes + gain_bf16_bytes) / mib
    q4_lowband = (assign_bytes + codebook_bytes + lowband_q4_bytes + gain_bf16_bytes) / mib
    q4_lowband_q8_gain = None
    if normalized_tail:
        q4_lowband_q8_gain = (assign_bytes + codebook_bytes + lowband_q4_bytes + gain_q8_bytes) / mib
    return bf16_lowband, q4_lowband, q4_lowband_q8_gain


def run_layer(
    weight: torch.Tensor,
    *,
    layer: int,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    low_basis: torch.Tensor,
    tail_basis: torch.Tensor,
    stages_grid: list[int],
    num_codes: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    seed: int,
    normalized_tail_options: list[bool],
    stage_gain_options: list[bool],
    refine_iters_options: list[int],
    sparse_payloads: list[tuple[str, torch.nn.Module, float]],
    num_layers: int,
    ple_dim: int,
) -> list[AQResult]:
    start_col = layer * ple_dim
    stop_col = start_col + ple_dim
    x_train = weight.index_select(0, train_ids)[:, start_col:stop_col].float()
    x_val = weight.index_select(0, val_ids)[:, start_col:stop_col].float()
    low_train = x_train @ low_basis.T
    low_val = x_val @ low_basis.T
    tail_train = x_train @ tail_basis.T
    tail_val = x_val @ tail_basis.T
    low_recon_val = low_val @ low_basis
    lowband_rel = relative_mse(x_val - low_recon_val, x_val)

    results: list[AQResult] = []
    for payload_name, payload_module, payload_mib in sparse_payloads:
        t0 = time.perf_counter()
        sparse_parts = []
        for start in range(0, val_ids.numel(), assign_chunk):
            stop = min(start + assign_chunk, val_ids.numel())
            out = payload_module(val_ids[start:stop].view(1, -1))
            sparse_parts.append(out.reshape(stop - start, num_layers, ple_dim)[:, layer].float())
        sparse_val = torch.cat(sparse_parts, dim=0) / float(payload_module.embed_scale)
        seconds = time.perf_counter() - t0
        sparse_tail = sparse_val @ tail_basis.T
        results.append(
            AQResult(
                layer=layer,
                variant=f"sparse_payload:{payload_name}",
                stages=0,
                num_codes=0,
                train_tokens=int(train_ids.numel()),
                val_tokens=int(val_ids.numel()),
                normalized_tail=False,
                stage_gain=False,
                refine_iters=0,
                full_rel_mse=relative_mse(x_val - sparse_val, x_val),
                tail_rel_mse=relative_mse(tail_val - sparse_tail, tail_val),
                lowband_rel_mse=lowband_rel,
                seconds=seconds,
                est_total_mib_bf16_lowband=payload_mib,
                est_total_mib_q4_lowband=payload_mib,
                est_total_mib_q4_lowband_q8_gain=None,
            )
        )

    for normalized_tail in normalized_tail_options:
        if normalized_tail:
            train_gain = tail_train.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
            val_gain = tail_val.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
            y_train = tail_train / train_gain
            y_val = tail_val / val_gain
        else:
            train_gain = None
            val_gain = None
            y_train = tail_train
            y_val = tail_val
        for stage_gain in stage_gain_options:
            for refine_iters in refine_iters_options:
                max_stages = max(stages_grid)
                t0 = time.perf_counter()
                codebooks, gains = train_rvq(
                    y_train,
                    num_codes=num_codes,
                    stages=max_stages,
                    kmeans_iters=kmeans_iters,
                    kmeans_chunk=kmeans_chunk,
                    assign_chunk=assign_chunk,
                    seed=seed + 100_003 * layer + 17 * int(normalized_tail) + 31 * int(stage_gain),
                    stage_gain=stage_gain,
                    refine_iters=refine_iters,
                )
                train_seconds = time.perf_counter() - t0
                for stages in stages_grid:
                    tail_hat_val, _ = reconstruct_greedy(
                        y_val,
                        codebooks[:stages],
                        gains[:stages],
                        chunk=assign_chunk,
                    )
                    if normalized_tail:
                        tail_hat_val = tail_hat_val * val_gain
                    x_hat_val = low_recon_val + tail_hat_val @ tail_basis
                    tail_num = tail_val - tail_hat_val
                    bf16_lowband, q4_lowband, q4_lowband_q8_gain = estimate_storage_mib(
                        vocab_size=weight.shape[0],
                        num_layers=num_layers,
                        ple_dim=ple_dim,
                        lowband_r=low_basis.shape[0],
                        tail_dim=tail_basis.shape[0],
                        num_codes=num_codes,
                        stages=stages,
                        normalized_tail=normalized_tail,
                    )
                    variant = (
                        f"{'normtail' if normalized_tail else 'rawtail'}"
                        f"_{'stagegain' if stage_gain else 'nogain'}"
                        f"_refine{refine_iters}"
                    )
                    results.append(
                        AQResult(
                            layer=layer,
                            variant=variant,
                            stages=stages,
                            num_codes=num_codes,
                            train_tokens=int(train_ids.numel()),
                            val_tokens=int(val_ids.numel()),
                            normalized_tail=normalized_tail,
                            stage_gain=stage_gain,
                            refine_iters=refine_iters,
                            full_rel_mse=relative_mse(x_val - x_hat_val, x_val),
                            tail_rel_mse=relative_mse(tail_num, tail_val),
                            lowband_rel_mse=lowband_rel,
                            seconds=train_seconds,
                            est_total_mib_bf16_lowband=bf16_lowband,
                            est_total_mib_q4_lowband=q4_lowband,
                            est_total_mib_q4_lowband_q8_gain=q4_lowband_q8_gain,
                        )
                    )
    return results


def write_reports(results: list[AQResult], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    by_key: dict[tuple[str, int], list[AQResult]] = {}
    for result in results:
        by_key.setdefault((result.variant, result.stages), []).append(result)
    summary_rows = []
    for (variant, stages), group in sorted(by_key.items(), key=lambda item: (item[0][0], item[0][1])):
        full = sum(item.full_rel_mse for item in group) / len(group)
        tail = sum(item.tail_rel_mse for item in group) / len(group)
        summary_rows.append(
            {
                "variant": variant,
                "stages": stages,
                "layers": len(group),
                "mean_full_rel_mse": full,
                "mean_tail_rel_mse": tail,
                "est_total_mib_bf16_lowband": group[0].est_total_mib_bf16_lowband,
                "est_total_mib_q4_lowband": group[0].est_total_mib_q4_lowband,
                "est_total_mib_q4_lowband_q8_gain": group[0].est_total_mib_q4_lowband_q8_gain,
            }
        )
    payload = {
        "args": vars(args),
        "summary": summary_rows,
        "per_layer": rows,
    }
    (out_dir / "ple_aqlm_lite_smoke.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# PLE AQLM-Lite Smoke",
        "",
        "This is a local RD smoke for additive codebooks on DCT-tail PLE rows.",
        "",
        "## Summary",
        "",
        "| variant | stages | layers | mean full relMSE | mean tail relMSE | est MiB bf16-lowband | est MiB q4-lowband | est MiB q4-lowband+q8-gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary_rows, key=lambda item: item["mean_full_rel_mse"]):
        q8_gain = row["est_total_mib_q4_lowband_q8_gain"]
        lines.append(
            "| {variant} | {stages} | {layers} | {mean_full_rel_mse:.6f} | "
            "{mean_tail_rel_mse:.6f} | {est_total_mib_bf16_lowband:.1f} | "
            "{est_total_mib_q4_lowband:.1f} | {q8_gain} |".format(
                **row,
                q8_gain="n/a" if q8_gain is None else f"{q8_gain:.1f}",
            )
        )
    lines.extend(
        [
            "",
            "## Per Layer",
            "",
            "| layer | variant | stages | full relMSE | tail relMSE | lowband relMSE | seconds |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for result in sorted(results, key=lambda item: (item.layer, item.variant, item.stages)):
        lines.append(
            f"| {result.layer} | {result.variant} | {result.stages} | "
            f"{result.full_rel_mse:.6f} | {result.tail_rel_mse:.6f} | "
            f"{result.lowband_rel_mse:.6f} | {result.seconds:.1f} |"
        )
    (out_dir / "ple_aqlm_lite_smoke.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local AQLM-lite additive-codebook smoke for Gemma4 PLE.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--layers", default=",".join(str(v) for v in DEFAULT_LAYERS))
    parser.add_argument("--train-tokens", type=int, default=32768)
    parser.add_argument("--val-tokens", type=int, default=8192)
    parser.add_argument("--lowband-r", type=int, default=2)
    parser.add_argument("--num-codes", type=int, default=256)
    parser.add_argument("--stages", default="4,8,12,16")
    parser.add_argument("--kmeans-iters", type=int, default=8)
    parser.add_argument("--kmeans-chunk", type=int, default=4096)
    parser.add_argument("--assign-chunk", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--normalized-tail", action="store_true")
    parser.add_argument("--raw-tail", action="store_true")
    parser.add_argument("--stage-gain", action="store_true")
    parser.add_argument("--no-stage-gain", action="store_true")
    parser.add_argument("--refine-iters", default="0")
    parser.add_argument(
        "--sparse-payload",
        action="append",
        default=[],
        help="Optional NAME=PATH sparse_ple payload baseline to evaluate on the same val rows.",
    )
    parser.add_argument(
        "--sparse-payload-mib",
        type=float,
        default=None,
        help="Override sparse payload storage estimate when comparing against an active packed artifact.",
    )
    parser.add_argument("--out-dir", default="/workspace/logs/ple_aqlm_lite_smoke")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    layers = parse_ints(args.layers, DEFAULT_LAYERS)
    stages_grid = parse_ints(args.stages, (4, 8, 12, 16))
    refine_iters_options = parse_ints(args.refine_iters, (0,))
    normalized_tail_options = []
    if args.raw_tail or not args.normalized_tail:
        normalized_tail_options.append(False)
    if args.normalized_tail:
        normalized_tail_options.append(True)
    stage_gain_options = []
    if args.no_stage_gain or not args.stage_gain:
        stage_gain_options.append(False)
    if args.stage_gain:
        stage_gain_options.append(True)

    from transformers import AutoModelForCausalLM

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype, token=token)
    model.to(device)
    model.eval()
    weight = find_ple_weight(model).detach()
    vocab_size, packed_dim = weight.shape
    num_layers = max(layers) + 1
    if packed_dim % 256 != 0:
        raise RuntimeError(f"Unexpected PLE packed dim {packed_dim}; expected multiple of 256")
    inferred_layers = packed_dim // 256
    num_layers = inferred_layers
    ple_dim = 256
    if args.lowband_r < 0 or args.lowband_r >= ple_dim:
        raise ValueError(f"--lowband-r must be in [0, {ple_dim - 1}]")
    needed = args.train_tokens + args.val_tokens
    if needed > vocab_size:
        raise ValueError(f"train+val token count {needed} exceeds vocab size {vocab_size}")
    perm = torch.randperm(vocab_size, generator=torch.Generator(device="cpu").manual_seed(args.seed))
    train_ids = perm[: args.train_tokens].to(device=device)
    val_ids = perm[args.train_tokens : needed].to(device=device)
    low_basis = make_dct_basis(ple_dim, start=0, stop=args.lowband_r, device=device, dtype=torch.float32)
    tail_basis = make_dct_basis(ple_dim, start=args.lowband_r, stop=ple_dim, device=device, dtype=torch.float32)
    sparse_payloads: list[tuple[str, torch.nn.Module, float]] = []
    for item in args.sparse_payload:
        if "=" in item:
            name, raw_path = item.split("=", 1)
        else:
            raw_path = item
            name = Path(raw_path).stem
        payload_path = Path(raw_path)
        payload_module = load_sparse_ple_payload(payload_path, compute_dtype=dtype).to(device)
        payload_module.eval()
        storage = payload_module.storage_bytes()
        payload_mib = (
            float(args.sparse_payload_mib)
            if args.sparse_payload_mib is not None
            else sum(storage.values()) / (1024.0 * 1024.0)
        )
        sparse_payloads.append((name, payload_module, payload_mib))

    all_results: list[AQResult] = []
    with torch.no_grad():
        for layer in layers:
            print(f"=== layer {layer} ===", flush=True)
            all_results.extend(
                run_layer(
                    weight,
                    layer=layer,
                    train_ids=train_ids,
                    val_ids=val_ids,
                    low_basis=low_basis,
                    tail_basis=tail_basis,
                    stages_grid=stages_grid,
                    num_codes=args.num_codes,
                    kmeans_iters=args.kmeans_iters,
                    kmeans_chunk=args.kmeans_chunk,
                    assign_chunk=args.assign_chunk,
                    seed=args.seed,
                    normalized_tail_options=normalized_tail_options,
                    stage_gain_options=stage_gain_options,
                    refine_iters_options=refine_iters_options,
                    sparse_payloads=sparse_payloads,
                    num_layers=num_layers,
                    ple_dim=ple_dim,
                )
            )
            torch.cuda.empty_cache()

    write_reports(all_results, Path(args.out_dir), args)
    print(f"Wrote reports to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
