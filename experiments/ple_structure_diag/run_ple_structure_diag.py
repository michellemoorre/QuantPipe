from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch


DEFAULT_TENSOR_NAME = "model.language_model.embed_tokens_per_layer.weight"
DEFAULT_OUTPUT_DIR = "/workspace/logs/ple_diag/gemma4_e2b/mvp"


@dataclass(frozen=True)
class PleShape:
    vocab: int
    layers: int
    dim: int


@dataclass
class BaseStats:
    total_energy: float
    total_energy_w: float
    delta_energy: float
    delta_energy_w: float
    b_rel_mse: float
    b_rel_mse_w: float
    layer_energy: torch.Tensor
    layer_energy_w: torch.Tensor
    layer_delta_energy: torch.Tensor
    layer_delta_energy_w: torch.Tensor
    dim_energy: torch.Tensor
    dim_delta_energy: torch.Tensor
    token_energy: torch.Tensor
    token_delta_energy: torch.Tensor
    token_weighted_delta_energy: torch.Tensor
    layer_cosine: torch.Tensor
    layer_cosine_w: torch.Tensor
    c_delta_depth: torch.Tensor
    c_delta_depth_w: torch.Tensor
    per_layer_cov: torch.Tensor
    per_layer_cov_w: torch.Tensor
    dim_cov_delta: torch.Tensor
    dim_cov_delta_w: torch.Tensor


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    ranks_depth = parse_int_list(args.depth_ranks)
    ranks_shared = parse_int_list(args.shared_ranks)
    ranks_per_layer = parse_int_list(args.per_layer_ranks)
    gauge_alphas = parse_float_list(args.gauge_alphas)
    direct_quant_bits = parse_int_list(args.direct_quant_bits)
    direct_quant_group_sizes = parse_int_list(args.direct_quant_group_sizes)
    direct_quant_modes = parse_str_list(args.direct_quant_modes)

    write_json(
        output_dir / "config.json",
        {
            "model_id": args.model_id,
            "revision": args.revision,
            "checkpoint_dir": args.checkpoint_dir,
            "tensor_name": args.tensor_name,
            "output_dir": str(output_dir),
            "block_size": args.block_size,
            "device": str(device),
            "depth_ranks": ranks_depth,
            "shared_ranks": ranks_shared,
            "per_layer_ranks": ranks_per_layer,
            "gauge_alphas": gauge_alphas,
            "gauge_iters": args.gauge_iters,
            "direct_quant_bits": direct_quant_bits,
            "direct_quant_group_sizes": direct_quant_group_sizes,
            "direct_quant_modes": direct_quant_modes,
            "weighted": bool(args.token_weights_path),
        },
    )

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    ple = ple_raw.reshape(shape.vocab, shape.layers, shape.dim).contiguous()
    del ple_raw

    token_weights = load_token_weights(args.token_weights_path, shape.vocab)
    write_json(
        output_dir / "tensor_meta.json",
        {
            "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
            "dtype": str(ple.dtype),
            "token_weight_path": args.token_weights_path,
            "token_weight_min": float(token_weights.min().item()),
            "token_weight_max": float(token_weights.max().item()),
            "token_weight_mean": float(token_weights.mean().item()),
        },
    )

    print(f"PLE_DIAG loaded tensor shape=({shape.vocab},{shape.layers},{shape.dim}) dtype={ple.dtype}")
    print("PLE_DIAG pass=base")
    base, stats = compute_base_and_stats(
        ple=ple,
        shape=shape,
        token_weights=token_weights,
        block_size=args.block_size,
        device=device,
    )

    print("PLE_DIAG pass=depth/per-layer summaries")
    depth_rows = depth_rows_from_stats(stats, ranks_depth)
    per_layer_rows, per_layer_aggregate_rows = per_layer_svd_rows(stats, ranks_per_layer)
    dim_rows = dim_spectrum_rows(stats, [16, 32, 64, 96, 128, 192, 256])

    print("PLE_DIAG pass=shared-token covariance")
    shared_rows = []
    if not args.skip_shared:
        shared_rows = shared_token_svd_rows(
            ple=ple,
            base=base,
            shape=shape,
            token_weights=token_weights,
            ranks=ranks_shared,
            block_size=args.block_size,
            device=device,
            total_energy=stats.total_energy,
            total_energy_w=stats.total_energy_w,
            delta_energy=stats.delta_energy,
            delta_energy_w=stats.delta_energy_w,
        )

    print("PLE_DIAG pass=diag gauge")
    gauge_rows = []
    if gauge_alphas:
        gauge_rows = diag_gauge_rows(
            ple=ple,
            shape=shape,
            token_weights=token_weights,
            alphas=gauge_alphas,
            num_iters=args.gauge_iters,
            block_size=args.block_size,
            device=device,
            total_energy=stats.total_energy,
            total_energy_w=stats.total_energy_w,
        )

    print("PLE_DIAG pass=direct quant")
    direct_quant_rows_out = []
    if direct_quant_bits and direct_quant_group_sizes and direct_quant_modes:
        direct_quant_rows_out = direct_quant_rows(
            ple=ple,
            shape=shape,
            token_weights=token_weights,
            bits_list=direct_quant_bits,
            group_sizes=direct_quant_group_sizes,
            modes=direct_quant_modes,
            block_size=args.block_size,
            device=device,
            total_energy=stats.total_energy,
            total_energy_w=stats.total_energy_w,
        )

    print("PLE_DIAG pass=write reports")
    layer_rows = layer_stats_rows(stats)
    dim_stat_rows = dim_stats_rows(stats)
    token_rows = token_error_top_rows(
        stats=stats,
        token_weights=token_weights,
        max_rows=args.max_token_error_rows,
    )
    storage_rows = storage_estimate_rows(
        vocab=shape.vocab,
        layers=shape.layers,
        dim=shape.dim,
        shared_ranks=ranks_shared,
        depth_ranks=ranks_depth,
        per_layer_ranks=ranks_per_layer,
    )

    write_csv(output_dir / "layer_stats.csv", layer_rows)
    write_csv(output_dir / "dim_stats.csv", dim_stat_rows)
    write_csv(output_dir / "token_error_top.csv", token_rows)
    write_csv(output_dir / "depth_spectrum.csv", depth_rows)
    write_csv(output_dir / "shared_token_svd.csv", shared_rows)
    write_csv(output_dir / "per_layer_svd.csv", per_layer_rows)
    write_csv(output_dir / "per_layer_svd_aggregate.csv", per_layer_aggregate_rows)
    write_csv(output_dir / "dim_spectrum.csv", dim_rows)
    write_csv(output_dir / "gauge_diag.csv", gauge_rows)
    write_csv(output_dir / "direct_quant.csv", direct_quant_rows_out)
    write_csv(output_dir / "storage_estimates.csv", storage_rows)

    metrics = {
        "b_only": {
            "rel_mse": stats.b_rel_mse,
            "rel_mse_weighted": stats.b_rel_mse_w,
        },
        "depth": depth_rows,
        "shared_token": shared_rows,
        "per_layer_svd_aggregate": per_layer_aggregate_rows,
        "dim_spectrum": dim_rows,
        "gauge": gauge_rows,
        "direct_quant": direct_quant_rows_out,
        "token_tail": token_tail_summary(stats.token_weighted_delta_energy),
        "storage_estimates": storage_rows,
    }
    write_json(output_dir / "metrics.json", metrics)
    write_summary(output_dir / "summary.md", metrics=metrics, shape=shape)
    if not args.no_plots:
        write_plots(output_dir / "plots", metrics=metrics)
    print(f"PLE_DIAG done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemma4 PLE tensor structure diagnostics.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--token-weights-path", default=None)
    parser.add_argument("--depth-ranks", default="1,2,4,8,12,16,24,35")
    parser.add_argument("--shared-ranks", default="64,128,256,512,1024")
    parser.add_argument("--per-layer-ranks", default="16,32,64,128,192,256")
    parser.add_argument("--gauge-alphas", default="1.5,2.0")
    parser.add_argument("--gauge-iters", type=int, default=8)
    parser.add_argument("--direct-quant-bits", default="2,3,4")
    parser.add_argument("--direct-quant-group-sizes", default="64,128,256")
    parser.add_argument("--direct-quant-modes", default="llama_k_symmetric")
    parser.add_argument("--max-token-error-rows", type=int, default=2048)
    parser.add_argument("--skip-shared", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def choose_device(raw: str) -> torch.device:
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def parse_int_list(raw: str) -> list[int]:
    if not raw:
        return []
    return [int(item) for item in raw.split(",") if item.strip()]


def parse_float_list(raw: str) -> list[float]:
    if not raw:
        return []
    return [float(item) for item in raw.split(",") if item.strip()]


def parse_str_list(raw: str) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def load_ple_tensor(
    *,
    model_id: str,
    revision: str | None,
    checkpoint_dir: str | None,
    tensor_name: str,
) -> torch.Tensor:
    from safetensors import safe_open

    root = Path(checkpoint_dir) if checkpoint_dir else resolve_hf_snapshot(model_id, revision)
    if root.is_file():
        files = [root]
    else:
        files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors files found under {root}")

    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if tensor_name in handle.keys():
                tensor = handle.get_tensor(tensor_name)
                if not tensor.is_floating_point():
                    raise TypeError(f"Tensor {tensor_name} in {path} is not floating point: {tensor.dtype}")
                return tensor.contiguous()
    available: list[str] = []
    for path in files[:3]:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            available.extend(list(handle.keys())[:20])
    raise KeyError(f"Tensor {tensor_name!r} not found in {root}. Example keys: {available[:40]}")


def resolve_hf_snapshot(model_id: str, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json"],
        token=token,
    )
    return Path(path)


def infer_ple_shape(raw: torch.Tensor, *, layers: int, dim: int) -> PleShape:
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D PLE tensor, got shape={tuple(raw.shape)}")
    vocab, total_dim = raw.shape
    expected = layers * dim
    if total_dim != expected:
        if total_dim % layers == 0:
            dim = total_dim // layers
        else:
            raise ValueError(
                f"Cannot reshape PLE tensor shape={tuple(raw.shape)} with layers={layers} dim={dim}"
            )
    return PleShape(vocab=int(vocab), layers=int(layers), dim=int(dim))


def load_token_weights(path: str | None, vocab: int) -> torch.Tensor:
    if path is None:
        return torch.ones(vocab, dtype=torch.float32)
    p = Path(path)
    if p.suffix == ".pt":
        payload = torch.load(p, map_location="cpu")
        if isinstance(payload, dict):
            for key in ("token_weight", "token_weights", "freq", "token_freq"):
                if key in payload:
                    payload = payload[key]
                    break
        weights = torch.as_tensor(payload, dtype=torch.float32)
    elif p.suffix == ".npy":
        import numpy as np

        weights = torch.from_numpy(np.load(p)).float()
    elif p.suffix in {".json", ".jsonl"}:
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            for key in ("token_weight", "token_weights", "freq", "token_freq"):
                if key in data:
                    data = data[key]
                    break
        weights = torch.as_tensor(data, dtype=torch.float32)
    else:
        rows = []
        with p.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(float(row.get("weight") or row.get("freq") or row.get("count") or 0.0))
        weights = torch.tensor(rows, dtype=torch.float32)
    if weights.numel() != vocab:
        raise ValueError(f"Token weights length {weights.numel()} does not match vocab {vocab}")
    weights = weights.clamp_min(0.0)
    if float(weights.sum().item()) <= 0.0:
        raise ValueError("Token weights sum is zero")
    return weights / weights.mean().clamp_min(1e-12)


def compute_base_and_stats(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, BaseStats]:
    base = torch.empty((shape.vocab, shape.dim), dtype=torch.float32)

    total_energy = 0.0
    total_energy_w = 0.0
    layer_energy = torch.zeros(shape.layers, dtype=torch.float64)
    layer_energy_w = torch.zeros(shape.layers, dtype=torch.float64)
    dim_energy = torch.zeros(shape.dim, dtype=torch.float64)
    token_energy = torch.empty(shape.vocab, dtype=torch.float32)
    c_layer = torch.zeros((shape.layers, shape.layers), dtype=torch.float64)
    c_layer_w = torch.zeros((shape.layers, shape.layers), dtype=torch.float64)

    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        w = token_weights[start:stop].to(device=device, dtype=torch.float32)
        base[start:stop] = e.mean(dim=1).cpu()

        e2 = e.square()
        token_energy[start:stop] = e2.sum(dim=(1, 2)).cpu()
        total_energy += float(e2.sum().item())
        total_energy_w += float((e2 * w[:, None, None]).sum().item())
        layer_energy += e2.sum(dim=(0, 2)).double().cpu()
        layer_energy_w += (e2 * w[:, None, None]).sum(dim=(0, 2)).double().cpu()
        dim_energy += e2.sum(dim=(0, 1)).double().cpu()

        m = e.permute(1, 0, 2).reshape(shape.layers, -1)
        c_layer += (m @ m.T).double().cpu()
        ew = e * torch.sqrt(w)[:, None, None]
        mw = ew.permute(1, 0, 2).reshape(shape.layers, -1)
        c_layer_w += (mw @ mw.T).double().cpu()
        del e, ew, m, mw

    delta_energy = 0.0
    delta_energy_w = 0.0
    layer_delta_energy = torch.zeros(shape.layers, dtype=torch.float64)
    layer_delta_energy_w = torch.zeros(shape.layers, dtype=torch.float64)
    dim_delta_energy = torch.zeros(shape.dim, dtype=torch.float64)
    token_delta_energy = torch.empty(shape.vocab, dtype=torch.float32)
    token_weighted_delta_energy = torch.empty(shape.vocab, dtype=torch.float32)
    c_delta_depth = torch.zeros((shape.layers, shape.layers), dtype=torch.float64)
    c_delta_depth_w = torch.zeros((shape.layers, shape.layers), dtype=torch.float64)
    per_layer_cov = torch.zeros((shape.layers, shape.dim, shape.dim), dtype=torch.float64)
    per_layer_cov_w = torch.zeros((shape.layers, shape.dim, shape.dim), dtype=torch.float64)
    dim_cov_delta = torch.zeros((shape.dim, shape.dim), dtype=torch.float64)
    dim_cov_delta_w = torch.zeros((shape.dim, shape.dim), dtype=torch.float64)

    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        b = base[start:stop].to(device=device, dtype=torch.float32)
        w = token_weights[start:stop].to(device=device, dtype=torch.float32)
        delta = e - b[:, None, :]
        d2 = delta.square()
        token_delta = d2.sum(dim=(1, 2))
        token_delta_energy[start:stop] = token_delta.cpu()
        token_weighted_delta_energy[start:stop] = (token_delta * w).cpu()
        delta_energy += float(d2.sum().item())
        delta_energy_w += float((d2 * w[:, None, None]).sum().item())
        layer_delta_energy += d2.sum(dim=(0, 2)).double().cpu()
        layer_delta_energy_w += (d2 * w[:, None, None]).sum(dim=(0, 2)).double().cpu()
        dim_delta_energy += d2.sum(dim=(0, 1)).double().cpu()

        md = delta.permute(1, 0, 2).reshape(shape.layers, -1)
        c_delta_depth += (md @ md.T).double().cpu()
        dw = delta * torch.sqrt(w)[:, None, None]
        mdw = dw.permute(1, 0, 2).reshape(shape.layers, -1)
        c_delta_depth_w += (mdw @ mdw.T).double().cpu()

        per_layer_cov += torch.einsum("bld,ble->lde", delta, delta).double().cpu()
        per_layer_cov_w += torch.einsum("bld,ble->lde", dw, dw).double().cpu()
        flat = delta.reshape(-1, shape.dim)
        dim_cov_delta += (flat.T @ flat).double().cpu()
        flat_w = dw.reshape(-1, shape.dim)
        dim_cov_delta_w += (flat_w.T @ flat_w).double().cpu()
        del e, b, w, delta, dw, md, mdw, flat, flat_w

    stats = BaseStats(
        total_energy=total_energy,
        total_energy_w=total_energy_w,
        delta_energy=delta_energy,
        delta_energy_w=delta_energy_w,
        b_rel_mse=safe_div(delta_energy, total_energy),
        b_rel_mse_w=safe_div(delta_energy_w, total_energy_w),
        layer_energy=layer_energy,
        layer_energy_w=layer_energy_w,
        layer_delta_energy=layer_delta_energy,
        layer_delta_energy_w=layer_delta_energy_w,
        dim_energy=dim_energy,
        dim_delta_energy=dim_delta_energy,
        token_energy=token_energy,
        token_delta_energy=token_delta_energy,
        token_weighted_delta_energy=token_weighted_delta_energy,
        layer_cosine=cov_to_cosine(c_layer),
        layer_cosine_w=cov_to_cosine(c_layer_w),
        c_delta_depth=c_delta_depth,
        c_delta_depth_w=c_delta_depth_w,
        per_layer_cov=per_layer_cov,
        per_layer_cov_w=per_layer_cov_w,
        dim_cov_delta=dim_cov_delta,
        dim_cov_delta_w=dim_cov_delta_w,
    )
    return base, stats


def shared_token_svd_rows(
    *,
    ple: torch.Tensor,
    base: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    ranks: list[int],
    block_size: int,
    device: torch.device,
    total_energy: float,
    total_energy_w: float,
    delta_energy: float,
    delta_energy_w: float,
) -> list[dict[str, Any]]:
    feature_dim = shape.layers * shape.dim
    cov = torch.zeros((feature_dim, feature_dim), device=device, dtype=torch.float32)
    cov_w = torch.zeros_like(cov)
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        b = base[start:stop].to(device=device, dtype=torch.float32)
        w = token_weights[start:stop].to(device=device, dtype=torch.float32)
        m = (e - b[:, None, :]).reshape(stop - start, feature_dim)
        cov.add_(m.T @ m)
        mw = m * torch.sqrt(w)[:, None]
        cov_w.add_(mw.T @ mw)
        del e, b, w, m, mw

    evals = eigvalsh_desc(cov).cpu()
    evals_w = eigvalsh_desc(cov_w).cpu()
    del cov, cov_w
    rows = []
    for rank in ranks:
        rank = min(rank, feature_dim)
        kept = float(evals[:rank].sum().item())
        kept_w = float(evals_w[:rank].sum().item())
        rows.append(
            {
                "rank": rank,
                "delta_energy_explained": safe_div(kept, delta_energy),
                "delta_energy_explained_weighted": safe_div(kept_w, delta_energy_w),
                "rel_mse": safe_div(max(delta_energy - kept, 0.0), total_energy),
                "rel_mse_weighted": safe_div(max(delta_energy_w - kept_w, 0.0), total_energy_w),
                "est_size_mb_bq4_aq4_tbf16": estimate_shared_token_mb(
                    shape.vocab, shape.layers, shape.dim, rank, b_bits=4, a_bits=4, t_bits=16
                ),
                "est_size_mb_bq2_aq4_tbf16": estimate_shared_token_mb(
                    shape.vocab, shape.layers, shape.dim, rank, b_bits=2, a_bits=4, t_bits=16
                ),
            }
        )
    return rows


def depth_rows_from_stats(stats: BaseStats, ranks: list[int]) -> list[dict[str, Any]]:
    evals = eigvalsh_desc(stats.c_delta_depth)
    evals_w = eigvalsh_desc(stats.c_delta_depth_w)
    total_delta = float(evals.sum().item())
    total_delta_w = float(evals_w.sum().item())
    rows = []
    for rank in ranks:
        rank = min(rank, int(evals.numel()))
        kept = float(evals[:rank].sum().item())
        kept_w = float(evals_w[:rank].sum().item())
        rows.append(
            {
                "rank": rank,
                "delta_energy_explained": safe_div(kept, total_delta),
                "delta_energy_explained_weighted": safe_div(kept_w, total_delta_w),
                "rel_mse": safe_div(max(stats.delta_energy - kept, 0.0), stats.total_energy),
                "rel_mse_weighted": safe_div(max(stats.delta_energy_w - kept_w, 0.0), stats.total_energy_w),
                "est_size_mb_bq4_depthq4": estimate_depth_mb(
                    vocab=int(stats.token_energy.numel()),
                    layers=int(stats.c_delta_depth.shape[0]),
                    dim=int(stats.dim_energy.numel()),
                    rank=rank,
                    b_bits=4,
                    depth_bits=4,
                ),
                "est_size_mb_bq2_depthq4": estimate_depth_mb(
                    vocab=int(stats.token_energy.numel()),
                    layers=int(stats.c_delta_depth.shape[0]),
                    dim=int(stats.dim_energy.numel()),
                    rank=rank,
                    b_bits=2,
                    depth_bits=4,
                ),
            }
        )
    return rows


def per_layer_svd_rows(
    stats: BaseStats,
    ranks: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    aggregate = []
    evals_per_layer = []
    evals_per_layer_w = []
    for layer in range(stats.per_layer_cov.shape[0]):
        evals = eigvalsh_desc(stats.per_layer_cov[layer])
        evals_w = eigvalsh_desc(stats.per_layer_cov_w[layer])
        evals_per_layer.append(evals)
        evals_per_layer_w.append(evals_w)
        delta_energy = float(evals.sum().item())
        delta_energy_w = float(evals_w.sum().item())
        total_energy = float(stats.layer_energy[layer].item())
        total_energy_w = float(stats.layer_energy_w[layer].item())
        for rank in ranks:
            rank = min(rank, int(evals.numel()))
            kept = float(evals[:rank].sum().item())
            kept_w = float(evals_w[:rank].sum().item())
            rows.append(
                {
                    "layer": layer,
                    "rank": rank,
                    "delta_energy_explained": safe_div(kept, delta_energy),
                    "delta_energy_explained_weighted": safe_div(kept_w, delta_energy_w),
                    "rel_mse_total": safe_div(max(delta_energy - kept, 0.0), total_energy),
                    "rel_mse_total_weighted": safe_div(max(delta_energy_w - kept_w, 0.0), total_energy_w),
                }
            )

    for rank in ranks:
        residual = 0.0
        residual_w = 0.0
        explained_fracs = []
        explained_fracs_w = []
        for evals, evals_w in zip(evals_per_layer, evals_per_layer_w, strict=True):
            r = min(rank, int(evals.numel()))
            total = float(evals.sum().item())
            total_w = float(evals_w.sum().item())
            kept = float(evals[:r].sum().item())
            kept_w = float(evals_w[:r].sum().item())
            residual += max(total - kept, 0.0)
            residual_w += max(total_w - kept_w, 0.0)
            explained_fracs.append(safe_div(kept, total))
            explained_fracs_w.append(safe_div(kept_w, total_w))
        aggregate.append(
            {
                "rank": rank,
                "rel_mse": safe_div(residual, stats.total_energy),
                "rel_mse_weighted": safe_div(residual_w, stats.total_energy_w),
                "mean_delta_energy_explained": mean(explained_fracs),
                "mean_delta_energy_explained_weighted": mean(explained_fracs_w),
                "est_size_mb_bq4_aq4_cbf16": estimate_per_layer_lora_mb(
                    vocab=int(stats.token_energy.numel()),
                    layers=int(stats.per_layer_cov.shape[0]),
                    dim=int(stats.per_layer_cov.shape[1]),
                    rank=rank,
                    b_bits=4,
                    a_bits=4,
                    c_bits=16,
                ),
                "est_size_mb_bq2_aq4_cbf16": estimate_per_layer_lora_mb(
                    vocab=int(stats.token_energy.numel()),
                    layers=int(stats.per_layer_cov.shape[0]),
                    dim=int(stats.per_layer_cov.shape[1]),
                    rank=rank,
                    b_bits=2,
                    a_bits=4,
                    c_bits=16,
                ),
            }
        )
    return rows, aggregate


def dim_spectrum_rows(stats: BaseStats, ranks: list[int]) -> list[dict[str, Any]]:
    evals = eigvalsh_desc(stats.dim_cov_delta)
    evals_w = eigvalsh_desc(stats.dim_cov_delta_w)
    total = float(evals.sum().item())
    total_w = float(evals_w.sum().item())
    rows = []
    for rank in ranks:
        rank = min(rank, int(evals.numel()))
        rows.append(
            {
                "rank": rank,
                "delta_energy_explained": safe_div(float(evals[:rank].sum().item()), total),
                "delta_energy_explained_weighted": safe_div(float(evals_w[:rank].sum().item()), total_w),
            }
        )
    return rows


def diag_gauge_rows(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    alphas: list[float],
    num_iters: int,
    block_size: int,
    device: torch.device,
    total_energy: float,
    total_energy_w: float,
) -> list[dict[str, Any]]:
    rows = []
    for alpha in alphas:
        lo = 1.0 / alpha
        hi = alpha
        scales = torch.ones((shape.layers, shape.dim), dtype=torch.float32, device=device)
        for it in range(num_iters):
            base = torch.empty((shape.vocab, shape.dim), dtype=torch.float32)
            for start, stop in block_ranges(shape.vocab, block_size):
                e = ple[start:stop].to(device=device, dtype=torch.float32)
                f = e * scales[None, :, :]
                base[start:stop] = f.mean(dim=1).cpu()
                del e, f
            numerator = torch.zeros_like(scales)
            denom = torch.zeros_like(scales)
            for start, stop in block_ranges(shape.vocab, block_size):
                e = ple[start:stop].to(device=device, dtype=torch.float32)
                b = base[start:stop].to(device=device, dtype=torch.float32)
                w = token_weights[start:stop].to(device=device, dtype=torch.float32)
                numerator += (e * b[:, None, :] * w[:, None, None]).sum(dim=0)
                denom += (e.square() * w[:, None, None]).sum(dim=0)
                del e, b, w
            scales = normalize_layer_scales(numerator / denom.clamp_min(1e-12), lo=lo, hi=hi)
            if it == num_iters - 1:
                break

        base = torch.empty((shape.vocab, shape.dim), dtype=torch.float32)
        for start, stop in block_ranges(shape.vocab, block_size):
            e = ple[start:stop].to(device=device, dtype=torch.float32)
            f = e * scales[None, :, :]
            base[start:stop] = f.mean(dim=1).cpu()
            del e, f

        residual = 0.0
        residual_w = 0.0
        transformed_residual = 0.0
        transformed_energy = 0.0
        for start, stop in block_ranges(shape.vocab, block_size):
            e = ple[start:stop].to(device=device, dtype=torch.float32)
            b = base[start:stop].to(device=device, dtype=torch.float32)
            w = token_weights[start:stop].to(device=device, dtype=torch.float32)
            e_hat = b[:, None, :] / scales[None, :, :].clamp_min(1e-12)
            r = e - e_hat
            residual += float(r.square().sum().item())
            residual_w += float((r.square() * w[:, None, None]).sum().item())
            f = e * scales[None, :, :]
            rf = f - b[:, None, :]
            transformed_residual += float(rf.square().sum().item())
            transformed_energy += float(f.square().sum().item())
            del e, b, w, e_hat, r, f, rf

        s_cpu = scales.detach().cpu()
        rows.append(
            {
                "alpha": alpha,
                "iters": num_iters,
                "rel_mse_original_space": safe_div(residual, total_energy),
                "rel_mse_original_space_weighted": safe_div(residual_w, total_energy_w),
                "rel_mse_transformed_space": safe_div(transformed_residual, transformed_energy),
                "scale_min": float(s_cpu.min().item()),
                "scale_p01": quantile(s_cpu, 0.01),
                "scale_p50": quantile(s_cpu, 0.50),
                "scale_p99": quantile(s_cpu, 0.99),
                "scale_max": float(s_cpu.max().item()),
            }
        )
    return rows


def direct_quant_rows(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    bits_list: list[int],
    group_sizes: list[int],
    modes: list[str],
    block_size: int,
    device: torch.device,
    total_energy: float,
    total_energy_w: float,
) -> list[dict[str, Any]]:
    feature_dim = shape.layers * shape.dim
    rows: list[dict[str, Any]] = []
    for mode in modes:
        for bits in bits_list:
            for group_size in group_sizes:
                residual = 0.0
                residual_w = 0.0
                for start, stop in block_ranges(shape.vocab, block_size):
                    e = ple[start:stop].to(device=device, dtype=torch.float32).reshape(stop - start, feature_dim)
                    w = token_weights[start:stop].to(device=device, dtype=torch.float32)
                    q = dequantize_groupwise(e, bits=bits, group_size=group_size, mode=mode)
                    r2_token = (e - q).square().sum(dim=1)
                    residual += float(r2_token.sum().item())
                    residual_w += float((r2_token * w).sum().item())
                    del e, w, q, r2_token
                rows.append(
                    {
                        "mode": mode,
                        "bits": bits,
                        "group_size": group_size,
                        "rel_mse": safe_div(residual, total_energy),
                        "rel_mse_weighted": safe_div(residual_w, total_energy_w),
                        "estimated_mb_codes_plus_fp16_scales": estimate_direct_quant_mb(
                            shape.vocab,
                            feature_dim,
                            bits=bits,
                            group_size=group_size,
                            scale_bits=16,
                        ),
                    }
                )
    return rows


def dequantize_groupwise(
    x: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    mode: str,
) -> torch.Tensor:
    if bits < 2:
        raise ValueError(f"Expected bits >= 2, got {bits}")
    if group_size <= 0:
        raise ValueError(f"Expected positive group_size, got {group_size}")
    rows, cols = x.shape
    pad = (-cols) % group_size
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    grouped = x.reshape(rows, -1, group_size)

    if mode == "llama_k_symmetric":
        # Matches the llama-k helper style used elsewhere in the repo:
        # qmax=2^(bits-1), codes clipped to [-qmax, qmax-1].
        qmax = float(1 << (bits - 1))
        scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        codes = torch.round(grouped / scale).clamp(-qmax, qmax - 1.0)
        out = codes * scale
    elif mode == "standard_symmetric":
        qmax = float((1 << (bits - 1)) - 1)
        scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        codes = torch.round(grouped / scale).clamp(-qmax, qmax)
        out = codes * scale
    elif mode == "affine":
        qmax = float((1 << bits) - 1)
        mn = grouped.amin(dim=-1, keepdim=True)
        mx = grouped.amax(dim=-1, keepdim=True)
        scale = (mx - mn).clamp_min(1e-8) / qmax
        codes = torch.round((grouped - mn) / scale).clamp(0.0, qmax)
        out = codes * scale + mn
    else:
        raise ValueError(
            f"Unknown direct quant mode {mode!r}; expected llama_k_symmetric, standard_symmetric, or affine"
        )

    out = out.reshape(rows, -1)
    if pad:
        out = out[:, :cols]
    return out


def layer_stats_rows(stats: BaseStats) -> list[dict[str, Any]]:
    rows = []
    cos = stats.layer_cosine
    for layer in range(stats.layer_energy.numel()):
        rows.append(
            {
                "layer": layer,
                "energy": float(stats.layer_energy[layer].item()),
                "energy_weighted": float(stats.layer_energy_w[layer].item()),
                "b_residual_energy": float(stats.layer_delta_energy[layer].item()),
                "b_residual_energy_weighted": float(stats.layer_delta_energy_w[layer].item()),
                "b_rel_mse": safe_div(
                    float(stats.layer_delta_energy[layer].item()),
                    float(stats.layer_energy[layer].item()),
                ),
                "b_rel_mse_weighted": safe_div(
                    float(stats.layer_delta_energy_w[layer].item()),
                    float(stats.layer_energy_w[layer].item()),
                ),
                "adjacent_cos_prev": float(cos[layer - 1, layer].item()) if layer > 0 else None,
            }
        )
    return rows


def dim_stats_rows(stats: BaseStats) -> list[dict[str, Any]]:
    rows = []
    for dim in range(stats.dim_energy.numel()):
        rows.append(
            {
                "dim": dim,
                "energy": float(stats.dim_energy[dim].item()),
                "b_residual_energy": float(stats.dim_delta_energy[dim].item()),
                "b_rel_mse": safe_div(
                    float(stats.dim_delta_energy[dim].item()),
                    float(stats.dim_energy[dim].item()),
                ),
            }
        )
    return rows


def token_error_top_rows(
    *,
    stats: BaseStats,
    token_weights: torch.Tensor,
    max_rows: int,
) -> list[dict[str, Any]]:
    values, indices = stats.token_weighted_delta_energy.sort(descending=True)
    rows = []
    total = float(values.sum().item())
    limit = min(max_rows, indices.numel())
    cumulative = 0.0
    for rank in range(limit):
        token_id = int(indices[rank].item())
        weighted_error = float(values[rank].item())
        cumulative += weighted_error
        rows.append(
            {
                "rank": rank + 1,
                "token_id": token_id,
                "token_weight": float(token_weights[token_id].item()),
                "orig_energy": float(stats.token_energy[token_id].item()),
                "b_residual_energy": float(stats.token_delta_energy[token_id].item()),
                "weighted_b_residual_energy": weighted_error,
                "b_rel_mse": safe_div(
                    float(stats.token_delta_energy[token_id].item()),
                    float(stats.token_energy[token_id].item()),
                ),
                "cumulative_weighted_error_share": safe_div(cumulative, total),
            }
        )
    return rows


def token_tail_summary(weighted_error: torch.Tensor) -> dict[str, float]:
    sorted_err = weighted_error.sort(descending=True).values
    total = float(sorted_err.sum().item())
    out = {}
    for k in (128, 512, 1024, 4096, 16384, 32768, 65536):
        kk = min(k, sorted_err.numel())
        out[f"top_{k}_share"] = safe_div(float(sorted_err[:kk].sum().item()), total)
    return out


def storage_estimate_rows(
    *,
    vocab: int,
    layers: int,
    dim: int,
    shared_ranks: list[int],
    depth_ranks: list[int],
    per_layer_ranks: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bits in (16, 4, 3, 2):
        rows.append(
            {
                "candidate": f"B_only_q{bits}" if bits < 16 else "B_only_bf16",
                "rank": None,
                "estimated_mb": bytes_to_mb(vocab * dim * bits / 8.0),
            }
        )
    for rank in shared_ranks:
        rows.append(
            {
                "candidate": "B_q4_shared_A_q4_T_bf16",
                "rank": rank,
                "estimated_mb": estimate_shared_token_mb(vocab, layers, dim, rank, 4, 4, 16),
            }
        )
        rows.append(
            {
                "candidate": "B_q2_shared_A_q4_T_bf16",
                "rank": rank,
                "estimated_mb": estimate_shared_token_mb(vocab, layers, dim, rank, 2, 4, 16),
            }
        )
    for rank in depth_ranks:
        rows.append(
            {
                "candidate": "B_q4_depth_q4",
                "rank": rank,
                "estimated_mb": estimate_depth_mb(vocab, layers, dim, rank, b_bits=4, depth_bits=4),
            }
        )
    for rank in per_layer_ranks:
        rows.append(
            {
                "candidate": "B_q4_per_layer_lora_A_q4_C_bf16",
                "rank": rank,
                "estimated_mb": estimate_per_layer_lora_mb(vocab, layers, dim, rank, 4, 4, 16),
            }
        )
    return rows


def estimate_shared_token_mb(
    vocab: int,
    layers: int,
    dim: int,
    rank: int,
    b_bits: int,
    a_bits: int,
    t_bits: int,
) -> float:
    b = vocab * dim * b_bits / 8.0
    a = vocab * rank * a_bits / 8.0
    t = rank * layers * dim * t_bits / 8.0
    return bytes_to_mb(b + a + t)


def estimate_depth_mb(
    vocab: int,
    layers: int,
    dim: int,
    rank: int,
    *,
    b_bits: int,
    depth_bits: int,
) -> float:
    b = vocab * dim * b_bits / 8.0
    basis = rank * vocab * dim * depth_bits / 8.0
    coeff = rank * layers * 2.0
    return bytes_to_mb(b + basis + coeff)


def estimate_per_layer_lora_mb(
    vocab: int,
    layers: int,
    dim: int,
    rank: int,
    b_bits: int,
    a_bits: int,
    c_bits: int,
) -> float:
    b = vocab * dim * b_bits / 8.0
    a = layers * vocab * rank * a_bits / 8.0
    c = layers * rank * dim * c_bits / 8.0
    return bytes_to_mb(b + a + c)


def estimate_direct_quant_mb(
    vocab: int,
    feature_dim: int,
    *,
    bits: int,
    group_size: int,
    scale_bits: int,
) -> float:
    code_bytes = vocab * feature_dim * bits / 8.0
    groups_per_row = math.ceil(feature_dim / group_size)
    scale_bytes = vocab * groups_per_row * scale_bits / 8.0
    return bytes_to_mb(code_bytes + scale_bytes)


def dim_spectrum_storage_note() -> str:
    return "Dim spectrum is diagnostic only; storage depends on paired token/layer factors."


def block_ranges(total: int, block_size: int) -> Iterable[tuple[int, int]]:
    for start in range(0, total, block_size):
        yield start, min(start + block_size, total)


def eigvalsh_desc(matrix: torch.Tensor) -> torch.Tensor:
    evals = torch.linalg.eigvalsh(matrix)
    return evals.clamp_min(0).flip(0).contiguous()


def normalize_layer_scales(scales: torch.Tensor, *, lo: float, hi: float) -> torch.Tensor:
    # The factorization E_l * D_l ~= B has a global per-channel scale degeneracy.
    # Fix it so the diagnostic measures relative layer alignment, not collapse to
    # the clipping boundary.
    centered = scales / scales.mean(dim=0, keepdim=True).clamp_min(1e-12)
    centered = centered.clamp(lo, hi)
    centered = centered / centered.mean(dim=0, keepdim=True).clamp_min(1e-12)
    return centered.clamp(lo, hi)


def cov_to_cosine(cov: torch.Tensor) -> torch.Tensor:
    diag = torch.diag(cov).clamp_min(1e-30).sqrt()
    return cov / (diag[:, None] * diag[None, :]).clamp_min(1e-30)


def safe_div(num: float, denom: float) -> float:
    if denom == 0.0:
        return float("nan")
    return float(num / denom)


def mean(values: list[float]) -> float:
    return float(sum(values) / max(len(values), 1))


def quantile(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x.float().reshape(-1), q).item())


def bytes_to_mb(value: float) -> float:
    return float(value / 1_000_000.0)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True) + "\n")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return value


def write_summary(path: Path, *, metrics: dict[str, Any], shape: PleShape) -> None:
    def fmt(x: Any) -> str:
        if x is None:
            return ""
        if isinstance(x, float):
            return f"{x:.6g}"
        return str(x)

    lines = [
        "# PLE Diagnostics Summary",
        "",
        "## Tensor",
        "",
        f"- Shape: `{shape.vocab} x {shape.layers} x {shape.dim}`",
        f"- B-only rel MSE: `{metrics['b_only']['rel_mse']:.6g}`",
        f"- B-only weighted rel MSE: `{metrics['b_only']['rel_mse_weighted']:.6g}`",
        "",
        "## Depth Basis",
        "",
        "| rank | rel_mse | rel_mse_w | delta explained | delta explained w | est MB Bq4+depthq4 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.get("depth", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(row["rank"]),
                    fmt(row["rel_mse"]),
                    fmt(row["rel_mse_weighted"]),
                    fmt(row["delta_energy_explained"]),
                    fmt(row["delta_energy_explained_weighted"]),
                    fmt(row["est_size_mb_bq4_depthq4"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Shared Token Factor",
        "",
        "| rank | rel_mse | rel_mse_w | delta explained | delta explained w | est MB Bq4+Aq4 | est MB Bq2+Aq4 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.get("shared_token", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(row["rank"]),
                    fmt(row["rel_mse"]),
                    fmt(row["rel_mse_weighted"]),
                    fmt(row["delta_energy_explained"]),
                    fmt(row["delta_energy_explained_weighted"]),
                    fmt(row["est_size_mb_bq4_aq4_tbf16"]),
                    fmt(row["est_size_mb_bq2_aq4_tbf16"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Per-Layer LoRA Aggregate",
        "",
        "| rank | rel_mse | rel_mse_w | mean delta explained | est MB Bq4+Aq4 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.get("per_layer_svd_aggregate", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(row["rank"]),
                    fmt(row["rel_mse"]),
                    fmt(row["rel_mse_weighted"]),
                    fmt(row["mean_delta_energy_explained"]),
                    fmt(row["est_size_mb_bq4_aq4_cbf16"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Diagonal Codec Gauge",
        "",
        "| alpha | rel_mse original | rel_mse_w original | rel_mse transformed | p01 | p50 | p99 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.get("gauge", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(row["alpha"]),
                    fmt(row["rel_mse_original_space"]),
                    fmt(row["rel_mse_original_space_weighted"]),
                    fmt(row["rel_mse_transformed_space"]),
                    fmt(row["scale_p01"]),
                    fmt(row["scale_p50"]),
                    fmt(row["scale_p99"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Direct W -> Dequant Baseline",
        "",
        "| mode | bits | group_size | rel_mse | rel_mse_w | est MB codes+fp16 scales |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.get("direct_quant", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    fmt(row["mode"]),
                    fmt(row["bits"]),
                    fmt(row["group_size"]),
                    fmt(row["rel_mse"]),
                    fmt(row["rel_mse_weighted"]),
                    fmt(row["estimated_mb_codes_plus_fp16_scales"]),
                ]
            )
            + " |"
        )

    lines += [
        "",
        "## Token Tail",
        "",
        "| bucket | weighted residual share |",
        "|---|---:|",
    ]
    for key, value in metrics.get("token_tail", {}).items():
        lines.append(f"| `{key}` | {fmt(value)} |")

    lines += [
        "",
        "## Files",
        "",
        "- `metrics.json`",
        "- `depth_spectrum.csv`",
        "- `shared_token_svd.csv`",
        "- `per_layer_svd.csv`",
        "- `per_layer_svd_aggregate.csv`",
        "- `gauge_diag.csv`",
        "- `direct_quant.csv`",
        "- `token_error_top.csv`",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_plots(plot_dir: Path, *, metrics: dict[str, Any]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        (plot_dir / "PLOTS_SKIPPED.txt").write_text(f"matplotlib import failed: {exc}\n")
        return

    def plot_rows(rows: list[dict[str, Any]], y_key: str, title: str, name: str) -> None:
        if not rows:
            return
        xs = [row["rank"] for row in rows]
        ys = [row[y_key] for row in rows]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys, marker="o")
        plt.xlabel("rank")
        plt.ylabel(y_key)
        plt.title(title)
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(plot_dir / name)
        plt.close()

    plot_rows(metrics.get("depth", []), "rel_mse_weighted", "Depth basis weighted rel MSE", "depth_energy.png")
    plot_rows(
        metrics.get("shared_token", []),
        "rel_mse_weighted",
        "Shared-token factor weighted rel MSE",
        "shared_token_energy.png",
    )
    plot_rows(
        metrics.get("per_layer_svd_aggregate", []),
        "rel_mse_weighted",
        "Per-layer SVD weighted rel MSE",
        "per_layer_svd_energy.png",
    )
    gauge = metrics.get("gauge", [])
    if gauge:
        plt.figure(figsize=(6, 4))
        plt.plot(
            [row["alpha"] for row in gauge],
            [row["rel_mse_original_space_weighted"] for row in gauge],
            marker="o",
        )
        plt.xlabel("alpha")
        plt.ylabel("weighted rel MSE")
        plt.title("Diagonal codec-gauge B-only error")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(plot_dir / "gauge_gain.png")
        plt.close()


if __name__ == "__main__":
    main()
