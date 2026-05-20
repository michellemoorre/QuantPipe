from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import torch

from experiments.ple_structure_diag.run_ple_structure_diag import (
    DEFAULT_TENSOR_NAME,
    PleShape,
    choose_device,
    dequantize_groupwise,
    estimate_direct_quant_mb,
    infer_ple_shape,
    load_ple_tensor,
    load_token_weights,
    parse_int_list,
    safe_div,
)


DEFAULT_OUTPUT_DIR = "/workspace/logs/ple_diag/gemma4_e2b/row_vq_smoke"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    layers = parse_int_list(args.layers)
    k_values = parse_int_list(args.k_values)
    scalar_bits = parse_int_list(args.scalar_bits)
    hot_counts = parse_int_list(args.hot_counts)

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    ple = ple_raw.reshape(shape.vocab, shape.layers, shape.dim).contiguous()
    del ple_raw

    if not layers:
        layers = list(range(shape.layers))
    layers = [layer for layer in layers if 0 <= layer < shape.layers]
    if not layers:
        raise ValueError("No valid layers selected")

    token_weights = load_token_weights(args.token_weights_path, shape.vocab)
    sampled_tokens = make_token_sample(shape.vocab, args.sample_tokens, seed=args.seed)
    train_tokens, val_tokens = train_val_split(sampled_tokens, args.val_fraction, seed=args.seed + 1)

    write_json(
        output_dir / "config.json",
        {
            "model_id": args.model_id,
            "revision": args.revision,
            "checkpoint_dir": args.checkpoint_dir,
            "tensor_name": args.tensor_name,
            "output_dir": str(output_dir),
            "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
            "layers": layers,
            "sample_tokens": int(sampled_tokens.numel()),
            "train_tokens": int(train_tokens.numel()),
            "val_tokens": int(val_tokens.numel()),
            "k_values": k_values,
            "kmeans_iters": args.kmeans_iters,
            "assign_chunk_size": args.assign_chunk_size,
            "device": str(device),
            "scalar_bits": scalar_bits,
            "scalar_group_size": args.scalar_group_size,
            "hot_counts": hot_counts,
            "token_weights_path": args.token_weights_path,
        },
    )

    print(
        "PLE_ROW_VQ loaded "
        f"shape=({shape.vocab},{shape.layers},{shape.dim}) "
        f"layers={layers} sample_tokens={sampled_tokens.numel()} device={device}"
    )

    layer_rows: list[dict[str, Any]] = []
    scalar_rows: list[dict[str, Any]] = []
    hot_cold_rows: list[dict[str, Any]] = []

    for layer in layers:
        print(f"PLE_ROW_VQ layer={layer} pass=data")
        train_x = ple[train_tokens, layer, :].to(device=device, dtype=torch.float32)
        val_x = ple[val_tokens, layer, :].to(device=device, dtype=torch.float32)
        val_w = token_weights[val_tokens].to(device=device, dtype=torch.float32)
        train_w = token_weights[train_tokens].to(device=device, dtype=torch.float32)

        val_energy = float(val_x.square().sum().item())
        val_energy_w = float((val_x.square().sum(dim=1) * val_w).sum().item())

        scalar_rows.extend(
            scalar_quant_rows(
                layer=layer,
                val_x=val_x,
                val_w=val_w,
                val_energy=val_energy,
                val_energy_w=val_energy_w,
                bits_list=scalar_bits,
                group_size=args.scalar_group_size,
                shape=shape,
            )
        )

        train_gauss, val_gauss = matched_gaussian_samples(
            train_x=train_x,
            val_n=val_x.shape[0],
            seed=args.seed + 1000 + layer,
        )
        val_gauss_energy = float(val_gauss.square().sum().item())

        for k in k_values:
            if k > train_x.shape[0]:
                continue
            print(f"PLE_ROW_VQ layer={layer} k={k} pass=real")
            centers = kmeans_chunked(
                train_x,
                k=k,
                iters=args.kmeans_iters,
                assign_chunk_size=args.assign_chunk_size,
                seed=args.seed + 10_000 + layer * 101 + k,
            )
            real_err, real_err_w = nearest_error(
                val_x,
                centers,
                weights=val_w,
                assign_chunk_size=args.assign_chunk_size,
            )
            train_err, _ = nearest_error(
                train_x,
                centers,
                weights=train_w,
                assign_chunk_size=args.assign_chunk_size,
            )

            print(f"PLE_ROW_VQ layer={layer} k={k} pass=gaussian")
            gauss_centers = kmeans_chunked(
                train_gauss,
                k=k,
                iters=args.kmeans_iters,
                assign_chunk_size=args.assign_chunk_size,
                seed=args.seed + 20_000 + layer * 101 + k,
            )
            gauss_err, _ = nearest_error(
                val_gauss,
                gauss_centers,
                weights=None,
                assign_chunk_size=args.assign_chunk_size,
            )
            row = {
                "layer": layer,
                "k": k,
                "train_rel_mse": safe_div(train_err, float(train_x.square().sum().item())),
                "val_rel_mse": safe_div(real_err, val_energy),
                "val_rel_mse_weighted": safe_div(real_err_w, val_energy_w),
                "gaussian_val_rel_mse": safe_div(gauss_err, val_gauss_energy),
                "real_vs_gaussian_error_ratio": safe_div(
                    safe_div(real_err, val_energy),
                    safe_div(gauss_err, val_gauss_energy),
                ),
                "estimated_mb_bf16_prototypes": estimate_row_vq_mb(
                    shape.vocab, shape.layers, shape.dim, k, prototype_bits=16
                ),
                "estimated_mb_q8_prototypes": estimate_row_vq_mb(
                    shape.vocab, shape.layers, shape.dim, k, prototype_bits=8
                ),
            }
            layer_rows.append(row)

        for hot_count in hot_counts:
            if hot_count <= 0 or hot_count >= shape.vocab:
                continue
            for k in k_values:
                hot_cold_rows.append(
                    {
                        "layer": layer,
                        "hot_count": hot_count,
                        "cold_k": k,
                        "hot_storage": "direct_q4_gs64_token_slab_proxy",
                        "cold_storage": "per_layer_vq_bf16_prototypes",
                        "estimated_mb": estimate_hot_cold_row_vq_mb(
                            shape.vocab,
                            shape.layers,
                            shape.dim,
                            hot_count=hot_count,
                            cold_k=k,
                            hot_bits=4,
                            hot_group_size=64,
                            hot_scale_bits=16,
                            prototype_bits=16,
                        ),
                    }
                )

        del train_x, val_x, train_gauss, val_gauss

    aggregate_rows = aggregate_by_k(layer_rows)
    storage_rows = storage_overview_rows(shape, k_values, hot_counts)

    write_csv(output_dir / "row_vq_by_layer.csv", layer_rows)
    write_csv(output_dir / "row_vq_aggregate.csv", aggregate_rows)
    write_csv(output_dir / "scalar_quant_sample.csv", scalar_rows)
    write_csv(output_dir / "hot_cold_storage.csv", hot_cold_rows)
    write_csv(output_dir / "storage_overview.csv", storage_rows)

    metrics = {
        "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
        "layers": layers,
        "sample_tokens": int(sampled_tokens.numel()),
        "row_vq_by_layer": layer_rows,
        "row_vq_aggregate": aggregate_rows,
        "scalar_quant_sample": scalar_rows,
        "hot_cold_storage": hot_cold_rows,
        "storage_overview": storage_rows,
    }
    write_json(output_dir / "metrics.json", metrics)
    write_summary(output_dir / "summary.md", metrics)
    print(f"PLE_ROW_VQ done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PLE row-level VQ/token-tying smoke diagnostics.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--token-weights-path", default=None)
    parser.add_argument("--layers", default="0,4,12,20,34")
    parser.add_argument("--sample-tokens", type=int, default=32768)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--k-values", default="256,512,1024,2048,4096")
    parser.add_argument("--kmeans-iters", type=int, default=15)
    parser.add_argument("--assign-chunk-size", type=int, default=4096)
    parser.add_argument("--scalar-bits", default="2,3,4")
    parser.add_argument("--scalar-group-size", type=int, default=64)
    parser.add_argument("--hot-counts", default="8192,32768,65536")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def make_token_sample(vocab: int, sample_tokens: int, *, seed: int) -> torch.Tensor:
    n = min(vocab, sample_tokens)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randperm(vocab, generator=generator)[:n].sort().values


def train_val_split(tokens: torch.Tensor, val_fraction: float, *, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    perm = torch.randperm(tokens.numel(), generator=generator)
    n_val = max(1, int(round(tokens.numel() * val_fraction)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    if train_idx.numel() == 0:
        raise ValueError("Train split is empty")
    return tokens[train_idx], tokens[val_idx]


def kmeans_chunked(
    x: torch.Tensor,
    *,
    k: int,
    iters: int,
    assign_chunk_size: int,
    seed: int,
) -> torch.Tensor:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if k > x.shape[0]:
        raise ValueError(f"k={k} is larger than sample count={x.shape[0]}")
    generator = torch.Generator(device=x.device)
    generator.manual_seed(seed)
    centers = x[torch.randperm(x.shape[0], generator=generator, device=x.device)[:k]].clone()
    for _ in range(iters):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, dtype=torch.float32, device=x.device)
        for start, stop in block_ranges(x.shape[0], assign_chunk_size):
            xb = x[start:stop]
            assign = assign_nearest(xb, centers)
            sums.index_add_(0, assign, xb)
            counts += torch.bincount(assign, minlength=k).to(dtype=torch.float32, device=x.device)
        live = counts > 0
        centers[live] = sums[live] / counts[live, None]
    return centers


def assign_nearest(x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    x_norm = x.square().sum(dim=1, keepdim=True)
    c_norm = centers.square().sum(dim=1).unsqueeze(0)
    dist = x_norm + c_norm - 2.0 * (x @ centers.T)
    return dist.argmin(dim=1)


def nearest_error(
    x: torch.Tensor,
    centers: torch.Tensor,
    *,
    weights: torch.Tensor | None,
    assign_chunk_size: int,
) -> tuple[float, float]:
    total = 0.0
    total_w = 0.0
    for start, stop in block_ranges(x.shape[0], assign_chunk_size):
        xb = x[start:stop]
        assign = assign_nearest(xb, centers)
        err = (xb - centers[assign]).square().sum(dim=1)
        total += float(err.sum().item())
        if weights is not None:
            total_w += float((err * weights[start:stop]).sum().item())
    return total, total_w


def matched_gaussian_samples(
    *,
    train_x: torch.Tensor,
    val_n: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=train_x.device)
    generator.manual_seed(seed)
    mean = train_x.mean(dim=0)
    centered = train_x - mean[None, :]
    cov = centered.T @ centered / float(max(train_x.shape[0] - 1, 1))
    evals, vecs = torch.linalg.eigh(cov.float())
    evals = evals.clamp_min(0.0)
    transform = vecs * evals.sqrt()[None, :]
    train_z = torch.randn((train_x.shape[0], train_x.shape[1]), generator=generator, device=train_x.device)
    val_z = torch.randn((val_n, train_x.shape[1]), generator=generator, device=train_x.device)
    return train_z @ transform.T + mean[None, :], val_z @ transform.T + mean[None, :]


def scalar_quant_rows(
    *,
    layer: int,
    val_x: torch.Tensor,
    val_w: torch.Tensor,
    val_energy: float,
    val_energy_w: float,
    bits_list: list[int],
    group_size: int,
    shape: PleShape,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bits in bits_list:
        q = dequantize_groupwise(val_x, bits=bits, group_size=group_size, mode="llama_k_symmetric")
        err_vec = (val_x - q).square().sum(dim=1)
        rows.append(
            {
                "layer": layer,
                "bits": bits,
                "group_size": group_size,
                "sample_rel_mse": safe_div(float(err_vec.sum().item()), val_energy),
                "sample_rel_mse_weighted": safe_div(float((err_vec * val_w).sum().item()), val_energy_w),
                "full_ple_estimated_mb_codes_plus_fp16_scales": estimate_direct_quant_mb(
                    shape.vocab,
                    shape.layers * shape.dim,
                    bits=bits,
                    group_size=group_size,
                    scale_bits=16,
                ),
            }
        )
    return rows


def aggregate_by_k(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_k: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_k.setdefault(int(row["k"]), []).append(row)
    out = []
    for k, group in sorted(by_k.items()):
        out.append(
            {
                "k": k,
                "layers": len(group),
                "mean_val_rel_mse": mean(row["val_rel_mse"] for row in group),
                "mean_val_rel_mse_weighted": mean(row["val_rel_mse_weighted"] for row in group),
                "mean_gaussian_val_rel_mse": mean(row["gaussian_val_rel_mse"] for row in group),
                "mean_real_vs_gaussian_error_ratio": mean(row["real_vs_gaussian_error_ratio"] for row in group),
                "estimated_mb_bf16_prototypes": group[0]["estimated_mb_bf16_prototypes"],
                "estimated_mb_q8_prototypes": group[0]["estimated_mb_q8_prototypes"],
            }
        )
    return out


def storage_overview_rows(shape: PleShape, k_values: list[int], hot_counts: list[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bits in (2, 3, 4):
        rows.append(
            {
                "candidate": f"direct_w{bits}_gs64_fp16_scales",
                "k": None,
                "hot_count": None,
                "estimated_mb": estimate_direct_quant_mb(
                    shape.vocab,
                    shape.layers * shape.dim,
                    bits=bits,
                    group_size=64,
                    scale_bits=16,
                ),
            }
        )
    for k in k_values:
        rows.append(
            {
                "candidate": "per_layer_row_vq_bf16_prototypes",
                "k": k,
                "hot_count": None,
                "estimated_mb": estimate_row_vq_mb(shape.vocab, shape.layers, shape.dim, k, prototype_bits=16),
            }
        )
        rows.append(
            {
                "candidate": "per_layer_row_vq_q8_prototypes",
                "k": k,
                "hot_count": None,
                "estimated_mb": estimate_row_vq_mb(shape.vocab, shape.layers, shape.dim, k, prototype_bits=8),
            }
        )
    for hot_count in hot_counts:
        for k in k_values:
            rows.append(
                {
                    "candidate": "hot_direct_w4_cold_per_layer_row_vq",
                    "k": k,
                    "hot_count": hot_count,
                    "estimated_mb": estimate_hot_cold_row_vq_mb(
                        shape.vocab,
                        shape.layers,
                        shape.dim,
                        hot_count=hot_count,
                        cold_k=k,
                        hot_bits=4,
                        hot_group_size=64,
                        hot_scale_bits=16,
                        prototype_bits=16,
                    ),
                }
            )
    return rows


def estimate_row_vq_mb(
    vocab: int,
    layers: int,
    dim: int,
    k: int,
    *,
    prototype_bits: int,
) -> float:
    codebook_bytes = layers * k * dim * prototype_bits / 8.0
    assignment_bits = math.ceil(math.log2(k))
    assignment_bytes = vocab * layers * assignment_bits / 8.0
    return bytes_to_mb(codebook_bytes + assignment_bytes)


def estimate_hot_cold_row_vq_mb(
    vocab: int,
    layers: int,
    dim: int,
    *,
    hot_count: int,
    cold_k: int,
    hot_bits: int,
    hot_group_size: int,
    hot_scale_bits: int,
    prototype_bits: int,
) -> float:
    feature_dim = layers * dim
    hot_code_bytes = hot_count * feature_dim * hot_bits / 8.0
    hot_scale_bytes = hot_count * math.ceil(feature_dim / hot_group_size) * hot_scale_bits / 8.0
    codebook_bytes = layers * cold_k * dim * prototype_bits / 8.0
    assignment_bits = math.ceil(math.log2(cold_k))
    cold_assignment_bytes = max(vocab - hot_count, 0) * layers * assignment_bits / 8.0
    return bytes_to_mb(hot_code_bytes + hot_scale_bytes + codebook_bytes + cold_assignment_bytes)


def write_summary(path: Path, metrics: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "# PLE Row-VQ Smoke Diagnostic",
        "",
        "## Setup",
        "",
        f"- Shape: `{metrics['shape']['vocab']} x {metrics['shape']['layers']} x {metrics['shape']['dim']}`",
        f"- Layers: `{metrics['layers']}`",
        f"- Sample tokens: `{metrics['sample_tokens']}`",
        "",
        "## Row-VQ Aggregate",
        "",
        "| K | est MB bf16 prototypes | est MB q8 prototypes | val rel MSE | weighted val rel MSE | Gaussian rel MSE | real/Gaussian |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["row_vq_aggregate"]:
        lines.append(
            f"| {row['k']} | {fmt(row['estimated_mb_bf16_prototypes'])} | "
            f"{fmt(row['estimated_mb_q8_prototypes'])} | {fmt(row['mean_val_rel_mse'])} | "
            f"{fmt(row['mean_val_rel_mse_weighted'])} | {fmt(row['mean_gaussian_val_rel_mse'])} | "
            f"{fmt(row['mean_real_vs_gaussian_error_ratio'])} |"
        )
    lines += [
        "",
        "## Sample Scalar Quant Baseline",
        "",
        "| layer | bits | group | sample rel MSE | weighted sample rel MSE | full PLE est MB |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["scalar_quant_sample"]:
        lines.append(
            f"| {row['layer']} | {row['bits']} | {row['group_size']} | "
            f"{fmt(row['sample_rel_mse'])} | {fmt(row['sample_rel_mse_weighted'])} | "
            f"{fmt(row['full_ple_estimated_mb_codes_plus_fp16_scales'])} |"
        )
    lines += [
        "",
        "## Storage Overview",
        "",
        "| candidate | K | hot count | estimated MB |",
        "|---|---:|---:|---:|",
    ]
    for row in metrics["storage_overview"]:
        lines.append(
            f"| {row['candidate']} | {fmt(row['k'])} | {fmt(row['hot_count'])} | {fmt(row['estimated_mb'])} |"
        )
    lines += [
        "",
        "## Interpretation Guide",
        "",
        "- If `real/Gaussian` is close to `1`, Euclidean row-level VQ sees little non-Gaussian tying structure.",
        "- If row-VQ rel MSE is much worse than direct W2 at similar or smaller storage, this path needs task metric or hot/cold protection.",
        "- Hot/cold rows here are storage-only; they do not yet use real token frequency unless a token weight file is supplied.",
        "",
        "## Files",
        "",
        "- `metrics.json`",
        "- `row_vq_by_layer.csv`",
        "- `row_vq_aggregate.csv`",
        "- `scalar_quant_sample.csv`",
        "- `hot_cold_storage.csv`",
        "- `storage_overview.csv`",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def block_ranges(total: int, block_size: int) -> Iterable[tuple[int, int]]:
    for start in range(0, total, block_size):
        yield start, min(start + block_size, total)


def mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    if not vals:
        return float("nan")
    return float(sum(vals) / len(vals))


def bytes_to_mb(value: float) -> float:
    return float(value / 1_000_000.0)


if __name__ == "__main__":
    main()
