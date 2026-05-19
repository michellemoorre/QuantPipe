from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch

from experiments.ple_structure_diag.run_ple_structure_diag import (
    DEFAULT_TENSOR_NAME,
    PleShape,
    block_ranges,
    choose_device,
    infer_ple_shape,
    load_ple_tensor,
    parse_int_list,
    parse_str_list,
    safe_div,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = "/workspace/logs/ple_diag/gemma4_e2b/intrinsic_dim"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    k_values = parse_int_list(args.k_values)
    variants = parse_str_list(args.variants)

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    sample_size = min(args.sample_size, shape.vocab)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    sample_indices = torch.randperm(shape.vocab, generator=generator)[:sample_size].sort().values
    x_raw = ple_raw[sample_indices].float()
    del ple_raw

    print(
        f"PLE_ID loaded sample={sample_size} feature_dim={shape.layers * shape.dim} "
        f"variants={','.join(variants)}"
    )
    index_rows = [{"sample_rank": i, "token_id": int(idx.item())} for i, idx in enumerate(sample_indices)]
    write_csv(output_dir / "sample_indices.csv", index_rows)

    estimate_rows: list[dict[str, Any]] = []
    distance_rows: list[dict[str, Any]] = []
    for variant in variants:
        print(f"PLE_ID variant={variant} prepare")
        x = make_variant(x_raw, shape=shape, variant=variant).to(device=device, dtype=torch.float32)
        stats = vector_stats(x)
        print(f"PLE_ID variant={variant} knn")
        knn_dist = knn_distances(x, k=max(max(k_values), 2), chunk_size=args.chunk_size)
        estimate_rows.extend(intrinsic_dim_rows(variant=variant, knn_dist=knn_dist, k_values=k_values))
        distance_rows.extend(distance_stat_rows(variant=variant, x=x, knn_dist=knn_dist, stats=stats))
        del x, knn_dist

    write_csv(output_dir / "intrinsic_dim_estimates.csv", estimate_rows)
    write_csv(output_dir / "distance_stats.csv", distance_rows)
    metrics = {
        "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
        "sample_size": sample_size,
        "seed": args.seed,
        "variants": variants,
        "k_values": k_values,
        "estimates": estimate_rows,
        "distance_stats": distance_rows,
    }
    write_json(output_dir / "metrics.json", metrics)
    write_summary(output_dir / "summary.md", metrics)
    print(f"PLE_ID done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="kNN intrinsic dimension diagnostics for Gemma4 E2B PLE.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sample-size", type=int, default=10_000)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k-values", default="10,20,50")
    parser.add_argument("--variants", default="raw,residual,normalized")
    return parser.parse_args()


def make_variant(x_raw: torch.Tensor, *, shape: PleShape, variant: str) -> torch.Tensor:
    if variant == "raw":
        return x_raw.contiguous()
    x = x_raw.reshape(x_raw.shape[0], shape.layers, shape.dim)
    if variant == "residual":
        y = x - x.mean(dim=1, keepdim=True)
        return y.reshape(x_raw.shape[0], shape.layers * shape.dim).contiguous()
    if variant == "normalized":
        return torch.nn.functional.normalize(x_raw, dim=1).contiguous()
    if variant == "residual_normalized":
        y = x - x.mean(dim=1, keepdim=True)
        y = y.reshape(x_raw.shape[0], shape.layers * shape.dim)
        return torch.nn.functional.normalize(y, dim=1).contiguous()
    raise ValueError(f"Unknown variant {variant!r}")


def knn_distances(x: torch.Tensor, *, k: int, chunk_size: int) -> torch.Tensor:
    n = x.shape[0]
    norms = x.square().sum(dim=1)
    topk_chunks = []
    x_t = x.T.contiguous()
    for start, stop in block_ranges(n, chunk_size):
        chunk = x[start:stop]
        dist2 = norms[start:stop, None] + norms[None, :] - 2.0 * (chunk @ x_t)
        dist2.clamp_min_(0.0)
        row = torch.arange(stop - start, device=x.device)
        col = torch.arange(start, stop, device=x.device)
        dist2[row, col] = float("inf")
        vals = torch.topk(dist2, k=k, largest=False, sorted=True, dim=1).values
        topk_chunks.append(vals.sqrt().detach().cpu())
        print(f"PLE_ID knn rows={stop}/{n}")
        del chunk, dist2, vals
    return torch.cat(topk_chunks, dim=0)


def intrinsic_dim_rows(
    *,
    variant: str,
    knn_dist: torch.Tensor,
    k_values: list[int],
) -> list[dict[str, Any]]:
    eps = 1e-12
    r1 = knn_dist[:, 0].clamp_min(eps)
    r2 = knn_dist[:, 1].clamp_min(eps)
    mu = (r2 / r1).clamp_min(1.0 + 1e-12)
    log_mu = torch.log(mu)
    two_nn_mean = 1.0 / log_mu.mean().clamp_min(eps)
    two_nn_median = 1.0 / log_mu.median().clamp_min(eps)
    two_nn_fit = two_nn_fit_dim(mu)
    rows = [
        {
            "variant": variant,
            "estimator": "two_nn_mean",
            "k": 2,
            "dim": float(two_nn_mean.item()),
            "dim_median": float(two_nn_median.item()),
            "dim_p10": None,
            "dim_p90": None,
        },
        {
            "variant": variant,
            "estimator": "two_nn_fit",
            "k": 2,
            "dim": float(two_nn_fit),
            "dim_median": None,
            "dim_p10": None,
            "dim_p90": None,
        },
    ]
    for k in k_values:
        kk = min(k, knn_dist.shape[1])
        tk = knn_dist[:, kk - 1].clamp_min(eps)
        tj = knn_dist[:, : kk - 1].clamp_min(eps)
        local = 1.0 / torch.log(tk[:, None] / tj).mean(dim=1).clamp_min(eps)
        rows.append(
            {
                "variant": variant,
                "estimator": "levina_bickel",
                "k": kk,
                "dim": float(local.mean().item()),
                "dim_median": float(local.median().item()),
                "dim_p10": quantile(local, 0.10),
                "dim_p90": quantile(local, 0.90),
            }
        )
    return rows


def two_nn_fit_dim(mu: torch.Tensor) -> float:
    x = torch.log(mu.sort().values).clamp_min(1e-12)
    n = x.numel()
    # Facco et al.: F(mu)=1-mu^{-d}, so -log(1-F)=d log(mu).
    ranks = torch.arange(1, n + 1, dtype=torch.float32)
    f = (ranks - 0.5) / float(n)
    y = -torch.log((1.0 - f).clamp_min(1e-12))
    slope = (x.cpu() * y).sum() / x.cpu().square().sum().clamp_min(1e-12)
    return float(slope.item())


def vector_stats(x: torch.Tensor) -> dict[str, float]:
    norms = x.norm(dim=1)
    return {
        "norm_mean": float(norms.mean().item()),
        "norm_std": float(norms.std(unbiased=False).item()),
        "norm_p01": quantile(norms, 0.01),
        "norm_p50": quantile(norms, 0.50),
        "norm_p99": quantile(norms, 0.99),
    }


def distance_stat_rows(
    *,
    variant: str,
    x: torch.Tensor,
    knn_dist: torch.Tensor,
    stats: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    for idx, name in ((0, "r1"), (1, "r2"), (9, "r10"), (19, "r20"), (49, "r50")):
        if idx < knn_dist.shape[1]:
            values = knn_dist[:, idx]
            rows.append(
                {
                    "variant": variant,
                    "stat": name,
                    "mean": float(values.mean().item()),
                    "std": float(values.std(unbiased=False).item()),
                    "p10": quantile(values, 0.10),
                    "p50": quantile(values, 0.50),
                    "p90": quantile(values, 0.90),
                }
            )
    r1 = knn_dist[:, 0].clamp_min(1e-12)
    for idx, name in ((1, "r2_over_r1"), (9, "r10_over_r1"), (19, "r20_over_r1"), (49, "r50_over_r1")):
        if idx < knn_dist.shape[1]:
            values = knn_dist[:, idx] / r1
            rows.append(
                {
                    "variant": variant,
                    "stat": name,
                    "mean": float(values.mean().item()),
                    "std": float(values.std(unbiased=False).item()),
                    "p10": quantile(values, 0.10),
                    "p50": quantile(values, 0.50),
                    "p90": quantile(values, 0.90),
                }
            )
    for key, value in stats.items():
        rows.append({"variant": variant, "stat": key, "mean": value, "std": None, "p10": None, "p50": None, "p90": None})
    return rows


def quantile(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x.float().reshape(-1), q).item())


def write_summary(path: Path, metrics: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "# PLE Intrinsic Dimension",
        "",
        f"- Sample size: `{metrics['sample_size']}`",
        f"- Seed: `{metrics['seed']}`",
        f"- Variants: `{', '.join(metrics['variants'])}`",
        "",
        "## Estimates",
        "",
        "| variant | estimator | k | dim | median | p10 | p90 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics["estimates"]:
        lines.append(
            f"| {row['variant']} | {row['estimator']} | {row['k']} | {fmt(row['dim'])} | "
            f"{fmt(row['dim_median'])} | {fmt(row['dim_p10'])} | {fmt(row['dim_p90'])} |"
        )
    lines += [
        "",
        "## Files",
        "",
        "- `metrics.json`",
        "- `intrinsic_dim_estimates.csv`",
        "- `distance_stats.csv`",
        "- `sample_indices.csv`",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
