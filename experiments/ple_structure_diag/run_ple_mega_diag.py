from __future__ import annotations

import argparse
import heapq
import math
from pathlib import Path
from typing import Any

import torch

from experiments.ple_structure_diag.run_ple_frequency_codec import (
    apply_inverse_transform,
    apply_transform,
    build_dim_transforms,
    quantile_or_nan,
    quantize_rows_symmetric,
)
from experiments.ple_structure_diag.run_ple_intrinsic_dim import (
    intrinsic_dim_rows,
    knn_distances,
    make_variant,
)
from experiments.ple_structure_diag.run_ple_structure_diag import (
    DEFAULT_TENSOR_NAME,
    PleShape,
    block_ranges,
    bytes_to_mb,
    choose_device,
    infer_ple_shape,
    load_ple_tensor,
    parse_float_list,
    parse_int_list,
    parse_str_list,
    safe_div,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = "/workspace/logs/ple_diag/gemma4_e2b/mega_v0"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    phases = set(parse_str_list(args.phases))
    budgets_mb = parse_float_list(args.budgets_mb)
    qbits = parse_int_list(args.qbits)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    sample_tokens = min(args.sample_tokens, shape.vocab)
    sample_token_ids = torch.randperm(shape.vocab, generator=generator)[:sample_tokens].sort().values
    sample_e = ple_raw[sample_token_ids].float().reshape(sample_tokens, shape.layers, shape.dim).contiguous()
    ple = ple_raw.reshape(shape.vocab, shape.layers, shape.dim)
    del ple_raw

    print(
        f"PLE_MEGA loaded shape=({shape.vocab},{shape.layers},{shape.dim}) "
        f"sample_tokens={sample_tokens} phases={','.join(sorted(phases))}"
    )
    write_csv(
        tables_dir / "sample_tokens.csv",
        [{"sample_rank": i, "token_id": int(idx.item())} for i, idx in enumerate(sample_token_ids)],
    )

    metrics: dict[str, Any] = {
        "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
        "sample_tokens": sample_tokens,
        "seed": args.seed,
        "phases": sorted(phases),
    }

    transforms = build_dim_transforms(shape.dim, device=device)

    if "basic" in phases:
        print("PLE_MEGA phase=basic")
        basic_rows = basic_stats_rows(sample_e)
        write_csv(tables_dir / "basic_stats.csv", basic_rows)
        metrics["basic_stats"] = basic_rows

    if "intrinsic" in phases:
        print("PLE_MEGA phase=intrinsic")
        intrinsic = intrinsic_phase(
            sample_e=sample_e,
            shape=shape,
            variants=parse_str_list(args.intrinsic_variants),
            k_values=parse_int_list(args.intrinsic_k_values),
            sample_size=min(args.intrinsic_sample_size, sample_tokens),
            chunk_size=args.intrinsic_chunk_size,
            device=device,
        )
        write_csv(tables_dir / "intrinsic_dim.csv", intrinsic["estimates"])
        write_csv(tables_dir / "distance_concentration.csv", intrinsic["distance"])
        metrics["intrinsic"] = intrinsic

    if "layer" in phases:
        print("PLE_MEGA phase=layer")
        sample_shape = PleShape(vocab=sample_e.shape[0], layers=shape.layers, dim=shape.dim)
        layer = layer_similarity_phase(
            ple=sample_e,
            shape=sample_shape,
            block_size=min(args.block_size, sample_e.shape[0]),
            device=device,
        )
        write_csv(tables_dir / "layer_similarity.csv", layer["similarity"])
        write_csv(tables_dir / "procrustes_gain.csv", layer["procrustes"])
        metrics["layer"] = layer

    gaussian_covs: dict[str, tuple[torch.Tensor, float]] = {}
    if "gaussian" in phases or "transform" in phases:
        print("PLE_MEGA phase=gaussian_cov")
        gaussian_covs = covariance_phase(
            ple=ple,
            shape=shape,
            block_size=args.block_size,
            device=device,
        )

    if "gaussian" in phases:
        print("PLE_MEGA phase=gaussian_rd")
        gaussian_rows = gaussian_rd_rows(
            covs=gaussian_covs,
            budgets_mb=budgets_mb,
            full_values=shape.vocab * shape.layers * shape.dim,
        )
        write_csv(tables_dir / "gaussian_rd_bounds.csv", gaussian_rows)
        metrics["gaussian_rd"] = gaussian_rows

    if "transform" in phases:
        print("PLE_MEGA phase=transform")
        transform_rows = transform_rd_phase(
            sample_e=sample_e,
            shape=shape,
            transforms=transforms,
            gaussian_covs=gaussian_covs,
            qbits=qbits,
            max_vectors=args.transform_sample_vectors,
            device=device,
        )
        write_csv(tables_dir / "transform_rd.csv", transform_rows)
        metrics["transform_rd"] = transform_rows

    if "sparse" in phases:
        print("PLE_MEGA phase=sparse")
        sparse_rows = sparse_transform_phase(
            sample_e=sample_e,
            shape=shape,
            transforms=transforms,
            topks=parse_int_list(args.sparse_topks),
            qbits=parse_int_list(args.sparse_qbits),
            max_vectors=args.sparse_sample_vectors,
            device=device,
        )
        write_csv(tables_dir / "sparse_transform_oracle.csv", sparse_rows)
        metrics["sparse_transform"] = sparse_rows

    if "pq" in phases:
        print("PLE_MEGA phase=pq")
        pq_rows = pq_phase(
            sample_e=sample_e,
            chunk_sizes=parse_int_list(args.pq_chunk_sizes),
            codebook_sizes=parse_int_list(args.pq_codebook_sizes),
            train_units=args.pq_train_units,
            val_units=args.pq_val_units,
            iters=args.pq_iters,
            seed=args.seed,
            device=device,
        )
        write_csv(tables_dir / "pq_vs_gaussian.csv", pq_rows)
        metrics["pq"] = pq_rows

    if "mixed" in phases:
        print("PLE_MEGA phase=mixed")
        mixed_rows = mixed_scalar_oracle_phase(
            sample_e=sample_e,
            shape=shape,
            bits=parse_int_list(args.mixed_bits),
            budgets_mb=budgets_mb,
            max_vectors=args.mixed_sample_vectors,
            seed=args.seed,
        )
        write_csv(tables_dir / "mixed_scalar_oracle.csv", mixed_rows)
        metrics["mixed_scalar"] = mixed_rows

    write_json(output_dir / "metrics.json", metrics)
    write_summary(output_dir / "summary.md", metrics)
    print(f"PLE_MEGA done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PLE Diagnostic Mega Run v0.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--sample-tokens", type=int, default=20_000)
    parser.add_argument(
        "--phases",
        default="basic,intrinsic,layer,gaussian,transform,sparse,pq,mixed",
    )
    parser.add_argument("--budgets-mb", default="50,100,200,300,500,587,881,1174")
    parser.add_argument("--qbits", default="2,3,4,6")
    parser.add_argument("--intrinsic-variants", default="raw,residual,normalized")
    parser.add_argument("--intrinsic-k-values", default="10,20,50")
    parser.add_argument("--intrinsic-sample-size", type=int, default=10_000)
    parser.add_argument("--intrinsic-chunk-size", type=int, default=512)
    parser.add_argument("--transform-sample-vectors", type=int, default=200_000)
    parser.add_argument("--sparse-sample-vectors", type=int, default=200_000)
    parser.add_argument("--sparse-topks", default="4,8,16,32,64")
    parser.add_argument("--sparse-qbits", default="3,4")
    parser.add_argument("--pq-chunk-sizes", default="8,16")
    parser.add_argument("--pq-codebook-sizes", default="16,256")
    parser.add_argument("--pq-train-units", type=int, default=100_000)
    parser.add_argument("--pq-val-units", type=int, default=50_000)
    parser.add_argument("--pq-iters", type=int, default=15)
    parser.add_argument("--mixed-sample-vectors", type=int, default=200_000)
    parser.add_argument("--mixed-bits", default="0,2,3,4,6,8")
    return parser.parse_args()


def basic_stats_rows(sample_e: torch.Tensor) -> list[dict[str, Any]]:
    reps = sample_representations(sample_e)
    rows: list[dict[str, Any]] = []
    for name, x in reps.items():
        flat = x.reshape(-1)
        rms = flat.square().mean().sqrt()
        abs_flat = flat.abs()
        p99 = approx_quantile(abs_flat, 0.99)
        p999 = approx_quantile(abs_flat, 0.999)
        rows.append(
            {
                "representation": name,
                "num_values": int(flat.numel()),
                "rms": float(rms.item()),
                "max_abs": float(abs_flat.max().item()),
                "maxabs_over_rms": float((abs_flat.max() / rms.clamp_min(1e-12)).item()),
                "p99_over_rms": float((p99 / rms.clamp_min(1e-12)).item()),
                "p999_over_rms": float((p999 / rms.clamp_min(1e-12)).item()),
                "kurtosis": float((flat.float().pow(4).mean() / flat.float().pow(2).mean().square().clamp_min(1e-12)).item()),
            }
        )
    norms = sample_e.norm(dim=-1)
    rows.append(
        {
            "representation": "token_layer_vector_norm",
            "num_values": int(norms.numel()),
            "rms": float(norms.square().mean().sqrt().item()),
            "max_abs": float(norms.max().item()),
            "maxabs_over_rms": None,
            "p99_over_rms": None,
            "p999_over_rms": None,
            "kurtosis": float((norms.float().pow(4).mean() / norms.float().pow(2).mean().square().clamp_min(1e-12)).item()),
        }
    )
    return rows


def approx_quantile(x: torch.Tensor, q: float, *, max_values: int = 4_000_000) -> torch.Tensor:
    flat = x.reshape(-1)
    if flat.numel() > max_values:
        step = math.ceil(flat.numel() / max_values)
        flat = flat[::step][:max_values]
    return torch.quantile(flat.float(), q)


def intrinsic_phase(
    *,
    sample_e: torch.Tensor,
    shape: PleShape,
    variants: list[str],
    k_values: list[int],
    sample_size: int,
    chunk_size: int,
    device: torch.device,
) -> dict[str, Any]:
    raw = sample_e[:sample_size].reshape(sample_size, shape.layers * shape.dim).contiguous()
    estimate_rows: list[dict[str, Any]] = []
    distance_rows: list[dict[str, Any]] = []
    for variant in variants:
        x = make_variant(raw, shape=shape, variant=variant).to(device=device, dtype=torch.float32)
        knn = knn_distances(x, k=max(k_values), chunk_size=chunk_size)
        estimate_rows.extend(intrinsic_dim_rows(variant=variant, knn_dist=knn, k_values=k_values))
        r1 = knn[:, 0].clamp_min(1e-12)
        for idx, label in ((1, "r2/r1"), (4, "r5/r1"), (9, "r10/r1"), (49, "r50/r1")):
            if idx < knn.shape[1]:
                ratio = knn[:, idx] / r1
                distance_rows.append(
                    {
                        "variant": variant,
                        "ratio": label,
                        "mean": float(ratio.mean().item()),
                        "p50": quantile_or_nan(ratio, 0.50),
                        "p90": quantile_or_nan(ratio, 0.90),
                        "p99": quantile_or_nan(ratio, 0.99),
                    }
                )
        del x, knn
    return {"estimates": estimate_rows, "distance": distance_rows}


def layer_similarity_phase(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    block_size: int,
    device: torch.device,
) -> dict[str, Any]:
    flat_dot = torch.zeros((shape.layers, shape.layers), device=device, dtype=torch.float64)
    cross_frob = torch.zeros_like(flat_dot)
    cross_ref = torch.zeros((shape.layers, shape.dim, shape.dim), device=device, dtype=torch.float64)
    for start, stop in block_ranges(shape.vocab, block_size):
        x = ple[start:stop].to(device=device, dtype=torch.float32)
        flat_dot += torch.einsum("bld,bmd->lm", x, x).double()
        cross = torch.einsum("bld,bme->lmde", x, x)
        cross_frob += cross.square().sum(dim=(2, 3)).double()
        cross_ref += cross[:, 0].double()
        del x, cross
        print(f"PLE_MEGA layer rows={stop}/{shape.vocab}")
    energy = torch.diag(flat_dot).clamp_min(1e-30)
    denom = (energy[:, None] * energy[None, :]).sqrt().clamp_min(1e-30)
    cosine = flat_dot / denom
    cka = cross_frob / torch.diag(cross_frob).clamp_min(1e-30).sqrt()[:, None] / torch.diag(cross_frob).clamp_min(1e-30).sqrt()[None, :]

    similarity_rows = []
    for l in range(shape.layers):
        for m in range(shape.layers):
            similarity_rows.append(
                {
                    "layer_i": l,
                    "layer_j": m,
                    "flat_cosine": float(cosine[l, m].item()),
                    "linear_cka": float(cka[l, m].item()),
                }
            )

    procrustes_rows = []
    ref_energy = float(energy[0].item())
    for l in range(shape.layers):
        singular = torch.linalg.svdvals(cross_ref[l].float()).double()
        raw_error = float((energy[l] + energy[0] - 2.0 * flat_dot[l, 0]).item())
        aligned_error = float((energy[l] + energy[0] - 2.0 * singular.sum()).item())
        procrustes_rows.append(
            {
                "layer": l,
                "reference_layer": 0,
                "raw_error_to_ref": raw_error,
                "aligned_error_to_ref": aligned_error,
                "gain": safe_div(raw_error, aligned_error),
                "flat_cosine_to_ref": float(cosine[l, 0].item()),
                "linear_cka_to_ref": float(cka[l, 0].item()),
            }
        )
    return {"similarity": similarity_rows, "procrustes": procrustes_rows}


def covariance_phase(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    block_size: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, float]]:
    accum: dict[str, CovAccumulator] = {
        "raw256": CovAccumulator(256, device),
        "residual256": CovAccumulator(256, device),
        "raw16": CovAccumulator(16, device),
        "raw8": CovAccumulator(8, device),
        "residual16": CovAccumulator(16, device),
        "residual8": CovAccumulator(8, device),
    }
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        base = e.mean(dim=1, keepdim=True)
        residual = e - base
        raw_flat = e.reshape(-1, shape.dim)
        res_flat = residual.reshape(-1, shape.dim)
        accum["raw256"].add(raw_flat)
        accum["residual256"].add(res_flat)
        accum["raw16"].add(raw_flat.reshape(-1, 16))
        accum["raw8"].add(raw_flat.reshape(-1, 8))
        accum["residual16"].add(res_flat.reshape(-1, 16))
        accum["residual8"].add(res_flat.reshape(-1, 8))
        del e, base, residual, raw_flat, res_flat
        print(f"PLE_MEGA cov rows={stop}/{shape.vocab}")
    return {name: acc.eigenvalues_and_energy() for name, acc in accum.items()}


class CovAccumulator:
    def __init__(self, dim: int, device: torch.device) -> None:
        self.dim = dim
        self.device = device
        self.count = 0
        self.sum = torch.zeros(dim, dtype=torch.float64, device=device)
        self.xtx = torch.zeros((dim, dim), dtype=torch.float64, device=device)

    def add(self, x: torch.Tensor) -> None:
        xd = x.double()
        self.count += x.shape[0]
        self.sum += xd.sum(dim=0)
        self.xtx += xd.T @ xd

    def eigenvalues_and_energy(self) -> tuple[torch.Tensor, float]:
        mean = self.sum / float(self.count)
        cov = self.xtx / float(self.count) - mean[:, None] @ mean[None, :]
        evals = torch.linalg.eigvalsh(cov.float()).clamp_min(0).flip(0).cpu()
        return evals, float(evals.sum().item())


def gaussian_rd_rows(
    *,
    covs: dict[str, tuple[torch.Tensor, float]],
    budgets_mb: list[float],
    full_values: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, (evals, total_var) in covs.items():
        unit_dim = int(evals.numel())
        for budget in budgets_mb:
            bpp = budget * 1e6 * 8.0 / float(full_values)
            bits_per_unit = bpp * unit_dim
            distortion = gaussian_distortion_for_rate(evals, bits_per_unit)
            rows.append(
                {
                    "representation": name,
                    "budget_mb": budget,
                    "bpp": bpp,
                    "bits_per_unit": bits_per_unit,
                    "relative_distortion": safe_div(distortion, total_var),
                }
            )
    return rows


def gaussian_distortion_for_rate(evals: torch.Tensor, rate_bits: float) -> float:
    lam = evals.float().clamp_min(0)
    if rate_bits <= 0:
        return float(lam.sum().item())
    positive = lam[lam > 0]
    if positive.numel() == 0:
        return 0.0
    lo = torch.tensor(1e-30)
    hi = positive.max()
    for _ in range(80):
        mid = (lo + hi) / 2.0
        rate = 0.5 * torch.clamp(torch.log2(positive / mid), min=0.0).sum()
        if float(rate.item()) > rate_bits:
            lo = mid
        else:
            hi = mid
    theta = hi
    return float(torch.minimum(lam, theta).sum().item())


def transform_rd_phase(
    *,
    sample_e: torch.Tensor,
    shape: PleShape,
    transforms: dict[str, torch.Tensor | None],
    gaussian_covs: dict[str, tuple[torch.Tensor, float]],
    qbits: list[int],
    max_vectors: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reps = vector_samples(sample_e, shape=shape, max_vectors=max_vectors, device=device)
    for rep_name, x in reps.items():
        energy = float(x.square().sum().item())
        klt = klt_transform(x)
        local_transforms = {**transforms, "klt": klt}
        for transform_name, transform in local_transforms.items():
            coeff = apply_transform(x, transform)
            for bits in qbits:
                q = quantize_rows_symmetric(coeff, bits)
                x_hat = apply_inverse_transform(q, transform)
                rows.append(
                    {
                        "representation": rep_name,
                        "transform": transform_name,
                        "bits": bits,
                        "rel_mse": safe_div(float((x - x_hat).square().sum().item()), energy),
                        "sample_vectors": int(x.shape[0]),
                    }
                )
            if transform_name in {"identity", "hadamard", "klt"}:
                for bits in qbits:
                    coeff_asinh = asinh_quantize(coeff, bits)
                    x_hat = apply_inverse_transform(coeff_asinh, transform)
                    rows.append(
                        {
                            "representation": rep_name,
                            "transform": f"{transform_name}+asinh" if transform_name != "identity" else "asinh",
                            "bits": bits,
                            "rel_mse": safe_div(float((x - x_hat).square().sum().item()), energy),
                            "sample_vectors": int(x.shape[0]),
                        }
                    )
        del x
    return rows


def sparse_transform_phase(
    *,
    sample_e: torch.Tensor,
    shape: PleShape,
    transforms: dict[str, torch.Tensor | None],
    topks: list[int],
    qbits: list[int],
    max_vectors: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reps = vector_samples(sample_e, shape=shape, max_vectors=max_vectors, device=device)
    for rep_name, x in reps.items():
        energy = float(x.square().sum().item())
        klt = klt_transform(x)
        local_transforms = {**transforms, "klt": klt}
        for transform_name, transform in local_transforms.items():
            coeff = apply_transform(x, transform)
            c2 = coeff.square()
            coeff_energy = c2.sum(dim=1).clamp_min(1e-30)
            top_vals, top_idx = torch.topk(coeff.abs(), k=max(topks), dim=1)
            for k in topks:
                kk = min(k, coeff.shape[1])
                idx = top_idx[:, :kk]
                coeff_hat = torch.zeros_like(coeff)
                coeff_hat.scatter_(1, idx, coeff.gather(1, idx))
                x_hat = apply_inverse_transform(coeff_hat, transform)
                rows.append(
                    {
                        "representation": rep_name,
                        "transform": transform_name,
                        "topk": kk,
                        "bits": "float",
                        "energy_capture": float(c2.gather(1, idx).sum().item() / coeff_energy.sum().item()),
                        "rel_mse": safe_div(float((x - x_hat).square().sum().item()), energy),
                        "sample_vectors": int(x.shape[0]),
                    }
                )
                vals = coeff.gather(1, idx)
                for bits in qbits:
                    vals_q = quantize_rows_symmetric(vals, bits)
                    coeff_q = torch.zeros_like(coeff)
                    coeff_q.scatter_(1, idx, vals_q)
                    x_q = apply_inverse_transform(coeff_q, transform)
                    rows.append(
                        {
                            "representation": rep_name,
                            "transform": transform_name,
                            "topk": kk,
                            "bits": bits,
                            "energy_capture": float(c2.gather(1, idx).sum().item() / coeff_energy.sum().item()),
                            "rel_mse": safe_div(float((x - x_q).square().sum().item()), energy),
                            "sample_vectors": int(x.shape[0]),
                        }
                    )
        del x
    return rows


def pq_phase(
    *,
    sample_e: torch.Tensor,
    chunk_sizes: list[int],
    codebook_sizes: list[int],
    train_units: int,
    val_units: int,
    iters: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    raw = sample_e.reshape(-1, sample_e.shape[-1]).contiguous()
    residual = (sample_e - sample_e.mean(dim=1, keepdim=True)).reshape(-1, sample_e.shape[-1]).contiguous()
    for rep_name, x256 in {"raw": raw, "residual": residual}.items():
        for chunk in chunk_sizes:
            units = x256.reshape(-1, chunk)
            perm = torch.randperm(units.shape[0], generator=generator)
            train = units[perm[: min(train_units, perm.numel())]].to(device=device, dtype=torch.float32)
            val = units[perm[min(train_units, perm.numel()) : min(train_units + val_units, perm.numel())]].to(
                device=device, dtype=torch.float32
            )
            if val.numel() == 0:
                val = train
            mu = train.mean(dim=0)
            cov = covariance_matrix(train - mu)
            gauss_train = sample_gaussian(mu, cov, train.shape[0], device=device, seed=seed + chunk)
            gauss_val = sample_gaussian(mu, cov, val.shape[0], device=device, seed=seed + chunk + 17)
            for k in codebook_sizes:
                for domain, train_x, val_x in (
                    ("real", train, val),
                    ("gaussian", gauss_train, gauss_val),
                ):
                    centers = kmeans(train_x, k=k, iters=iters, seed=seed)
                    err = kmeans_eval_mse(val_x, centers)
                    rows.append(
                        {
                            "representation": rep_name,
                            "unit_dim": chunk,
                            "codebook_size": k,
                            "domain": domain,
                            "bits_per_unit": math.log2(k),
                            "rel_mse": err / float(val_x.square().sum(dim=1).mean().item()),
                            "train_units": int(train_x.shape[0]),
                            "val_units": int(val_x.shape[0]),
                        }
                    )
            del train, val
    return rows


def mixed_scalar_oracle_phase(
    *,
    sample_e: torch.Tensor,
    shape: PleShape,
    bits: list[int],
    budgets_mb: list[float],
    max_vectors: int,
    seed: int,
) -> list[dict[str, Any]]:
    x = sample_e.reshape(-1, shape.dim).contiguous()
    if x.shape[0] > max_vectors:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        idx = torch.randperm(x.shape[0], generator=g)[:max_vectors]
        x = x[idx]
    bit_levels = sorted(set(bits))
    if bit_levels[0] != 0:
        bit_levels = [0] + bit_levels
    errors = []
    costs = []
    for bit in bit_levels:
        if bit == 0:
            x_hat = torch.zeros_like(x)
            cost = 0.0
        else:
            x_hat = quantize_rows_symmetric(x, bit)
            cost = shape.dim * bit + 16.0
        errors.append((x - x_hat).square().sum(dim=1))
        costs.append(cost)
    err = torch.stack(errors, dim=1).double()
    costs_t = torch.tensor(costs, dtype=torch.float64)
    full_vectors = shape.vocab * shape.layers
    sample_vectors = x.shape[0]
    sample_energy = float(x.square().sum().item())
    target_bits_sample = [budget * 1e6 * 8.0 * sample_vectors / float(full_vectors) for budget in budgets_mb]
    order = sorted(range(len(target_bits_sample)), key=lambda i: target_bits_sample[i])
    rows: list[dict[str, Any]] = []
    current_level = torch.zeros(sample_vectors, dtype=torch.long)
    current_err = err[:, 0].clone()
    current_bits = 0.0
    heap: list[tuple[float, int]] = []
    for i in range(sample_vectors):
        if len(bit_levels) > 1:
            gain = float((err[i, 0] - err[i, 1]).item() / max(costs_t[1].item() - costs_t[0].item(), 1e-12))
            heapq.heappush(heap, (-gain, i))
    hist = {bit: 0 for bit in bit_levels}
    hist[0] = sample_vectors
    for target_idx in order:
        target = target_bits_sample[target_idx]
        while heap and current_bits < target:
            _, i = heapq.heappop(heap)
            level = int(current_level[i].item())
            if level >= len(bit_levels) - 1:
                continue
            next_level = level + 1
            delta_bits = float((costs_t[next_level] - costs_t[level]).item())
            current_bits += delta_bits
            current_err[i] = err[i, next_level]
            hist[bit_levels[level]] -= 1
            hist[bit_levels[next_level]] += 1
            current_level[i] = next_level
            if next_level < len(bit_levels) - 1:
                gain = float(
                    (err[i, next_level] - err[i, next_level + 1]).item()
                    / max(costs_t[next_level + 1].item() - costs_t[next_level].item(), 1e-12)
                )
                heapq.heappush(heap, (-gain, i))
        rows.append(
            {
                "budget_mb": budgets_mb[target_idx],
                "estimated_storage_mb": current_bits / 8.0 * full_vectors / sample_vectors / 1e6,
                "rel_mse": safe_div(float(current_err.sum().item()), sample_energy),
                "sample_vectors": sample_vectors,
                **{f"frac_b{bit}": hist[bit] / sample_vectors for bit in bit_levels},
            }
        )
    return sorted(rows, key=lambda row: row["budget_mb"])


def sample_representations(sample_e: torch.Tensor) -> dict[str, torch.Tensor]:
    base = sample_e.mean(dim=1, keepdim=True)
    layer_center = sample_e - sample_e.mean(dim=0, keepdim=True)
    global_mean = sample_e.mean(dim=(0, 1), keepdim=True)
    two_way = sample_e - base - sample_e.mean(dim=0, keepdim=True) + global_mean
    return {
        "raw": sample_e,
        "token_residual": sample_e - base,
        "layer_centered": layer_center,
        "two_way": two_way,
        "normed": torch.nn.functional.normalize(sample_e, dim=-1),
    }


def vector_samples(
    sample_e: torch.Tensor,
    *,
    shape: PleShape,
    max_vectors: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    raw = sample_e.reshape(-1, shape.dim)
    residual = (sample_e - sample_e.mean(dim=1, keepdim=True)).reshape(-1, shape.dim)
    out = {}
    for name, x in {"raw": raw, "residual": residual}.items():
        if x.shape[0] > max_vectors:
            idx = torch.randperm(x.shape[0])[:max_vectors]
            x = x[idx]
        out[name] = x.to(device=device, dtype=torch.float32).contiguous()
    return out


def klt_transform(x: torch.Tensor) -> torch.Tensor:
    centered = x - x.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / float(max(centered.shape[0] - 1, 1))
    _, vecs = torch.linalg.eigh(cov)
    return vecs.T.contiguous()


def asinh_quantize(x: torch.Tensor, bits: int) -> torch.Tensor:
    scale = x.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
    y = torch.asinh(x / scale)
    y_q = quantize_rows_symmetric(y, bits)
    return scale * torch.sinh(y_q)


def covariance_matrix(x: torch.Tensor) -> torch.Tensor:
    centered = x - x.mean(dim=0, keepdim=True)
    return centered.T @ centered / float(max(centered.shape[0] - 1, 1))


def sample_gaussian(mu: torch.Tensor, cov: torch.Tensor, n: int, *, device: torch.device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    evals, vecs = torch.linalg.eigh(cov.float())
    evals = evals.clamp_min(0)
    z = torch.randn((n, mu.numel()), generator=generator, device=device)
    return z @ (vecs * evals.sqrt()[None, :]).T + mu[None, :]


def kmeans(x: torch.Tensor, *, k: int, iters: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    init = torch.randperm(x.shape[0], generator=g, device=x.device)[:k]
    centers = x[init].clone()
    for _ in range(iters):
        dist = torch.cdist(x, centers).square()
        assign = dist.argmin(dim=1)
        new_centers = torch.zeros_like(centers)
        counts = torch.bincount(assign, minlength=k).float().clamp_min(1.0).to(x.device)
        new_centers.index_add_(0, assign, x)
        centers = new_centers / counts[:, None]
    return centers


def kmeans_eval_mse(x: torch.Tensor, centers: torch.Tensor) -> float:
    dist = torch.cdist(x, centers).square()
    return float(dist.min(dim=1).values.mean().item())


def write_summary(path: Path, metrics: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "# PLE Diagnostic Mega Summary v0",
        "",
        f"- Sample tokens: `{metrics['sample_tokens']}`",
        f"- Phases: `{', '.join(metrics['phases'])}`",
        "",
    ]
    if "gaussian_rd" in metrics:
        lines += [
            "## Gaussian RD Bound",
            "",
            "| representation | budget MB | bpp | relative distortion |",
            "|---|---:|---:|---:|",
        ]
        for row in metrics["gaussian_rd"]:
            if row["budget_mb"] in {100.0, 300.0, 587.0}:
                lines.append(
                    f"| {row['representation']} | {fmt(row['budget_mb'])} | {fmt(row['bpp'])} | {fmt(row['relative_distortion'])} |"
                )
        lines.append("")
    if "transform_rd" in metrics:
        best = best_by_group(metrics["transform_rd"], keys=("representation", "bits"), value="rel_mse")
        lines += [
            "## Best Transform RD By Bits",
            "",
            "| representation | bits | transform | rel MSE |",
            "|---|---:|---|---:|",
        ]
        for row in best:
            lines.append(f"| {row['representation']} | {row['bits']} | {row['transform']} | {fmt(row['rel_mse'])} |")
        lines.append("")
    if "pq" in metrics:
        lines += [
            "## PQ Real vs Gaussian",
            "",
            "| rep | dim | K | domain | rel MSE |",
            "|---|---:|---:|---|---:|",
        ]
        for row in metrics["pq"]:
            lines.append(
                f"| {row['representation']} | {row['unit_dim']} | {row['codebook_size']} | {row['domain']} | {fmt(row['rel_mse'])} |"
            )
        lines.append("")
    if "mixed_scalar" in metrics:
        lines += [
            "## Mixed Scalar Oracle",
            "",
            "| budget MB | estimated MB | rel MSE | b0 | b2 | b3 | b4 | b6 | b8 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in metrics["mixed_scalar"]:
            lines.append(
                f"| {fmt(row['budget_mb'])} | {fmt(row['estimated_storage_mb'])} | {fmt(row['rel_mse'])} | "
                f"{fmt(row.get('frac_b0'))} | {fmt(row.get('frac_b2'))} | {fmt(row.get('frac_b3'))} | "
                f"{fmt(row.get('frac_b4'))} | {fmt(row.get('frac_b6'))} | {fmt(row.get('frac_b8'))} |"
            )
        lines.append("")
    lines += [
        "## Files",
        "",
        "- `metrics.json`",
        "- `tables/basic_stats.csv`",
        "- `tables/intrinsic_dim.csv`",
        "- `tables/distance_concentration.csv`",
        "- `tables/layer_similarity.csv`",
        "- `tables/procrustes_gain.csv`",
        "- `tables/gaussian_rd_bounds.csv`",
        "- `tables/transform_rd.csv`",
        "- `tables/sparse_transform_oracle.csv`",
        "- `tables/pq_vs_gaussian.csv`",
        "- `tables/mixed_scalar_oracle.csv`",
    ]
    path.write_text("\n".join(lines) + "\n")


def best_by_group(rows: list[dict[str, Any]], *, keys: tuple[str, ...], value: str) -> list[dict[str, Any]]:
    best: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key not in best or row[value] < best[key][value]:
            best[key] = row
    return list(best.values())


if __name__ == "__main__":
    main()
