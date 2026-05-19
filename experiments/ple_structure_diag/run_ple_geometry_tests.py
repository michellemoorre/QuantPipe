from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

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


DEFAULT_OUTPUT_DIR = "/workspace/logs/ple_diag/gemma4_e2b/geometry_tests"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    tests = set(parse_str_list(args.tests))

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    ple = ple_raw.reshape(shape.vocab, shape.layers, shape.dim).contiguous()
    del ple_raw

    total_energy = compute_total_energy(ple, shape, args.block_size, device)
    metrics: dict[str, Any] = {
        "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
        "dtype": str(ple.dtype),
        "total_energy": total_energy,
        "tests": sorted(tests),
    }

    print(f"PLE_GEOM loaded shape=({shape.vocab},{shape.layers},{shape.dim}) dtype={ple.dtype}")

    if "procrustes" in tests:
        print("PLE_GEOM test=procrustes")
        procrustes = generalized_procrustes_test(
            ple=ple,
            shape=shape,
            total_energy=total_energy,
            ranks_shared=parse_int_list(args.procrustes_shared_ranks),
            ranks_per_layer=parse_int_list(args.procrustes_per_layer_ranks),
            max_iters=args.procrustes_iters,
            tol=args.procrustes_tol,
            block_size=args.block_size,
            device=device,
        )
        metrics["procrustes"] = procrustes
        write_csv(output_dir / "procrustes_iterations.csv", procrustes["iterations"])
        write_csv(output_dir / "procrustes_shared.csv", procrustes["shared_token"])
        write_csv(output_dir / "procrustes_per_layer.csv", procrustes["per_layer"])

    if "polar" in tests:
        print("PLE_GEOM test=polar")
        polar = polar_lowrank_test(
            ple=ple,
            shape=shape,
            total_energy=total_energy,
            radii_ranks=parse_int_list(args.polar_radii_ranks),
            direction_ranks=parse_int_list(args.polar_direction_ranks),
            gate_threshold=args.polar_gate_threshold,
            frechet_iters=args.polar_frechet_iters,
            block_size=args.block_size,
            device=device,
        )
        metrics["polar"] = polar
        write_csv(output_dir / "polar_radii.csv", polar["radii"])
        write_csv(output_dir / "polar_direction.csv", polar.get("direction", []))
        write_csv(output_dir / "polar_reconstruction.csv", polar.get("reconstruction", []))

    if "gaussian" in tests:
        print("PLE_GEOM test=rank_gaussian")
        gaussian = rank_gaussian_test(
            ple=ple,
            shape=shape,
            total_energy=total_energy,
            ranks=parse_int_list(args.gaussian_ranks),
            knots=args.gaussian_knots,
            dim_block=args.gaussian_dim_block,
            token_block=args.gaussian_token_block,
            work_dir=Path(args.gaussian_work_dir or (output_dir / "gaussian_cache")),
            reuse_cache=args.gaussian_reuse_cache,
            eval_token_limit=args.gaussian_eval_token_limit,
            device=device,
        )
        metrics["rank_gaussian"] = gaussian
        write_csv(output_dir / "rank_gaussian.csv", gaussian["rows"])

    write_json(output_dir / "metrics.json", metrics)
    write_summary(output_dir / "summary.md", metrics)
    print(f"PLE_GEOM done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Geometry diagnostics for Gemma4 E2B PLE.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tests", default="procrustes,polar,gaussian")

    parser.add_argument("--procrustes-iters", type=int, default=20)
    parser.add_argument("--procrustes-tol", type=float, default=1e-4)
    parser.add_argument("--procrustes-shared-ranks", default="128,512,1024")
    parser.add_argument("--procrustes-per-layer-ranks", default="32,64")

    parser.add_argument("--polar-radii-ranks", default="4,8,16,32")
    parser.add_argument("--polar-direction-ranks", default="64,128,256")
    parser.add_argument("--polar-gate-threshold", type=float, default=0.1)
    parser.add_argument("--polar-frechet-iters", type=int, default=15)

    parser.add_argument("--gaussian-ranks", default="256,512,1024")
    parser.add_argument("--gaussian-knots", type=int, default=256)
    parser.add_argument("--gaussian-dim-block", type=int, default=8)
    parser.add_argument("--gaussian-token-block", type=int, default=512)
    parser.add_argument("--gaussian-work-dir", default=None)
    parser.add_argument("--gaussian-reuse-cache", action="store_true")
    parser.add_argument("--gaussian-eval-token-limit", type=int, default=0)
    return parser.parse_args()


def compute_total_energy(
    ple: torch.Tensor,
    shape: PleShape,
    block_size: int,
    device: torch.device,
) -> float:
    total = 0.0
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        total += float(e.square().sum().item())
        del e
    return total


def generalized_procrustes_test(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    total_energy: float,
    ranks_shared: list[int],
    ranks_per_layer: list[int],
    max_iters: int,
    tol: float,
    block_size: int,
    device: torch.device,
) -> dict[str, Any]:
    base = torch.empty((shape.vocab, shape.dim), dtype=torch.float32)
    for start, stop in block_ranges(shape.vocab, block_size):
        base[start:stop] = ple[start:stop, 0, :].float().cpu()

    rotations = torch.eye(shape.dim, device=device, dtype=torch.float32).repeat(shape.layers, 1, 1)
    iteration_rows: list[dict[str, Any]] = []
    for it in range(max_iters):
        cross = torch.zeros((shape.layers, shape.dim, shape.dim), device=device, dtype=torch.float32)
        for start, stop in block_ranges(shape.vocab, block_size):
            e = ple[start:stop].to(device=device, dtype=torch.float32)
            b = base[start:stop].to(device=device, dtype=torch.float32)
            cross.add_(torch.einsum("bld,be->lde", e, b))
            del e, b

        u, _, vh = torch.linalg.svd(cross, full_matrices=False)
        rotations = u @ vh

        new_base = torch.empty_like(base)
        for start, stop in block_ranges(shape.vocab, block_size):
            e = ple[start:stop].to(device=device, dtype=torch.float32)
            f = torch.einsum("bld,lde->ble", e, rotations)
            new_base[start:stop] = f.mean(dim=1).cpu()
            del e, f

        diff = float((new_base - base).square().sum().sqrt().item())
        denom = float(base.square().sum().sqrt().item())
        rel_change = safe_div(diff, denom)
        b_rel = aligned_b_rel_mse(
            ple=ple,
            base=new_base,
            rotations=rotations,
            shape=shape,
            total_energy=total_energy,
            block_size=block_size,
            device=device,
        )
        iteration_rows.append({"iter": it + 1, "base_rel_change": rel_change, "b_only_rel_mse": b_rel})
        print(f"PLE_GEOM procrustes iter={it + 1} rel_change={rel_change:.6g} b_rel_mse={b_rel:.6g}")
        base = new_base
        if rel_change < tol:
            break

    b_rel_mse = iteration_rows[-1]["b_only_rel_mse"] if iteration_rows else float("nan")
    shared_rows, per_layer_rows = aligned_lowrank_rows(
        ple=ple,
        base=base,
        rotations=rotations,
        shape=shape,
        total_energy=total_energy,
        ranks_shared=ranks_shared,
        ranks_per_layer=ranks_per_layer,
        block_size=block_size,
        device=device,
    )
    return {
        "storage_overhead_mb_fp16_rotations": bytes_to_mb(shape.layers * shape.dim * shape.dim * 2.0),
        "b_only_rel_mse": b_rel_mse,
        "iterations": iteration_rows,
        "shared_token": shared_rows,
        "per_layer": per_layer_rows,
    }


def aligned_b_rel_mse(
    *,
    ple: torch.Tensor,
    base: torch.Tensor,
    rotations: torch.Tensor,
    shape: PleShape,
    total_energy: float,
    block_size: int,
    device: torch.device,
) -> float:
    residual = 0.0
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        b = base[start:stop].to(device=device, dtype=torch.float32)
        f = torch.einsum("bld,lde->ble", e, rotations)
        residual += float((f - b[:, None, :]).square().sum().item())
        del e, b, f
    return safe_div(residual, total_energy)


def aligned_lowrank_rows(
    *,
    ple: torch.Tensor,
    base: torch.Tensor,
    rotations: torch.Tensor,
    shape: PleShape,
    total_energy: float,
    ranks_shared: list[int],
    ranks_per_layer: list[int],
    block_size: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    feature_dim = shape.layers * shape.dim
    cov = torch.zeros((feature_dim, feature_dim), device=device, dtype=torch.float32)
    per_layer_cov = torch.zeros((shape.layers, shape.dim, shape.dim), device=device, dtype=torch.float32)
    delta_energy = 0.0
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        b = base[start:stop].to(device=device, dtype=torch.float32)
        f = torch.einsum("bld,lde->ble", e, rotations)
        delta = f - b[:, None, :]
        delta_energy += float(delta.square().sum().item())
        m = delta.reshape(stop - start, feature_dim)
        cov.add_(m.T @ m)
        per_layer_cov.add_(torch.einsum("bld,ble->lde", delta, delta))
        del e, b, f, delta, m

    evals = eigvalsh_desc(cov)
    shared_rows = []
    for rank in ranks_shared:
        r = min(rank, feature_dim)
        kept = float(evals[:r].sum().item())
        shared_rows.append(
            {
                "rank": r,
                "rel_mse_original_space": safe_div(max(delta_energy - kept, 0.0), total_energy),
                "delta_energy_explained": safe_div(kept, delta_energy),
            }
        )

    evals_per_layer = [eigvalsh_desc(per_layer_cov[layer]) for layer in range(shape.layers)]
    per_rows = []
    for rank in ranks_per_layer:
        residual = 0.0
        explained = []
        for evals_l in evals_per_layer:
            r = min(rank, shape.dim)
            total_l = float(evals_l.sum().item())
            kept_l = float(evals_l[:r].sum().item())
            residual += max(total_l - kept_l, 0.0)
            explained.append(safe_div(kept_l, total_l))
        per_rows.append(
            {
                "rank": rank,
                "rel_mse_original_space": safe_div(residual, total_energy),
                "mean_delta_energy_explained": float(sum(explained) / max(len(explained), 1)),
            }
        )
    return shared_rows, per_rows


def polar_lowrank_test(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    total_energy: float,
    radii_ranks: list[int],
    direction_ranks: list[int],
    gate_threshold: float,
    frechet_iters: int,
    block_size: int,
    device: torch.device,
) -> dict[str, Any]:
    c_r = torch.zeros((shape.layers, shape.layers), device=device, dtype=torch.float32)
    adj_sum = 0.0
    cross_sum = 0.0
    adj_count = shape.vocab * (shape.layers - 1)
    cross_count = shape.vocab * shape.layers * (shape.layers - 1)
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        r = e.norm(dim=-1).clamp_min(1e-12)
        u = e / r[:, :, None]
        c_r.add_(r.T @ r)
        dots = torch.bmm(u, u.transpose(1, 2))
        adj = dots[:, torch.arange(shape.layers - 1, device=device), torch.arange(1, shape.layers, device=device)]
        adj_sum += float(adj.sum().item())
        cross_sum += float((dots.sum(dim=(1, 2)) - torch.diagonal(dots, dim1=1, dim2=2).sum(dim=1)).sum().item())
        del e, r, u, dots, adj

    radii_evals, radii_vecs = eigh_desc(c_r)
    total_r = float(radii_evals.sum().item())
    radii_rows = []
    for rank in radii_ranks:
        r = min(rank, shape.layers)
        kept = float(radii_evals[:r].sum().item())
        radii_rows.append(
            {
                "rank": r,
                "radii_rel_mse": safe_div(max(total_r - kept, 0.0), total_r),
                "radii_energy_explained": safe_div(kept, total_r),
                "sigma_over_sigma1": math.sqrt(float(radii_evals[r - 1].item() / radii_evals[0].clamp_min(1e-30).item())),
            }
        )

    c_adj = safe_div(adj_sum, float(adj_count))
    c_cross = safe_div(cross_sum, float(cross_count))
    gate_pass = max(c_adj, c_cross) >= gate_threshold
    out: dict[str, Any] = {
        "c_adj": c_adj,
        "c_cross": c_cross,
        "gate_threshold": gate_threshold,
        "gate_pass": gate_pass,
        "radii": radii_rows,
    }
    print(f"PLE_GEOM polar gate c_adj={c_adj:.6g} c_cross={c_cross:.6g} pass={gate_pass}")
    if not gate_pass:
        out["aborted"] = True
        out["abort_reason"] = "direction gate failed"
        return out

    mean_dirs = frechet_means(
        ple=ple,
        shape=shape,
        iters=frechet_iters,
        block_size=block_size,
        device=device,
    )
    feature_dim = shape.layers * shape.dim
    cov = torch.zeros((feature_dim, feature_dim), device=device, dtype=torch.float32)
    delta_energy = 0.0
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        r = e.norm(dim=-1).clamp_min(1e-12)
        u = e / r[:, :, None]
        m = mean_dirs[start:stop].to(device=device, dtype=torch.float32)
        delta = log_map_sphere(m, u)
        delta_energy += float(delta.square().sum().item())
        flat = delta.reshape(stop - start, feature_dim)
        cov.add_(flat.T @ flat)
        del e, r, u, m, delta, flat

    dir_evals, dir_vecs = eigh_desc(cov)
    direction_rows = []
    for rank in direction_ranks:
        r = min(rank, feature_dim)
        kept = float(dir_evals[:r].sum().item())
        direction_rows.append(
            {
                "rank": r,
                "direction_delta_energy_explained": safe_div(kept, delta_energy),
                "direction_delta_rel_mse": safe_div(max(delta_energy - kept, 0.0), delta_energy),
            }
        )

    reconstruction_rows = polar_reconstruction_rows(
        ple=ple,
        mean_dirs=mean_dirs,
        radii_vecs=radii_vecs[:, : max(radii_ranks)].contiguous(),
        direction_vecs=dir_vecs[:, : max(direction_ranks)].contiguous(),
        shape=shape,
        total_energy=total_energy,
        radii_ranks=radii_ranks,
        direction_ranks=direction_ranks,
        block_size=block_size,
        device=device,
    )
    out["direction"] = direction_rows
    out["reconstruction"] = reconstruction_rows
    return out


def frechet_means(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    iters: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    means = torch.empty((shape.vocab, shape.dim), dtype=torch.float32)
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        r = e.norm(dim=-1).clamp_min(1e-12)
        u = e / r[:, :, None]
        means[start:stop] = torch.nn.functional.normalize(u.sum(dim=1), dim=-1).cpu()
        del e, r, u

    eta = 1.0 / float(shape.layers)
    for it in range(iters):
        for start, stop in block_ranges(shape.vocab, block_size):
            e = ple[start:stop].to(device=device, dtype=torch.float32)
            r = e.norm(dim=-1).clamp_min(1e-12)
            u = e / r[:, :, None]
            m = means[start:stop].to(device=device, dtype=torch.float32)
            delta = log_map_sphere(m, u).sum(dim=1)
            means[start:stop] = torch.nn.functional.normalize(m + eta * delta, dim=-1).cpu()
            del e, r, u, m, delta
        print(f"PLE_GEOM polar frechet_iter={it + 1}")
    return means


def log_map_sphere(base: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    dot = (points * base[:, None, :]).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(dot)
    tangent = points - dot[:, :, None] * base[:, None, :]
    scale = theta / torch.sin(theta).clamp_min(1e-6)
    return tangent * scale[:, :, None]


def exp_map_sphere(base: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
    norm = tangent.norm(dim=-1).clamp_min(1e-12)
    return torch.cos(norm)[:, :, None] * base[:, None, :] + torch.sin(norm)[:, :, None] * tangent / norm[:, :, None]


def polar_reconstruction_rows(
    *,
    ple: torch.Tensor,
    mean_dirs: torch.Tensor,
    radii_vecs: torch.Tensor,
    direction_vecs: torch.Tensor,
    shape: PleShape,
    total_energy: float,
    radii_ranks: list[int],
    direction_ranks: list[int],
    block_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    max_r0 = max(radii_ranks)
    max_rd = max(direction_ranks)
    errors = {(r0, rd): 0.0 for r0 in radii_ranks for rd in direction_ranks}
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        radii = e.norm(dim=-1).clamp_min(1e-12)
        u = e / radii[:, :, None]
        m = mean_dirs[start:stop].to(device=device, dtype=torch.float32)
        delta = log_map_sphere(m, u).reshape(stop - start, shape.layers * shape.dim)
        radii_coeff = radii @ radii_vecs[:, :max_r0]
        direction_coeff = delta @ direction_vecs[:, :max_rd]
        for rd in direction_ranks:
            delta_hat = (direction_coeff[:, :rd] @ direction_vecs[:, :rd].T).reshape(
                stop - start, shape.layers, shape.dim
            )
            u_hat = exp_map_sphere(m, delta_hat)
            for r0 in radii_ranks:
                radii_hat = radii_coeff[:, :r0] @ radii_vecs[:, :r0].T
                e_hat = radii_hat[:, :, None].clamp_min(0.0) * u_hat
                errors[(r0, rd)] += float((e - e_hat).square().sum().item())
        del e, radii, u, m, delta, radii_coeff, direction_coeff

    rows = []
    for r0 in radii_ranks:
        for rd in direction_ranks:
            rows.append(
                {
                    "radii_rank": r0,
                    "direction_rank": rd,
                    "rel_mse_original_space": safe_div(errors[(r0, rd)], total_energy),
                    "estimated_mb_spec_proxy": estimate_polar_mb(shape, r0, rd),
                }
            )
    return rows


def rank_gaussian_test(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    total_energy: float,
    ranks: list[int],
    knots: int,
    dim_block: int,
    token_block: int,
    work_dir: Path,
    reuse_cache: bool,
    eval_token_limit: int,
    device: torch.device,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    feature_dim = shape.layers * shape.dim
    cache = GaussianCache(
        work_dir=work_dir,
        shape=shape,
        knots=knots,
    )
    if not reuse_cache or not cache.ready():
        build_gaussian_cache(
            ple=ple,
            shape=shape,
            cache=cache,
            dim_block=dim_block,
            device=device,
        )

    meta = cache.load_meta()
    y_delta = cache.y_delta_memmap(mode="r")
    cov = torch.zeros((feature_dim, feature_dim), device=device, dtype=torch.float32)
    for start, stop in block_ranges(shape.vocab, token_block):
        m = torch.from_numpy(np.asarray(y_delta[start:stop])).to(device=device, dtype=torch.float32)
        cov.add_(m.T @ m)
        del m
    evals, evecs = eigh_desc(cov)
    max_rank = min(max(ranks), feature_dim)
    top_vecs = evecs[:, :max_rank].contiguous()
    rows = []
    for rank in ranks:
        r = min(rank, feature_dim)
        kept = float(evals[:r].sum().item())
        rows.append(
            {
                "rank": r,
                "rel_mse_y_space": safe_div(max(meta["delta_y_energy"] - kept, 0.0), meta["total_y_energy"]),
                "delta_y_energy_explained": safe_div(kept, meta["delta_y_energy"]),
                "estimated_mb_spec_proxy": estimate_gaussian_mb(shape, r, knots),
            }
        )

    original_errors = gaussian_original_space_errors(
        ple=ple,
        shape=shape,
        cache=cache,
        top_vecs=top_vecs,
        ranks=ranks,
        total_energy=total_energy,
        token_block=token_block,
        eval_token_limit=eval_token_limit,
        device=device,
    )
    for row in rows:
        rank = int(row["rank"])
        row["rel_mse_original_space"] = original_errors[rank]["rel_mse"]
        row["original_space_tokens_evaluated"] = original_errors[rank]["tokens_evaluated"]
    return {"rows": rows, "cache_dir": str(work_dir), "meta": meta}


class GaussianCache:
    def __init__(self, *, work_dir: Path, shape: PleShape, knots: int) -> None:
        self.work_dir = work_dir
        self.shape = shape
        self.knots = knots
        self.feature_dim = shape.layers * shape.dim

    @property
    def y_delta_path(self) -> Path:
        return self.work_dir / "y_delta.float16.memmap"

    @property
    def b_y_path(self) -> Path:
        return self.work_dir / "b_y.float16.memmap"

    @property
    def lut_path(self) -> Path:
        return self.work_dir / "lut.float16.memmap"

    @property
    def meta_path(self) -> Path:
        return self.work_dir / "meta.json"

    def ready(self) -> bool:
        return self.y_delta_path.exists() and self.b_y_path.exists() and self.lut_path.exists() and self.meta_path.exists()

    def y_delta_memmap(self, *, mode: str) -> np.memmap:
        return np.memmap(self.y_delta_path, dtype=np.float16, mode=mode, shape=(self.shape.vocab, self.feature_dim))

    def b_y_memmap(self, *, mode: str) -> np.memmap:
        return np.memmap(self.b_y_path, dtype=np.float16, mode=mode, shape=(self.shape.vocab, self.shape.dim))

    def lut_memmap(self, *, mode: str) -> np.memmap:
        return np.memmap(self.lut_path, dtype=np.float16, mode=mode, shape=(self.feature_dim, self.knots))

    def load_meta(self) -> dict[str, float]:
        return json.loads(self.meta_path.read_text())


def build_gaussian_cache(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    cache: GaussianCache,
    dim_block: int,
    device: torch.device,
) -> None:
    y_delta = cache.y_delta_memmap(mode="w+")
    y_delta_3d = y_delta.reshape(shape.vocab, shape.layers, shape.dim)
    b_y = cache.b_y_memmap(mode="w+")
    lut = cache.lut_memmap(mode="w+")
    lut_3d = lut.reshape(shape.layers, shape.dim, cache.knots)
    scores = normal_scores(shape.vocab, device=device)
    q_indices = torch.linspace(0, shape.vocab - 1, cache.knots, device=device).round().long()
    total_y = 0.0
    delta_y = 0.0
    for d0 in range(0, shape.dim, dim_block):
        d1 = min(d0 + dim_block, shape.dim)
        e = ple[:, :, d0:d1].to(device=device, dtype=torch.float32)
        x = e.reshape(shape.vocab, -1)
        sorted_vals, indices = torch.sort(x, dim=0)
        y = torch.empty_like(x)
        y.scatter_(0, indices, scores[:, None].expand(-1, x.shape[1]))
        b = y.reshape(shape.vocab, shape.layers, d1 - d0).mean(dim=1)
        y_3d = y.reshape(shape.vocab, shape.layers, d1 - d0)
        delta = y_3d - b[:, None, :]
        delta_np = delta.detach().cpu().numpy().astype(np.float16)
        sorted_np = sorted_vals.reshape(shape.vocab, shape.layers, d1 - d0).index_select(
            0, q_indices
        ).detach().cpu().numpy().astype(np.float16)
        y_delta_3d[:, :, d0:d1] = delta_np
        b_y[:, d0:d1] = b.detach().cpu().numpy().astype(np.float16)
        lut_3d[:, d0:d1, :] = sorted_np.transpose(1, 2, 0)
        total_y += float(y.square().sum().item())
        delta_y += float(delta.square().sum().item())
        y_delta.flush()
        b_y.flush()
        lut.flush()
        print(f"PLE_GEOM gaussian cache dim={d0}:{d1}")
        del e, x, sorted_vals, indices, y, y_3d, b, delta, delta_np, sorted_np
    cache.meta_path.write_text(
        json.dumps(
            {
                "total_y_energy": total_y,
                "delta_y_energy": delta_y,
                "knots": cache.knots,
                "feature_dim": cache.feature_dim,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def gaussian_original_space_errors(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    cache: GaussianCache,
    top_vecs: torch.Tensor,
    ranks: list[int],
    total_energy: float,
    token_block: int,
    eval_token_limit: int,
    device: torch.device,
) -> dict[int, dict[str, float]]:
    y_delta = cache.y_delta_memmap(mode="r")
    b_y = cache.b_y_memmap(mode="r")
    lut = torch.from_numpy(np.asarray(cache.lut_memmap(mode="r"))).to(device=device, dtype=torch.float32)
    max_rank = min(max(ranks), top_vecs.shape[1])
    total_tokens = shape.vocab if eval_token_limit <= 0 else min(shape.vocab, eval_token_limit)
    errors = {rank: 0.0 for rank in ranks}
    energy = 0.0
    for start, stop in block_ranges(total_tokens, token_block):
        delta = torch.from_numpy(np.asarray(y_delta[start:stop])).to(device=device, dtype=torch.float32)
        b = torch.from_numpy(np.asarray(b_y[start:stop])).to(device=device, dtype=torch.float32)
        e = ple[start:stop].to(device=device, dtype=torch.float32).reshape(stop - start, -1)
        energy += float(e.square().sum().item())
        coeff = delta @ top_vecs[:, :max_rank]
        for rank in ranks:
            r = min(rank, max_rank)
            y_hat = coeff[:, :r] @ top_vecs[:, :r].T
            y_hat = y_hat.reshape(stop - start, shape.layers, shape.dim) + b[:, None, :]
            e_hat = decode_gaussian_lut(y_hat.reshape(stop - start, -1), lut)
            errors[rank] += float((e - e_hat).square().sum().item())
            del y_hat, e_hat
        del delta, b, e, coeff
        print(f"PLE_GEOM gaussian original_eval tokens={stop}/{total_tokens}")
    denom = energy if eval_token_limit > 0 else total_energy
    return {rank: {"rel_mse": safe_div(err, denom), "tokens_evaluated": total_tokens} for rank, err in errors.items()}


def decode_gaussian_lut(y: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    q = 0.5 * (1.0 + torch.erf(y / math.sqrt(2.0)))
    pos = (q * float(lut.shape[1] - 1)).clamp(0.0, float(lut.shape[1] - 1))
    lo = torch.floor(pos).long()
    hi = (lo + 1).clamp_max(lut.shape[1] - 1)
    frac = (pos - lo.float()).clamp(0.0, 1.0)
    lo_vals = lut.gather(1, lo.T).T
    hi_vals = lut.gather(1, hi.T).T
    return lo_vals + (hi_vals - lo_vals) * frac


def normal_scores(vocab: int, *, device: torch.device) -> torch.Tensor:
    p = (torch.arange(vocab, device=device, dtype=torch.float32) + 0.5) / float(vocab)
    return math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)


def estimate_polar_mb(shape: PleShape, radii_rank: int, direction_rank: int) -> float:
    radii = radii_rank * (shape.vocab + shape.layers) * 2.0
    mean_dirs = shape.vocab * shape.dim * 4.0 / 8.0
    direction = direction_rank * (shape.vocab + shape.layers * shape.dim) * 4.0 / 8.0
    return bytes_to_mb(radii + mean_dirs + direction)


def estimate_gaussian_mb(shape: PleShape, rank: int, knots: int) -> float:
    b = shape.vocab * shape.dim * 4.0 / 8.0
    factors = rank * (shape.vocab + shape.layers * shape.dim) * 4.0 / 8.0
    lut = shape.layers * shape.dim * knots * 2.0
    return bytes_to_mb(b + factors + lut)


def eigh_desc(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    evals, evecs = torch.linalg.eigh(matrix)
    evals = evals.clamp_min(0).flip(0).contiguous()
    evecs = evecs.flip(1).contiguous()
    return evals, evecs


def eigvalsh_desc(matrix: torch.Tensor) -> torch.Tensor:
    return torch.linalg.eigvalsh(matrix).clamp_min(0).flip(0).contiguous()


def write_summary(path: Path, metrics: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "# PLE Geometry Tests",
        "",
        f"- Shape: `{metrics['shape']['vocab']} x {metrics['shape']['layers']} x {metrics['shape']['dim']}`",
        f"- Tests: `{', '.join(metrics.get('tests', []))}`",
        "",
    ]
    if "procrustes" in metrics:
        p = metrics["procrustes"]
        lines += [
            "## Generalized Procrustes",
            "",
            f"- B-only original-space rel MSE: `{fmt(p['b_only_rel_mse'])}`",
            f"- fp16 rotation overhead: `{fmt(p['storage_overhead_mb_fp16_rotations'])}` MB",
            "",
            "| shared rank | rel MSE original space | delta explained |",
            "|---:|---:|---:|",
        ]
        for row in p["shared_token"]:
            lines.append(
                f"| {row['rank']} | {fmt(row['rel_mse_original_space'])} | {fmt(row['delta_energy_explained'])} |"
            )
        lines += ["", "| per-layer rank | rel MSE original space | mean delta explained |", "|---:|---:|---:|"]
        for row in p["per_layer"]:
            lines.append(
                f"| {row['rank']} | {fmt(row['rel_mse_original_space'])} | {fmt(row['mean_delta_energy_explained'])} |"
            )
        lines.append("")

    if "polar" in metrics:
        p = metrics["polar"]
        lines += [
            "## Polar",
            "",
            f"- c_adj: `{fmt(p['c_adj'])}`",
            f"- c_cross: `{fmt(p['c_cross'])}`",
            f"- gate pass: `{p['gate_pass']}`",
            "",
            "| radii rank | radii rel MSE | radii explained | sigma/sigma1 |",
            "|---:|---:|---:|---:|",
        ]
        for row in p["radii"]:
            lines.append(
                f"| {row['rank']} | {fmt(row['radii_rel_mse'])} | {fmt(row['radii_energy_explained'])} | {fmt(row['sigma_over_sigma1'])} |"
            )
        if p.get("reconstruction"):
            lines += [
                "",
                "| radii rank | direction rank | rel MSE original space | est MB |",
                "|---:|---:|---:|---:|",
            ]
            for row in p["reconstruction"]:
                lines.append(
                    f"| {row['radii_rank']} | {row['direction_rank']} | {fmt(row['rel_mse_original_space'])} | {fmt(row['estimated_mb_spec_proxy'])} |"
                )
        lines.append("")

    if "rank_gaussian" in metrics:
        g = metrics["rank_gaussian"]
        lines += [
            "## Rank Gaussian Warp",
            "",
            f"- cache: `{g['cache_dir']}`",
            "",
            "| rank | rel MSE Y space | rel MSE original space | delta Y explained | est MB | tokens eval |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for row in g["rows"]:
            lines.append(
                f"| {row['rank']} | {fmt(row['rel_mse_y_space'])} | {fmt(row['rel_mse_original_space'])} | {fmt(row['delta_y_energy_explained'])} | {fmt(row['estimated_mb_spec_proxy'])} | {row['original_space_tokens_evaluated']} |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
