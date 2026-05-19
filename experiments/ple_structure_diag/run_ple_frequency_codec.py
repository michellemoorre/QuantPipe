from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from experiments.ple_structure_diag.run_ple_structure_diag import (
    DEFAULT_TENSOR_NAME,
    PleShape,
    block_ranges,
    bytes_to_mb,
    choose_device,
    infer_ple_shape,
    load_ple_tensor,
    load_token_weights,
    parse_int_list,
    parse_str_list,
    safe_div,
    token_tail_summary,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = "/workspace/logs/ple_diag/gemma4_e2b/frequency_codec_v0"


@dataclass(frozen=True)
class Candidate:
    name: str
    dense_bits: int
    dct_k: int
    residual_transform: str
    residual_m: int
    residual_bits: int


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    if args.vocab_limit > 0:
        vocab = min(args.vocab_limit, shape.vocab)
        ple_raw = ple_raw[:vocab].contiguous()
        shape = PleShape(vocab=vocab, layers=shape.layers, dim=shape.dim)
    ple = ple_raw.reshape(shape.vocab, shape.layers, shape.dim).contiguous()
    del ple_raw

    token_weights = load_token_weights(args.token_weights_path, shape.vocab) if args.token_weights_path else torch.ones(shape.vocab)
    if token_weights.numel() != shape.vocab:
        token_weights = token_weights[: shape.vocab].contiguous()
        token_weights = token_weights / token_weights.mean().clamp_min(1e-12)

    layer_dct = dct_ortho_matrix(shape.layers, device=device)
    transforms = build_dim_transforms(shape.dim, device=device)
    dct_ks = parse_int_list(args.dct_ks)
    top_ms = parse_int_list(args.top_ms)
    residual_transforms = parse_str_list(args.residual_transforms)

    print(f"PLE_FREQ loaded shape=({shape.vocab},{shape.layers},{shape.dim}) dtype={ple.dtype}")
    total = total_stats(ple, shape, token_weights, args.block_size, device)

    print("PLE_FREQ pass=base/dct")
    dct_rows, float_rows = dct_spectrum_and_float_rows(
        ple=ple,
        shape=shape,
        token_weights=token_weights,
        layer_dct=layer_dct,
        dct_ks=dct_ks,
        total_energy=total["energy"],
        total_energy_w=total["energy_w"],
        block_size=args.block_size,
        device=device,
    )
    write_csv(output_dir / "layer_dct_spectrum.csv", dct_rows)
    write_csv(output_dir / "float_dct_recon.csv", float_rows)

    print("PLE_FREQ pass=residual topk energy")
    topk_rows = residual_topk_energy_rows(
        ple=ple,
        shape=shape,
        token_weights=token_weights,
        layer_dct=layer_dct,
        transforms=transforms,
        dct_ks=dct_ks,
        transform_names=residual_transforms,
        top_ms=top_ms,
        quantile_sample=args.topk_quantile_sample,
        block_size=args.block_size,
        device=device,
    )
    write_csv(output_dir / "residual_topk_energy.csv", topk_rows)

    candidate_rows: list[dict[str, Any]] = []
    layer_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    if not args.skip_candidates:
        print("PLE_FREQ pass=quantized candidates")
        candidates = parse_candidates(args.candidates)
        candidate_rows, layer_rows, tail_rows = quantized_candidate_rows(
            ple=ple,
            shape=shape,
            token_weights=token_weights,
            layer_dct=layer_dct,
            transforms=transforms,
            candidates=candidates,
            total_energy=total["energy"],
            total_energy_w=total["energy_w"],
            layer_energy=total["layer_energy"],
            layer_energy_w=total["layer_energy_w"],
            block_size=args.block_size,
            device=device,
        )
        write_csv(output_dir / "quantized_candidates.csv", candidate_rows)
        write_csv(output_dir / "quantized_candidate_layers.csv", layer_rows)
        write_csv(output_dir / "quantized_candidate_token_tail.csv", tail_rows)

    metrics = {
        "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
        "dtype": str(ple.dtype),
        "total": total,
        "dct_spectrum": dct_rows,
        "float_dct": float_rows,
        "residual_topk": topk_rows,
        "quantized_candidates": candidate_rows,
    }
    write_json(output_dir / "metrics.json", metrics)
    write_summary(output_dir / "summary.md", metrics)
    print(f"PLE_FREQ done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PLE fixed frequency codec v0 diagnostics.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--vocab-limit", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--token-weights-path", default=None)
    parser.add_argument("--dct-ks", default="1,2,4,6,8,12,16,24,35")
    parser.add_argument("--residual-transforms", default="hadamard,dct_dim,haar,identity")
    parser.add_argument("--top-ms", default="1,2,4,8,16,32,64")
    parser.add_argument("--topk-quantile-sample", type=int, default=262144)
    parser.add_argument("--candidates", default="A,B,C,D,E,F")
    parser.add_argument("--skip-candidates", action="store_true")
    return parser.parse_args()


def parse_candidates(raw: str) -> list[Candidate]:
    presets = {
        "B_ONLY": Candidate("B_ONLY", dense_bits=4, dct_k=0, residual_transform="identity", residual_m=0, residual_bits=4),
        "DCT2": Candidate("DCT2", dense_bits=4, dct_k=2, residual_transform="identity", residual_m=0, residual_bits=4),
        "DCT4": Candidate("DCT4", dense_bits=4, dct_k=4, residual_transform="identity", residual_m=0, residual_bits=4),
        "DCT6": Candidate("DCT6", dense_bits=4, dct_k=6, residual_transform="identity", residual_m=0, residual_bits=4),
        "DCT8": Candidate("DCT8", dense_bits=4, dct_k=8, residual_transform="identity", residual_m=0, residual_bits=4),
        "A": Candidate("A_Bq4_DCT4q4_Htop8q4", 4, 4, "hadamard", 8, 4),
        "B": Candidate("B_Bq4_DCT6q4_Htop4q4", 4, 6, "hadamard", 4, 4),
        "C": Candidate("C_Bq4_DCT8q4", 4, 8, "identity", 0, 4),
        "D": Candidate("D_Bq4_DCT4q4_DCTdim_top8q4", 4, 4, "dct_dim", 8, 4),
        "E": Candidate("E_Bq4_DCT4q4_Haar_top8q4", 4, 4, "haar", 8, 4),
        "F": Candidate("F_Bq4_DCT2q4_Htop16q4", 4, 2, "hadamard", 16, 4),
    }
    out: list[Candidate] = []
    for name in parse_str_list(raw):
        key = name.upper()
        if key not in presets:
            raise ValueError(f"Unknown candidate {name!r}. Known: {sorted(presets)}")
        out.append(presets[key])
    baselines = [presets[key] for key in ("B_ONLY", "DCT2", "DCT4", "DCT6", "DCT8")]
    seen = {candidate.name for candidate in out}
    return baselines + [candidate for candidate in out if candidate.name not in seen.intersection({b.name for b in baselines})]


def total_stats(
    ple: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    block_size: int,
    device: torch.device,
) -> dict[str, Any]:
    energy = 0.0
    energy_w = 0.0
    layer_energy = torch.zeros(shape.layers, dtype=torch.float64)
    layer_energy_w = torch.zeros(shape.layers, dtype=torch.float64)
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        w = token_weights[start:stop].to(device=device, dtype=torch.float32)
        e2 = e.square()
        energy += float(e2.sum().item())
        energy_w += float((e2 * w[:, None, None]).sum().item())
        layer_energy += e2.sum(dim=(0, 2)).double().cpu()
        layer_energy_w += (e2 * w[:, None, None]).sum(dim=(0, 2)).double().cpu()
        del e, w, e2
    return {
        "energy": energy,
        "energy_w": energy_w,
        "layer_energy": layer_energy,
        "layer_energy_w": layer_energy_w,
    }


def dct_spectrum_and_float_rows(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    layer_dct: torch.Tensor,
    dct_ks: list[int],
    total_energy: float,
    total_energy_w: float,
    block_size: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    energy_k = torch.zeros(shape.layers, dtype=torch.float64)
    energy_k_w = torch.zeros(shape.layers, dtype=torch.float64)
    delta_energy = 0.0
    delta_energy_w = 0.0
    for start, stop in block_ranges(shape.vocab, block_size):
        e = ple[start:stop].to(device=device, dtype=torch.float32)
        w = token_weights[start:stop].to(device=device, dtype=torch.float32)
        base = e.mean(dim=1)
        residual = e - base[:, None, :]
        coeff = dct_layer(residual, layer_dct)
        c2 = coeff.square()
        energy_k += c2.sum(dim=(0, 2)).double().cpu()
        energy_k_w += (c2 * w[:, None, None]).sum(dim=(0, 2)).double().cpu()
        r2 = residual.square()
        delta_energy += float(r2.sum().item())
        delta_energy_w += float((r2 * w[:, None, None]).sum().item())
        del e, w, base, residual, coeff, c2, r2

    spectrum_rows = []
    denom = float(energy_k.sum().item())
    denom_w = float(energy_k_w.sum().item())
    for k in dct_ks:
        kk = min(k, shape.layers)
        kept = float(energy_k[:kk].sum().item())
        kept_w = float(energy_k_w[:kk].sum().item())
        spectrum_rows.append(
            {
                "K": kk,
                "delta_energy_explained": safe_div(kept, denom),
                "delta_energy_explained_weighted": safe_div(kept_w, denom_w),
            }
        )

    float_rows = []
    for row in spectrum_rows:
        k = int(row["K"])
        kept = float(energy_k[:k].sum().item())
        kept_w = float(energy_k_w[:k].sum().item())
        float_rows.append(
            {
                "K": k,
                "rel_mse": safe_div(max(delta_energy - kept, 0.0), total_energy),
                "rel_mse_weighted": safe_div(max(delta_energy_w - kept_w, 0.0), total_energy_w),
                "storage_mb_bq4_dctq4_codes_only": bytes_to_mb((1 + k) * shape.vocab * shape.dim * 4.0 / 8.0),
            }
        )
    return spectrum_rows, float_rows


def residual_topk_energy_rows(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    layer_dct: torch.Tensor,
    transforms: dict[str, torch.Tensor | None],
    dct_ks: list[int],
    transform_names: list[str],
    top_ms: list[int],
    quantile_sample: int,
    block_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows = []
    for k in dct_ks:
        if k >= shape.layers:
            continue
        for transform_name in transform_names:
            if transform_name not in transforms:
                raise ValueError(f"Unknown transform {transform_name!r}")
            sums = {m: 0.0 for m in top_ms}
            sums_w = {m: 0.0 for m in top_ms}
            denom = 0.0
            denom_w = 0.0
            samples: dict[int, list[torch.Tensor]] = {m: [] for m in top_ms}
            sampled = 0
            for start, stop in block_ranges(shape.vocab, block_size):
                e = ple[start:stop].to(device=device, dtype=torch.float32)
                w = token_weights[start:stop].to(device=device, dtype=torch.float32)
                base = e.mean(dim=1)
                residual = e - base[:, None, :]
                coeff = dct_layer(residual, layer_dct)
                low = idct_layer_keep(coeff, layer_dct, k)
                u = residual - low
                flat = u.reshape(-1, shape.dim)
                c = apply_transform(flat, transforms[transform_name])
                c2 = c.square()
                energy = c2.sum(dim=1).clamp_min(1e-30)
                w_vec = w[:, None].expand(-1, shape.layers).reshape(-1)
                denom += float(energy.sum().item())
                denom_w += float((energy * w_vec).sum().item())
                top_vals = torch.topk(c2, k=min(max(top_ms), shape.dim), dim=1).values
                cumsum = top_vals.cumsum(dim=1)
                for m in top_ms:
                    mm = min(m, shape.dim)
                    ratio = cumsum[:, mm - 1] / energy if mm > 0 else torch.zeros_like(energy)
                    sums[m] += float((ratio * energy).sum().item())
                    sums_w[m] += float((ratio * energy * w_vec).sum().item())
                    if sampled < quantile_sample:
                        take = min(quantile_sample - sampled, ratio.numel())
                        samples[m].append(ratio[:take].detach().cpu())
                sampled = min(quantile_sample, sampled + energy.numel())
                del e, w, base, residual, coeff, low, u, flat, c, c2, energy, w_vec, top_vals, cumsum

            for m in top_ms:
                sample = torch.cat(samples[m]) if samples[m] else torch.empty(0)
                rows.append(
                    {
                        "K": k,
                        "transform": transform_name,
                        "m": m,
                        "energy_capture": safe_div(sums[m], denom),
                        "energy_capture_weighted": safe_div(sums_w[m], denom_w),
                        "sample_p50": quantile_or_nan(sample, 0.50),
                        "sample_p90": quantile_or_nan(sample, 0.90),
                        "sample_p99": quantile_or_nan(sample, 0.99),
                        "sample_size": int(sample.numel()),
                    }
                )
            print(f"PLE_FREQ topk K={k} transform={transform_name}")
    return rows


def quantized_candidate_rows(
    *,
    ple: torch.Tensor,
    shape: PleShape,
    token_weights: torch.Tensor,
    layer_dct: torch.Tensor,
    transforms: dict[str, torch.Tensor | None],
    candidates: list[Candidate],
    total_energy: float,
    total_energy_w: float,
    layer_energy: torch.Tensor,
    layer_energy_w: torch.Tensor,
    block_size: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    candidate_rows = []
    all_layer_rows = []
    all_tail_rows = []
    for candidate in candidates:
        layer_err = torch.zeros(shape.layers, dtype=torch.float64)
        layer_err_w = torch.zeros(shape.layers, dtype=torch.float64)
        token_err = torch.empty(shape.vocab, dtype=torch.float32)
        token_err_w = torch.empty(shape.vocab, dtype=torch.float32)
        vector_rel = torch.empty(shape.vocab * shape.layers, dtype=torch.float32)
        total_err = 0.0
        total_err_w = 0.0
        max_abs = 0.0
        offset = 0
        for start, stop in block_ranges(shape.vocab, block_size):
            e = ple[start:stop].to(device=device, dtype=torch.float32)
            w = token_weights[start:stop].to(device=device, dtype=torch.float32)
            recon = reconstruct_candidate_block(
                e=e,
                layer_dct=layer_dct,
                transform=transforms[candidate.residual_transform],
                candidate=candidate,
            )
            err = e - recon
            err2 = err.square()
            err_token = err2.sum(dim=(1, 2))
            token_err[start:stop] = err_token.detach().cpu()
            token_err_w[start:stop] = (err_token * w).detach().cpu()
            layer_err += err2.sum(dim=(0, 2)).double().cpu()
            layer_err_w += (err2 * w[:, None, None]).sum(dim=(0, 2)).double().cpu()
            total_err += float(err2.sum().item())
            total_err_w += float((err2 * w[:, None, None]).sum().item())
            max_abs = max(max_abs, float(err.abs().max().item()))
            e_vec = e.square().sum(dim=2).clamp_min(1e-30)
            rel_vec = err2.sum(dim=2) / e_vec
            n_vec = rel_vec.numel()
            vector_rel[offset : offset + n_vec] = rel_vec.reshape(-1).detach().cpu()
            offset += n_vec
            del e, w, recon, err, err2, err_token, e_vec, rel_vec

        storage = estimate_candidate_storage(shape, candidate)
        row = {
            "candidate": candidate.name,
            "dense_bits": candidate.dense_bits,
            "dct_K": candidate.dct_k,
            "residual_transform": candidate.residual_transform,
            "residual_m": candidate.residual_m,
            "residual_bits": candidate.residual_bits,
            "rel_mse": safe_div(total_err, total_energy),
            "rel_mse_weighted": safe_div(total_err_w, total_energy_w),
            "max_abs_error": max_abs,
            "vector_rel_p99": quantile_or_nan(vector_rel, 0.99),
            "vector_rel_p999": quantile_or_nan(vector_rel, 0.999),
            **storage,
        }
        candidate_rows.append(row)
        for layer in range(shape.layers):
            all_layer_rows.append(
                {
                    "candidate": candidate.name,
                    "layer": layer,
                    "rel_mse": safe_div(float(layer_err[layer].item()), float(layer_energy[layer].item())),
                    "rel_mse_weighted": safe_div(
                        float(layer_err_w[layer].item()), float(layer_energy_w[layer].item())
                    ),
                }
            )
        tail = token_tail_summary(token_err_w)
        for key, value in tail.items():
            all_tail_rows.append({"candidate": candidate.name, "bucket": key, "weighted_error_share": value})
        print(
            "PLE_FREQ candidate="
            f"{candidate.name} rel_mse={row['rel_mse']:.6g} mb_fp16_scale={row['storage_mb_fp16_sparse_scale']:.3f}"
        )
    return candidate_rows, all_layer_rows, all_tail_rows


def reconstruct_candidate_block(
    *,
    e: torch.Tensor,
    layer_dct: torch.Tensor,
    transform: torch.Tensor | None,
    candidate: Candidate,
) -> torch.Tensor:
    base = e.mean(dim=1)
    base_q = quantize_rows_symmetric(base, candidate.dense_bits)
    if candidate.dct_k > 0:
        residual = e - base[:, None, :]
        coeff = dct_layer(residual, layer_dct)
        coeff_keep = coeff[:, : candidate.dct_k, :]
        coeff_keep_q = quantize_rows_symmetric(coeff_keep.reshape(-1, e.shape[-1]), candidate.dense_bits).reshape_as(
            coeff_keep
        )
        coeff_q = torch.zeros_like(coeff)
        coeff_q[:, : candidate.dct_k, :] = coeff_keep_q
        low_q = idct_layer(coeff_q, layer_dct)
        low_float = idct_layer_keep(coeff, layer_dct, candidate.dct_k)
        sparse_source = residual - low_float
    else:
        low_q = torch.zeros_like(e)
        sparse_source = e - base[:, None, :]

    if candidate.residual_m > 0:
        sparse = sparse_topm_reconstruct(
            sparse_source,
            transform=transform,
            m=candidate.residual_m,
            bits=candidate.residual_bits,
        )
    else:
        sparse = torch.zeros_like(e)
    return base_q[:, None, :] + low_q + sparse


def sparse_topm_reconstruct(
    u: torch.Tensor,
    *,
    transform: torch.Tensor | None,
    m: int,
    bits: int,
) -> torch.Tensor:
    rows, layers, dim = u.shape
    flat = u.reshape(-1, dim)
    coeff = apply_transform(flat, transform)
    idx = torch.topk(coeff.abs(), k=min(m, dim), dim=1).indices
    vals = coeff.gather(1, idx)
    vals_q = quantize_rows_symmetric(vals, bits)
    coeff_hat = torch.zeros_like(coeff)
    coeff_hat.scatter_(1, idx, vals_q)
    out = apply_inverse_transform(coeff_hat, transform)
    return out.reshape(rows, layers, dim)


def quantize_rows_symmetric(x: torch.Tensor, bits: int) -> torch.Tensor:
    if bits < 2:
        raise ValueError(f"Expected bits >= 2, got {bits}")
    qmax = float((1 << (bits - 1)) - 1)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    codes = torch.round(x / scale).clamp(-qmax, qmax)
    return codes * scale


def dct_layer(x: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    return torch.einsum("kl,bld->bkd", mat, x)


def idct_layer(coeff: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    return torch.einsum("kl,bkd->bld", mat, coeff)


def idct_layer_keep(coeff: torch.Tensor, mat: torch.Tensor, k: int) -> torch.Tensor:
    kept = torch.zeros_like(coeff)
    kept[:, :k, :] = coeff[:, :k, :]
    return idct_layer(kept, mat)


def apply_transform(x: torch.Tensor, transform: torch.Tensor | None) -> torch.Tensor:
    if transform is None:
        return x
    return x @ transform.T


def apply_inverse_transform(x: torch.Tensor, transform: torch.Tensor | None) -> torch.Tensor:
    if transform is None:
        return x
    return x @ transform


def build_dim_transforms(dim: int, *, device: torch.device) -> dict[str, torch.Tensor | None]:
    return {
        "identity": None,
        "hadamard": hadamard_matrix(dim, device=device),
        "dct_dim": dct_ortho_matrix(dim, device=device),
        "haar": haar_matrix(dim, device=device),
    }


def dct_ortho_matrix(n: int, *, device: torch.device) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(n, device=device, dtype=torch.float32)[None, :]
    mat = torch.cos(math.pi / float(n) * (i + 0.5) * k)
    mat[0, :] *= math.sqrt(1.0 / float(n))
    if n > 1:
        mat[1:, :] *= math.sqrt(2.0 / float(n))
    return mat.contiguous()


def hadamard_matrix(n: int, *, device: torch.device) -> torch.Tensor:
    if n & (n - 1):
        raise ValueError(f"Hadamard size must be power of two, got {n}")
    mat = torch.ones((1, 1), device=device, dtype=torch.float32)
    while mat.shape[0] < n:
        mat = torch.cat([torch.cat([mat, mat], dim=1), torch.cat([mat, -mat], dim=1)], dim=0)
    return mat / math.sqrt(float(n))


def haar_matrix(n: int, *, device: torch.device) -> torch.Tensor:
    if n & (n - 1):
        raise ValueError(f"Haar size must be power of two, got {n}")
    mat = torch.tensor([[1.0]], device=device)
    size = 1
    while size < n:
        eye = torch.eye(size, device=device)
        mat = torch.cat(
            [
                torch.kron(mat, torch.tensor([[1.0, 1.0]], device=device)) / math.sqrt(2.0),
                torch.kron(eye, torch.tensor([[1.0, -1.0]], device=device)) / math.sqrt(2.0),
            ],
            dim=0,
        )
        size *= 2
    return mat.contiguous()


def estimate_candidate_storage(shape: PleShape, candidate: Candidate) -> dict[str, float]:
    b_codes = shape.vocab * shape.dim * candidate.dense_bits / 8.0
    b_scales = shape.vocab * 2.0
    dct_codes = shape.vocab * candidate.dct_k * shape.dim * candidate.dense_bits / 8.0
    dct_scales = shape.vocab * candidate.dct_k * 2.0
    vectors = shape.vocab * shape.layers
    sparse_index = vectors * candidate.residual_m * 8.0 / 8.0
    sparse_values = vectors * candidate.residual_m * candidate.residual_bits / 8.0
    sparse_scale_q8 = vectors if candidate.residual_m > 0 else 0.0
    sparse_scale_fp16 = vectors * 2.0 if candidate.residual_m > 0 else 0.0
    no_scale = b_codes + b_scales + dct_codes + dct_scales + sparse_index + sparse_values
    q8_scale = no_scale + sparse_scale_q8
    fp16_scale = no_scale + sparse_scale_fp16
    return {
        "storage_mb_no_sparse_scale": bytes_to_mb(no_scale),
        "storage_mb_q8_sparse_scale": bytes_to_mb(q8_scale),
        "storage_mb_fp16_sparse_scale": bytes_to_mb(fp16_scale),
        "effective_bpp_fp16_sparse_scale": safe_div(8.0 * fp16_scale, shape.vocab * shape.layers * shape.dim),
        "storage_mb_b_codes": bytes_to_mb(b_codes),
        "storage_mb_b_scales": bytes_to_mb(b_scales),
        "storage_mb_dct_codes": bytes_to_mb(dct_codes),
        "storage_mb_dct_scales": bytes_to_mb(dct_scales),
        "storage_mb_sparse_indices": bytes_to_mb(sparse_index),
        "storage_mb_sparse_values": bytes_to_mb(sparse_values),
        "storage_mb_sparse_scales_fp16": bytes_to_mb(sparse_scale_fp16),
    }


def quantile_or_nan(x: torch.Tensor, q: float) -> float:
    if x.numel() == 0:
        return float("nan")
    return float(torch.quantile(x.float().reshape(-1), q).item())


def write_summary(path: Path, metrics: dict[str, Any]) -> None:
    def fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "# PLE Frequency Codec v0",
        "",
        f"- Shape: `{metrics['shape']['vocab']} x {metrics['shape']['layers']} x {metrics['shape']['dim']}`",
        "",
        "## Layer DCT Spectrum",
        "",
        "| K | delta explained | delta explained weighted |",
        "|---:|---:|---:|",
    ]
    for row in metrics["dct_spectrum"]:
        lines.append(
            f"| {row['K']} | {fmt(row['delta_energy_explained'])} | {fmt(row['delta_energy_explained_weighted'])} |"
        )

    lines += [
        "",
        "## Float B + DCT-K",
        "",
        "| K | rel MSE | rel MSE weighted | storage MB codes only |",
        "|---:|---:|---:|---:|",
    ]
    for row in metrics["float_dct"]:
        lines.append(
            f"| {row['K']} | {fmt(row['rel_mse'])} | {fmt(row['rel_mse_weighted'])} | {fmt(row['storage_mb_bq4_dctq4_codes_only'])} |"
        )

    if metrics.get("quantized_candidates"):
        lines += [
            "",
            "## Quantized Candidates",
            "",
            "| candidate | rel MSE | rel MSE weighted | MB fp16 sparse scale | p99 vec rel | p999 vec rel |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in metrics["quantized_candidates"]:
            lines.append(
                f"| {row['candidate']} | {fmt(row['rel_mse'])} | {fmt(row['rel_mse_weighted'])} | "
                f"{fmt(row['storage_mb_fp16_sparse_scale'])} | {fmt(row['vector_rel_p99'])} | {fmt(row['vector_rel_p999'])} |"
            )

    lines += [
        "",
        "## Files",
        "",
        "- `metrics.json`",
        "- `layer_dct_spectrum.csv`",
        "- `float_dct_recon.csv`",
        "- `residual_topk_energy.csv`",
        "- `quantized_candidates.csv`",
        "- `quantized_candidate_layers.csv`",
        "- `quantized_candidate_token_tail.csv`",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
