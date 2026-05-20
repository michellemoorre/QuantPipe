from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn


@torch.no_grad()
def quantize_uint4_affine_groupwise(
    values: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Affine uint4 quantization along the last dimension."""
    if values.shape[-1] % group_size != 0:
        raise ValueError(f"last dim {values.shape[-1]} must be divisible by group_size={group_size}")
    orig_shape = values.shape
    width = orig_shape[-1]
    num_groups = width // group_size

    grouped = values.reshape(*orig_shape[:-1], num_groups, group_size)
    g_min = grouped.amin(dim=-1, keepdim=True)
    g_max = grouped.amax(dim=-1, keepdim=True)
    scales = ((g_max - g_min) / 15.0).clamp(min=1e-8)
    offsets = g_min
    q = ((grouped - offsets) / scales).round().clamp(0, 15).to(torch.uint8)
    q = q.reshape(*orig_shape)

    high = q[..., 0::2]
    low = q[..., 1::2]
    packed = ((high << 4) | low).contiguous()
    return packed, scales.squeeze(-1).contiguous(), offsets.squeeze(-1).contiguous()


def unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    return torch.stack([high, low], dim=-1).reshape(*packed.shape[:-1], -1)


@torch.no_grad()
def _assign_labels_gpu(x: torch.Tensor, centers: torch.Tensor, chunk: int) -> torch.Tensor:
    labels = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    center_norms = (centers * centers).sum(dim=1)
    for start in range(0, x.shape[0], chunk):
        stop = min(start + chunk, x.shape[0])
        xb = x[start:stop]
        distances = center_norms.unsqueeze(0) - 2.0 * (xb @ centers.T)
        labels[start:stop] = distances.argmin(dim=1)
    return labels


@torch.no_grad()
def gpu_kmeans(
    x: torch.Tensor,
    num_codes: int,
    n_iter: int,
    chunk: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain Lloyd k-means on rows of x. Returns centers and labels."""
    if x.shape[0] < num_codes:
        raise ValueError(f"Need at least {num_codes} rows for k-means, got {x.shape[0]}")
    generator = torch.Generator(device=x.device).manual_seed(seed)
    init_idx = torch.randperm(x.shape[0], generator=generator, device=x.device)[:num_codes]
    centers = x[init_idx].clone()
    prev_labels = None

    for iteration in range(n_iter):
        labels = _assign_labels_gpu(x, centers, chunk)
        new_centers = torch.zeros_like(centers)
        counts = torch.zeros(num_codes, dtype=x.dtype, device=x.device)
        new_centers.index_add_(0, labels, x)
        counts.index_add_(0, labels, torch.ones(x.shape[0], dtype=x.dtype, device=x.device))

        nonempty = counts > 0
        new_centers[nonempty] = new_centers[nonempty] / counts[nonempty].unsqueeze(1)
        n_empty = int((~nonempty).sum().item())
        if n_empty:
            repl = torch.randperm(x.shape[0], generator=generator, device=x.device)[:n_empty]
            new_centers[~nonempty] = x[repl]

        if prev_labels is not None:
            changed = (labels != prev_labels).float().mean().item()
        else:
            changed = 1.0
        shift = (new_centers - centers).pow(2).sum().sqrt().item()
        print(f"  iter {iteration + 1:02d}/{n_iter}: shift={shift:.4f} changed={changed:.4f}")
        centers = new_centers
        prev_labels = labels
        if iteration > 0 and changed < 1e-4:
            break

    return centers, _assign_labels_gpu(x, centers, chunk)


@torch.no_grad()
def batched_omp(
    x: torch.Tensor,
    dictionary: torch.Tensor,
    num_sparse: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthogonal Matching Pursuit for row vectors."""
    num_rows = x.shape[0]
    all_idx = torch.empty(num_rows, num_sparse, dtype=torch.long, device=x.device)
    all_coefs = torch.empty(num_rows, num_sparse, dtype=x.dtype, device=x.device)

    for start in range(0, num_rows, batch_size):
        stop = min(start + batch_size, num_rows)
        xb = x[start:stop]
        batch = xb.shape[0]
        residual = xb.clone()
        supports = torch.empty(batch, num_sparse, dtype=torch.long, device=x.device)
        coefs_b = torch.zeros(batch, num_sparse, dtype=x.dtype, device=x.device)

        for step in range(num_sparse):
            corr_abs = (residual @ dictionary.T).abs()
            if step:
                corr_abs.scatter_(1, supports[:, :step], 0.0)
            best = corr_abs.argmax(dim=1)
            supports[:, step] = best

            atoms = dictionary[supports[:, : step + 1]]
            gram = atoms @ atoms.transpose(-1, -2)
            rhs = (atoms @ xb.unsqueeze(-1)).squeeze(-1)
            ridge = 1e-6 * torch.eye(step + 1, dtype=gram.dtype, device=gram.device).unsqueeze(0)
            coefs = torch.linalg.solve(gram + ridge, rhs.unsqueeze(-1)).squeeze(-1)
            residual = xb - torch.bmm(coefs.unsqueeze(1), atoms).squeeze(1)
            coefs_b[:, : step + 1] = coefs

        all_idx[start:stop] = supports
        all_coefs[start:stop] = coefs_b

    return all_idx, all_coefs


class SparseCodedPLEEmbedding(nn.Module):
    """Drop-in replacement for Gemma4 embed_tokens_per_layer."""

    def __init__(
        self,
        *,
        indices: torch.Tensor,
        num_layers: int,
        num_groups: int,
        ple_dim: int,
        subdim: int,
        num_atoms: int,
        num_sparse: int,
        vocab_size: int,
        embed_scale: float,
        compute_dtype: torch.dtype,
        dict_fp: Optional[torch.Tensor] = None,
        coef_fp: Optional[torch.Tensor] = None,
        dict_q4: Optional[torch.Tensor] = None,
        dict_scales: Optional[torch.Tensor] = None,
        dict_offsets: Optional[torch.Tensor] = None,
        dict_group_size: Optional[int] = None,
        coef_q4: Optional[torch.Tensor] = None,
        coef_scales: Optional[torch.Tensor] = None,
        coef_offsets: Optional[torch.Tensor] = None,
        coef_group_size: Optional[int] = None,
        row_mu: Optional[torch.Tensor] = None,
        row_sigma: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if ple_dim != subdim * num_groups:
            raise ValueError("ple_dim must equal subdim * num_groups")
        if tuple(indices.shape) != (num_layers, num_groups, vocab_size, num_sparse):
            raise ValueError(f"bad indices shape: {tuple(indices.shape)}")

        self.num_layers = num_layers
        self.num_groups = num_groups
        self.ple_dim = ple_dim
        self.subdim = subdim
        self.num_atoms = num_atoms
        self.num_sparse = num_sparse
        self.vocab_size = vocab_size
        self.embed_scale = float(embed_scale)
        self.compute_dtype = compute_dtype

        idx_dtype = torch.int16 if num_atoms <= 32768 else torch.int32
        self.register_buffer("indices", indices.to(idx_dtype).contiguous(), persistent=True)

        if dict_q4 is not None:
            if dict_scales is None or dict_offsets is None or dict_group_size is None:
                raise ValueError("dict_q4 requires dict_scales, dict_offsets, and dict_group_size")
            self.dict_quantized = True
            self.dict_group_size = int(dict_group_size)
            self.register_buffer("dict_q4", dict_q4.contiguous(), persistent=True)
            self.dict_scales = nn.Parameter(dict_scales.to(compute_dtype).contiguous(), requires_grad=False)
            self.dict_offsets = nn.Parameter(dict_offsets.to(compute_dtype).contiguous(), requires_grad=False)
            self.dict_fp = None
        else:
            if dict_fp is None:
                raise ValueError("dict_fp is required when dict_q4 is absent")
            self.dict_quantized = False
            self.dict_group_size = None
            self.dict_fp = nn.Parameter(dict_fp.to(compute_dtype).contiguous(), requires_grad=False)

        if coef_q4 is not None:
            if coef_scales is None or coef_offsets is None or coef_group_size is None:
                raise ValueError("coef_q4 requires coef_scales, coef_offsets, and coef_group_size")
            self.coef_quantized = True
            self.coef_group_size = int(coef_group_size)
            self.register_buffer("coef_q4", coef_q4.contiguous(), persistent=True)
            self.coef_scales = nn.Parameter(coef_scales.to(compute_dtype).contiguous(), requires_grad=False)
            self.coef_offsets = nn.Parameter(coef_offsets.to(compute_dtype).contiguous(), requires_grad=False)
            self.coef_fp = None
        else:
            if coef_fp is None:
                raise ValueError("coef_fp is required when coef_q4 is absent")
            self.coef_quantized = False
            self.coef_group_size = None
            self.coef_fp = nn.Parameter(coef_fp.to(compute_dtype).contiguous(), requires_grad=False)

        if row_mu is not None:
            if row_sigma is None:
                raise ValueError("row_mu requires row_sigma")
            self.use_prenorm = True
            self.register_buffer("row_mu", row_mu.to(compute_dtype).contiguous(), persistent=True)
            self.register_buffer("row_sigma", row_sigma.to(compute_dtype).contiguous(), persistent=True)
        else:
            if row_sigma is not None:
                raise ValueError("row_sigma cannot be provided without row_mu")
            self.use_prenorm = False

        self.register_buffer("forward_calls", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("forward_tokens", torch.zeros((), dtype=torch.long), persistent=False)

    @classmethod
    def from_fp(
        cls,
        *,
        indices: torch.Tensor,
        dict_fp: torch.Tensor,
        coef_fp: torch.Tensor,
        ple_dim: int,
        embed_scale: float,
        compute_dtype: torch.dtype,
        row_mu: Optional[torch.Tensor] = None,
        row_sigma: Optional[torch.Tensor] = None,
    ) -> "SparseCodedPLEEmbedding":
        num_layers, num_groups, num_atoms, subdim = dict_fp.shape
        vocab_size = coef_fp.shape[2]
        num_sparse = coef_fp.shape[3]
        return cls(
            indices=indices,
            num_layers=num_layers,
            num_groups=num_groups,
            ple_dim=ple_dim,
            subdim=subdim,
            num_atoms=num_atoms,
            num_sparse=num_sparse,
            vocab_size=vocab_size,
            embed_scale=embed_scale,
            compute_dtype=compute_dtype,
            dict_fp=dict_fp,
            coef_fp=coef_fp,
            row_mu=row_mu,
            row_sigma=row_sigma,
        )

    def to_int4(self, *, dict_group_size: int, coef_group_size: int) -> "SparseCodedPLEEmbedding":
        if self.dict_quantized or self.coef_quantized:
            raise RuntimeError("to_int4 expects fp dictionary and coefficients")
        if self.subdim % dict_group_size != 0:
            raise ValueError("subdim must be divisible by dict_group_size")
        if self.num_sparse % coef_group_size != 0:
            raise ValueError("num_sparse must be divisible by coef_group_size")
        device = self.dict_fp.device
        dict_q4, dict_scales, dict_offsets = quantize_uint4_affine_groupwise(
            self.dict_fp.detach().float(), group_size=dict_group_size
        )
        coef_q4, coef_scales, coef_offsets = quantize_uint4_affine_groupwise(
            self.coef_fp.detach().float(), group_size=coef_group_size
        )
        converted = SparseCodedPLEEmbedding(
            indices=self.indices.detach().clone(),
            num_layers=self.num_layers,
            num_groups=self.num_groups,
            ple_dim=self.ple_dim,
            subdim=self.subdim,
            num_atoms=self.num_atoms,
            num_sparse=self.num_sparse,
            vocab_size=self.vocab_size,
            embed_scale=self.embed_scale,
            compute_dtype=self.compute_dtype,
            dict_q4=dict_q4,
            dict_scales=dict_scales,
            dict_offsets=dict_offsets,
            dict_group_size=dict_group_size,
            coef_q4=coef_q4,
            coef_scales=coef_scales,
            coef_offsets=coef_offsets,
            coef_group_size=coef_group_size,
            row_mu=self.row_mu.detach().clone() if self.use_prenorm else None,
            row_sigma=self.row_sigma.detach().clone() if self.use_prenorm else None,
        )
        return converted.to(device)

    def _gather_atoms(self, layer_idx: int, group_idx: int, flat_atom_idx: torch.LongTensor) -> torch.Tensor:
        if not self.dict_quantized:
            return self.dict_fp[layer_idx, group_idx].index_select(0, flat_atom_idx).to(self.compute_dtype)
        packed = self.dict_q4[layer_idx, group_idx].index_select(0, flat_atom_idx)
        scales = self.dict_scales[layer_idx, group_idx].index_select(0, flat_atom_idx)
        offsets = self.dict_offsets[layer_idx, group_idx].index_select(0, flat_atom_idx)
        unpacked = unpack_uint4(packed).to(self.compute_dtype)
        rows, width = unpacked.shape
        grouped = unpacked.view(rows, width // self.dict_group_size, self.dict_group_size)
        deq = grouped * scales.unsqueeze(-1) + offsets.unsqueeze(-1)
        return deq.view(rows, width)

    def _gather_coefs(self, layer_idx: int, group_idx: int, flat_token_idx: torch.LongTensor) -> torch.Tensor:
        if not self.coef_quantized:
            return self.coef_fp[layer_idx, group_idx].index_select(0, flat_token_idx).to(self.compute_dtype)
        packed = self.coef_q4[layer_idx, group_idx].index_select(0, flat_token_idx)
        scales = self.coef_scales[layer_idx, group_idx].index_select(0, flat_token_idx)
        offsets = self.coef_offsets[layer_idx, group_idx].index_select(0, flat_token_idx)
        unpacked = unpack_uint4(packed).to(self.compute_dtype)
        rows, width = unpacked.shape
        grouped = unpacked.view(rows, width // self.coef_group_size, self.coef_group_size)
        deq = grouped * scales.unsqueeze(-1) + offsets.unsqueeze(-1)
        return deq.view(rows, width)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        batch, seq = input_ids.shape
        flat_ids = input_ids.reshape(-1)
        num_tokens = flat_ids.shape[0]
        self.forward_calls += 1
        self.forward_tokens += batch * seq

        layer_outs = []
        for layer_idx in range(self.num_layers):
            group_outs = []
            for group_idx in range(self.num_groups):
                idx = self.indices[layer_idx, group_idx].index_select(0, flat_ids).to(torch.long)
                coefs = self._gather_coefs(layer_idx, group_idx, flat_ids)
                atoms = self._gather_atoms(layer_idx, group_idx, idx.reshape(-1))
                atoms = atoms.view(num_tokens, self.num_sparse, self.subdim)
                sub = (coefs.unsqueeze(-1) * atoms).sum(dim=1)
                if self.use_prenorm:
                    mu = self.row_mu[layer_idx, group_idx].index_select(0, flat_ids).to(self.compute_dtype)
                    sigma = self.row_sigma[layer_idx, group_idx].index_select(0, flat_ids).to(self.compute_dtype)
                    sub = sub * sigma.unsqueeze(-1) + mu.unsqueeze(-1)
                group_outs.append(sub)
            layer_outs.append(torch.cat(group_outs, dim=-1).view(batch, seq, self.ple_dim))

        out = torch.stack(layer_outs, dim=2)
        return (out * self.embed_scale).reshape(batch, seq, self.num_layers * self.ple_dim)

    def storage_bytes(self) -> dict[str, int]:
        out: dict[str, int] = {"indices": self.indices.numel() * self.indices.element_size()}
        if self.dict_quantized:
            out["dict_q4"] = self.dict_q4.numel() * self.dict_q4.element_size()
            out["dict_scales"] = self.dict_scales.numel() * self.dict_scales.element_size()
            out["dict_offsets"] = self.dict_offsets.numel() * self.dict_offsets.element_size()
        else:
            out["dict_fp"] = self.dict_fp.numel() * self.dict_fp.element_size()
        if self.coef_quantized:
            out["coef_q4"] = self.coef_q4.numel() * self.coef_q4.element_size()
            out["coef_scales"] = self.coef_scales.numel() * self.coef_scales.element_size()
            out["coef_offsets"] = self.coef_offsets.numel() * self.coef_offsets.element_size()
        else:
            out["coef_fp"] = self.coef_fp.numel() * self.coef_fp.element_size()
        if self.use_prenorm:
            out["row_mu"] = self.row_mu.numel() * self.row_mu.element_size()
            out["row_sigma"] = self.row_sigma.numel() * self.row_sigma.element_size()
        out["total"] = sum(out.values())
        return out


@torch.no_grad()
def build_sparse_coded_ple_from_weight(
    weight_2d: torch.Tensor,
    *,
    num_layers: int,
    ple_dim: int,
    num_groups: int,
    num_atoms: int,
    num_sparse: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    omp_batch: int,
    device: torch.device,
    output_dtype: torch.dtype,
    seed: int,
    prenorm: bool,
    verbose: bool = True,
) -> SparseCodedPLEEmbedding:
    """Fit sparse-code dictionaries/coefs for a Gemma4 PLE weight matrix."""
    weight_cpu = weight_2d.detach().to("cpu")
    vocab_size, packed_dim = weight_cpu.shape
    if packed_dim != num_layers * ple_dim:
        raise ValueError(f"packed_dim={packed_dim} does not match num_layers * ple_dim={num_layers * ple_dim}")
    if ple_dim % num_groups != 0:
        raise ValueError(f"ple_dim={ple_dim} must be divisible by num_groups={num_groups}")
    if num_sparse <= 0:
        raise ValueError("num_sparse must be positive")
    subdim = ple_dim // num_groups

    dict_full = torch.empty(num_layers, num_groups, num_atoms, subdim, dtype=output_dtype)
    coef_full = torch.empty(num_layers, num_groups, vocab_size, num_sparse, dtype=output_dtype)
    idx_full = torch.empty(num_layers, num_groups, vocab_size, num_sparse, dtype=torch.int64)
    if prenorm:
        mu_full = torch.empty(num_layers, num_groups, vocab_size, dtype=output_dtype)
        sigma_full = torch.empty(num_layers, num_groups, vocab_size, dtype=output_dtype)
    else:
        mu_full = sigma_full = None

    for layer_idx in range(num_layers):
        if verbose:
            print(f"PLE sparse layer {layer_idx + 1}/{num_layers}")
        layer_w = weight_cpu[:, layer_idx * ple_dim : (layer_idx + 1) * ple_dim]
        for group_idx in range(num_groups):
            x = layer_w[:, group_idx * subdim : (group_idx + 1) * subdim].to(device=device, dtype=torch.float32)
            if prenorm:
                mu = x.mean(dim=1, keepdim=True)
                sigma = x.std(dim=1, keepdim=True).clamp_min(1e-6)
                x_fit = (x - mu) / sigma
                mu_full[layer_idx, group_idx] = mu.squeeze(-1).to(output_dtype).cpu()
                sigma_full[layer_idx, group_idx] = sigma.squeeze(-1).to(output_dtype).cpu()
            else:
                x_fit = x

            if verbose:
                print(f"  group {group_idx + 1}/{num_groups}: kmeans K={num_atoms} subdim={subdim}")
            centers, _ = gpu_kmeans(
                x_fit,
                num_codes=num_atoms,
                n_iter=kmeans_iters,
                chunk=kmeans_chunk,
                seed=seed + 1000 * layer_idx + group_idx,
            )
            dictionary = centers / centers.norm(dim=1, keepdim=True).clamp_min(1e-6)

            if verbose:
                print(f"  group {group_idx + 1}/{num_groups}: omp s={num_sparse}")
            idx, coefs = batched_omp(x_fit, dictionary, num_sparse=num_sparse, batch_size=omp_batch)
            dict_full[layer_idx, group_idx] = dictionary.to(output_dtype).cpu()
            coef_full[layer_idx, group_idx] = coefs.to(output_dtype).cpu()
            idx_full[layer_idx, group_idx] = idx.cpu()

            del x, x_fit, centers, dictionary, idx, coefs
            if prenorm:
                del mu, sigma
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return SparseCodedPLEEmbedding.from_fp(
        indices=idx_full,
        dict_fp=dict_full,
        coef_fp=coef_full,
        ple_dim=ple_dim,
        embed_scale=math.sqrt(ple_dim),
        compute_dtype=output_dtype,
        row_mu=mu_full,
        row_sigma=sigma_full,
    )


@torch.no_grad()
def reconstruction_error_report(
    *,
    original_weight_2d: torch.Tensor,
    compressed: SparseCodedPLEEmbedding,
    num_layers: int,
    ple_dim: int,
    num_sample_tokens: int,
    seed: int,
) -> dict[str, Any]:
    vocab_size = original_weight_2d.shape[0]
    sample = min(num_sample_tokens, vocab_size)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    token_ids = torch.randperm(vocab_size, generator=gen)[:sample].sort().values
    device = next(compressed.parameters()).device
    input_ids = token_ids.to(device).view(1, -1)
    recon = compressed(input_ids).view(sample, num_layers, ple_dim).cpu().float()
    recon = recon.reshape(sample, num_layers * ple_dim) / float(compressed.embed_scale)
    orig = original_weight_2d.index_select(0, token_ids).float()
    err = recon - orig
    mse = float(err.square().mean().item())
    mae = float(err.abs().mean().item())
    cos = torch.nn.functional.cosine_similarity(recon, orig, dim=1).mean().item()
    rel_mse = float(err.square().sum().item() / max(float(orig.square().sum().item()), 1e-30))
    return {
        "sample_tokens": int(sample),
        "mse": mse,
        "mae": mae,
        "cosine": float(cos),
        "rel_mse": rel_mse,
    }


def save_sparse_ple_payload(path: Path, compressed: SparseCodedPLEEmbedding) -> None:
    payload: dict[str, Any] = {
        "indices": compressed.indices.detach().cpu(),
        "embed_scale": compressed.embed_scale,
        "num_layers": compressed.num_layers,
        "num_groups": compressed.num_groups,
        "ple_dim": compressed.ple_dim,
        "subdim": compressed.subdim,
        "num_atoms": compressed.num_atoms,
        "num_sparse": compressed.num_sparse,
        "vocab_size": compressed.vocab_size,
        "dict_quantized": compressed.dict_quantized,
        "coef_quantized": compressed.coef_quantized,
        "use_prenorm": compressed.use_prenorm,
    }
    if compressed.use_prenorm:
        payload["row_mu"] = compressed.row_mu.detach().cpu()
        payload["row_sigma"] = compressed.row_sigma.detach().cpu()
    if compressed.dict_quantized:
        payload["dict_q4"] = compressed.dict_q4.detach().cpu()
        payload["dict_scales"] = compressed.dict_scales.detach().cpu()
        payload["dict_offsets"] = compressed.dict_offsets.detach().cpu()
        payload["dict_group_size"] = compressed.dict_group_size
    else:
        payload["dict_fp"] = compressed.dict_fp.detach().cpu()
    if compressed.coef_quantized:
        payload["coef_q4"] = compressed.coef_q4.detach().cpu()
        payload["coef_scales"] = compressed.coef_scales.detach().cpu()
        payload["coef_offsets"] = compressed.coef_offsets.detach().cpu()
        payload["coef_group_size"] = compressed.coef_group_size
    else:
        payload["coef_fp"] = compressed.coef_fp.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
