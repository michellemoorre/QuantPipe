#!/usr/bin/env python3

"""
Sparse-coding PLE compression for Gemma 4.

Per layer slice [V, D] is split into `num_groups` independent sub-slices of size
`subdim = D / num_groups`. For each group g:
    1. Init a dictionary D_g[K, subdim] via GPU k-means centroids.
    2. For every token, run OMP (orthogonal matching pursuit) to select `s` atom
       indices and compute their least-squares coefficients.
    3. Store dict / indices / coefs.

Forward per layer:
    For each group g:
        atoms = dict[g][indices[g, token]]   # [s, subdim]
        sub   = sum_i coefs[g, token, i] * atoms[i]
    concat across groups -> [D] -> * sqrt(D)

Storage per layer (with int4 quant on dict and coefs):
    dict_q4         : [G, K, subdim/2]      uint8
    dict_scales/offsets : [G, K, subdim/g_d]  bf16
    indices         : [G, V, s]             int16/int32
    coef_q4         : [G, V, s/2]           uint8
    coef_scales/offsets : [G, V, s/g_c]       bf16

num_groups=1 is the "single big dictionary" variant (default).

Reuses helpers from code_book_ple.py.
"""

import argparse
import gc
import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM, AutoProcessor

from code_book_ple import (
    DEFAULT_PROMPTS,
    _load_prompts,
    find_module_with_attr,
    generate_for_prompts,
    gpu_kmeans,
    quantize_uint4_affine_groupwise,
    quick_perplexity_eval,
    reconstruction_error_report,
    unpack_uint4,
)

assert DEFAULT_PROMPTS is not None  # silence unused-import lint


# --------------------------------------------------------------------------- #
# OMP sparse coding on GPU                                                    #
# --------------------------------------------------------------------------- #


@torch.no_grad()
def batched_omp(
    X: torch.Tensor,
    D: torch.Tensor,
    s: int,
    batch: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Orthogonal Matching Pursuit on rows of X using dictionary D.

    X: [N, subdim] float on device
    D: [K, subdim] float on device, dictionary atoms (rows)
    s: number of sparse coefs per row

    Returns:
        indices: [N, s] int64
        coefs:   [N, s] float (same dtype as X)
    """
    N, subdim = X.shape
    K = D.shape[0]

    all_idx = torch.empty(N, s, dtype=torch.long, device=X.device)
    all_coefs = torch.empty(N, s, dtype=X.dtype, device=X.device)

    for start in range(0, N, batch):
        end = min(start + batch, N)
        Xb = X[start:end]               # [B, subdim]
        B = Xb.shape[0]

        residual = Xb.clone()
        supports = torch.empty(B, s, dtype=torch.long, device=X.device)
        coefs_b = torch.zeros(B, s, dtype=X.dtype, device=X.device)

        for step in range(s):
            corr = residual @ D.T                       # [B, K]
            corr_abs = corr.abs()
            if step > 0:
                # mask already-picked atoms
                corr_abs.scatter_(1, supports[:, :step], 0.0)
            best = corr_abs.argmax(dim=1)               # [B]
            supports[:, step] = best

            # Gather selected atoms so far: [B, step+1, subdim]
            A = D[supports[:, : step + 1]]
            # Solve least squares: (A A^T) c = A x
            AAT = A @ A.transpose(-1, -2)               # [B, step+1, step+1]
            Ax = (A @ Xb.unsqueeze(-1)).squeeze(-1)     # [B, step+1]
            # Tiny ridge for numerical safety on near-singular AAT.
            AAT = AAT + 1e-6 * torch.eye(
                step + 1, dtype=AAT.dtype, device=AAT.device
            ).unsqueeze(0)
            coefs_sel = torch.linalg.solve(AAT, Ax.unsqueeze(-1)).squeeze(-1)  # [B, step+1]

            # Update residual = X - sum_i c_i * a_i
            recon = torch.bmm(coefs_sel.unsqueeze(1), A).squeeze(1)  # [B, subdim]
            residual = Xb - recon

            # Stash final-step coefs into the wider buffer.
            coefs_b[:, : step + 1] = coefs_sel

        all_idx[start:end] = supports
        all_coefs[start:end] = coefs_b

    return all_idx, all_coefs


# --------------------------------------------------------------------------- #
# Compressed embedding                                                        #
# --------------------------------------------------------------------------- #


class SparseCodedPLEEmbedding(nn.Module):
    """
    Drop-in replacement for Gemma 4 embed_tokens_per_layer using sparse coding
    with per-group dictionaries.

    Forward per layer l:
        For each group g in [0, G):
            atoms = dictionary[l, g][indices[l, g, token]]  # [s, subdim]
            sub_n = sum_i coefs[l, g, token, i] * atoms[i]  # [subdim]
            if prenorm:
                sub = sub_n * row_sigma[l, g, token] + row_mu[l, g, token]
            else:
                sub = sub_n
        x_token = concat(sub_g for g in 0..G) * sqrt(D)

    Math notes:
        - The dictionary stored here is expected to be UNIT-NORM along subdim
          (rows L2-normalized). This makes OMP atom selection unbiased.
        - When prenorm is enabled, row_mu/row_sigma are computed PER (layer,
          group, token) over only that group's `subdim` slice (NOT the full D).
          This decouples groups with different statistics.
    """

    def __init__(
        self,
        indices: torch.Tensor,           # [L, G, V, s] long/int
        num_layers: int,
        num_groups: int,
        ple_dim: int,
        subdim: int,
        num_atoms: int,                  # K
        num_sparse: int,                 # s
        vocab_size: int,
        embed_scale: float,
        compute_dtype: torch.dtype,
        # fp paths
        dict_fp: Optional[torch.Tensor] = None,        # [L, G, K, subdim]
        coef_fp: Optional[torch.Tensor] = None,        # [L, G, V, s]
        # int4 paths
        dict_q4: Optional[torch.Tensor] = None,        # [L, G, K, subdim/2]
        dict_scales: Optional[torch.Tensor] = None,
        dict_offsets: Optional[torch.Tensor] = None,
        dict_group_size: Optional[int] = None,
        coef_q4: Optional[torch.Tensor] = None,        # [L, G, V, s/2]
        coef_scales: Optional[torch.Tensor] = None,
        coef_offsets: Optional[torch.Tensor] = None,
        coef_group_size: Optional[int] = None,
        # per-group per-row affine prenorm (μ, σ over subdim slice only)
        row_mu: Optional[torch.Tensor] = None,         # [L, G, V] bf16
        row_sigma: Optional[torch.Tensor] = None,      # [L, G, V] bf16
    ):
        super().__init__()
        assert ple_dim == subdim * num_groups
        assert indices.shape == (num_layers, num_groups, vocab_size, num_sparse)

        self.num_layers = num_layers
        self.num_groups = num_groups
        self.ple_dim = ple_dim
        self.subdim = subdim
        self.num_atoms = num_atoms
        self.num_sparse = num_sparse
        self.vocab_size = vocab_size
        self.embed_scale = embed_scale
        self.compute_dtype = compute_dtype

        # Indices: pick the smallest integer dtype that fits K.
        if num_atoms <= 32768:
            idx_dtype = torch.int16
        elif num_atoms <= 2**31:
            idx_dtype = torch.int32
        else:
            idx_dtype = torch.int64
        self.register_buffer(
            "indices", indices.to(idx_dtype).contiguous(), persistent=True
        )

        # Dictionary storage.
        if dict_q4 is not None:
            assert dict_scales is not None and dict_offsets is not None
            assert dict_group_size is not None
            num_dgroups = subdim // dict_group_size
            assert dict_q4.shape == (num_layers, num_groups, num_atoms, subdim // 2)
            assert dict_scales.shape == (num_layers, num_groups, num_atoms, num_dgroups)
            assert dict_offsets.shape == (num_layers, num_groups, num_atoms, num_dgroups)
            self.dict_quantized = True
            self.dict_group_size = dict_group_size
            self.register_buffer("dict_q4", dict_q4.contiguous(), persistent=True)
            self.dict_scales = nn.Parameter(dict_scales.to(compute_dtype).contiguous())
            self.dict_offsets = nn.Parameter(dict_offsets.to(compute_dtype).contiguous())
            self.dict_fp = None
        else:
            assert dict_fp is not None
            assert dict_fp.shape == (num_layers, num_groups, num_atoms, subdim)
            self.dict_quantized = False
            self.dict_group_size = None
            self.dict_fp = nn.Parameter(dict_fp.to(compute_dtype).contiguous())

        # Coefficient storage.
        if coef_q4 is not None:
            assert coef_scales is not None and coef_offsets is not None
            assert coef_group_size is not None
            num_cgroups = num_sparse // coef_group_size
            assert coef_q4.shape == (num_layers, num_groups, vocab_size, num_sparse // 2)
            assert coef_scales.shape == (num_layers, num_groups, vocab_size, num_cgroups)
            assert coef_offsets.shape == (num_layers, num_groups, vocab_size, num_cgroups)
            self.coef_quantized = True
            self.coef_group_size = coef_group_size
            self.register_buffer("coef_q4", coef_q4.contiguous(), persistent=True)
            self.coef_scales = nn.Parameter(coef_scales.to(compute_dtype).contiguous())
            self.coef_offsets = nn.Parameter(coef_offsets.to(compute_dtype).contiguous())
            self.coef_fp = None
        else:
            assert coef_fp is not None
            assert coef_fp.shape == (num_layers, num_groups, vocab_size, num_sparse)
            self.coef_quantized = False
            self.coef_group_size = None
            self.coef_fp = nn.Parameter(coef_fp.to(compute_dtype).contiguous())

        # Per-group per-row affine prenorm
        if row_mu is not None:
            assert row_sigma is not None
            assert row_mu.shape == (num_layers, num_groups, vocab_size)
            assert row_sigma.shape == (num_layers, num_groups, vocab_size)
            self.use_prenorm = True
            self.register_buffer(
                "row_mu", row_mu.to(compute_dtype).contiguous(), persistent=True
            )
            self.register_buffer(
                "row_sigma", row_sigma.to(compute_dtype).contiguous(), persistent=True
            )
        else:
            assert row_sigma is None
            self.use_prenorm = False

        self.register_buffer(
            "forward_calls", torch.zeros((), dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "forward_tokens", torch.zeros((), dtype=torch.long), persistent=False
        )

    # ----- factories -----

    @classmethod
    def from_fp(
        cls,
        indices: torch.Tensor,
        dict_fp: torch.Tensor,
        coef_fp: torch.Tensor,
        ple_dim: int,
        embed_scale: float,
        compute_dtype: torch.dtype,
        row_mu: Optional[torch.Tensor] = None,
        row_sigma: Optional[torch.Tensor] = None,
    ) -> "SparseCodedPLEEmbedding":
        L, G, K, subdim = dict_fp.shape
        V = coef_fp.shape[2]
        s = coef_fp.shape[3]
        return cls(
            indices=indices,
            num_layers=L,
            num_groups=G,
            ple_dim=ple_dim,
            subdim=subdim,
            num_atoms=K,
            num_sparse=s,
            vocab_size=V,
            embed_scale=embed_scale,
            compute_dtype=compute_dtype,
            dict_fp=dict_fp,
            coef_fp=coef_fp,
            row_mu=row_mu,
            row_sigma=row_sigma,
        )

    def to_int4(
        self,
        dict_group_size: int,
        coef_group_size: int,
    ) -> "SparseCodedPLEEmbedding":
        assert not (self.dict_quantized or self.coef_quantized)
        assert self.subdim % dict_group_size == 0
        assert self.num_sparse % coef_group_size == 0
        device = self.dict_fp.device

        d_q4, d_scales, d_offsets = quantize_uint4_affine_groupwise(
            self.dict_fp.detach().float(), group_size=dict_group_size
        )
        c_q4, c_scales, c_offsets = quantize_uint4_affine_groupwise(
            self.coef_fp.detach().float(), group_size=coef_group_size
        )

        new = SparseCodedPLEEmbedding(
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
            dict_q4=d_q4,
            dict_scales=d_scales,
            dict_offsets=d_offsets,
            dict_group_size=dict_group_size,
            coef_q4=c_q4,
            coef_scales=c_scales,
            coef_offsets=c_offsets,
            coef_group_size=coef_group_size,
            row_mu=self.row_mu.detach().clone() if self.use_prenorm else None,
            row_sigma=self.row_sigma.detach().clone() if self.use_prenorm else None,
        )
        return new.to(device)

    # ----- gather helpers -----

    def _gather_atoms(self, layer_idx: int, group_idx: int, flat_atom_idx: torch.LongTensor) -> torch.Tensor:
        """flat_atom_idx: [M]. Returns [M, subdim] dequantized atoms."""
        if not self.dict_quantized:
            return self.dict_fp[layer_idx, group_idx].index_select(0, flat_atom_idx).to(self.compute_dtype)

        packed = self.dict_q4[layer_idx, group_idx].index_select(0, flat_atom_idx)  # [M, subdim/2]
        scales = self.dict_scales[layer_idx, group_idx].index_select(0, flat_atom_idx)  # [M, sgroups]
        offsets = self.dict_offsets[layer_idx, group_idx].index_select(0, flat_atom_idx)  # [M, sgroups]
        unpacked = unpack_uint4(packed).to(self.compute_dtype)  # [M, subdim]
        M, sd = unpacked.shape
        unpacked = unpacked.view(M, sd // self.dict_group_size, self.dict_group_size)
        x = unpacked * scales.unsqueeze(-1) + offsets.unsqueeze(-1)
        return x.view(M, sd)

    def _gather_coefs(self, layer_idx: int, group_idx: int, flat_token_idx: torch.LongTensor) -> torch.Tensor:
        """flat_token_idx: [N]. Returns [N, s] dequantized coefficients."""
        if not self.coef_quantized:
            return self.coef_fp[layer_idx, group_idx].index_select(0, flat_token_idx).to(self.compute_dtype)

        packed = self.coef_q4[layer_idx, group_idx].index_select(0, flat_token_idx)  # [N, s/2]
        scales = self.coef_scales[layer_idx, group_idx].index_select(0, flat_token_idx)  # [N, cgroups]
        offsets = self.coef_offsets[layer_idx, group_idx].index_select(0, flat_token_idx)  # [N, cgroups]
        unpacked = unpack_uint4(packed).to(self.compute_dtype)  # [N, s]
        N, S = unpacked.shape
        unpacked = unpacked.view(N, S // self.coef_group_size, self.coef_group_size)
        x = unpacked * scales.unsqueeze(-1) + offsets.unsqueeze(-1)
        return x.view(N, S)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        B, T = input_ids.shape
        flat_ids = input_ids.reshape(-1)
        N = flat_ids.shape[0]

        self.forward_calls += 1
        self.forward_tokens += B * T

        layer_outs = []
        for l in range(self.num_layers):
            group_outs = []
            for g in range(self.num_groups):
                idx = self.indices[l, g].index_select(0, flat_ids).to(torch.long)  # [N, s]
                coefs = self._gather_coefs(l, g, flat_ids)                          # [N, s]
                # Gather atoms via flat index, then reshape.
                flat_atom = idx.reshape(-1)                                          # [N*s]
                atoms = self._gather_atoms(l, g, flat_atom).view(N, self.num_sparse, self.subdim)
                sub = (coefs.unsqueeze(-1) * atoms).sum(dim=1)                       # [N, subdim]

                if self.use_prenorm:
                    mu = self.row_mu[l, g].index_select(0, flat_ids).to(self.compute_dtype)
                    sigma = self.row_sigma[l, g].index_select(0, flat_ids).to(self.compute_dtype)
                    sub = sub * sigma.unsqueeze(-1) + mu.unsqueeze(-1)

                group_outs.append(sub)

            x = torch.cat(group_outs, dim=-1)  # [N, D]
            layer_outs.append(x.view(B, T, self.ple_dim))

        out = torch.stack(layer_outs, dim=2)   # [B, T, L, D]
        out = out * self.embed_scale
        return out.reshape(B, T, self.num_layers * self.ple_dim)

    def storage_bytes(self) -> dict:
        out = {
            "indices": self.indices.numel() * self.indices.element_size(),
        }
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
        out["total"] = sum(v for k, v in out.items() if k != "total")
        return out


# --------------------------------------------------------------------------- #
# Build                                                                       #
# --------------------------------------------------------------------------- #


@torch.no_grad()
def build_sparse_coded_ple(
    original_embedding: nn.Module,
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
) -> SparseCodedPLEEmbedding:
    full_weight = original_embedding.weight.detach().float().cpu()
    vocab_size, packed_dim = full_weight.shape
    assert packed_dim == num_layers * ple_dim
    assert ple_dim % num_groups == 0, f"ple_dim={ple_dim} not divisible by num_groups={num_groups}"
    subdim = ple_dim // num_groups
    assert num_atoms <= vocab_size

    print(f"Original PLE table: [{vocab_size}, {packed_dim}]")
    print(f"Layers:    {num_layers}")
    print(f"PLE dim:   {ple_dim}  ->  num_groups={num_groups} x subdim={subdim}")
    print(f"K atoms:   {num_atoms}    sparse s={num_sparse}")
    print(f"prenorm:   {prenorm}  (per (layer, group, row), μ/σ over subdim only)")
    print(f"OMP uses unit-normalized dictionary atoms (correct selection metric).")

    # Per-layer per-group storage on CPU.
    dict_full = torch.empty(num_layers, num_groups, num_atoms, subdim, dtype=output_dtype)
    coef_full = torch.empty(num_layers, num_groups, vocab_size, num_sparse, dtype=output_dtype)
    idx_full = torch.empty(num_layers, num_groups, vocab_size, num_sparse, dtype=torch.int64)
    if prenorm:
        mu_full = torch.empty(num_layers, num_groups, vocab_size, dtype=output_dtype)
        sigma_full = torch.empty(num_layers, num_groups, vocab_size, dtype=output_dtype)
    else:
        mu_full = sigma_full = None

    for l in range(num_layers):
        print(f"\n--- Layer {l + 1}/{num_layers} ---")
        layer_w = full_weight[:, l * ple_dim : (l + 1) * ple_dim]  # [V, D]

        for g in range(num_groups):
            X = layer_w[:, g * subdim : (g + 1) * subdim].to(device)  # [V, subdim]

            # Per-group per-row affine prenorm: μ, σ computed within the
            # subdim slice only — this is what the user asked for and
            # decouples groups with different statistics.
            if prenorm:
                mu = X.mean(dim=1, keepdim=True)                        # [V, 1]
                sigma = X.std(dim=1, keepdim=True).clamp_min(1e-6)      # [V, 1]
                X_fit = (X - mu) / sigma
                mu_full[l, g] = mu.squeeze(-1).to(output_dtype).cpu()
                sigma_full[l, g] = sigma.squeeze(-1).to(output_dtype).cpu()
            else:
                X_fit = X

            print(f"  group {g + 1}/{num_groups}: k-means init K={num_atoms} on subdim={subdim} ...")
            centers, _ = gpu_kmeans(
                X=X_fit,
                num_codes=num_atoms,
                n_iter=kmeans_iters,
                chunk=kmeans_chunk,
                seed=seed + 1000 * l + g,
            )
            # centers: [K, subdim] on device. Unit-normalize for OMP correctness.
            atom_norms = centers.norm(dim=1, keepdim=True).clamp_min(1e-6)
            D_unit = centers / atom_norms

            print(f"  group {g + 1}/{num_groups}: OMP s={num_sparse} on unit dict ...")
            idx, coefs = batched_omp(X=X_fit, D=D_unit, s=num_sparse, batch=omp_batch)

            # Quality (in fit-space, i.e. normalized if prenorm)
            with torch.no_grad():
                A = D_unit[idx]                              # [V, s, subdim]
                recon_fit = (coefs.unsqueeze(-1) * A).sum(dim=1)
                mse_fit = (recon_fit - X_fit).pow(2).mean().item()
                var_fit = X_fit.var().item()
                ve_fit = 1.0 - mse_fit / max(var_fit, 1e-12)
                if prenorm:
                    recon = recon_fit * sigma + mu
                    mse_orig = (recon - X).pow(2).mean().item()
                    var_orig = X.var().item()
                    ve_orig = 1.0 - mse_orig / max(var_orig, 1e-12)
                    print(f"  group {g + 1}/{num_groups}: "
                          f"fit ve={ve_fit:.4f}  orig ve={ve_orig:.4f}  "
                          f"orig mse={mse_orig:.4e}")
                else:
                    print(f"  group {g + 1}/{num_groups}: "
                          f"ve={ve_fit:.4f}  mse={mse_fit:.4e}")

            dict_full[l, g] = D_unit.to(output_dtype).cpu()
            coef_full[l, g] = coefs.to(output_dtype).cpu()
            idx_full[l, g] = idx.cpu()

            del X, X_fit, centers, D_unit, idx, coefs, atom_norms
            if prenorm:
                del mu, sigma
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    embed_scale = math.sqrt(ple_dim)
    return SparseCodedPLEEmbedding.from_fp(
        indices=idx_full,
        dict_fp=dict_full,
        coef_fp=coef_full,
        ple_dim=ple_dim,
        embed_scale=embed_scale,
        compute_dtype=output_dtype,
        row_mu=mu_full,
        row_sigma=sigma_full,
    )


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="google/gemma-4-E2B-it")
    p.add_argument("--num_atoms", "--K", type=int, default=32768,
                   help="Dictionary size per (layer, group).")
    p.add_argument("--num_sparse", "--s", type=int, default=4,
                   help="Number of sparse coefficients per token per group.")
    p.add_argument("--num_groups", "--G", type=int, default=1,
                   help="Split ple_dim into G sub-vectors with independent dictionaries.")
    p.add_argument("--kmeans_iters", type=int, default=10)
    p.add_argument("--kmeans_chunk", type=int, default=2048)
    p.add_argument("--omp_batch", type=int, default=512)
    p.add_argument("--quant_4bit", action="store_true")
    p.add_argument("--dict_group_size", type=int, default=64,
                   help="int4 group size along subdim for dictionary atoms.")
    p.add_argument("--coef_group_size", type=int, default=None,
                   help="int4 group size along sparse dim for coefficients. "
                        "Defaults to s (1 group per row).")
    p.add_argument("--prenorm", action="store_true", default=True,
                   help="Per-(layer, group, row) affine prenorm computed over "
                        "the subdim slice only. ON by default for best quality.")
    p.add_argument("--no_prenorm", dest="prenorm", action="store_false")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt", default=None)
    p.add_argument("--prompts_file", default=None)
    p.add_argument("--max_new_tokens", type=int, default=120)
    p.add_argument("--eval_texts", type=int, default=8)
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--exp_name", default=None)
    p.add_argument("--save_dir", default=None)
    p.add_argument(
        "--save_model",
        action="store_true",
        help="Also save the full HF model. By default only sparse_ple.pt is saved.",
    )
    args = p.parse_args()

    if args.coef_group_size is None:
        args.coef_group_size = args.num_sparse

    if args.exp_name is None:
        suffix = "_aint4" if args.quant_4bit else ""
        pn = "_pn" if args.prenorm else ""
        args.exp_name = (
            f"sparse_K{args.num_atoms}_s{args.num_sparse}_G{args.num_groups}{pn}{suffix}"
        )
    if args.save_dir is None:
        args.save_dir = f"/workspace/compyui/gemma_{args.exp_name}"

    torch.set_grad_enabled(False)

    print("Loading model...")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    owner_name, owner = find_module_with_attr(model, "embed_tokens_per_layer")
    print(f"Found embed_tokens_per_layer under: {owner_name}")
    original_ple = owner.embed_tokens_per_layer
    cfg = getattr(model.config, "text_config", model.config)
    num_layers = cfg.num_hidden_layers
    vocab_size, packed_dim = original_ple.weight.shape
    ple_dim = packed_dim // num_layers

    print(f"V={vocab_size}  L={num_layers}  D={ple_dim}  "
          f"G={args.num_groups}  K={args.num_atoms}  s={args.num_sparse}")
    assert ple_dim % args.num_groups == 0
    assert args.num_sparse % args.coef_group_size == 0

    prompts = _load_prompts(args)
    print(f"\nUsing {len(prompts)} prompt(s) for fair side-by-side generation.")

    # ---- Stage 0: baseline ----
    print("\n=== Stage 0: original (uncompressed) generation ===")
    baseline_outputs = generate_for_prompts(model, processor, prompts, args.max_new_tokens)

    baseline_ppl = None
    if not args.skip_eval:
        print("\nValidation: original perplexity")
        baseline_ppl = quick_perplexity_eval(model, processor, args.eval_texts)

    # ---- Build sparse-coded PLE ----
    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"\nFit device: {device}")

    compressed = build_sparse_coded_ple(
        original_embedding=original_ple,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_groups=args.num_groups,
        num_atoms=args.num_atoms,
        num_sparse=args.num_sparse,
        kmeans_iters=args.kmeans_iters,
        kmeans_chunk=args.kmeans_chunk,
        omp_batch=args.omp_batch,
        device=device,
        output_dtype=torch.bfloat16,
        seed=args.seed,
        prenorm=args.prenorm,
    )

    owner_device = next(owner.parameters()).device
    compressed = compressed.to(owner_device)

    original_weight_cpu = original_ple.weight.detach().float().cpu()
    original_module_type = type(owner.embed_tokens_per_layer).__name__
    original_module_id = id(owner.embed_tokens_per_layer)

    owner.embed_tokens_per_layer = compressed
    del original_ple
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    patched = owner.embed_tokens_per_layer
    print()
    print(f"[patch] original module: type={original_module_type} id={original_module_id}")
    print(f"[patch] patched  module: type={type(patched).__name__} id={id(patched)}")
    assert isinstance(patched, SparseCodedPLEEmbedding)
    assert patched is compressed

    fp_recon = reconstruction_error_report(
        original_weight_2d=original_weight_cpu,
        compressed=compressed,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_sample_tokens=2048,
        seed=args.seed,
    )
    print(f"[recon fp]   mse={fp_recon['mse']:.4e}  mae={fp_recon['mae']:.4e}  "
          f"cos={fp_recon['cos']:.4f}")

    # ---- Stage A: sparse fp ----
    print("\n=== Stage A: sparse coded (fp) generation ===")
    fp_outputs = generate_for_prompts(model, processor, prompts, args.max_new_tokens)

    fp_ppl = None
    if not args.skip_eval:
        print("\nValidation: sparse fp perplexity")
        fp_ppl = quick_perplexity_eval(model, processor, args.eval_texts)

    fp_bytes = compressed.storage_bytes()
    fp_forward_calls = int(compressed.forward_calls.item())
    fp_forward_tokens = int(compressed.forward_tokens.item())

    # ---- Stage B: int4 ----
    q4_outputs = None
    q4_ppl = None
    q4_bytes = None
    q4_recon = None
    q4_forward_calls = 0
    q4_forward_tokens = 0
    if args.quant_4bit:
        print(f"\n=== Stage B: int4 quantization (dict g={args.dict_group_size}, "
              f"coef g={args.coef_group_size}) ===")
        compressed_q4 = compressed.to_int4(
            dict_group_size=args.dict_group_size,
            coef_group_size=args.coef_group_size,
        )
        owner.embed_tokens_per_layer = compressed_q4

        del compressed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        assert isinstance(owner.embed_tokens_per_layer, SparseCodedPLEEmbedding)
        assert owner.embed_tokens_per_layer.dict_quantized
        assert owner.embed_tokens_per_layer.coef_quantized
        print(f"[patch] int4 module installed")

        q4_recon = reconstruction_error_report(
            original_weight_2d=original_weight_cpu,
            compressed=compressed_q4,
            num_layers=num_layers,
            ple_dim=ple_dim,
            num_sample_tokens=2048,
            seed=args.seed,
        )
        print(f"[recon int4] mse={q4_recon['mse']:.4e}  mae={q4_recon['mae']:.4e}  "
              f"cos={q4_recon['cos']:.4f}")

        print("Generation (int4):")
        q4_outputs = generate_for_prompts(model, processor, prompts, args.max_new_tokens)

        if not args.skip_eval:
            print("\nValidation: sparse int4 perplexity")
            q4_ppl = quick_perplexity_eval(model, processor, args.eval_texts)

        q4_bytes = compressed_q4.storage_bytes()
        q4_forward_calls = int(compressed_q4.forward_calls.item())
        q4_forward_tokens = int(compressed_q4.forward_tokens.item())
        compressed = compressed_q4

    # ---- Summary ----
    original_bytes = vocab_size * num_layers * ple_dim * 2  # fp16 baseline

    def _print_breakdown(name, bd):
        total = bd["total"]
        print(f"  {name:48s} {total / 1024 ** 2:>10.2f} MiB  {original_bytes / total:>7.2f}x")
        for kk, vv in bd.items():
            if kk == "total":
                continue
            print(f"    - {kk:46s} {vv / 1024 ** 2:>10.2f} MiB")

    print("\n" + "=" * 88)
    print("FINAL SPARSE-CODING COMPRESSION SUMMARY")
    print("=" * 88)
    print(f"  model:    {args.model_id}")
    print(f"  V/L/D:    {vocab_size}/{num_layers}/{ple_dim}")
    print(f"  G/K/s:    {args.num_groups}/{args.num_atoms}/{args.num_sparse}  "
          f"(subdim={ple_dim // args.num_groups})")
    if args.quant_4bit:
        print(f"  int4:     dict g={args.dict_group_size}, coef g={args.coef_group_size}")
    print()
    print(f"  {'Stage':48s} {'Size':>14s} {'Ratio':>9s}")
    print("  " + "-" * 80)
    print(f"  {'Original PLE (fp16)':48s} "
          f"{original_bytes / 1024 ** 2:>10.2f} MiB  {1.0:>7.2f}x")
    _print_breakdown("Sparse fp", fp_bytes)
    if q4_bytes is not None:
        _print_breakdown("Sparse int4", q4_bytes)

    print()
    print(f"  {'Stage':48s} {'PPL':>12s}")
    print("  " + "-" * 80)
    print(f"  {'Original (uncompressed)':48s} "
          f"{(f'{baseline_ppl:.2f}' if baseline_ppl is not None else '-'): >12s}")
    print(f"  {'Sparse fp':48s} "
          f"{(f'{fp_ppl:.2f}' if fp_ppl is not None else '-'): >12s}")
    if args.quant_4bit:
        print(f"  {'Sparse int4':48s} "
              f"{(f'{q4_ppl:.2f}' if q4_ppl is not None else '-'): >12s}")

    print()
    print(f"  {'Reconstruction (vs original PLE)':48s} "
          f"{'MSE':>12s} {'MAE':>12s} {'cosine':>12s}")
    print("  " + "-" * 86)
    print(f"  {'Sparse fp':48s} "
          f"{fp_recon['mse']:>12.4e} {fp_recon['mae']:>12.4e} {fp_recon['cos']:>12.4f}")
    if q4_recon is not None:
        print(f"  {'Sparse int4':48s} "
              f"{q4_recon['mse']:>12.4e} {q4_recon['mae']:>12.4e} {q4_recon['cos']:>12.4f}")

    print()
    print("  [hot-path proof]")
    print(f"    Stage A (fp)   forward_calls={fp_forward_calls}, "
          f"tokens={fp_forward_tokens}")
    if args.quant_4bit:
        print(f"    Stage B (int4) forward_calls={q4_forward_calls}, "
              f"tokens={q4_forward_tokens}")

    print()
    print("  [per-prompt side-by-side]")
    for i, p in enumerate(prompts):
        print(f"\n  --- Prompt {i + 1}: {p}")
        b = baseline_outputs[i].strip().replace("\n", " ")
        f = fp_outputs[i].strip().replace("\n", " ")
        print(f"    [original]: {b[:240]}{'...' if len(b) > 240 else ''}")
        print(f"    [fp     ]: {f[:240]}{'...' if len(f) > 240 else ''}")
        if q4_outputs is not None:
            qt = q4_outputs[i].strip().replace("\n", " ")
            print(f"    [int4   ]: {qt[:240]}{'...' if len(qt) > 240 else ''}")
    print("=" * 88)

    if args.save_dir is not None:
        print(f"\nSaving to: {args.save_dir}")
        os.makedirs(args.save_dir, exist_ok=True)
        if args.save_model:
            model.save_pretrained(args.save_dir)
            processor.save_pretrained(args.save_dir)

        payload = {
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

        torch.save(payload, os.path.join(args.save_dir, "sparse_ple.pt"))

    print("\nDone.")


if __name__ == "__main__":
    main()
