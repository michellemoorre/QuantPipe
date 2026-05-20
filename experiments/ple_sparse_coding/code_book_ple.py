#!/usr/bin/env python3

"""
Compress Gemma 4 token-identity Per-Layer Embeddings using codebooks.

Idea:
    Original PLE token table:
        [vocab_size, num_layers * ple_dim]

    Per layer:
        [vocab_size, ple_dim]

    Compressed per layer:
        codebook:      [vocab_size // compression_ratio, ple_dim]
        token_to_code: [vocab_size]

This gives about compression_ratio reduction on the big float table.

Example:
    python compress_gemma4_ple.py \
        --model_id google/gemma-4-E2B-it \
        --compression_ratio 4 \
        --max_kmeans_samples 120000 \
        --prompt "Explain SpinQuant in one paragraph." \
        --eval_texts 16
"""

import argparse
import copy
import gc
import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoProcessor

try:
    from datasets import load_dataset
except Exception:
    load_dataset = None


def find_module_with_attr(root: nn.Module, attr_name: str) -> Tuple[str, nn.Module]:
    """
    Finds the first submodule that has attr_name.
    For Gemma4 text model, this should find the module containing:
        embed_tokens_per_layer
    """
    for name, module in root.named_modules():
        if hasattr(module, attr_name):
            return name, module
    raise RuntimeError(f"Could not find module with attribute `{attr_name}`.")


@torch.no_grad()
def quantize_uint4_affine_groupwise(
    W: torch.Tensor, group_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Affine (asymmetric) uint4 groupwise quantization along the last dim.

    For each group of `group_size` values:
        scale  = (max - min) / 15
        zero   = min                              (stored as float "offset")
        q      = round((W - zero) / scale)         in [0, 15]
        deq    = q * scale + zero

    Input:
        W: [..., D] float
    Returns:
        packed:  [..., D // 2] uint8   (two uint4 per byte: high nibble first)
        scales:  [..., D // group_size] same float dtype as W
        offsets: [..., D // group_size] same float dtype as W
    """
    assert W.shape[-1] % group_size == 0, "last dim must be divisible by group_size"
    orig_shape = W.shape
    D = orig_shape[-1]
    num_groups = D // group_size

    Wg = W.reshape(*orig_shape[:-1], num_groups, group_size)
    g_min = Wg.amin(dim=-1, keepdim=True)
    g_max = Wg.amax(dim=-1, keepdim=True)

    scales = ((g_max - g_min) / 15.0).clamp(min=1e-8)
    offsets = g_min

    q = ((Wg - offsets) / scales).round().clamp(0, 15).to(torch.uint8)  # [..., G, gs]
    q = q.reshape(*orig_shape)  # [..., D]

    high = q[..., 0::2]
    low = q[..., 1::2]
    packed = ((high << 4) | low).contiguous()

    return (
        packed,
        scales.squeeze(-1).contiguous(),
        offsets.squeeze(-1).contiguous(),
    )


def unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [..., D//2] -> uint8 values in [0, 15], shape [..., D]."""
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    return torch.stack([high, low], dim=-1).reshape(*packed.shape[:-1], -1)


class CompressedPLEEmbedding(nn.Module):
    """
    Drop-in replacement for Gemma 4's embed_tokens_per_layer.

    Supports two storage modes:

    Mode "fp" (default):
        codebooks_fp:  [L, K, D] in `compute_dtype`

    Mode "int4" (affine, asymmetric):
        codebooks_q4:     [L, K, D // 2] uint8 (packed uint4, two per byte)
        codebook_scales:  [L, K, D // group_size] in `compute_dtype`
        codebook_offsets: [L, K, D // group_size] in `compute_dtype`
        dequant: x = q * scale + offset, with q in [0, 15]

    Common:
        token_to_code: [L, V] int32
        embed_scale:   sqrt(ple_dim) scalar

    Optional per-token affine prenorm (applied AFTER codebook lookup):
        row_scales:    [L, V] in compute_dtype
        row_offsets:   [L, V] in compute_dtype
        reconstruction: x_token = row_scale * codebook_row + row_offset
    """

    def __init__(
        self,
        token_to_code: torch.Tensor,
        embed_scale: float,
        num_layers: int,
        num_codes: int,
        ple_dim: int,
        vocab_size: int,
        compute_dtype: torch.dtype,
        codebooks_fp: Optional[torch.Tensor] = None,
        codebooks_q4: Optional[torch.Tensor] = None,
        codebook_scales: Optional[torch.Tensor] = None,
        codebook_offsets: Optional[torch.Tensor] = None,
        group_size: Optional[int] = None,
        row_scales: Optional[torch.Tensor] = None,
        row_offsets: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        assert token_to_code.ndim == 2 and token_to_code.shape == (num_layers, vocab_size)

        self.num_layers = num_layers
        self.num_codes = num_codes
        self.ple_dim = ple_dim
        self.vocab_size = vocab_size
        self.embed_scale = embed_scale
        self.compute_dtype = compute_dtype

        self.register_buffer(
            "token_to_code",
            token_to_code.to(torch.int32).contiguous(),
            persistent=True,
        )

        if codebooks_q4 is not None:
            assert codebook_scales is not None and codebook_offsets is not None
            assert group_size is not None
            assert codebooks_q4.shape == (num_layers, num_codes, ple_dim // 2)
            num_groups = ple_dim // group_size
            assert codebook_scales.shape == (num_layers, num_codes, num_groups)
            assert codebook_offsets.shape == (num_layers, num_codes, num_groups)
            self.quantized = True
            self.group_size = group_size
            self.register_buffer("codebooks_q4", codebooks_q4.contiguous(), persistent=True)
            self.codebook_scales = nn.Parameter(codebook_scales.to(compute_dtype).contiguous())
            self.codebook_offsets = nn.Parameter(codebook_offsets.to(compute_dtype).contiguous())
            self.codebooks_fp = None
        else:
            assert codebooks_fp is not None
            assert codebooks_fp.shape == (num_layers, num_codes, ple_dim)
            self.quantized = False
            self.group_size = None
            self.codebooks_fp = nn.Parameter(codebooks_fp.to(compute_dtype).contiguous())

        if row_scales is not None:
            assert row_offsets is not None
            assert row_scales.shape == (num_layers, vocab_size)
            assert row_offsets.shape == (num_layers, vocab_size)
            self.prenorm = True
            self.row_scales = nn.Parameter(row_scales.to(compute_dtype).contiguous())
            self.row_offsets = nn.Parameter(row_offsets.to(compute_dtype).contiguous())
        else:
            self.prenorm = False

        # Sanity counters. Bumped on every forward; reading this lets callers
        # prove the compressed module is actually on the inference hot path.
        self.register_buffer(
            "forward_calls",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "forward_tokens",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )

    @classmethod
    def from_fp(
        cls,
        codebooks_fp: torch.Tensor,
        token_to_code: torch.Tensor,
        embed_scale: float,
        compute_dtype: torch.dtype,
        row_scales: Optional[torch.Tensor] = None,
        row_offsets: Optional[torch.Tensor] = None,
    ) -> "CompressedPLEEmbedding":
        L, K, D = codebooks_fp.shape
        V = token_to_code.shape[1]
        return cls(
            token_to_code=token_to_code,
            embed_scale=embed_scale,
            num_layers=L,
            num_codes=K,
            ple_dim=D,
            vocab_size=V,
            compute_dtype=compute_dtype,
            codebooks_fp=codebooks_fp,
            row_scales=row_scales,
            row_offsets=row_offsets,
        )

    def to_int4(self, group_size: int) -> "CompressedPLEEmbedding":
        """Return a new module with codebooks quantized to affine uint4 groupwise."""
        assert not self.quantized, "Module already quantized."
        device = self.codebooks_fp.device

        packed, scales, offsets = quantize_uint4_affine_groupwise(
            self.codebooks_fp.detach().float(), group_size=group_size
        )

        new = CompressedPLEEmbedding(
            token_to_code=self.token_to_code.detach().clone(),
            embed_scale=self.embed_scale,
            num_layers=self.num_layers,
            num_codes=self.num_codes,
            ple_dim=self.ple_dim,
            vocab_size=self.vocab_size,
            compute_dtype=self.compute_dtype,
            codebooks_q4=packed,
            codebook_scales=scales,
            codebook_offsets=offsets,
            group_size=group_size,
            row_scales=self.row_scales.detach().clone() if self.prenorm else None,
            row_offsets=self.row_offsets.detach().clone() if self.prenorm else None,
        )
        return new.to(device)

    def _gather_layer(self, layer_idx: int, code_ids: torch.LongTensor) -> torch.Tensor:
        """Return [N, ple_dim] in compute_dtype for the given codes of one layer."""
        if not self.quantized:
            return self.codebooks_fp[layer_idx].index_select(0, code_ids).to(self.compute_dtype)

        # Gather only the rows we need, then dequantize.
        packed_rows = self.codebooks_q4[layer_idx].index_select(0, code_ids)  # [N, D//2]
        scale_rows = self.codebook_scales[layer_idx].index_select(0, code_ids)  # [N, G]
        offset_rows = self.codebook_offsets[layer_idx].index_select(0, code_ids)  # [N, G]

        unpacked = unpack_uint4(packed_rows).to(self.compute_dtype)  # [N, D] in [0, 15]
        N, D = unpacked.shape
        unpacked = unpacked.view(N, D // self.group_size, self.group_size)
        x = unpacked * scale_rows.unsqueeze(-1) + offset_rows.unsqueeze(-1)
        return x.view(N, D)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        B, T = input_ids.shape
        flat_ids = input_ids.reshape(-1)

        self.forward_calls += 1
        self.forward_tokens += B * T

        outputs = []
        for layer_idx in range(self.num_layers):
            code_ids = self.token_to_code[layer_idx, flat_ids].to(torch.long)
            x = self._gather_layer(layer_idx, code_ids)  # [N, D] in compute_dtype

            if self.prenorm:
                rs = self.row_scales[layer_idx, flat_ids].unsqueeze(-1)
                ro = self.row_offsets[layer_idx, flat_ids].unsqueeze(-1)
                x = x * rs + ro

            outputs.append(x.view(B, T, self.ple_dim))

        out = torch.stack(outputs, dim=2)  # [B, T, L, D]
        out = out * self.embed_scale
        return out.reshape(B, T, self.num_layers * self.ple_dim)

    def storage_bytes(self) -> dict:
        """Return a dict of byte counts per stored tensor."""
        out = {
            "token_to_code": self.token_to_code.numel() * self.token_to_code.element_size(),
        }
        if self.quantized:
            out["codebooks_q4"] = self.codebooks_q4.numel() * self.codebooks_q4.element_size()
            out["codebook_scales"] = (
                self.codebook_scales.numel() * self.codebook_scales.element_size()
            )
            out["codebook_offsets"] = (
                self.codebook_offsets.numel() * self.codebook_offsets.element_size()
            )
        else:
            out["codebooks_fp"] = self.codebooks_fp.numel() * self.codebooks_fp.element_size()
        if self.prenorm:
            out["row_scales"] = self.row_scales.numel() * self.row_scales.element_size()
            out["row_offsets"] = self.row_offsets.numel() * self.row_offsets.element_size()
        out["total"] = sum(v for k, v in out.items() if k != "total")
        return out


@torch.no_grad()
def _assign_labels_gpu(
    X: torch.Tensor,
    C: torch.Tensor,
    chunk: int,
) -> torch.Tensor:
    """Argmin ||x - c||^2 over rows of X against centers C, chunked."""
    N = X.shape[0]
    labels = torch.empty(N, dtype=torch.int64, device=X.device)
    c_norms = (C * C).sum(dim=1)  # [K]
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        xb = X[s:e]
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c; drop ||x||^2 for argmin
        d = c_norms.unsqueeze(0) - 2.0 * (xb @ C.T)
        labels[s:e] = d.argmin(dim=1)
    return labels


@torch.no_grad()
def gpu_kmeans(
    X: torch.Tensor,
    num_codes: int,
    n_iter: int,
    chunk: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Plain Lloyd's k-means on GPU in fp32. Returns (centers, labels)."""
    device = X.device
    N, D = X.shape

    g = torch.Generator(device=device).manual_seed(seed)
    init_idx = torch.randperm(N, generator=g, device=device)[:num_codes]
    C = X[init_idx].clone()

    prev_labels = None
    for it in range(n_iter):
        labels = _assign_labels_gpu(X, C, chunk)

        new_C = torch.zeros_like(C)
        counts = torch.zeros(num_codes, device=device, dtype=X.dtype)
        new_C.index_add_(0, labels, X)
        counts.index_add_(0, labels, torch.ones(N, device=device, dtype=X.dtype))

        mask = counts > 0
        new_C[mask] = new_C[mask] / counts[mask].unsqueeze(1)

        n_empty = int((~mask).sum().item())
        if n_empty > 0:
            replace_idx = torch.randperm(N, generator=g, device=device)[:n_empty]
            new_C[~mask] = X[replace_idx]

        shift = (new_C - C).pow(2).sum().sqrt().item()
        C = new_C

        if prev_labels is not None:
            changed = (labels != prev_labels).float().mean().item()
        else:
            changed = 1.0
        prev_labels = labels

        print(f"  iter {it + 1:02d}/{n_iter}: shift={shift:.4f} changed={changed:.4f}")

        if it > 0 and changed < 1e-4:
            break

    final_labels = _assign_labels_gpu(X, C, chunk)
    return C, final_labels


@torch.no_grad()
def gpu_kmeans_compress_matrix(
    weight_2d: torch.Tensor,
    num_codes: int,
    max_kmeans_samples: Optional[int],
    chunk: int,
    n_iter: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compress one matrix [V, D] into:
        codebook:      [K, D]
        token_to_code: [V]

    Runs Lloyd k-means on GPU in fp32. If max_kmeans_samples < V, fit on a random
    subset and then assign all V rows to the resulting codebook.
    """
    weight = weight_2d.detach().float().to(device)
    vocab_size, _ = weight.shape

    if max_kmeans_samples is not None and max_kmeans_samples < vocab_size:
        g = torch.Generator(device=device).manual_seed(seed)
        sample_idx = torch.randperm(vocab_size, generator=g, device=device)[:max_kmeans_samples]
        train_data = weight[sample_idx]
    else:
        train_data = weight

    if train_data.shape[0] < num_codes:
        raise ValueError(
            f"Need at least num_codes={num_codes} samples for k-means, got "
            f"{train_data.shape[0]} (vocab_size={vocab_size}, "
            f"max_kmeans_samples={max_kmeans_samples})."
        )

    centers, _ = gpu_kmeans(
        X=train_data,
        num_codes=num_codes,
        n_iter=n_iter,
        chunk=chunk,
        seed=seed,
    )

    labels = _assign_labels_gpu(weight, centers, chunk)

    centers_out = centers.to(dtype).cpu()
    token_to_code = labels.to(torch.int32).cpu()
    return centers_out, token_to_code


@torch.no_grad()
def _prenorm_rows(W: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Per-row affine prenorm so each row sits in [0, 1].

    For row x:
        offset = min(x)
        scale  = max(x) - min(x)  (clamped to eps)
        x_norm = (x - offset) / scale

    Reconstruction: x = scale * x_norm + offset.
    """
    row_min = W.amin(dim=-1, keepdim=True)
    row_max = W.amax(dim=-1, keepdim=True)
    row_scale = (row_max - row_min).clamp(min=eps)
    row_offset = row_min
    W_norm = (W - row_offset) / row_scale
    return W_norm, row_scale.squeeze(-1), row_offset.squeeze(-1)


@torch.no_grad()
def build_compressed_ple_embedding(
    original_embedding: nn.Module,
    num_layers: int,
    ple_dim: int,
    compression_ratio: int,
    max_kmeans_samples: Optional[int],
    kmeans_chunk: int,
    kmeans_iters: int,
    kmeans_device: torch.device,
    seed: int,
    output_dtype: torch.dtype,
    prenorm: bool = False,
) -> CompressedPLEEmbedding:
    """
    Reads original embed_tokens_per_layer.weight:
        [V, L * D]

    Builds compressed module:
        codebooks:     [L, K, D]
        token_to_code: [L, V]
    """
    full_weight = original_embedding.weight.detach().float().cpu()
    vocab_size, packed_dim = full_weight.shape

    assert packed_dim == num_layers * ple_dim, (
        f"Expected packed dim {num_layers * ple_dim}, got {packed_dim}."
    )

    num_codes = vocab_size // compression_ratio

    print(f"Original PLE table: [{vocab_size}, {packed_dim}]")
    print(f"Per-layer slice:    [{vocab_size}, {ple_dim}]")
    print(f"Compressed K:       {num_codes}")
    print(f"Layers:             {num_layers}")

    codebooks = []
    mappings = []
    row_scales_list = []
    row_offsets_list = []

    for layer_idx in range(num_layers):
        print(f"\nCompressing PLE layer {layer_idx + 1}/{num_layers}")

        start = layer_idx * ple_dim
        end = start + ple_dim
        layer_weight = full_weight[:, start:end]

        if prenorm:
            layer_weight_norm, rs, ro = _prenorm_rows(layer_weight)
            row_scales_list.append(rs)
            row_offsets_list.append(ro)
            kmeans_input = layer_weight_norm
        else:
            kmeans_input = layer_weight

        cb, ids = gpu_kmeans_compress_matrix(
            weight_2d=kmeans_input,
            num_codes=num_codes,
            max_kmeans_samples=max_kmeans_samples,
            chunk=kmeans_chunk,
            n_iter=kmeans_iters,
            seed=seed + layer_idx,
            device=kmeans_device,
            dtype=output_dtype,
        )

        codebooks.append(cb)
        mappings.append(ids)

        del layer_weight, cb, ids, kmeans_input
        gc.collect()

    codebooks = torch.stack(codebooks, dim=0)
    mappings = torch.stack(mappings, dim=0)

    row_scales = torch.stack(row_scales_list, dim=0) if prenorm else None
    row_offsets = torch.stack(row_offsets_list, dim=0) if prenorm else None

    embed_scale = math.sqrt(ple_dim)

    return CompressedPLEEmbedding.from_fp(
        codebooks_fp=codebooks,
        token_to_code=mappings,
        embed_scale=embed_scale,
        row_scales=row_scales,
        row_offsets=row_offsets,
        compute_dtype=output_dtype,
    )


def estimate_memory(vocab_size: int, num_layers: int, ple_dim: int, num_codes: int):
    original_fp16 = vocab_size * num_layers * ple_dim * 2
    compressed_fp16 = num_layers * num_codes * ple_dim * 2
    mapping_int32 = num_layers * vocab_size * 4

    print("\nApprox memory:")
    print(f"  Original fp16 PLE:       {original_fp16 / 1024**2:.1f} MiB")
    print(f"  Codebooks fp16:          {compressed_fp16 / 1024**2:.1f} MiB")
    print(f"  Token maps int32:        {mapping_int32 / 1024**2:.1f} MiB")
    print(f"  Total compressed:        {(compressed_fp16 + mapping_int32) / 1024**2:.1f} MiB")
    print(f"  Effective reduction:     {original_fp16 / (compressed_fp16 + mapping_int32):.2f}x")


@torch.no_grad()
def reconstruction_error_report(
    original_weight_2d: torch.Tensor,
    compressed: "CompressedPLEEmbedding",
    num_layers: int,
    ple_dim: int,
    num_sample_tokens: int = 2048,
    seed: int = 0,
) -> dict:
    """
    Compare the original PLE table against what the compressed embedding
    would reconstruct (BEFORE the embed_scale is applied).

    Returns per-layer MSE, mean abs error, and cosine similarity averaged
    over a random sample of vocab rows.
    """
    device = next(compressed.parameters()).device
    V = original_weight_2d.shape[0]

    g = torch.Generator().manual_seed(seed)
    sample_ids = torch.randperm(V, generator=g)[:num_sample_tokens]
    sample_ids_dev = sample_ids.to(device)

    # original rows: [N, L*D] -> [N, L, D]
    orig_rows = original_weight_2d[sample_ids].to(torch.float32)
    orig_rows = orig_rows.view(-1, num_layers, ple_dim)

    # reconstructed: run forward on shape [1, N] then unscale and reshape
    fake_input = sample_ids_dev.unsqueeze(0)  # [1, N]
    out = compressed(fake_input).to(torch.float32)  # [1, N, L*D]
    # forward multiplies by embed_scale; divide it back out to compare to raw weight
    out = out / float(compressed.embed_scale)
    out = out.view(-1, num_layers, ple_dim).cpu()

    per_layer = []
    for L_idx in range(num_layers):
        a = orig_rows[:, L_idx, :]
        b = out[:, L_idx, :]
        mse = (a - b).pow(2).mean().item()
        mae = (a - b).abs().mean().item()
        cos = F.cosine_similarity(a, b, dim=-1).mean().item()
        per_layer.append({"layer": L_idx, "mse": mse, "mae": mae, "cos": cos})

    overall = {
        "mse": sum(x["mse"] for x in per_layer) / num_layers,
        "mae": sum(x["mae"] for x in per_layer) / num_layers,
        "cos": sum(x["cos"] for x in per_layer) / num_layers,
        "per_layer": per_layer,
    }
    return overall


@torch.no_grad()
def run_lm_eval_benchmarks(
    model,
    processor,
    tasks: list,
    limit: Optional[int],
    batch_size: int,
) -> dict:
    """Run lm-eval-harness tasks on the already-loaded HF model. Returns dict per task."""
    if not tasks:
        return {}

    try:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
    except Exception as e:
        print(f"lm-eval-harness not installed ({e}); skipping benchmarks.")
        return {}

    tokenizer = getattr(processor, "tokenizer", processor)

    try:
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    except Exception as e:
        print(f"Could not wrap model with HFLM: {e}; skipping benchmarks.")
        return {}

    print(f"Running lm-eval tasks: {tasks} (limit={limit})")
    try:
        try:
            results = simple_evaluate(
                model=lm,
                tasks=tasks,
                limit=limit,
                bootstrap_iters=0,
                apply_chat_template=True,
                fewshot_as_multiturn=False,
            )
        except TypeError:
            results = simple_evaluate(
                model=lm,
                tasks=tasks,
                limit=limit,
                bootstrap_iters=0,
            )
    except Exception as e:
        print(f"lm-eval simple_evaluate failed: {e}; skipping.")
        return {}

    summary = {}
    for task in tasks:
        if task in results["results"]:
            summary[task] = results["results"][task]
    return summary


def _fmt_bench(summary: dict) -> str:
    """Format a lm-eval results dict into a compact one-line string."""
    if not summary:
        return "-"
    parts = []
    for metric, value in summary.items():
        if not isinstance(value, (int, float)):
            continue
        if metric.endswith("_stderr,none") or "alias" in metric:
            continue
        parts.append(f"{metric}={value:.4f}")
    return ", ".join(parts) if parts else "-"


DEFAULT_PROMPTS = [
    "Explain Per-Layer Embeddings in Gemma 4 in one paragraph.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What is the capital of France, and what river runs through it?",
    "Translate to Spanish: 'I love pizza and learning languages.'",
    "Give me three short tips for writing clear commit messages.",
]


def _load_prompts(args) -> list:
    if args.prompt is not None:
        return [args.prompt]
    if args.prompts_file is not None:
        with open(args.prompts_file) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if lines:
            return lines
    return list(DEFAULT_PROMPTS)


@torch.no_grad()
def generate_text(model, processor, prompt: str, max_new_tokens: int):
    device = next(model.parameters()).device

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]

    try:
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = processor(text=text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    new_tokens = output_ids[0, input_len:]
    return processor.decode(new_tokens, skip_special_tokens=True)


@torch.no_grad()
def generate_for_prompts(model, processor, prompts: list, max_new_tokens: int) -> list:
    results = []
    for i, p in enumerate(prompts):
        print(f"  [{i + 1}/{len(prompts)}] prompt: {p}")
        out = generate_text(model, processor, p, max_new_tokens)
        print(f"      -> {out[:200]}{'...' if len(out) > 200 else ''}")
        results.append(out)
    return results


@torch.no_grad()
def quick_perplexity_eval(model, processor, max_texts: int = 16, seq_len: int = 512):
    """
    Fast sanity eval on WikiText-2 validation.

    This is not a full benchmark. It is good for checking whether compression
    destroyed the model.
    """
    if load_dataset is None:
        print("datasets is not installed. Install with: pip install datasets")
        return None

    device = next(model.parameters()).device

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")

    losses = []
    used = 0

    for item in ds:
        text = item["text"].strip()
        if len(text) < 100:
            continue

        enc = processor(
            text=text,
            return_tensors="pt",
            truncation=True,
            max_length=seq_len,
        )

        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        if input_ids.shape[1] < 16:
            continue

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
        )

        losses.append(outputs.loss.detach().float().cpu())
        used += 1

        if used >= max_texts:
            break

    if not losses:
        return None

    mean_loss = torch.stack(losses).mean()
    ppl = torch.exp(mean_loss).item()

    print(f"\nQuick eval:")
    print(f"  Texts:      {used}")
    print(f"  Loss:       {mean_loss.item():.4f}")
    print(f"  Perplexity: {ppl:.2f}")

    return ppl


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--compression_ratio", type=int, default=4)
    parser.add_argument("--max_kmeans_samples", type=int, default=None,
                        help="If set, fit k-means on this many random rows. "
                             "Defaults to all vocab rows.")
    parser.add_argument("--kmeans_chunk", type=int, default=2048,
                        help="Chunk size for GPU assignment step.")
    parser.add_argument("--kmeans_iters", type=int, default=20)
    parser.add_argument("--kmeans_device", type=str, default=None,
                        help="Device for k-means. Defaults to cuda if available.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt", type=str, default=None,
                        help="Single prompt (if set, overrides --prompts).")
    parser.add_argument("--prompts_file", type=str, default=None,
                        help="Optional path to a file with one prompt per line.")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--eval_texts", type=int, default=16)
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--prenorm", action="store_true",
                        help="Per-row affine normalization to [0,1] BEFORE k-means. "
                             "Stores per-token (per-layer) scale/offset and applies them "
                             "after codebook lookup at inference time.")
    parser.add_argument("--quant_4bit", action="store_true",
                        help="Quantize codebooks to int4 group-wise after k-means.")
    parser.add_argument("--group_size", type=int, default=64,
                        help="Group size along ple_dim for int4 quantization.")
    parser.add_argument("--benchmarks", type=str, default="",
                        help="Comma-separated lm-eval tasks to run, e.g. 'ifeval,mmlu'. "
                             "Empty disables benchmarks.")
    parser.add_argument("--benchmark_limit", type=int, default=None,
                        help="If set, evaluate only this many examples per task (for speed).")
    parser.add_argument("--benchmark_batch_size", type=int, default=4)
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Experiment name. Used to build save_dir if not given.")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Where to save the compressed model. "
                             "Defaults to /workspace/compyui/gemma_{exp_name}.")

    args = parser.parse_args()

    if args.exp_name is None:
        args.exp_name = f"cr{args.compression_ratio}_iters{args.kmeans_iters}"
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

    # Find Gemma4 text module that owns embed_tokens_per_layer.
    owner_name, owner = find_module_with_attr(model, "embed_tokens_per_layer")
    print(f"Found embed_tokens_per_layer under module: {owner_name}")

    original_ple = owner.embed_tokens_per_layer

    # Infer dimensions from the config and weight shape.
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)

    num_layers = getattr(text_cfg, "num_hidden_layers")
    hidden_size = getattr(text_cfg, "hidden_size")

    vocab_size, packed_dim = original_ple.weight.shape
    ple_dim = packed_dim // num_layers

    print(f"num_layers:  {num_layers}")
    print(f"hidden_size:  {hidden_size}")
    print(f"ple_dim:      {ple_dim}")
    print(f"vocab_size:   {vocab_size}")

    num_codes = vocab_size // args.compression_ratio
    estimate_memory(vocab_size, num_layers, ple_dim, num_codes)

    prompts = _load_prompts(args)
    print(f"\nUsing {len(prompts)} prompt(s) for fair side-by-side generation.")

    print("\n=== Stage 0: original (uncompressed) generation ===")
    baseline_outputs = generate_for_prompts(model, processor, prompts, args.max_new_tokens)

    baseline_ppl = None
    if not args.skip_eval:
        print("\nValidation: original perplexity")
        baseline_ppl = quick_perplexity_eval(model, processor, args.eval_texts)

    if args.kmeans_device is not None:
        kmeans_device = torch.device(args.kmeans_device)
    elif torch.cuda.is_available():
        kmeans_device = torch.device("cuda")
    else:
        kmeans_device = torch.device("cpu")
    print(f"\nK-means device: {kmeans_device}")

    print(f"\nBuilding compressed PLE embedding (prenorm={args.prenorm})...")
    compressed_ple = build_compressed_ple_embedding(
        original_embedding=original_ple,
        num_layers=num_layers,
        ple_dim=ple_dim,
        compression_ratio=args.compression_ratio,
        max_kmeans_samples=args.max_kmeans_samples,
        kmeans_chunk=args.kmeans_chunk,
        kmeans_iters=args.kmeans_iters,
        kmeans_device=kmeans_device,
        seed=args.seed,
        output_dtype=torch.bfloat16,
        prenorm=args.prenorm,
    )

    # Put compressed module on same device as original owner.
    device = next(owner.parameters()).device
    compressed_ple = compressed_ple.to(device)

    # Keep the original weight (on CPU, fp32) for reconstruction-error checks.
    original_weight_cpu = original_ple.weight.detach().float().cpu()
    original_module_id = id(owner.embed_tokens_per_layer)
    original_module_type = type(owner.embed_tokens_per_layer).__name__

    # Patch model.
    owner.embed_tokens_per_layer = compressed_ple

    # Drop strong reference to the original so memory can be reclaimed.
    del original_ple
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Sanity proof that the compressed module is on the inference path ---
    patched_module = owner.embed_tokens_per_layer
    patched_id = id(patched_module)
    print()
    print("[patch] original module:  type=%s  id=%d"
          % (original_module_type, original_module_id))
    print("[patch] patched  module:  type=%s  id=%d"
          % (type(patched_module).__name__, patched_id))
    assert isinstance(patched_module, CompressedPLEEmbedding), \
        "embed_tokens_per_layer was not replaced!"
    assert patched_module is compressed_ple, \
        "patched module is not the compressed instance we built!"
    print("[patch] forward_calls BEFORE generate: %d"
          % int(compressed_ple.forward_calls.item()))

    fp_recon = reconstruction_error_report(
        original_weight_2d=original_weight_cpu,
        compressed=compressed_ple,
        num_layers=num_layers,
        ple_dim=ple_dim,
        num_sample_tokens=2048,
        seed=args.seed,
    )
    print(f"[recon fp]   sampled 2048 tokens: "
          f"mse={fp_recon['mse']:.4e}  mae={fp_recon['mae']:.4e}  "
          f"cos={fp_recon['cos']:.4f}")
    calls_after_recon = int(compressed_ple.forward_calls.item())
    print(f"[patch] forward_calls AFTER recon: {calls_after_recon}")

    print("\n=== Stage A: codebook (fp) compression — generation ===")
    fp_outputs = generate_for_prompts(model, processor, prompts, args.max_new_tokens)

    fp_ppl = None
    if not args.skip_eval:
        print("\nValidation: codebook (fp) perplexity")
        fp_ppl = quick_perplexity_eval(model, processor, args.eval_texts)

    fp_bytes = compressed_ple.storage_bytes()
    fp_forward_calls = int(compressed_ple.forward_calls.item())
    fp_forward_tokens = int(compressed_ple.forward_tokens.item())

    q4_outputs = None
    q4_bytes = None
    q4_recon = None
    q4_forward_calls = 0
    q4_forward_tokens = 0

    if args.quant_4bit:
        assert ple_dim % args.group_size == 0, (
            f"ple_dim={ple_dim} must be divisible by group_size={args.group_size}"
        )

        print(f"\n=== Stage B: int4 groupwise quantization (group_size={args.group_size}) ===")
        compressed_ple_q4 = compressed_ple.to_int4(group_size=args.group_size)
        owner.embed_tokens_per_layer = compressed_ple_q4

        del compressed_ple
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        assert owner.embed_tokens_per_layer is compressed_ple_q4
        assert compressed_ple_q4.quantized
        print(f"[patch] int4 module installed: type="
              f"{type(owner.embed_tokens_per_layer).__name__} quantized="
              f"{owner.embed_tokens_per_layer.quantized}")

        q4_recon = reconstruction_error_report(
            original_weight_2d=original_weight_cpu,
            compressed=compressed_ple_q4,
            num_layers=num_layers,
            ple_dim=ple_dim,
            num_sample_tokens=2048,
            seed=args.seed,
        )
        print(f"[recon int4] sampled 2048 tokens: "
              f"mse={q4_recon['mse']:.4e}  mae={q4_recon['mae']:.4e}  "
              f"cos={q4_recon['cos']:.4f}")

        print("Generation (int4):")
        q4_outputs = generate_for_prompts(model, processor, prompts, args.max_new_tokens)

        q4_ppl = None
        if not args.skip_eval:
            print("\nValidation: codebook (int4) perplexity")
            q4_ppl = quick_perplexity_eval(model, processor, args.eval_texts)

        q4_bytes = compressed_ple_q4.storage_bytes()
        q4_forward_calls = int(compressed_ple_q4.forward_calls.item())
        q4_forward_tokens = int(compressed_ple_q4.forward_tokens.item())
        compressed_ple = compressed_ple_q4
    else:
        q4_ppl = None

    # ---- Final summary ----
    original_bytes = vocab_size * num_layers * ple_dim * 2  # fp16 baseline

    def _row(name, bytes_dict):
        if bytes_dict is None:
            return None
        total = bytes_dict["total"]
        return {
            "name": name,
            "bytes": total,
            "MiB": total / 1024**2,
            "ratio": original_bytes / total,
            "breakdown": {
                k: f"{v / 1024**2:.2f} MiB"
                for k, v in bytes_dict.items()
                if k != "total"
            },
        }

    rows = [
        {
            "name": "Original PLE (fp16)",
            "bytes": original_bytes,
            "MiB": original_bytes / 1024**2,
            "ratio": 1.0,
            "breakdown": {},
        },
        _row(f"Codebook (fp, K={num_codes})", fp_bytes),
    ]
    if q4_bytes is not None:
        rows.append(_row(
            f"Codebook (int4, K={num_codes}, g={args.group_size})",
            q4_bytes,
        ))

    print("\n" + "=" * 88)
    print("FINAL COMPRESSION SUMMARY")
    print("=" * 88)
    print(f"  model:          {args.model_id}")
    print(f"  vocab_size:     {vocab_size}")
    print(f"  num_layers:     {num_layers}")
    print(f"  ple_dim:        {ple_dim}")
    print(f"  num_codes (K):  {num_codes}  (compression_ratio={args.compression_ratio})")
    if args.quant_4bit:
        print(f"  quant:          int4 groupwise, group_size={args.group_size}")
    print()
    header = f"  {'Stage':45s} {'Size (MiB)':>12s} {'Compression':>12s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        if r is None:
            continue
        print(f"  {r['name']:45s} {r['MiB']:>12.2f} {r['ratio']:>11.2f}x")
        for k, v in r["breakdown"].items():
            print(f"    - {k:41s} {v:>12s}")
    print()
    print(f"  {'Stage':45s} {'PPL':>12s}")
    print("  " + "-" * (len(header) - 2))
    print(f"  {'Original (uncompressed)':45s} "
          f"{(f'{baseline_ppl:.2f}' if baseline_ppl is not None else '-'): >12s}")
    print(f"  {'Codebook (fp)':45s} "
          f"{(f'{fp_ppl:.2f}' if fp_ppl is not None else '-'): >12s}")
    if args.quant_4bit:
        print(f"  {'Codebook (int4)':45s} "
              f"{(f'{q4_ppl:.2f}' if q4_ppl is not None else '-'): >12s}")

    print()
    print(f"  {'Reconstruction (vs original PLE)':45s} {'MSE':>12s} {'MAE':>12s} {'cosine':>12s}")
    print("  " + "-" * 86)
    print(f"  {'Codebook (fp)':45s} "
          f"{fp_recon['mse']:>12.4e} {fp_recon['mae']:>12.4e} {fp_recon['cos']:>12.4f}")
    if args.quant_4bit and q4_recon is not None:
        print(f"  {'Codebook (int4)':45s} "
              f"{q4_recon['mse']:>12.4e} {q4_recon['mae']:>12.4e} {q4_recon['cos']:>12.4f}")

    print()
    print("  [hot-path proof]")
    print(f"    Stage A (fp)   forward calls: {fp_forward_calls:>8d}  "
          f"tokens embedded: {fp_forward_tokens:>10d}")
    if args.quant_4bit:
        print(f"    Stage B (int4) forward calls: {q4_forward_calls:>8d}  "
              f"tokens embedded: {q4_forward_tokens:>10d}")
    print("    -> If counters > 0, the compressed module was on the hot path.")

    print()
    print("  [per-prompt side-by-side generations]")
    for i, prompt in enumerate(prompts):
        print()
        print(f"  --- Prompt {i + 1}: {prompt}")
        b = baseline_outputs[i].strip().replace("\n", " ")
        f = fp_outputs[i].strip().replace("\n", " ")
        print(f"    [original]: {b[:240]}{'...' if len(b) > 240 else ''}")
        print(f"    [fp     ]: {f[:240]}{'...' if len(f) > 240 else ''}")
        if q4_outputs is not None:
            q = q4_outputs[i].strip().replace("\n", " ")
            print(f"    [int4   ]: {q[:240]}{'...' if len(q) > 240 else ''}")
        # Per-prompt agreement signal (cheap heuristic): exact-prefix match length.
        def _prefix_match(a, b):
            n = min(len(a), len(b))
            for j in range(n):
                if a[j] != b[j]:
                    return j
            return n
        pm_fp = _prefix_match(baseline_outputs[i], fp_outputs[i])
        line = f"    agreement: fp_vs_orig={pm_fp} chars"
        if q4_outputs is not None:
            pm_q4 = _prefix_match(baseline_outputs[i], q4_outputs[i])
            line += f"   int4_vs_orig={pm_q4} chars"
        print(line)
    print("=" * 88)

    if args.save_dir is not None:
        print(f"\nSaving to: {args.save_dir}")
        os.makedirs(args.save_dir, exist_ok=True)
        model.save_pretrained(args.save_dir)
        processor.save_pretrained(args.save_dir)

        payload = {
            "token_to_code": compressed_ple.token_to_code.detach().cpu(),
            "embed_scale": compressed_ple.embed_scale,
            "num_layers": compressed_ple.num_layers,
            "ple_dim": compressed_ple.ple_dim,
            "vocab_size": compressed_ple.vocab_size,
            "num_codes": compressed_ple.num_codes,
            "quantized": compressed_ple.quantized,
        }
        if compressed_ple.quantized:
            payload["codebooks_q4"] = compressed_ple.codebooks_q4.detach().cpu()
            payload["codebook_scales"] = compressed_ple.codebook_scales.detach().cpu()
            payload["codebook_offsets"] = compressed_ple.codebook_offsets.detach().cpu()
            payload["group_size"] = compressed_ple.group_size
        else:
            payload["codebooks_fp"] = compressed_ple.codebooks_fp.detach().cpu()
        if compressed_ple.prenorm:
            payload["row_scales"] = compressed_ple.row_scales.detach().cpu()
            payload["row_offsets"] = compressed_ple.row_offsets.detach().cpu()
        torch.save(payload, os.path.join(args.save_dir, "compressed_ple.pt"))

    print("\nDone.")


if __name__ == "__main__":
    main()