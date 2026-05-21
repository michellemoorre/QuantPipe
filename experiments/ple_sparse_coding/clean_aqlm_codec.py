from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from experiments.ple_sparse_coding.codec import gpu_kmeans


def assign_nearest(x: torch.Tensor, centers: torch.Tensor, chunk: int) -> torch.Tensor:
    labels = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    center_norms = centers.square().sum(dim=1)
    for start in range(0, x.shape[0], int(chunk)):
        stop = min(start + int(chunk), x.shape[0])
        xb = x[start:stop]
        distances = xb.square().sum(dim=1, keepdim=True) + center_norms.unsqueeze(0) - 2.0 * (xb @ centers.T)
        labels[start:stop] = distances.argmin(dim=1)
    return labels


def assign_greedy(x: torch.Tensor, codebooks: Sequence[torch.Tensor], *, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    residual = x
    recon = torch.zeros_like(x)
    labels_out = []
    for centers in codebooks:
        labels = assign_nearest(residual, centers, chunk)
        contribution = centers[labels]
        recon = recon + contribution
        residual = residual - contribution
        labels_out.append(labels)
    return torch.stack(labels_out, dim=1), recon


def assign_beam(
    x: torch.Tensor,
    codebooks: Sequence[torch.Tensor],
    *,
    beam_size: int,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if int(beam_size) <= 1 or len(codebooks) <= 1:
        return assign_greedy(x, codebooks, chunk=chunk)

    labels_pieces = []
    recon_pieces = []
    stages = len(codebooks)
    for start in range(0, x.shape[0], int(chunk)):
        stop = min(start + int(chunk), x.shape[0])
        xb = x[start:stop]
        batch, dim = xb.shape
        beam_sums = torch.zeros(batch, 1, dim, dtype=xb.dtype, device=xb.device)
        beam_labels = torch.zeros(batch, 1, stages, dtype=torch.long, device=xb.device)
        beam_scores = xb.square().sum(dim=1, keepdim=True)
        active_beam = 1
        for stage_idx, centers in enumerate(codebooks):
            residual = xb[:, None, :] - beam_sums
            flat_residual = residual.reshape(batch * active_beam, dim)
            center_norms = centers.square().sum(dim=1)
            distances = (
                flat_residual.square().sum(dim=1, keepdim=True)
                + center_norms.unsqueeze(0)
                - 2.0 * (flat_residual @ centers.T)
            )
            candidate_scores = distances.view(batch, active_beam * centers.shape[0])
            next_beam = min(int(beam_size), int(candidate_scores.shape[1]))
            top_scores, top_indices = torch.topk(candidate_scores, k=next_beam, dim=1, largest=False)
            prev_beam = top_indices // centers.shape[0]
            center_idx = top_indices % centers.shape[0]
            selected_sums = beam_sums.gather(1, prev_beam.unsqueeze(-1).expand(-1, -1, dim))
            selected_labels = beam_labels.gather(1, prev_beam.unsqueeze(-1).expand(-1, -1, stages))
            beam_sums = selected_sums + centers[center_idx]
            beam_labels = selected_labels.clone()
            beam_labels[:, :, stage_idx] = center_idx
            beam_scores = top_scores
            active_beam = next_beam
        best = beam_scores.argmin(dim=1)
        rows = torch.arange(batch, device=xb.device)
        labels_pieces.append(beam_labels[rows, best])
        recon_pieces.append(beam_sums[rows, best])
    return torch.cat(labels_pieces, dim=0), torch.cat(recon_pieces, dim=0)


def train_residual_codebooks(
    x: torch.Tensor,
    *,
    num_codes: int,
    stages: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    seed: int,
) -> list[torch.Tensor]:
    residual = x
    codebooks: list[torch.Tensor] = []
    for stage_idx in range(int(stages)):
        centers, labels = gpu_kmeans(
            residual,
            num_codes=int(num_codes),
            n_iter=int(kmeans_iters),
            chunk=int(kmeans_chunk),
            seed=int(seed) + 1009 * stage_idx,
        )
        codebooks.append(centers.contiguous())
        residual = residual - centers[labels]
    return codebooks


class CleanAQLMPLEEmbedding(nn.Module):
    """Drop-in Gemma PLE embedding backed by raw groupwise additive codebooks."""

    def __init__(
        self,
        *,
        codes: torch.Tensor,
        codebooks: torch.Tensor,
        ple_dim: int,
        embed_scale: float,
        compute_dtype: torch.dtype,
        index_storage_bits: int | None = None,
    ) -> None:
        super().__init__()
        if codes.ndim != 4:
            raise ValueError(f"codes must be [L,G,V,M], got {tuple(codes.shape)}")
        if codebooks.ndim != 5:
            raise ValueError(f"codebooks must be [L,G,M,K,D], got {tuple(codebooks.shape)}")
        num_layers, num_groups, vocab_size, stages = [int(v) for v in codes.shape]
        cb_layers, cb_groups, cb_stages, num_codes, group_size = [int(v) for v in codebooks.shape]
        if (cb_layers, cb_groups, cb_stages) != (num_layers, num_groups, stages):
            raise ValueError("codes and codebooks disagree on layer/group/stage axes")
        if int(ple_dim) != num_groups * group_size:
            raise ValueError("ple_dim must equal groups * group_size")
        if num_codes > 256:
            codes = codes.to(torch.int16)
        else:
            codes = codes.to(torch.uint8)
        self.num_layers = num_layers
        self.num_groups = num_groups
        self.vocab_size = vocab_size
        self.stages = stages
        self.num_codes = num_codes
        self.group_size = group_size
        self.ple_dim = int(ple_dim)
        self.embed_scale = float(embed_scale)
        self.compute_dtype = compute_dtype
        self.index_storage_bits = int(index_storage_bits) if index_storage_bits is not None else None
        self.register_buffer("codes", codes.contiguous(), persistent=True)
        self.codebooks = nn.Parameter(codebooks.to(compute_dtype).contiguous(), requires_grad=False)
        self.register_buffer("forward_calls", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("forward_tokens", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        batch, seq = input_ids.shape
        flat_ids = input_ids.reshape(-1)
        num_tokens = int(flat_ids.numel())
        self.forward_calls += 1
        self.forward_tokens += batch * seq

        layer_outs = []
        for layer_idx in range(self.num_layers):
            group_outs = []
            for group_idx in range(self.num_groups):
                labels = self.codes[layer_idx, group_idx].index_select(0, flat_ids).to(torch.long)
                sub = torch.zeros(num_tokens, self.group_size, dtype=self.compute_dtype, device=flat_ids.device)
                for stage_idx in range(self.stages):
                    centers = self.codebooks[layer_idx, group_idx, stage_idx]
                    sub = sub + centers.index_select(0, labels[:, stage_idx])
                group_outs.append(sub)
            layer_outs.append(torch.cat(group_outs, dim=-1).view(batch, seq, self.ple_dim))
        out = torch.stack(layer_outs, dim=2)
        return (out * self.embed_scale).reshape(batch, seq, self.num_layers * self.ple_dim)

    def storage_bytes(self) -> dict[str, int]:
        if self.index_storage_bits is None:
            code_bytes = self.codes.numel() * self.codes.element_size()
        else:
            code_bytes = int(math.ceil(self.codes.numel() * self.index_storage_bits / 8))
        out = {
            "codes": code_bytes,
            "codebooks": self.codebooks.numel() * self.codebooks.element_size(),
        }
        out["total"] = sum(out.values())
        return out


@torch.no_grad()
def build_clean_aqlm_ple_from_weight(
    weight_2d: torch.Tensor,
    *,
    num_layers: int,
    ple_dim: int,
    group_size: int,
    num_codes: int,
    stages: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    assignment: str,
    beam_size: int,
    train_tokens: int | None,
    device: torch.device,
    output_dtype: torch.dtype,
    seed: int,
    verbose: bool = True,
) -> CleanAQLMPLEEmbedding:
    if ple_dim % group_size != 0:
        raise ValueError(f"group_size={group_size} must divide ple_dim={ple_dim}")
    vocab_size, packed_dim = weight_2d.shape
    if packed_dim != num_layers * ple_dim:
        raise ValueError(f"bad packed dim: {packed_dim}, expected {num_layers * ple_dim}")
    num_groups = ple_dim // group_size
    if train_tokens is None or int(train_tokens) <= 0 or int(train_tokens) >= vocab_size:
        train_ids_cpu = torch.arange(vocab_size, dtype=torch.long)
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        train_ids_cpu = torch.randperm(vocab_size, generator=gen)[: int(train_tokens)]
    index_storage_bits = max(1, int(math.ceil(math.log2(max(int(num_codes), 2)))))
    code_dtype = torch.int16 if int(num_codes) > 256 else torch.uint8
    codes = torch.empty(num_layers, num_groups, vocab_size, stages, dtype=code_dtype)
    codebooks = torch.empty(num_layers, num_groups, stages, num_codes, group_size, dtype=output_dtype)
    assignment_mode = str(assignment).strip().lower()

    for layer_idx in range(num_layers):
        start_col = layer_idx * ple_dim
        for group_idx in range(num_groups):
            col0 = start_col + group_idx * group_size
            col1 = col0 + group_size
            x_cpu = weight_2d[:, col0:col1].float().contiguous()
            x_train = x_cpu.index_select(0, train_ids_cpu).to(device=device)
            if verbose:
                print(
                    f"clean AQLM layer={layer_idx:02d} group={group_idx:02d} "
                    f"K={num_codes} M={stages} train={int(train_ids_cpu.numel())}",
                    flush=True,
                )
            group_codebooks = train_residual_codebooks(
                x_train,
                num_codes=num_codes,
                stages=stages,
                kmeans_iters=kmeans_iters,
                kmeans_chunk=kmeans_chunk,
                assign_chunk=assign_chunk,
                seed=seed + 100_003 * layer_idx + 7001 * group_idx,
            )
            codebooks[layer_idx, group_idx] = torch.stack(
                [centers.detach().to("cpu", dtype=output_dtype) for centers in group_codebooks],
                dim=0,
            )
            labels_parts = []
            for start in range(0, vocab_size, int(assign_chunk)):
                stop = min(start + int(assign_chunk), vocab_size)
                xb = x_cpu[start:stop].to(device=device)
                if assignment_mode == "beam":
                    labels, _ = assign_beam(
                        xb,
                        group_codebooks,
                        beam_size=int(beam_size),
                        chunk=int(assign_chunk),
                    )
                elif assignment_mode == "greedy":
                    labels, _ = assign_greedy(xb, group_codebooks, chunk=int(assign_chunk))
                else:
                    raise ValueError(f"Unknown assignment={assignment!r}; expected greedy or beam")
                labels_parts.append(labels.detach().to("cpu", dtype=code_dtype))
            codes[layer_idx, group_idx] = torch.cat(labels_parts, dim=0)
            del x_cpu, x_train, group_codebooks, labels_parts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return CleanAQLMPLEEmbedding(
        codes=codes,
        codebooks=codebooks,
        ple_dim=ple_dim,
        embed_scale=math.sqrt(ple_dim),
        compute_dtype=output_dtype,
        index_storage_bits=index_storage_bits,
    )


@torch.no_grad()
def reconstruction_error_report(
    *,
    original_weight_2d: torch.Tensor,
    compressed: CleanAQLMPLEEmbedding,
    num_layers: int,
    ple_dim: int,
    num_sample_tokens: int,
    seed: int,
) -> dict[str, Any]:
    vocab_size = original_weight_2d.shape[0]
    sample = min(int(num_sample_tokens), vocab_size)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    token_ids = torch.randperm(vocab_size, generator=gen)[:sample]
    device = next(compressed.parameters()).device
    original = original_weight_2d.index_select(0, token_ids).float()
    recon = compressed(token_ids.to(device=device).view(1, -1)).detach().cpu().float()
    recon = recon.reshape(sample, num_layers * ple_dim) / float(compressed.embed_scale)
    err = original - recon
    rel_mse = err.square().sum() / original.square().sum().clamp_min(1.0e-12)
    layer_rel = []
    for layer_idx in range(num_layers):
        col0 = layer_idx * ple_dim
        col1 = col0 + ple_dim
        e = err[:, col0:col1]
        t = original[:, col0:col1]
        layer_rel.append(float((e.square().sum() / t.square().sum().clamp_min(1.0e-12)).item()))
    return {
        "sample_tokens": int(sample),
        "rel_mse": float(rel_mse.item()),
        "per_layer_rel_mse_mean": float(sum(layer_rel) / len(layer_rel)),
        "per_layer_rel_mse_max": float(max(layer_rel)),
        "per_layer_rel_mse": layer_rel,
    }


def save_clean_aqlm_payload(path: Path, module: CleanAQLMPLEEmbedding) -> None:
    payload = {
        "format": "clean_aqlm_ple_v1",
        "num_layers": module.num_layers,
        "num_groups": module.num_groups,
        "vocab_size": module.vocab_size,
        "stages": module.stages,
        "num_codes": module.num_codes,
        "group_size": module.group_size,
        "ple_dim": module.ple_dim,
        "embed_scale": module.embed_scale,
        "index_storage_bits": module.index_storage_bits,
        "codes": module.codes.detach().cpu(),
        "codebooks": module.codebooks.detach().cpu(),
    }
    torch.save(payload, path)


def clean_aqlm_from_payload(payload: dict[str, Any], *, compute_dtype: torch.dtype) -> CleanAQLMPLEEmbedding:
    if str(payload.get("format")) != "clean_aqlm_ple_v1":
        raise ValueError(f"Unsupported clean AQLM payload format: {payload.get('format')!r}")
    return CleanAQLMPLEEmbedding(
        codes=payload["codes"],
        codebooks=payload["codebooks"],
        ple_dim=int(payload["ple_dim"]),
        embed_scale=float(payload["embed_scale"]),
        compute_dtype=compute_dtype,
        index_storage_bits=payload.get("index_storage_bits"),
    )


def load_clean_aqlm_payload(path: Path, *, compute_dtype: torch.dtype) -> CleanAQLMPLEEmbedding:
    return clean_aqlm_from_payload(torch.load(path, map_location="cpu", weights_only=False), compute_dtype=compute_dtype)
