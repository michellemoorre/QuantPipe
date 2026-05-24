from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from experiments.ple_sparse_coding.kmeans import gpu_kmeans


def runtime_code_dtype(num_codes: int) -> torch.dtype:
    if int(num_codes) <= 256:
        return torch.uint8
    if int(num_codes) <= 32768:
        return torch.int16
    return torch.int32


def index_bit_width(num_codes: int) -> int:
    return max(1, int(math.ceil(math.log2(max(int(num_codes), 2)))))


def _packed_index_bytes(numel: int, bit_width: int) -> int:
    return int(math.ceil(int(numel) * int(bit_width) / 8))


def _normalize_index_shape(shape: Sequence[int] | torch.Tensor) -> tuple[int, ...]:
    if isinstance(shape, torch.Tensor):
        values = shape.detach().cpu().tolist()
    else:
        values = list(shape)
    if not values:
        raise ValueError("index shape cannot be empty")
    return tuple(int(value) for value in values)


def pack_uint_indices(indices: torch.Tensor, bit_width: int, *, chunk_values: int = 1_048_576) -> torch.Tensor:
    """Pack unsigned integer indices into a little-endian bitstream on CPU."""
    bit_width = int(bit_width)
    if bit_width < 1 or bit_width > 32:
        raise ValueError(f"bit_width must be in [1, 32], got {bit_width}")
    flat = indices.detach().to("cpu").reshape(-1).contiguous()
    count = int(flat.numel())
    if count == 0:
        return torch.empty(0, dtype=torch.uint8)
    min_value = int(flat.min().item())
    max_value = int(flat.max().item())
    if min_value < 0 or max_value >= (1 << bit_width):
        raise ValueError(f"indices exceed {bit_width}-bit range: min={min_value} max={max_value}")

    if bit_width == 8:
        return flat.to(torch.uint8).contiguous()

    import numpy as np

    flat_np = flat.numpy()
    if bit_width == 16:
        return torch.from_numpy(flat_np.astype("<u2", copy=False).view(np.uint8).copy())
    if bit_width == 32:
        return torch.from_numpy(flat_np.astype("<u4", copy=False).view(np.uint8).copy())

    total_bytes = _packed_index_bytes(count, bit_width)
    out = np.zeros(total_bytes, dtype=np.uint8)
    lanes = np.arange(bit_width, dtype=np.uint64)
    chunk_values = max(8, int(chunk_values))
    chunk_values = max(8, (chunk_values // 8) * 8)
    for start in range(0, count, chunk_values):
        stop = min(start + chunk_values, count)
        vals = flat_np[start:stop].astype(np.uint64, copy=False)
        bits = ((vals[:, None] >> lanes[None, :]) & 1).astype(np.uint8, copy=False).reshape(-1)
        packed = np.packbits(bits, bitorder="little")
        byte_start = (start * bit_width) // 8
        out[byte_start : byte_start + packed.size] = packed
    return torch.from_numpy(out)


def unpack_uint_indices(
    packed: torch.Tensor,
    shape: Sequence[int] | torch.Tensor,
    bit_width: int,
    *,
    dtype: torch.dtype = torch.long,
    chunk_values: int = 1_048_576,
) -> torch.Tensor:
    """Unpack a little-endian bitstream created by :func:`pack_uint_indices`."""
    bit_width = int(bit_width)
    if bit_width < 1 or bit_width > 32:
        raise ValueError(f"bit_width must be in [1, 32], got {bit_width}")
    shape_tuple = _normalize_index_shape(shape)
    count = int(math.prod(shape_tuple))
    packed_cpu = packed.detach().to("cpu", dtype=torch.uint8).reshape(-1).contiguous()
    expected = _packed_index_bytes(count, bit_width)
    if int(packed_cpu.numel()) < expected:
        raise ValueError(f"packed stream has {packed_cpu.numel()} bytes, expected at least {expected}")
    packed_cpu = packed_cpu[:expected]
    if count == 0:
        return torch.empty(shape_tuple, dtype=dtype)

    if bit_width == 8:
        return packed_cpu[:count].to(dtype=dtype).reshape(shape_tuple).contiguous()

    import numpy as np

    packed_np = packed_cpu.numpy()
    if bit_width in {16, 32}:
        np_dtype = np.dtype("<u2" if bit_width == 16 else "<u4")
        values = np.frombuffer(packed_np.tobytes(), dtype=np_dtype, count=count).astype(np.int64, copy=False)
        return torch.from_numpy(values.copy()).to(dtype=dtype).reshape(shape_tuple).contiguous()

    out = torch.empty(count, dtype=torch.long)
    lanes = np.arange(bit_width, dtype=np.uint64)
    chunk_values = max(8, int(chunk_values))
    chunk_values = max(8, (chunk_values // 8) * 8)
    for start in range(0, count, chunk_values):
        stop = min(start + chunk_values, count)
        n_values = stop - start
        byte_start = (start * bit_width) // 8
        byte_stop = byte_start + _packed_index_bytes(n_values, bit_width)
        bits = np.unpackbits(packed_np[byte_start:byte_stop], bitorder="little")[: n_values * bit_width]
        values = (bits.reshape(n_values, bit_width).astype(np.uint64, copy=False) << lanes[None, :]).sum(axis=1)
        out[start:stop] = torch.from_numpy(values.astype(np.int64, copy=False))
    return out.to(dtype=dtype).reshape(shape_tuple).contiguous()


def assign_nearest(x: torch.Tensor, centers: torch.Tensor, chunk: int) -> torch.Tensor:
    labels = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    center_norms = centers.square().sum(dim=1)
    for start in range(0, x.shape[0], int(chunk)):
        stop = min(start + int(chunk), x.shape[0])
        xb = x[start:stop]
        distances = xb.square().sum(dim=1, keepdim=True) + center_norms.unsqueeze(0) - 2.0 * (xb @ centers.T)
        labels[start:stop] = distances.argmin(dim=1)
    return labels


def reconstruction_mse(
    x: torch.Tensor,
    recon: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> float:
    row_error = (x - recon).float().square().sum(dim=1)
    if sample_weight is not None:
        weights = sample_weight.to(device=row_error.device, dtype=row_error.dtype).flatten()
        return float((row_error * weights).sum().div(weights.sum().clamp_min(1.0e-12)).item())
    return float(row_error.mean().item())


def _metric_factor(metric: torch.Tensor) -> torch.Tensor:
    if metric.ndim == 1:
        return metric.float().clamp_min(1.0e-8).sqrt()
    if metric.ndim != 2 or int(metric.shape[0]) != int(metric.shape[1]):
        raise ValueError(f"metric must be [D] or [D,D], got {tuple(metric.shape)}")
    metric = 0.5 * (metric.float() + metric.float().T)
    eye = torch.eye(metric.shape[0], dtype=metric.dtype, device=metric.device)
    for jitter in (0.0, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4):
        try:
            return torch.linalg.cholesky(metric + eye * jitter)
        except RuntimeError:
            continue
    eigvals, eigvecs = torch.linalg.eigh(metric)
    eigvals = eigvals.clamp_min(1.0e-6)
    repaired = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T
    return torch.linalg.cholesky(repaired + eye * 1.0e-6)


def _to_metric_space(x: torch.Tensor, factor: torch.Tensor | None) -> torch.Tensor:
    if factor is None:
        return x
    if factor.ndim == 1:
        return x * factor
    return x @ factor


def _metric_centers_to_raw(centers: torch.Tensor, factor: torch.Tensor | None) -> torch.Tensor:
    if factor is None:
        return centers
    if factor.ndim == 1:
        return centers * factor.reciprocal()
    # centers_metric = centers_raw @ factor, so solve factor.T @ centers_raw.T = centers_metric.T.
    return torch.linalg.solve(factor.T, centers.T).T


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


def assign_aqlm(
    x: torch.Tensor,
    codebooks: Sequence[torch.Tensor],
    *,
    assignment: str,
    beam_size: int,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assignment_mode = str(assignment).strip().lower()
    if assignment_mode == "beam":
        return assign_beam(x, codebooks, beam_size=int(beam_size), chunk=int(chunk))
    if assignment_mode == "greedy":
        return assign_greedy(x, codebooks, chunk=int(chunk))
    raise ValueError(f"Unknown assignment={assignment!r}; expected greedy or beam")


def train_residual_codebooks(
    x: torch.Tensor,
    *,
    num_codes: int,
    stages: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    seed: int,
    sample_weight: torch.Tensor | None = None,
    verbose: bool = True,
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
            sample_weight=sample_weight,
            verbose=verbose,
        )
        codebooks.append(centers.contiguous())
        residual = residual - centers[labels]
    return codebooks


def refit_codebooks_fixed_codes(
    x: torch.Tensor,
    codebooks: Sequence[torch.Tensor],
    labels: torch.Tensor,
    recon: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None,
) -> tuple[list[torch.Tensor], torch.Tensor, dict[str, Any]]:
    updated = [centers.clone() for centers in codebooks]
    current_recon = recon.clone()
    stage_dead: list[int] = []
    for stage_idx, centers in enumerate(updated):
        stage_labels = labels[:, stage_idx].to(torch.long)
        old_contribution = centers.index_select(0, stage_labels)
        target = x - current_recon + old_contribution

        new_centers = torch.zeros_like(centers)
        counts = torch.zeros(centers.shape[0], dtype=x.dtype, device=x.device)
        if sample_weight is None:
            new_centers.index_add_(0, stage_labels, target)
            counts.index_add_(0, stage_labels, torch.ones(x.shape[0], dtype=x.dtype, device=x.device))
        else:
            weights = sample_weight.to(device=x.device, dtype=x.dtype).flatten()
            new_centers.index_add_(0, stage_labels, target * weights.unsqueeze(1))
            counts.index_add_(0, stage_labels, weights)

        nonempty = counts > 0
        new_centers[nonempty] = new_centers[nonempty] / counts[nonempty].unsqueeze(1)
        dead = int((~nonempty).sum().item())
        stage_dead.append(dead)
        if dead:
            new_centers[~nonempty] = centers[~nonempty]
        new_contribution = new_centers.index_select(0, stage_labels)
        current_recon = current_recon - old_contribution + new_contribution
        updated[stage_idx] = new_centers.contiguous()
    return updated, current_recon, {
        "dead_codes_by_stage": stage_dead,
        "dead_codes_total": int(sum(stage_dead)),
    }


def optimize_aqlm_codebooks(
    x: torch.Tensor,
    codebooks: Sequence[torch.Tensor],
    *,
    iters: int,
    assignment: str,
    beam_size: int,
    assign_chunk: int,
    sample_weight: torch.Tensor | None = None,
    verbose: bool = True,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    optimized = [centers.contiguous() for centers in codebooks]
    stats: list[dict[str, Any]] = []
    for iter_idx in range(int(iters)):
        labels, recon = assign_aqlm(
            x,
            optimized,
            assignment=assignment,
            beam_size=beam_size,
            chunk=int(assign_chunk),
        )
        before = reconstruction_mse(x, recon, sample_weight)
        optimized, recon, refit_stats = refit_codebooks_fixed_codes(
            x,
            optimized,
            labels,
            recon,
            sample_weight=sample_weight,
        )
        labels, recon = assign_aqlm(
            x,
            optimized,
            assignment=assignment,
            beam_size=beam_size,
            chunk=int(assign_chunk),
        )
        after = reconstruction_mse(x, recon, sample_weight)
        row = {
            "iter": int(iter_idx + 1),
            "train_mse_before": before,
            "train_mse_after": after,
            **refit_stats,
        }
        stats.append(row)
        if verbose:
            print(
                "  aqlm-refit "
                f"iter={iter_idx + 1:02d}/{int(iters)} "
                f"mse_before={before:.6e} mse_after={after:.6e} "
                f"dead={refit_stats['dead_codes_total']}",
                flush=True,
            )
    return optimized, stats


class DensePLEEmbedding(nn.Module):
    """Dense PLE embedding with the same output scaling as Gemma's PLE table."""

    def __init__(self, *, weight: torch.Tensor, embed_scale: float, compute_dtype: torch.dtype) -> None:
        super().__init__()
        self.embed_scale = float(embed_scale)
        self.compute_dtype = compute_dtype
        self.weight = nn.Parameter(weight.to(compute_dtype).contiguous(), requires_grad=False)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        return torch.nn.functional.embedding(input_ids, self.weight) * self.embed_scale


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
        fit_stats: dict[str, Any] | None = None,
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
        codes = codes.to(runtime_code_dtype(num_codes))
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
        self.fit_stats = fit_stats or {}
        self.register_buffer("codes", codes.contiguous(), persistent=True)
        self.register_buffer("codebooks", codebooks.to(compute_dtype).contiguous(), persistent=True)
        self.register_buffer("forward_calls", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("forward_tokens", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        batch, seq = input_ids.shape
        flat_ids = input_ids.reshape(-1)
        num_tokens = int(flat_ids.numel())
        self.forward_calls += 1
        self.forward_tokens += batch * seq

        out = torch.empty(
            num_tokens,
            self.num_layers,
            self.ple_dim,
            dtype=self.compute_dtype,
            device=flat_ids.device,
        )
        for layer_idx in range(self.num_layers):
            for group_idx in range(self.num_groups):
                col0 = group_idx * self.group_size
                col1 = col0 + self.group_size
                labels = self.codes[layer_idx, group_idx].index_select(0, flat_ids).to(torch.long)
                sub = out[:, layer_idx, col0:col1]
                sub.zero_()
                for stage_idx in range(self.stages):
                    centers = self.codebooks[layer_idx, group_idx, stage_idx]
                    sub = sub + centers.index_select(0, labels[:, stage_idx])
                out[:, layer_idx, col0:col1] = sub
        return (out * self.embed_scale).reshape(batch, seq, self.num_layers * self.ple_dim)

    def storage_bytes(self) -> dict[str, int]:
        if self.index_storage_bits is None:
            code_bytes = self.codes.numel() * self.codes.element_size()
        else:
            code_bytes = _packed_index_bytes(self.codes.numel(), self.index_storage_bits)
        runtime_code_bytes = self.codes.numel() * self.codes.element_size()
        codebook_bytes = self.codebooks.numel() * self.codebooks.element_size()
        out = {
            "codes": code_bytes,
            "codes_packed": code_bytes,
            "codes_runtime_unpacked": runtime_code_bytes,
            "codebooks": codebook_bytes,
        }
        out["total"] = code_bytes + codebook_bytes
        out["runtime_unpacked_total"] = runtime_code_bytes + codebook_bytes
        return out

    @torch.no_grad()
    def materialize_weight(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
        token_chunk: int = 4096,
    ) -> torch.Tensor:
        chunks = []
        for start in range(0, self.vocab_size, int(token_chunk)):
            stop = min(start + int(token_chunk), self.vocab_size)
            token_ids = torch.arange(start, stop, dtype=torch.long, device=device).view(1, -1)
            out = self(token_ids).reshape(stop - start, self.num_layers * self.ple_dim)
            chunks.append((out / self.embed_scale).to("cpu", dtype=dtype))
        return torch.cat(chunks, dim=0).contiguous()

    @torch.no_grad()
    def to_dense_embedding(
        self,
        *,
        dtype: torch.dtype,
        device: torch.device,
        token_chunk: int = 4096,
    ) -> DensePLEEmbedding:
        weight = self.materialize_weight(dtype=dtype, device=device, token_chunk=token_chunk)
        return DensePLEEmbedding(weight=weight, embed_scale=self.embed_scale, compute_dtype=dtype).to(device)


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
    train_token_ids: torch.Tensor | None = None,
    row_weights: torch.Tensor | None = None,
    train_token_source: str = "random",
    aqlm_refit_iters: int = 0,
    objective_weights: torch.Tensor | None = None,
    embed_scale: float | None = None,
) -> CleanAQLMPLEEmbedding:
    if ple_dim % group_size != 0:
        raise ValueError(f"group_size={group_size} must divide ple_dim={ple_dim}")
    vocab_size, packed_dim = weight_2d.shape
    if packed_dim != num_layers * ple_dim:
        raise ValueError(f"bad packed dim: {packed_dim}, expected {num_layers * ple_dim}")
    num_groups = ple_dim // group_size
    objective_weights_cpu = None
    if objective_weights is not None:
        expected_diag = (num_layers, num_groups, group_size)
        expected_full = (num_layers, num_groups, group_size, group_size)
        if tuple(objective_weights.shape) not in {expected_diag, expected_full}:
            raise ValueError(
                f"objective_weights shape {tuple(objective_weights.shape)} must be "
                f"{expected_diag} or {expected_full}"
            )
        objective_weights_cpu = objective_weights.detach().to("cpu", dtype=torch.float32)
        if objective_weights_cpu.ndim == 3:
            objective_weights_cpu = objective_weights_cpu.clamp_min(1.0e-8)
    train_source = str(train_token_source).strip().lower()
    if train_token_ids is not None:
        train_ids_cpu = train_token_ids.detach().to("cpu", dtype=torch.long).flatten().unique(sorted=True)
        if int(train_ids_cpu.numel()) <= 0:
            raise ValueError("train_token_ids is empty")
        if int(train_ids_cpu.min().item()) < 0 or int(train_ids_cpu.max().item()) >= int(vocab_size):
            raise ValueError("train_token_ids contains ids outside the vocabulary")
        if train_tokens is not None and int(train_tokens) > 0 and int(train_ids_cpu.numel()) > int(train_tokens):
            if row_weights is not None:
                weights_cpu = row_weights.detach().to("cpu", dtype=torch.float32).flatten()
                ranked = weights_cpu.index_select(0, train_ids_cpu).argsort(descending=True)[: int(train_tokens)]
                train_ids_cpu = train_ids_cpu.index_select(0, ranked).sort().values
            else:
                train_ids_cpu = train_ids_cpu[: int(train_tokens)]
    elif row_weights is not None and train_source in {"positive_weight", "nonzero_weight", "weighted"}:
        weights_cpu = row_weights.detach().to("cpu", dtype=torch.float32).flatten()
        baseline = float(weights_cpu.min().item())
        train_ids_cpu = torch.nonzero(weights_cpu > baseline + 1.0e-12, as_tuple=False).flatten().to(torch.long)
        if int(train_ids_cpu.numel()) <= 0:
            train_ids_cpu = torch.arange(vocab_size, dtype=torch.long)
        if train_tokens is not None and int(train_tokens) > 0 and int(train_ids_cpu.numel()) > int(train_tokens):
            ranked = weights_cpu.index_select(0, train_ids_cpu).argsort(descending=True)[: int(train_tokens)]
            train_ids_cpu = train_ids_cpu.index_select(0, ranked).sort().values
    elif train_tokens is None or int(train_tokens) <= 0 or int(train_tokens) >= vocab_size:
        train_ids_cpu = torch.arange(vocab_size, dtype=torch.long)
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        train_ids_cpu = torch.randperm(vocab_size, generator=gen)[: int(train_tokens)]
    index_storage_bits = index_bit_width(int(num_codes))
    code_dtype = runtime_code_dtype(int(num_codes))
    codes = torch.empty(num_layers, num_groups, vocab_size, stages, dtype=code_dtype)
    codebooks = torch.empty(num_layers, num_groups, stages, num_codes, group_size, dtype=output_dtype)
    assignment_mode = str(assignment).strip().lower()
    train_sample_weight = None
    if row_weights is not None:
        weights_cpu = row_weights.detach().to("cpu", dtype=torch.float32).flatten()
        if int(weights_cpu.numel()) != int(vocab_size):
            raise ValueError(f"row_weights has {weights_cpu.numel()} entries, expected vocab_size={vocab_size}")
        train_sample_weight = weights_cpu.index_select(0, train_ids_cpu).to(device=device)
    refit_summary: list[dict[str, float | int]] = [
        {
            "iter": int(iter_idx + 1),
            "groups": 0,
            "train_mse_before_sum": 0.0,
            "train_mse_after_sum": 0.0,
            "train_mse_after_max": 0.0,
            "dead_codes_total": 0,
        }
        for iter_idx in range(max(0, int(aqlm_refit_iters)))
    ]

    for layer_idx in range(num_layers):
        start_col = layer_idx * ple_dim
        for group_idx in range(num_groups):
            col0 = start_col + group_idx * group_size
            col1 = col0 + group_size
            x_cpu = weight_2d[:, col0:col1].float().contiguous()
            metric_factor = None
            if objective_weights_cpu is not None:
                metric_factor = _metric_factor(objective_weights_cpu[layer_idx, group_idx].to(device=device))
            x_train = x_cpu.index_select(0, train_ids_cpu).to(device=device)
            x_train = _to_metric_space(x_train, metric_factor)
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
                sample_weight=train_sample_weight,
                verbose=verbose,
            )
            if int(aqlm_refit_iters) > 0:
                group_codebooks, _refit_stats = optimize_aqlm_codebooks(
                    x_train,
                    group_codebooks,
                    iters=int(aqlm_refit_iters),
                    assignment=assignment_mode,
                    beam_size=int(beam_size),
                    assign_chunk=int(assign_chunk),
                    sample_weight=train_sample_weight,
                    verbose=verbose,
                )
                for row in _refit_stats:
                    iter_index = int(row["iter"]) - 1
                    if 0 <= iter_index < len(refit_summary):
                        summary = refit_summary[iter_index]
                        summary["groups"] = int(summary["groups"]) + 1
                        summary["train_mse_before_sum"] = float(summary["train_mse_before_sum"]) + float(
                            row["train_mse_before"]
                        )
                        summary["train_mse_after_sum"] = float(summary["train_mse_after_sum"]) + float(
                            row["train_mse_after"]
                        )
                        summary["train_mse_after_max"] = max(
                            float(summary["train_mse_after_max"]),
                            float(row["train_mse_after"]),
                        )
                        summary["dead_codes_total"] = int(summary["dead_codes_total"]) + int(
                            row["dead_codes_total"]
                        )
            if metric_factor is None:
                raw_group_codebooks = group_codebooks
            else:
                raw_group_codebooks = [_metric_centers_to_raw(centers, metric_factor) for centers in group_codebooks]
            codebooks[layer_idx, group_idx] = torch.stack(
                [centers.detach().to("cpu", dtype=output_dtype) for centers in raw_group_codebooks],
                dim=0,
            )
            labels_parts = []
            for start in range(0, vocab_size, int(assign_chunk)):
                stop = min(start + int(assign_chunk), vocab_size)
                xb = x_cpu[start:stop].to(device=device)
                xb = _to_metric_space(xb, metric_factor)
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
            del x_cpu, x_train, group_codebooks, raw_group_codebooks, labels_parts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    refit_stats: list[dict[str, float | int]] = []
    for row in refit_summary:
        groups = max(1, int(row["groups"]))
        before_mean = float(row["train_mse_before_sum"]) / groups
        after_mean = float(row["train_mse_after_sum"]) / groups
        refit_stats.append(
            {
                "iter": int(row["iter"]),
                "groups": int(row["groups"]),
                "train_mse_before_mean": before_mean,
                "train_mse_after_mean": after_mean,
                "train_mse_delta_mean": after_mean - before_mean,
                "train_mse_after_max": float(row["train_mse_after_max"]),
                "dead_codes_total": int(row["dead_codes_total"]),
            }
        )

    return CleanAQLMPLEEmbedding(
        codes=codes,
        codebooks=codebooks,
        ple_dim=ple_dim,
        embed_scale=math.sqrt(ple_dim) if embed_scale is None else float(embed_scale),
        compute_dtype=output_dtype,
        index_storage_bits=index_storage_bits,
        fit_stats={
            "train_tokens": int(train_ids_cpu.numel()),
            "aqlm_refit_iters": int(aqlm_refit_iters),
            "alternating_refit": refit_stats,
        },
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
    objective_weights: torch.Tensor | None = None,
) -> dict[str, Any]:
    vocab_size = original_weight_2d.shape[0]
    sample = min(int(num_sample_tokens), vocab_size)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    token_ids = torch.randperm(vocab_size, generator=gen)[:sample]
    device = compressed.codebooks.device
    original = original_weight_2d.index_select(0, token_ids).float()
    recon = compressed(token_ids.to(device=device).view(1, -1)).detach().cpu().float()
    recon = recon.reshape(sample, num_layers * ple_dim) / float(compressed.embed_scale)
    err = original - recon
    rel_mse = err.square().sum() / original.square().sum().clamp_min(1.0e-12)
    layer_rel = []
    layer_weighted_rel = []
    weights_flat = None
    metric_blocks = None
    if objective_weights is not None:
        weights = objective_weights.detach().to("cpu", dtype=torch.float32)
        if weights.ndim == 4 and int(weights.shape[0]) == num_layers and int(weights.shape[2]) == int(weights.shape[3]):
            metric_blocks = weights
            if int(weights.shape[1]) * int(weights.shape[2]) != int(ple_dim):
                raise ValueError(
                    f"objective metric shape {tuple(objective_weights.shape)} is incompatible with "
                    f"{(num_layers, ple_dim)}"
                )
        elif weights.ndim == 3 and int(weights.shape[0]) == num_layers and int(weights.numel()) == num_layers * ple_dim:
            weights = weights.reshape(num_layers, ple_dim)
            weights_flat = weights.reshape(1, num_layers * ple_dim).clamp_min(1.0e-8)
        elif tuple(weights.shape) == (num_layers, ple_dim):
            weights_flat = weights.reshape(1, num_layers * ple_dim).clamp_min(1.0e-8)
        else:
            raise ValueError(
                f"objective_weights shape {tuple(objective_weights.shape)} is incompatible with "
                f"{(num_layers, ple_dim)} or full group metrics"
            )
    for layer_idx in range(num_layers):
        col0 = layer_idx * ple_dim
        col1 = col0 + ple_dim
        e = err[:, col0:col1]
        t = original[:, col0:col1]
        layer_rel.append(float((e.square().sum() / t.square().sum().clamp_min(1.0e-12)).item()))
        if weights_flat is not None:
            w = weights_flat[:, col0:col1]
            layer_weighted_rel.append(
                float(((e.square() * w).sum() / (t.square() * w).sum().clamp_min(1.0e-12)).item())
            )
        elif metric_blocks is not None:
            group_size = int(metric_blocks.shape[2])
            num_groups = int(metric_blocks.shape[1])
            e_blocks = e.reshape(sample, num_groups, group_size)
            t_blocks = t.reshape(sample, num_groups, group_size)
            g_blocks = metric_blocks[layer_idx]
            err_metric = torch.einsum("ngd,gde,nge->", e_blocks, g_blocks, e_blocks)
            tgt_metric = torch.einsum("ngd,gde,nge->", t_blocks, g_blocks, t_blocks)
            layer_weighted_rel.append(float((err_metric / tgt_metric.clamp_min(1.0e-12)).item()))
    report = {
        "sample_tokens": int(sample),
        "rel_mse": float(rel_mse.item()),
        "per_layer_rel_mse_mean": float(sum(layer_rel) / len(layer_rel)),
        "per_layer_rel_mse_max": float(max(layer_rel)),
        "per_layer_rel_mse": layer_rel,
    }
    if weights_flat is not None:
        weighted_rel_mse = (err.square() * weights_flat).sum() / (original.square() * weights_flat).sum().clamp_min(
            1.0e-12
        )
        report.update(
            {
                "objective_weighted_rel_mse": float(weighted_rel_mse.item()),
                "objective_weighted_per_layer_rel_mse_mean": float(sum(layer_weighted_rel) / len(layer_weighted_rel)),
                "objective_weighted_per_layer_rel_mse_max": float(max(layer_weighted_rel)),
                "objective_weighted_per_layer_rel_mse": layer_weighted_rel,
            }
        )
    elif metric_blocks is not None:
        group_size = int(metric_blocks.shape[2])
        num_groups = int(metric_blocks.shape[1])
        err_blocks = err.reshape(sample, num_layers, num_groups, group_size)
        orig_blocks = original.reshape(sample, num_layers, num_groups, group_size)
        weighted_err = torch.einsum("nlgd,lgde,nlge->", err_blocks, metric_blocks, err_blocks)
        weighted_orig = torch.einsum("nlgd,lgde,nlge->", orig_blocks, metric_blocks, orig_blocks)
        report.update(
            {
                "objective_weighted_rel_mse": float((weighted_err / weighted_orig.clamp_min(1.0e-12)).item()),
                "objective_weighted_per_layer_rel_mse_mean": float(sum(layer_weighted_rel) / len(layer_weighted_rel)),
                "objective_weighted_per_layer_rel_mse_max": float(max(layer_weighted_rel)),
                "objective_weighted_per_layer_rel_mse": layer_weighted_rel,
            }
        )
    return report


def save_clean_aqlm_payload(path: Path, module: CleanAQLMPLEEmbedding) -> None:
    bit_width = module.index_storage_bits or index_bit_width(module.num_codes)
    packed_codes = pack_uint_indices(module.codes, bit_width)
    payload = {
        "format": "clean_aqlm_ple_v2",
        "num_layers": module.num_layers,
        "num_groups": module.num_groups,
        "vocab_size": module.vocab_size,
        "stages": module.stages,
        "num_codes": module.num_codes,
        "group_size": module.group_size,
        "ple_dim": module.ple_dim,
        "embed_scale": module.embed_scale,
        "index_storage_bits": bit_width,
        "codes_shape": tuple(int(value) for value in module.codes.shape),
        "codes_packed": packed_codes,
        "codebooks": module.codebooks.detach().cpu(),
        "storage_bytes": module.storage_bytes(),
        "fit_stats": getattr(module, "fit_stats", None),
    }
    torch.save(payload, path)


def clean_aqlm_from_payload(payload: dict[str, Any], *, compute_dtype: torch.dtype) -> CleanAQLMPLEEmbedding:
    payload_format = str(payload.get("format"))
    if payload_format == "clean_aqlm_ple_v1":
        codes = payload["codes"]
    elif payload_format == "clean_aqlm_ple_v2":
        codes = unpack_uint_indices(
            payload["codes_packed"],
            payload["codes_shape"],
            int(payload["index_storage_bits"]),
            dtype=runtime_code_dtype(int(payload["num_codes"])),
        )
    else:
        raise ValueError(f"Unsupported clean AQLM payload format: {payload.get('format')!r}")
    return CleanAQLMPLEEmbedding(
        codes=codes,
        codebooks=payload["codebooks"],
        ple_dim=int(payload["ple_dim"]),
        embed_scale=float(payload["embed_scale"]),
        compute_dtype=compute_dtype,
        index_storage_bits=payload.get("index_storage_bits"),
        fit_stats=payload.get("fit_stats"),
    )


def load_clean_aqlm_payload(path: Path, *, compute_dtype: torch.dtype) -> CleanAQLMPLEEmbedding:
    return clean_aqlm_from_payload(torch.load(path, map_location="cpu", weights_only=False), compute_dtype=compute_dtype)
