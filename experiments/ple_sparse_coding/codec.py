from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Optional, Sequence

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


def _pack_int4_signed(codes: torch.Tensor) -> torch.Tensor:
    width = int(codes.shape[-1])
    if width % 2:
        codes = torch.cat([codes, torch.zeros_like(codes[..., :1])], dim=-1)
    encoded = (codes.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    high = encoded[..., 0::2]
    low = encoded[..., 1::2]
    return ((high << 4) | low).contiguous()


def unpack_int4_signed(packed: torch.Tensor, width: int) -> torch.Tensor:
    unsigned = unpack_uint4(packed)[..., :width]
    return unsigned.to(torch.int8) - 8


@torch.no_grad()
def quantize_int4_symmetric_groupwise(
    values: torch.Tensor,
    group_size: int,
    *,
    scale_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric signed int4 quantization along the last dimension."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    orig_shape = values.shape
    width = int(orig_shape[-1])
    num_groups = math.ceil(width / group_size)
    padded_width = num_groups * group_size
    if padded_width != width:
        pad = torch.zeros(*orig_shape[:-1], padded_width - width, dtype=values.dtype, device=values.device)
        values = torch.cat([values, pad], dim=-1)
    grouped = values.reshape(*orig_shape[:-1], num_groups, group_size)

    qmax = 8.0
    scales = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) / qmax
    codes = torch.round(grouped / scales).clamp(-8.0, 7.0)
    for _ in range(max(0, int(scale_iters))):
        numerator = (grouped * codes).sum(dim=-1, keepdim=True)
        denominator = codes.square().sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        scales = (numerator / denominator).abs().clamp_min(1.0e-8)
        codes = torch.round(grouped / scales).clamp(-8.0, 7.0)

    packed = _pack_int4_signed(codes.reshape(*orig_shape[:-1], padded_width).to(torch.int8))
    return packed, scales.squeeze(-1).contiguous()


def dequantize_int4_symmetric_groupwise(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int,
    width: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    num_groups = int(scales.shape[-1])
    padded_width = num_groups * group_size
    codes = unpack_int4_signed(packed, padded_width).to(dtype)
    rows = codes.shape[:-1]
    grouped = codes.view(*rows, num_groups, group_size)
    deq = grouped * scales.to(dtype).unsqueeze(-1)
    return deq.view(*rows, padded_width)[..., :width]


def pack_indices_14bit(indices: torch.Tensor) -> torch.Tensor:
    """Pack unsigned atom indices into a little-endian 14-bit stream.

    Four 14-bit values are packed into seven bytes. This is the exact format
    needed for K=16384 dictionaries.
    """
    flat = indices.detach().to("cpu", dtype=torch.int64).reshape(-1).contiguous()
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.uint8)
    min_value = int(flat.min().item())
    max_value = int(flat.max().item())
    if min_value < 0 or max_value >= (1 << 14):
        raise ValueError(f"indices must be in [0, 16383], got min={min_value} max={max_value}")
    pad = (-flat.numel()) % 4
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype)], dim=0)
    grouped = flat.view(-1, 4)
    words = (
        grouped[:, 0]
        | (grouped[:, 1] << 14)
        | (grouped[:, 2] << 28)
        | (grouped[:, 3] << 42)
    )
    shifts = torch.arange(7, dtype=torch.int64).mul_(8)
    return ((words.unsqueeze(1) >> shifts.unsqueeze(0)) & 0xFF).to(torch.uint8).reshape(-1).contiguous()


def unpack_indices_14bit(packed: torch.Tensor, *, count: int) -> torch.Tensor:
    """Unpack a little-endian 14-bit index stream produced by pack_indices_14bit."""
    count = int(count)
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if count == 0:
        return torch.empty(0, dtype=torch.int64)
    packed_cpu = packed.detach().to("cpu", dtype=torch.uint8).reshape(-1).contiguous()
    groups = math.ceil(count / 4)
    expected_bytes = groups * 7
    if packed_cpu.numel() < expected_bytes:
        raise ValueError(f"packed stream has {packed_cpu.numel()} bytes, expected at least {expected_bytes}")
    packed_cpu = packed_cpu[:expected_bytes].view(groups, 7).to(torch.int64)
    shifts = torch.arange(7, dtype=torch.int64).mul_(8)
    words = (packed_cpu << shifts.unsqueeze(0)).sum(dim=1)
    values = torch.stack(
        [
            words & 0x3FFF,
            (words >> 14) & 0x3FFF,
            (words >> 28) & 0x3FFF,
            (words >> 42) & 0x3FFF,
        ],
        dim=1,
    ).reshape(-1)
    return values[:count].contiguous()


def _indices_shape_tuple(shape: Any) -> tuple[int, int, int, int]:
    if isinstance(shape, torch.Tensor):
        values = shape.detach().cpu().tolist()
    else:
        values = list(shape)
    if len(values) != 4:
        raise ValueError(f"indices_shape must have 4 values, got {values}")
    return tuple(int(value) for value in values)  # type: ignore[return-value]


def flatten_active_indices(
    indices: torch.Tensor,
    num_sparse_by_support_block: Optional[Sequence[int] | torch.Tensor],
) -> torch.Tensor:
    """Flatten only deploy-active support entries, dropping padded schedule slots."""
    indices_cpu = indices.detach().to("cpu")
    if num_sparse_by_support_block is None:
        return indices_cpu.reshape(-1).contiguous()
    schedule = [int(value) for value in (
        num_sparse_by_support_block.detach().cpu().tolist()
        if isinstance(num_sparse_by_support_block, torch.Tensor)
        else num_sparse_by_support_block
    )]
    if len(schedule) != indices_cpu.shape[0]:
        raise ValueError(f"schedule length {len(schedule)} does not match support blocks {indices_cpu.shape[0]}")
    parts = []
    max_sparse = int(indices_cpu.shape[-1])
    for block_idx, active_sparse in enumerate(schedule):
        if active_sparse < 0 or active_sparse > max_sparse:
            raise ValueError(f"bad active sparse count {active_sparse} for block {block_idx}")
        parts.append(indices_cpu[block_idx, :, :, :active_sparse].reshape(-1))
    if not parts:
        return torch.empty(0, dtype=indices_cpu.dtype)
    return torch.cat(parts, dim=0).contiguous()


def restore_active_indices(
    flat_indices: torch.Tensor,
    *,
    indices_shape: Sequence[int] | torch.Tensor,
    num_sparse_by_support_block: Optional[Sequence[int] | torch.Tensor],
) -> torch.Tensor:
    """Restore the padded runtime indices tensor from deploy-active flattened ids."""
    shape = _indices_shape_tuple(indices_shape)
    out = torch.zeros(shape, dtype=torch.int64)
    flat = flat_indices.detach().to("cpu", dtype=torch.int64).reshape(-1)
    if num_sparse_by_support_block is None:
        expected = int(math.prod(shape))
        if flat.numel() != expected:
            raise ValueError(f"flat index count {flat.numel()} does not match expected {expected}")
        return flat.view(shape).contiguous()
    schedule = [int(value) for value in (
        num_sparse_by_support_block.detach().cpu().tolist()
        if isinstance(num_sparse_by_support_block, torch.Tensor)
        else num_sparse_by_support_block
    )]
    if len(schedule) != shape[0]:
        raise ValueError(f"schedule length {len(schedule)} does not match support blocks {shape[0]}")
    offset = 0
    _, groups, vocab_size, max_sparse = shape
    for block_idx, active_sparse in enumerate(schedule):
        if active_sparse < 0 or active_sparse > max_sparse:
            raise ValueError(f"bad active sparse count {active_sparse} for block {block_idx}")
        count = groups * vocab_size * active_sparse
        out[block_idx, :, :, :active_sparse] = flat[offset : offset + count].view(groups, vocab_size, active_sparse)
        offset += count
    if offset != flat.numel():
        raise ValueError(f"unused packed index values: consumed {offset}, total {flat.numel()}")
    return out.contiguous()


def _schedule_list(
    num_sparse_by_support_block: Optional[Sequence[int] | torch.Tensor],
) -> Optional[list[int]]:
    if num_sparse_by_support_block is None:
        return None
    if isinstance(num_sparse_by_support_block, torch.Tensor):
        return [int(value) for value in num_sparse_by_support_block.detach().cpu().tolist()]
    return [int(value) for value in num_sparse_by_support_block]


def _layer_block_span(block_idx: int, *, support_block_layers: int, num_layers: int) -> tuple[int, int]:
    block_start = int(block_idx) * int(support_block_layers)
    block_stop = min(block_start + int(support_block_layers), int(num_layers))
    return block_start, block_stop


def _active_scheduled_width(sparse_count: int, *, mode: str, group_size: Optional[int] = None) -> int:
    if mode == "values":
        return int(sparse_count)
    if mode == "q4":
        return int(math.ceil(int(sparse_count) / 2))
    if mode == "scale":
        if group_size is None:
            raise ValueError("group_size is required for scheduled scale packing")
        return int(math.ceil(int(sparse_count) / int(group_size)))
    raise ValueError(f"unknown scheduled width mode {mode!r}")


def flatten_active_scheduled_tensor(
    tensor: torch.Tensor,
    *,
    num_sparse_by_support_block: Optional[Sequence[int] | torch.Tensor],
    support_block_layers: int,
    mode: str,
    group_size: Optional[int] = None,
) -> torch.Tensor:
    """Flatten deploy-active per-layer coefficient payload entries.

    The runtime module keeps padded [num_layers, groups, vocab, max_width]
    tensors. For variable support schedules, only the prefix corresponding to
    each support block is used. This helper serializes only those active
    prefixes so torch payload size matches storage accounting.
    """
    schedule = _schedule_list(num_sparse_by_support_block)
    if schedule is None:
        return tensor.detach().cpu().reshape(-1).contiguous()
    tensor_cpu = tensor.detach().cpu()
    if tensor_cpu.ndim != 4:
        raise ValueError(f"scheduled tensor must be rank-4 [L,G,V,W], got {tuple(tensor_cpu.shape)}")
    num_layers = int(tensor_cpu.shape[0])
    parts = []
    for block_idx, sparse_count in enumerate(schedule):
        start, stop = _layer_block_span(block_idx, support_block_layers=support_block_layers, num_layers=num_layers)
        active_width = _active_scheduled_width(sparse_count, mode=mode, group_size=group_size)
        if active_width > int(tensor_cpu.shape[-1]):
            raise ValueError(
                f"active width {active_width} exceeds tensor width {int(tensor_cpu.shape[-1])} "
                f"for block {block_idx}"
            )
        if stop > start and active_width:
            parts.append(tensor_cpu[start:stop, :, :, :active_width].reshape(-1))
    if not parts:
        return torch.empty(0, dtype=tensor_cpu.dtype)
    return torch.cat(parts, dim=0).contiguous()


def restore_active_scheduled_tensor(
    flat: torch.Tensor,
    *,
    tensor_shape: Sequence[int] | torch.Tensor,
    num_sparse_by_support_block: Optional[Sequence[int] | torch.Tensor],
    support_block_layers: int,
    mode: str,
    group_size: Optional[int] = None,
    fill_value: int | float = 0,
) -> torch.Tensor:
    """Restore a padded runtime coefficient tensor from active payload values."""
    shape = tuple(int(value) for value in (
        tensor_shape.detach().cpu().tolist() if isinstance(tensor_shape, torch.Tensor) else tensor_shape
    ))
    if len(shape) != 4:
        raise ValueError(f"scheduled tensor shape must have 4 values, got {shape}")
    flat_cpu = flat.detach().cpu().reshape(-1).contiguous()
    out = torch.full(shape, fill_value, dtype=flat_cpu.dtype)
    schedule = _schedule_list(num_sparse_by_support_block)
    if schedule is None:
        expected = int(math.prod(shape))
        if flat_cpu.numel() != expected:
            raise ValueError(f"flat tensor count {flat_cpu.numel()} does not match expected {expected}")
        return flat_cpu.view(shape).contiguous()
    offset = 0
    num_layers, num_groups, vocab_size, _ = shape
    for block_idx, sparse_count in enumerate(schedule):
        start, stop = _layer_block_span(block_idx, support_block_layers=support_block_layers, num_layers=num_layers)
        active_width = _active_scheduled_width(sparse_count, mode=mode, group_size=group_size)
        count = max(stop - start, 0) * num_groups * vocab_size * active_width
        if count:
            out[start:stop, :, :, :active_width] = flat_cpu[offset : offset + count].view(
                stop - start,
                num_groups,
                vocab_size,
                active_width,
            )
        offset += count
    if offset != flat_cpu.numel():
        raise ValueError(f"unused scheduled tensor values: consumed {offset}, total {flat_cpu.numel()}")
    return out.contiguous()


def make_dct_basis(
    width: int,
    *,
    start: int = 0,
    stop: int | None = None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return orthonormal DCT-II rows over a PLE sub-vector dimension."""
    start = int(start)
    stop = width if stop is None else int(stop)
    if start < 0 or stop < start or stop > width:
        raise ValueError(f"bad DCT row range start={start} stop={stop} width={width}")
    n = torch.arange(width, device=device, dtype=torch.float32)
    rows = []
    for k in range(start, stop):
        if k == 0:
            row = torch.full((width,), 1.0 / math.sqrt(width), device=device, dtype=torch.float32)
        else:
            row = torch.cos(math.pi * (n + 0.5) * k / width) * math.sqrt(2.0 / width)
        rows.append(row)
    if not rows:
        return torch.empty(0, width, device=device, dtype=dtype)
    return torch.stack(rows, dim=0).to(dtype=dtype)


def make_fixed_basis(kind: str, width: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    """Return an orthonormal fixed basis over the PLE sub-vector dimension."""
    resolved = (kind or "none").strip().lower()
    if resolved in {"", "none", "off", "false"}:
        return None
    if resolved == "dc":
        num_basis = 1
    elif resolved.startswith("dct"):
        suffix = resolved[3:]
        num_basis = int(suffix) if suffix else 4
    else:
        raise ValueError(f"Unknown fixed_basis={kind!r}; expected none, dc, dct<N>.")
    if num_basis <= 0 or num_basis > width:
        raise ValueError(f"fixed_basis {kind!r} is invalid for width={width}")
    return make_dct_basis(width, start=0, stop=num_basis, device=device, dtype=dtype)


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
    sample_weight: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain Lloyd k-means on rows of x. Returns centers and labels."""
    if x.shape[0] < num_codes:
        raise ValueError(f"Need at least {num_codes} rows for k-means, got {x.shape[0]}")
    generator = torch.Generator(device=x.device).manual_seed(seed)
    if sample_weight is not None:
        sample_weight = sample_weight.to(device=x.device, dtype=x.dtype).flatten()
        if sample_weight.numel() != x.shape[0]:
            raise ValueError(f"sample_weight has {sample_weight.numel()} rows, expected {x.shape[0]}")
        sample_weight = sample_weight.clamp_min(1.0e-8)
        init_idx = torch.multinomial(sample_weight, num_codes, replacement=False, generator=generator)
    else:
        init_idx = torch.randperm(x.shape[0], generator=generator, device=x.device)[:num_codes]
    centers = x[init_idx].clone()
    prev_labels = None

    for iteration in range(n_iter):
        labels = _assign_labels_gpu(x, centers, chunk)
        new_centers = torch.zeros_like(centers)
        counts = torch.zeros(num_codes, dtype=x.dtype, device=x.device)
        if sample_weight is None:
            row_weight = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        else:
            row_weight = sample_weight
        new_centers.index_add_(0, labels, x * row_weight.unsqueeze(1))
        counts.index_add_(0, labels, row_weight)

        nonempty = counts > 0
        new_centers[nonempty] = new_centers[nonempty] / counts[nonempty].unsqueeze(1)
        n_empty = int((~nonempty).sum().item())
        if n_empty:
            if sample_weight is None:
                repl = torch.randperm(x.shape[0], generator=generator, device=x.device)[:n_empty]
            else:
                repl = torch.multinomial(sample_weight, n_empty, replacement=False, generator=generator)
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
def _solve_support_coefficients(
    xb: torch.Tensor,
    dictionary: torch.Tensor,
    supports: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve least-squares coefficients for per-row supports."""
    atoms = dictionary[supports]
    gram = atoms @ atoms.transpose(-1, -2)
    rhs = (atoms @ xb.unsqueeze(-1)).squeeze(-1)
    ridge = 1e-6 * torch.eye(
        supports.shape[1],
        dtype=gram.dtype,
        device=gram.device,
    ).unsqueeze(0)
    coefs = torch.linalg.solve(gram + ridge, rhs.unsqueeze(-1)).squeeze(-1)
    residual = xb - torch.bmm(coefs.unsqueeze(1), atoms).squeeze(1)
    return coefs, residual


@torch.no_grad()
def _refit_dictionary_fixed_support(
    x: torch.Tensor,
    dictionary: torch.Tensor,
    supports: torch.Tensor,
    coefs: torch.Tensor,
    *,
    num_iters: int,
    batch_size: int,
    sample_weight: Optional[torch.Tensor] = None,
    objective_weight: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Atomwise fixed-support dictionary refit.

    This is a memory-safe MOD/K-SVD-lite update. It avoids the impossible
    KxK normal equation for K=16k and instead applies the closed-form atom
    update with current coefficients, then resolves coefficients on the same
    support.
    """
    num_iters = int(num_iters)
    if num_iters <= 0:
        return dictionary, coefs
    batch_size = max(1, int(batch_size))
    if supports.ndim != 2 or coefs.shape != supports.shape:
        raise ValueError("supports and coefs must be [N, s] tensors with matching shape")

    x_fit = x.float()
    dictionary_fit = dictionary.float()
    coefs_fit = coefs.float()
    supports_fit = supports.to(torch.long)
    num_rows = x_fit.shape[0]
    num_atoms, atom_dim = dictionary_fit.shape
    weights_fit = None
    if sample_weight is not None:
        weights_fit = sample_weight.to(device=x_fit.device, dtype=torch.float32).flatten()
        if weights_fit.numel() != x_fit.shape[0]:
            raise ValueError(f"sample_weight has {weights_fit.numel()} rows, expected {x_fit.shape[0]}")
        weights_fit = weights_fit.clamp_min(1.0e-8)
    sqrt_objective_weight = None
    if objective_weight is not None:
        objective_weight = objective_weight.to(device=x_fit.device, dtype=torch.float32).flatten()
        if objective_weight.numel() != atom_dim:
            raise ValueError(f"objective_weight has {objective_weight.numel()} coords, expected {atom_dim}")
        sqrt_objective_weight = objective_weight.clamp_min(1.0e-8).sqrt()

    for _ in range(num_iters):
        numerator = torch.zeros(num_atoms, atom_dim, dtype=torch.float32, device=x_fit.device)
        denominator = torch.zeros(num_atoms, 1, dtype=torch.float32, device=x_fit.device)

        for start in range(0, num_rows, batch_size):
            stop = min(start + batch_size, num_rows)
            idx = supports_fit[start:stop]
            c = coefs_fit[start:stop]
            atoms = dictionary_fit[idx]
            recon = (c.unsqueeze(-1) * atoms).sum(dim=1)
            residual = x_fit[start:stop] - recon
            target_without_atom = residual.unsqueeze(1) + c.unsqueeze(-1) * atoms
            if weights_fit is None:
                row_weight = 1.0
            else:
                row_weight = weights_fit[start:stop].view(-1, 1, 1)
            updates = row_weight * c.unsqueeze(-1) * target_without_atom

            flat_idx = idx.reshape(-1)
            numerator.index_add_(0, flat_idx, updates.reshape(-1, atom_dim))
            if weights_fit is None:
                denom_updates = c.square().reshape(-1, 1)
            else:
                denom_updates = (weights_fit[start:stop].view(-1, 1) * c.square()).reshape(-1, 1)
            denominator.index_add_(0, flat_idx, denom_updates)

        updated = numerator / denominator.clamp_min(1.0e-8)
        used = denominator.squeeze(-1) > 1.0e-8
        dictionary_fit = torch.where(used[:, None], updated, dictionary_fit)
        dictionary_fit = dictionary_fit / dictionary_fit.norm(dim=1, keepdim=True).clamp_min(1.0e-6)

        next_coefs = torch.empty_like(coefs_fit)
        for start in range(0, num_rows, batch_size):
            stop = min(start + batch_size, num_rows)
            solve_x = x_fit[start:stop]
            solve_dictionary = dictionary_fit
            if sqrt_objective_weight is not None:
                solve_x = solve_x * sqrt_objective_weight
                solve_dictionary = solve_dictionary * sqrt_objective_weight
            solved, _ = _solve_support_coefficients(
                solve_x,
                solve_dictionary,
                supports_fit[start:stop],
            )
            next_coefs[start:stop] = solved
        coefs_fit = next_coefs

    return dictionary_fit.to(dictionary.dtype), coefs_fit.to(coefs.dtype)


@torch.no_grad()
def _refresh_dictionary_from_residuals(
    x: torch.Tensor,
    dictionary: torch.Tensor,
    supports: torch.Tensor,
    coefs: torch.Tensor,
    *,
    replace_fraction: float,
    batch_size: int,
    method: str = "top_residual",
    oversample: int = 8,
    kmeans_iters: int = 8,
    kmeans_chunk: Optional[int] = None,
    diversity_strength: float = 0.5,
    seed: int = 0,
    sample_weight: Optional[torch.Tensor] = None,
    objective_weight: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Replace least-used atoms with high-error residual directions."""
    replace_fraction = float(replace_fraction)
    if replace_fraction <= 0.0:
        return dictionary, {"enabled": False}
    batch_size = max(1, int(batch_size))
    method = (method or "top_residual").strip().lower()
    if method not in {"top_residual", "residual_kmeans", "kmeans_residual", "diverse_top_residual"}:
        raise ValueError(f"Unknown dictionary residual refresh method={method!r}")
    oversample = max(1, int(oversample))
    kmeans_iters = max(1, int(kmeans_iters))
    kmeans_chunk = max(1, int(kmeans_chunk or batch_size))
    x_fit = x.float()
    dictionary_fit = dictionary.float()
    supports_fit = supports.to(torch.long)
    coefs_fit = coefs.float()
    weights_fit = None
    if sample_weight is not None:
        weights_fit = sample_weight.to(device=x_fit.device, dtype=torch.float32).flatten()
        if weights_fit.numel() != x_fit.shape[0]:
            raise ValueError(f"sample_weight has {weights_fit.numel()} rows, expected {x_fit.shape[0]}")
        weights_fit = weights_fit.clamp_min(1.0e-8)
    objective_weight_fit = None
    if objective_weight is not None:
        objective_weight_fit = objective_weight.to(device=x_fit.device, dtype=torch.float32).flatten()
        if objective_weight_fit.numel() != x_fit.shape[1]:
            raise ValueError(
                f"objective_weight has {objective_weight_fit.numel()} coords, expected {x_fit.shape[1]}"
            )
        objective_weight_fit = objective_weight_fit.clamp_min(1.0e-8)
    num_rows = int(x_fit.shape[0])
    num_atoms = int(dictionary_fit.shape[0])
    atom_dim = int(dictionary_fit.shape[1])
    n_replace = max(1, min(num_atoms, num_rows, int(round(num_atoms * replace_fraction))))

    usage = torch.zeros(num_atoms, dtype=torch.float32, device=x_fit.device)
    residual_norm = torch.empty(num_rows, dtype=torch.float32, device=x_fit.device)
    residual_score = torch.empty(num_rows, dtype=torch.float32, device=x_fit.device)
    for start in range(0, num_rows, batch_size):
        stop = min(start + batch_size, num_rows)
        idx = supports_fit[start:stop]
        c = coefs_fit[start:stop]
        atoms = dictionary_fit[idx]
        recon = (c.unsqueeze(-1) * atoms).sum(dim=1)
        residual = x_fit[start:stop] - recon
        block_residual_norm = residual.square().sum(dim=1)
        residual_norm[start:stop] = block_residual_norm
        if objective_weight_fit is None:
            block_residual_score = block_residual_norm
        else:
            block_residual_score = (residual.square() * objective_weight_fit.unsqueeze(0)).sum(dim=1)
        if weights_fit is None:
            block_weight = torch.ones(stop - start, dtype=torch.float32, device=x_fit.device)
        else:
            block_weight = weights_fit[start:stop]
        residual_score[start:stop] = block_residual_score * block_weight
        usage.index_add_(0, idx.reshape(-1), block_weight[:, None].expand_as(idx).reshape(-1))

    replace_atoms = usage.argsort()[:n_replace]
    pool_size = n_replace
    if method in {"residual_kmeans", "kmeans_residual", "diverse_top_residual"}:
        pool_size = min(num_rows, max(n_replace, n_replace * oversample))
    source_rows = residual_score.topk(pool_size).indices
    source_idx = supports_fit[source_rows]
    source_coef = coefs_fit[source_rows]
    source_atoms = dictionary_fit[source_idx]
    source_recon = (source_coef.unsqueeze(-1) * source_atoms).sum(dim=1)
    source_residual = x_fit[source_rows] - source_recon
    source_residual_norm = source_residual.norm(dim=1)
    source_residual = source_residual / source_residual.norm(dim=1, keepdim=True).clamp_min(1.0e-6)
    if method == "diverse_top_residual" and pool_size > n_replace:
        diversity_strength = max(0.0, float(diversity_strength))
        source_score = residual_score[source_rows]
        norm_score = (source_score / source_score.max().clamp_min(1.0e-6)).float()
        active = torch.ones(pool_size, dtype=torch.bool, device=x_fit.device)
        max_abs_cos = torch.zeros(pool_size, dtype=torch.float32, device=x_fit.device)
        selected: list[torch.Tensor] = []
        for _ in range(n_replace):
            diversity_penalty = (1.0 - diversity_strength * max_abs_cos).clamp_min(0.0)
            score = norm_score * diversity_penalty
            score = score.masked_fill(~active, -torch.inf)
            chosen = score.argmax()
            selected.append(chosen)
            active[chosen] = False
            cos = (source_residual @ source_residual[chosen].unsqueeze(1)).squeeze(1).abs()
            max_abs_cos = torch.maximum(max_abs_cos, cos)
        select_idx = torch.stack(selected).to(torch.long)
        source_residual = source_residual[select_idx]
        source_residual_norm = source_residual_norm[select_idx]
    if method in {"residual_kmeans", "kmeans_residual"} and pool_size > n_replace:
        centers, _ = gpu_kmeans(
            source_residual,
            num_codes=n_replace,
            n_iter=kmeans_iters,
            chunk=kmeans_chunk,
            seed=seed,
        )
        source_residual = centers / centers.norm(dim=1, keepdim=True).clamp_min(1.0e-6)

    refreshed = dictionary_fit.clone()
    if source_residual.shape[1] != atom_dim:
        raise AssertionError("residual width does not match dictionary width")
    refreshed[replace_atoms] = source_residual
    stats = {
        "enabled": True,
        "method": method,
        "replace_fraction": replace_fraction,
        "objective_weighted_score": objective_weight_fit is not None,
        "num_atoms": num_atoms,
        "num_replaced": int(n_replace),
        "source_pool_size": int(pool_size),
        "diversity_strength": float(diversity_strength) if method == "diverse_top_residual" else None,
        "min_replaced_usage": float(usage[replace_atoms].min().item()),
        "max_replaced_usage": float(usage[replace_atoms].max().item()),
        "mean_replaced_usage": float(usage[replace_atoms].mean().item()),
        "mean_source_residual_norm": float(residual_norm[source_rows].mean().item()),
        "max_source_residual_norm": float(residual_norm[source_rows].max().item()),
        "mean_source_residual_score": float(residual_score[source_rows].mean().item()),
        "max_source_residual_score": float(residual_score[source_rows].max().item()),
        "mean_source_vector_norm": float(source_residual_norm.mean().item()),
        "max_source_vector_norm": float(source_residual_norm.max().item()),
    }
    return refreshed.to(dictionary.dtype), stats


@torch.no_grad()
def _refresh_shared_dictionaries_from_aligned_residuals(
    xs: Sequence[torch.Tensor],
    dictionaries: Sequence[torch.Tensor],
    supports: torch.Tensor,
    coefs_by_layer: torch.Tensor,
    *,
    replace_fraction: float,
    batch_size: int,
    method: str = "top_residual",
    oversample: int = 8,
    diversity_strength: float = 0.5,
    sample_weight: Optional[torch.Tensor] = None,
    objective_weights: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Refresh shared-support dictionaries using the same source rows.

    With shared supports, atom id `k` is a cross-layer concept: selecting `k`
    should be meaningful for every layer in the block. The per-layer residual
    refresh path can accidentally replace atom `k` from different token rows in
    neighboring layer dictionaries. This aligned variant ranks token rows by
    summed block residual score, then replaces the same atom ids using residuals
    from those same rows in every layer dictionary.
    """
    replace_fraction = float(replace_fraction)
    if replace_fraction <= 0.0:
        return [dictionary for dictionary in dictionaries], {"enabled": False}
    if not xs or len(xs) != len(dictionaries):
        raise ValueError("xs and dictionaries must be non-empty matching sequences")
    if coefs_by_layer.shape[0] != len(xs):
        raise ValueError("coefs_by_layer must have one entry per shared-support layer")

    batch_size = max(1, int(batch_size))
    method = (method or "top_residual").strip().lower()
    if method not in {"top_residual", "diverse_top_residual"}:
        raise ValueError(
            "aligned shared residual refresh currently supports only "
            f"top_residual/diverse_top_residual, got {method!r}"
        )
    oversample = max(1, int(oversample))
    diversity_strength = max(0.0, float(diversity_strength))

    x_fits = [x.float() for x in xs]
    dictionary_fits = [dictionary.float() for dictionary in dictionaries]
    supports_fit = supports.to(torch.long)
    coefs_fit = coefs_by_layer.float()
    num_layers = len(x_fits)
    num_rows = int(x_fits[0].shape[0])
    num_atoms = int(dictionary_fits[0].shape[0])
    atom_dim = int(dictionary_fits[0].shape[1])
    n_replace = max(1, min(num_atoms, num_rows, int(round(num_atoms * replace_fraction))))

    for x_fit, dictionary_fit in zip(x_fits, dictionary_fits):
        if x_fit.shape[0] != num_rows:
            raise ValueError("all xs must have the same row count")
        if dictionary_fit.shape != dictionary_fits[0].shape:
            raise ValueError("aligned shared refresh requires matching dictionary shapes")

    weights_fit = None
    if sample_weight is not None:
        weights_fit = sample_weight.to(device=x_fits[0].device, dtype=torch.float32).flatten()
        if weights_fit.numel() != num_rows:
            raise ValueError(f"sample_weight has {weights_fit.numel()} rows, expected {num_rows}")
        weights_fit = weights_fit.clamp_min(1.0e-8)

    if objective_weights is None:
        objective_weights = [None for _ in range(num_layers)]
    if len(objective_weights) != num_layers:
        raise ValueError("objective_weights must be absent or match xs length")
    objective_weight_fits: list[Optional[torch.Tensor]] = []
    for weight in objective_weights:
        if weight is None:
            objective_weight_fits.append(None)
            continue
        weight_fit = weight.to(device=x_fits[0].device, dtype=torch.float32).flatten()
        if weight_fit.numel() != atom_dim:
            raise ValueError(f"objective_weight has {weight_fit.numel()} coords, expected {atom_dim}")
        objective_weight_fits.append(weight_fit.clamp_min(1.0e-8))

    usage = torch.zeros(num_atoms, dtype=torch.float32, device=x_fits[0].device)
    residual_score = torch.zeros(num_rows, dtype=torch.float32, device=x_fits[0].device)
    residual_norm = torch.zeros(num_rows, dtype=torch.float32, device=x_fits[0].device)

    for start in range(0, num_rows, batch_size):
        stop = min(start + batch_size, num_rows)
        idx = supports_fit[start:stop]
        if weights_fit is None:
            block_weight = torch.ones(stop - start, dtype=torch.float32, device=x_fits[0].device)
        else:
            block_weight = weights_fit[start:stop]
        usage.index_add_(0, idx.reshape(-1), block_weight[:, None].expand_as(idx).reshape(-1))

        block_score = torch.zeros(stop - start, dtype=torch.float32, device=x_fits[0].device)
        block_norm = torch.zeros_like(block_score)
        for layer_idx, (x_fit, dictionary_fit, objective_weight_fit) in enumerate(
            zip(x_fits, dictionary_fits, objective_weight_fits)
        ):
            c = coefs_fit[layer_idx, start:stop]
            atoms = dictionary_fit[idx]
            recon = (c.unsqueeze(-1) * atoms).sum(dim=1)
            residual = x_fit[start:stop] - recon
            layer_norm = residual.square().sum(dim=1)
            block_norm = block_norm + layer_norm
            if objective_weight_fit is None:
                block_score = block_score + layer_norm
            else:
                block_score = block_score + (residual.square() * objective_weight_fit.unsqueeze(0)).sum(dim=1)
        residual_norm[start:stop] = block_norm
        residual_score[start:stop] = block_score * block_weight

    replace_atoms = usage.argsort()[:n_replace]
    pool_size = n_replace
    if method == "diverse_top_residual":
        pool_size = min(num_rows, max(n_replace, n_replace * oversample))
    source_rows = residual_score.topk(pool_size).indices

    source_residuals: list[torch.Tensor] = []
    source_residual_norms: list[torch.Tensor] = []
    source_idx = supports_fit[source_rows]
    for layer_idx, (x_fit, dictionary_fit) in enumerate(zip(x_fits, dictionary_fits)):
        source_coef = coefs_fit[layer_idx, source_rows]
        source_atoms = dictionary_fit[source_idx]
        source_recon = (source_coef.unsqueeze(-1) * source_atoms).sum(dim=1)
        source_residual = x_fit[source_rows] - source_recon
        source_norm = source_residual.norm(dim=1)
        source_residuals.append(source_residual / source_norm[:, None].clamp_min(1.0e-6))
        source_residual_norms.append(source_norm)

    if method == "diverse_top_residual" and pool_size > n_replace:
        combined = torch.cat(source_residuals, dim=1)
        combined = combined / combined.norm(dim=1, keepdim=True).clamp_min(1.0e-6)
        source_score = residual_score[source_rows]
        norm_score = (source_score / source_score.max().clamp_min(1.0e-6)).float()
        active = torch.ones(pool_size, dtype=torch.bool, device=x_fits[0].device)
        max_abs_cos = torch.zeros(pool_size, dtype=torch.float32, device=x_fits[0].device)
        selected: list[torch.Tensor] = []
        for _ in range(n_replace):
            diversity_penalty = (1.0 - diversity_strength * max_abs_cos).clamp_min(0.0)
            score = norm_score * diversity_penalty
            score = score.masked_fill(~active, -torch.inf)
            chosen = score.argmax()
            selected.append(chosen)
            active[chosen] = False
            cos = (combined @ combined[chosen].unsqueeze(1)).squeeze(1).abs()
            max_abs_cos = torch.maximum(max_abs_cos, cos)
        select_idx = torch.stack(selected).to(torch.long)
        source_rows = source_rows[select_idx]
        source_residuals = [source_residual[select_idx] for source_residual in source_residuals]
        source_residual_norms = [source_norm[select_idx] for source_norm in source_residual_norms]

    refreshed: list[torch.Tensor] = []
    for dictionary_fit, source_residual in zip(dictionary_fits, source_residuals):
        if source_residual.shape != (n_replace, atom_dim):
            raise AssertionError("aligned source residual shape does not match replacement atoms")
        refreshed_dictionary = dictionary_fit.clone()
        refreshed_dictionary[replace_atoms] = source_residual
        refreshed.append(refreshed_dictionary.to(dictionaries[0].dtype))

    norm_stack = torch.stack(source_residual_norms, dim=0)
    stats = {
        "enabled": True,
        "method": method,
        "aligned_shared_rows": True,
        "replace_fraction": replace_fraction,
        "num_layers": int(num_layers),
        "num_atoms": int(num_atoms),
        "num_replaced": int(n_replace),
        "source_pool_size": int(pool_size),
        "diversity_strength": float(diversity_strength) if method == "diverse_top_residual" else None,
        "objective_weighted_score": any(weight is not None for weight in objective_weight_fits),
        "min_replaced_usage": float(usage[replace_atoms].min().item()),
        "max_replaced_usage": float(usage[replace_atoms].max().item()),
        "mean_replaced_usage": float(usage[replace_atoms].mean().item()),
        "mean_source_residual_norm": float(residual_norm[source_rows].mean().item()),
        "max_source_residual_norm": float(residual_norm[source_rows].max().item()),
        "mean_source_residual_score": float(residual_score[source_rows].mean().item()),
        "max_source_residual_score": float(residual_score[source_rows].max().item()),
        "mean_source_vector_norm": float(norm_stack.mean().item()),
        "max_source_vector_norm": float(norm_stack.max().item()),
    }
    return refreshed, stats


@torch.no_grad()
def _refit_dictionary_then_refresh_support(
    x: torch.Tensor,
    dictionary: torch.Tensor,
    supports: torch.Tensor,
    coefs: torch.Tensor,
    *,
    num_iters: int,
    refit_batch_size: int,
    omp_batch_size: int,
    num_sparse: int,
    candidate_top_m: int,
    objective_weight: Optional[torch.Tensor] = None,
    support_search_method: str = "omp",
    ols_candidate_chunk: int = 1024,
    sample_weight: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Alternate atomwise dictionary refit with a fresh OMP pass.

    The older refit path updates atoms under a fixed support. This mode is a
    lightweight MOD/OMP alternation: update the dictionary for the current
    supports, then let the support set move under the improved dictionary.
    """
    num_iters = int(num_iters)
    if num_iters <= 0:
        return dictionary, supports, coefs
    refreshed_dictionary = dictionary
    refreshed_supports = supports
    refreshed_coefs = coefs
    for _ in range(num_iters):
        refreshed_dictionary, refreshed_coefs = _refit_dictionary_fixed_support(
            x,
            refreshed_dictionary,
            refreshed_supports,
            refreshed_coefs,
            num_iters=1,
            batch_size=refit_batch_size,
            sample_weight=sample_weight,
            objective_weight=objective_weight,
        )
        refreshed_supports, refreshed_coefs = batched_omp(
            x,
            refreshed_dictionary,
            num_sparse=num_sparse,
            batch_size=omp_batch_size,
            candidate_top_m=candidate_top_m,
            objective_weight=objective_weight,
            support_search_method=support_search_method,
            ols_candidate_chunk=ols_candidate_chunk,
        )
    return refreshed_dictionary, refreshed_supports, refreshed_coefs


@torch.no_grad()
def _dequantized_dictionary_for_refit(
    dictionary: torch.Tensor,
    *,
    quantization_mode: str,
    dict_group_size: int,
    scale_iters: int,
) -> torch.Tensor:
    mode = quantization_mode.strip().lower()
    if mode == "affine":
        packed, scales, offsets = quantize_uint4_affine_groupwise(
            dictionary.float(),
            group_size=dict_group_size,
        )
        unpacked = unpack_uint4(packed).to(dictionary.device, dtype=torch.float32)
        rows, width = unpacked.shape
        grouped = unpacked.view(rows, width // dict_group_size, dict_group_size)
        return (grouped * scales.to(dictionary.device).unsqueeze(-1) + offsets.to(dictionary.device).unsqueeze(-1)).view(
            rows,
            width,
        )
    if mode == "symmetric":
        packed, scales = quantize_int4_symmetric_groupwise(
            dictionary.float(),
            group_size=dict_group_size,
            scale_iters=scale_iters,
        )
        return dequantize_int4_symmetric_groupwise(
            packed,
            scales,
            group_size=dict_group_size,
            width=int(dictionary.shape[-1]),
            dtype=torch.float32,
        ).to(dictionary.device)
    raise ValueError(f"Unknown quantization_mode={quantization_mode!r}; expected affine or symmetric")


@torch.no_grad()
def refit_coefficients_for_quantized_dictionary(
    *,
    original_weight_2d: torch.Tensor,
    compressed: "SparseCodedPLEEmbedding",
    num_layers: int,
    ple_dim: int,
    dict_group_size: int,
    quantization_mode: str,
    scale_iters: int,
    batch_size: int,
    device: torch.device,
) -> tuple["SparseCodedPLEEmbedding", dict[str, Any]]:
    """Refit sparse coefficients against the dictionary after simulated int4 quantization.

    Dictionary and support ids stay fixed. This is a post-training local LS
    correction for the deploy path: the coefficients are solved against the
    dequantized dictionary that `to_int4()` will expose at runtime.
    """
    if compressed.dict_quantized or compressed.coef_quantized:
        raise RuntimeError("coefficient refit expects an fp sparse PLE module")
    if compressed.num_groups * compressed.subdim != ple_dim:
        raise ValueError("compressed PLE dimensions do not match requested ple_dim")
    if int(num_layers) != int(compressed.num_layers):
        raise ValueError("compressed layer count does not match requested num_layers")

    vocab_size = int(compressed.vocab_size)
    subdim = int(compressed.subdim)
    batch_size = max(1, int(batch_size))
    coef_out = torch.zeros_like(compressed.coef_fp.detach().cpu())
    fixed_basis = (
        compressed.fixed_basis.detach().to(device=device, dtype=torch.float32)
        if compressed.fixed_width
        else None
    )
    tail_basis = (
        compressed.tail_basis.detach().to(device=device, dtype=torch.float32)
        if compressed.use_tail_basis
        else None
    )
    schedule = (
        [int(value) for value in compressed.num_sparse_by_support_block.detach().cpu().tolist()]
        if compressed.num_sparse_by_support_block is not None
        else None
    )
    row_sparse_counts = (
        compressed.row_sparse_counts.detach().cpu().to(torch.int64)
        if compressed.row_sparse_counts is not None
        else None
    )
    total_rows = 0
    variable_count_rows = 0

    for layer_idx in range(num_layers):
        support_idx = min(layer_idx // compressed.support_block_layers, compressed.indices.shape[0] - 1)
        active_sparse = compressed.num_sparse if schedule is None else schedule[support_idx]
        layer_w = original_weight_2d[:, layer_idx * ple_dim : (layer_idx + 1) * ple_dim]
        for group_idx in range(compressed.num_groups):
            x = layer_w[:, group_idx * subdim : (group_idx + 1) * subdim].to(
                device=device,
                dtype=torch.float32,
            )
            if tail_basis is not None:
                target = x @ tail_basis.T
            elif fixed_basis is not None:
                fixed_coef = x @ fixed_basis.T
                target = x - fixed_coef @ fixed_basis
            elif compressed.use_prenorm:
                mu = compressed.row_mu[layer_idx, group_idx].to(device=device, dtype=torch.float32).unsqueeze(-1)
                sigma = compressed.row_sigma[layer_idx, group_idx].to(device=device, dtype=torch.float32).unsqueeze(-1)
                target = (x - mu) / sigma.clamp_min(1.0e-6)
            else:
                target = x
            del x

            dictionary = compressed.dict_fp[layer_idx, group_idx].detach().to(device=device, dtype=torch.float32)
            dictionary_q = _dequantized_dictionary_for_refit(
                dictionary,
                quantization_mode=quantization_mode,
                dict_group_size=dict_group_size,
                scale_iters=scale_iters,
            )
            supports = compressed.indices[support_idx, group_idx, :, :active_sparse].to(
                device=device,
                dtype=torch.long,
            )
            layer_coefs = torch.zeros(vocab_size, active_sparse, dtype=torch.float32, device=device)
            if row_sparse_counts is None:
                for start in range(0, vocab_size, batch_size):
                    stop = min(start + batch_size, vocab_size)
                    solved, _ = _solve_support_coefficients(
                        target[start:stop],
                        dictionary_q,
                        supports[start:stop],
                    )
                    layer_coefs[start:stop] = solved
            else:
                counts = row_sparse_counts[support_idx, group_idx].to(device=device, dtype=torch.long)
                counts = counts.clamp(min=1, max=active_sparse)
                variable_count_rows += int(counts.numel())
                for sparse_count_value in counts.unique(sorted=True).tolist():
                    sparse_count = int(sparse_count_value)
                    rows = torch.nonzero(counts == sparse_count, as_tuple=False).flatten()
                    if rows.numel() == 0:
                        continue
                    support_rows = supports.index_select(0, rows)[:, :sparse_count]
                    for start in range(0, int(rows.numel()), batch_size):
                        stop = min(start + batch_size, int(rows.numel()))
                        local_rows = rows[start:stop]
                        solved, _ = _solve_support_coefficients(
                            target.index_select(0, local_rows),
                            dictionary_q,
                            support_rows[start:stop],
                        )
                        layer_coefs[local_rows, :sparse_count] = solved
            coef_out[layer_idx, group_idx, :, :active_sparse] = layer_coefs.to(
                dtype=compressed.coef_fp.dtype,
                device="cpu",
            )
            total_rows += vocab_size
            del target, dictionary, dictionary_q, supports, layer_coefs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    compressed.coef_fp = nn.Parameter(
        coef_out.to(device=compressed.coef_fp.device, dtype=compressed.compute_dtype).contiguous(),
        requires_grad=False,
    )
    return compressed, {
        "enabled": True,
        "mode": "quantized_dictionary_ls",
        "quantization_mode": quantization_mode,
        "dict_group_size": int(dict_group_size),
        "scale_iters": int(scale_iters),
        "batch_size": int(batch_size),
        "rows_refit": int(total_rows),
        "respects_row_sparse_counts": row_sparse_counts is not None,
        "variable_count_rows": int(variable_count_rows),
    }


@torch.no_grad()
def _candidate_refit_objective(
    xb: torch.Tensor,
    dictionary: torch.Tensor,
    support_prefix: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    """Exact LS explained energy for adding each candidate to the current support."""
    batch, top_m = candidates.shape
    if support_prefix.numel():
        prefix = support_prefix.unsqueeze(1).expand(batch, top_m, support_prefix.shape[1])
        supports = torch.cat([prefix, candidates.unsqueeze(-1)], dim=-1)
    else:
        supports = candidates.unsqueeze(-1)
    support_width = supports.shape[-1]
    atoms = dictionary[supports.reshape(batch * top_m, support_width)]
    atoms = atoms.view(batch, top_m, support_width, dictionary.shape[1])
    gram = atoms @ atoms.transpose(-1, -2)
    rhs = (atoms @ xb[:, None, :, None]).squeeze(-1)
    ridge = 1e-6 * torch.eye(support_width, dtype=gram.dtype, device=gram.device).view(
        1, 1, support_width, support_width
    )
    coefs = torch.linalg.solve(
        (gram + ridge).reshape(batch * top_m, support_width, support_width),
        rhs.reshape(batch * top_m, support_width).unsqueeze(-1),
    ).reshape(batch, top_m, support_width)
    return (rhs * coefs).sum(dim=-1)


@torch.no_grad()
def _resolve_support_objective(
    xb: torch.Tensor,
    dictionary: torch.Tensor,
    supports: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve LS coefficients and explained energy for a complete support."""
    if supports.numel() == 0 or supports.shape[1] == 0:
        coefs = torch.empty(supports.shape[0], 0, dtype=xb.dtype, device=xb.device)
        objective = torch.zeros(supports.shape[0], dtype=xb.dtype, device=xb.device)
        return coefs, xb, objective
    coefs, residual = _solve_support_coefficients(xb, dictionary, supports)
    objective = xb.square().sum(dim=1) - residual.square().sum(dim=1)
    return coefs, residual, objective


@torch.no_grad()
def _resolve_shared_support(
    xb_list: Sequence[torch.Tensor],
    dictionaries: Sequence[torch.Tensor],
    supports: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Resolve per-layer coefficients/residuals for one shared support."""
    if len(xb_list) != len(dictionaries):
        raise ValueError("xb_list and dictionaries must have matching length")
    num_layers = len(xb_list)
    batch = supports.shape[0]
    support_width = supports.shape[1]
    coefs_by_layer = torch.zeros(num_layers, batch, support_width, dtype=xb_list[0].dtype, device=xb_list[0].device)
    residuals: list[torch.Tensor] = []
    objective = torch.zeros(batch, dtype=xb_list[0].dtype, device=xb_list[0].device)
    for layer_idx, (xb, dictionary) in enumerate(zip(xb_list, dictionaries)):
        coefs, residual, layer_objective = _resolve_support_objective(xb, dictionary, supports)
        if support_width:
            coefs_by_layer[layer_idx] = coefs
        residuals.append(residual)
        objective = objective + layer_objective
    return coefs_by_layer, residuals, objective


@torch.no_grad()
def _candidate_ols_gain_chunk(
    residual: torch.Tensor,
    dictionary: torch.Tensor,
    dictionary_norm: torch.Tensor,
    support_prefix: torch.Tensor,
    *,
    start: int,
    stop: int,
) -> torch.Tensor:
    """Exact OLS/Schur add-gain for candidate atoms in [start, stop)."""
    candidate_atoms = dictionary[start:stop]
    numerator = residual @ candidate_atoms.T
    if support_prefix.numel() == 0:
        denom = dictionary_norm[start:stop].unsqueeze(0)
    else:
        atoms = dictionary[support_prefix]
        width = support_prefix.shape[1]
        gram = atoms @ atoms.transpose(-1, -2)
        ridge = 1e-6 * torch.eye(width, dtype=gram.dtype, device=gram.device).unsqueeze(0)
        q = atoms @ candidate_atoms.T
        projected = torch.linalg.solve(gram + ridge, q)
        denom = dictionary_norm[start:stop].unsqueeze(0) - (q * projected).sum(dim=1)
    return numerator.square() / denom.clamp_min(1e-8)


@torch.no_grad()
def _select_ols_greedy_candidates(
    *,
    residuals: list[torch.Tensor],
    dictionaries: list[torch.Tensor],
    dictionary_norms: list[torch.Tensor],
    support_prefix: torch.Tensor,
    candidate_chunk: int,
) -> torch.Tensor:
    """Select one atom by summed exact OLS add-gain across one or more layers."""
    if not residuals or len(residuals) != len(dictionaries) or len(residuals) != len(dictionary_norms):
        raise ValueError("residuals, dictionaries and dictionary_norms must be non-empty matching lists")
    num_atoms = int(dictionaries[0].shape[0])
    batch = int(residuals[0].shape[0])
    candidate_chunk = max(1, int(candidate_chunk))
    best_gain = torch.full((batch,), -torch.inf, dtype=residuals[0].dtype, device=residuals[0].device)
    best_idx = torch.zeros(batch, dtype=torch.long, device=residuals[0].device)

    for start in range(0, num_atoms, candidate_chunk):
        stop = min(start + candidate_chunk, num_atoms)
        gain = None
        for residual, dictionary, dictionary_norm in zip(residuals, dictionaries, dictionary_norms):
            layer_gain = _candidate_ols_gain_chunk(
                residual,
                dictionary,
                dictionary_norm,
                support_prefix,
                start=start,
                stop=stop,
            )
            gain = layer_gain if gain is None else gain + layer_gain
        if gain is None:
            raise AssertionError("missing OLS gain")
        if support_prefix.numel():
            candidate_ids = torch.arange(start, stop, dtype=torch.long, device=support_prefix.device)
            already_selected = (support_prefix.unsqueeze(-1) == candidate_ids.view(1, 1, -1)).any(dim=1)
            gain = gain.masked_fill(already_selected, -torch.inf)
        local_gain, local_idx = gain.max(dim=1)
        update = local_gain > best_gain
        best_gain = torch.where(update, local_gain, best_gain)
        best_idx = torch.where(update, local_idx + start, best_idx)

    return best_idx


@torch.no_grad()
def _select_refit_topm_shared_candidate(
    *,
    xb_list: Sequence[torch.Tensor],
    residuals: Sequence[torch.Tensor],
    dictionaries: Sequence[torch.Tensor],
    dictionary_norms: Sequence[torch.Tensor],
    support_prefix: torch.Tensor,
    score_mode: str,
    candidate_top_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a shared-support candidate via cheap score then exact LS refit."""
    if not xb_list or len(xb_list) != len(residuals) or len(xb_list) != len(dictionaries):
        raise ValueError("xb_list, residuals and dictionaries must be non-empty matching sequences")
    score = None
    for residual, dictionary, dictionary_norm in zip(residuals, dictionaries, dictionary_norms):
        corr_abs = (residual @ dictionary.T).abs()
        if score_mode in {"l2", "square", "squared"}:
            layer_score = corr_abs.square() / dictionary_norm.unsqueeze(0)
        else:
            layer_score = corr_abs / dictionary_norm.sqrt().unsqueeze(0)
        score = layer_score if score is None else score + layer_score
    if score is None:
        raise AssertionError("missing shared-support score")
    if support_prefix.numel():
        score.scatter_(1, support_prefix, -torch.inf)
    top_m = min(max(1, int(candidate_top_m)), dictionaries[0].shape[0] - support_prefix.shape[1])
    candidates = score.topk(top_m, dim=1).indices
    objective = None
    for xb, dictionary in zip(xb_list, dictionaries):
        layer_objective = _candidate_refit_objective(
            xb,
            dictionary,
            support_prefix,
            candidates,
        )
        objective = layer_objective if objective is None else objective + layer_objective
    if objective is None:
        raise AssertionError("missing shared-support objective")
    best_local = objective.argmax(dim=1, keepdim=True)
    best = candidates.gather(1, best_local).squeeze(1)
    best_objective = objective.gather(1, best_local).squeeze(1)
    return best, best_objective


@torch.no_grad()
def _refine_shared_support_swaps(
    *,
    xb_list: Sequence[torch.Tensor],
    dictionaries: Sequence[torch.Tensor],
    dictionary_norms: Sequence[torch.Tensor],
    supports: torch.Tensor,
    score_mode: str,
    candidate_top_m: int,
    num_sweeps: int,
    use_ols_candidates: bool,
    ols_candidate_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap-descent refinement for shared support.

    Greedy OMP can lock in an early atom that is locally attractive but bad for
    the final shared support. This pass removes one selected atom at a time,
    proposes a replacement, and accepts it only if the exact per-layer LS
    objective improves for that row.
    """
    supports = supports.clone()
    coefs_by_layer, residuals, current_objective = _resolve_shared_support(xb_list, dictionaries, supports)
    num_sweeps = max(0, int(num_sweeps))
    if num_sweeps <= 0 or supports.shape[1] <= 1:
        return supports, coefs_by_layer

    for _ in range(num_sweeps):
        sweep_changed = False
        for slot in range(supports.shape[1]):
            prefix = torch.cat([supports[:, :slot], supports[:, slot + 1 :]], dim=1)
            _, prefix_residuals, _ = _resolve_shared_support(xb_list, dictionaries, prefix)
            if use_ols_candidates:
                best = _select_ols_greedy_candidates(
                    residuals=list(prefix_residuals),
                    dictionaries=list(dictionaries),
                    dictionary_norms=list(dictionary_norms),
                    support_prefix=prefix,
                    candidate_chunk=ols_candidate_chunk,
                )
                candidate_objective = None
                candidates = best.unsqueeze(1)
                for xb, dictionary in zip(xb_list, dictionaries):
                    layer_objective = _candidate_refit_objective(
                        xb,
                        dictionary,
                        prefix,
                        candidates,
                    ).squeeze(1)
                    candidate_objective = (
                        layer_objective if candidate_objective is None else candidate_objective + layer_objective
                    )
                if candidate_objective is None:
                    raise AssertionError("missing swap objective")
            else:
                best, candidate_objective = _select_refit_topm_shared_candidate(
                    xb_list=xb_list,
                    residuals=prefix_residuals,
                    dictionaries=dictionaries,
                    dictionary_norms=dictionary_norms,
                    support_prefix=prefix,
                    score_mode=score_mode,
                    candidate_top_m=candidate_top_m,
                )
            improve = candidate_objective > (current_objective + 1.0e-6)
            if improve.any():
                supports[improve, slot] = best[improve]
                coefs_by_layer, residuals, current_objective = _resolve_shared_support(
                    xb_list,
                    dictionaries,
                    supports,
                )
                sweep_changed = True
        if not sweep_changed:
            break

    return supports, coefs_by_layer


@torch.no_grad()
def batched_omp(
    x: torch.Tensor,
    dictionary: torch.Tensor,
    num_sparse: int,
    batch_size: int,
    candidate_top_m: int = 1,
    objective_weight: Optional[torch.Tensor] = None,
    support_search_method: str = "omp",
    ols_candidate_chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthogonal Matching Pursuit for row vectors."""
    candidate_top_m = max(1, int(candidate_top_m))
    support_search_method = (support_search_method or "omp").strip().lower()
    if support_search_method not in {
        "omp",
        "refit_topm",
        "refit_topm_swap",
        "swap",
        "ols",
        "ols_greedy",
        "ols_swap",
        "schur",
        "schur_greedy",
        "schur_swap",
        "summed_schur",
        "summed_schur_swap",
    }:
        raise ValueError(f"Unknown support_search_method={support_search_method!r}")
    if support_search_method in {"refit_topm_swap", "swap"}:
        support_search_method = "refit_topm"
    elif support_search_method in {"ols_swap", "schur_swap", "summed_schur_swap"}:
        support_search_method = "summed_schur"
    use_ols = support_search_method in {"ols", "ols_greedy", "schur", "schur_greedy", "summed_schur"}
    ols_candidate_chunk = max(1, int(ols_candidate_chunk))
    if objective_weight is not None:
        sqrt_weight = objective_weight.to(device=x.device, dtype=x.dtype).sqrt()
        x_objective = x * sqrt_weight
        dictionary_objective = dictionary * sqrt_weight
    else:
        x_objective = x
        dictionary_objective = dictionary
    dictionary_norm = dictionary_objective.square().sum(dim=1).clamp_min(1e-8)
    num_rows = x.shape[0]
    all_idx = torch.empty(num_rows, num_sparse, dtype=torch.long, device=x.device)
    all_coefs = torch.empty(num_rows, num_sparse, dtype=x.dtype, device=x.device)

    for start in range(0, num_rows, batch_size):
        stop = min(start + batch_size, num_rows)
        xb = x_objective[start:stop]
        batch = xb.shape[0]
        residual = xb.clone()
        supports = torch.empty(batch, num_sparse, dtype=torch.long, device=x.device)
        coefs_b = torch.zeros(batch, num_sparse, dtype=x.dtype, device=x.device)

        for step in range(num_sparse):
            if use_ols:
                best = _select_ols_greedy_candidates(
                    residuals=[residual],
                    dictionaries=[dictionary_objective],
                    dictionary_norms=[dictionary_norm],
                    support_prefix=supports[:, :step],
                    candidate_chunk=ols_candidate_chunk,
                )
            else:
                corr_abs = (residual @ dictionary_objective.T).abs() / dictionary_norm.sqrt().unsqueeze(0)
                if step:
                    corr_abs.scatter_(1, supports[:, :step], 0.0)
                if candidate_top_m <= 1:
                    best = corr_abs.argmax(dim=1)
                else:
                    top_m = min(candidate_top_m, dictionary_objective.shape[0] - step)
                    candidates = corr_abs.topk(top_m, dim=1).indices
                    objective = _candidate_refit_objective(
                        xb,
                        dictionary_objective,
                        supports[:, :step],
                        candidates,
                    )
                    best = candidates.gather(1, objective.argmax(dim=1, keepdim=True)).squeeze(1)
            supports[:, step] = best

            coefs, residual = _solve_support_coefficients(
                xb,
                dictionary_objective,
                supports[:, : step + 1],
            )
            coefs_b[:, : step + 1] = coefs

        all_idx[start:stop] = supports
        all_coefs[start:stop] = coefs_b

    return all_idx, all_coefs


@torch.no_grad()
def batched_shared_support_omp(
    xs: list[torch.Tensor],
    dictionaries: list[torch.Tensor],
    num_sparse: int,
    batch_size: int,
    score_mode: str = "abs",
    candidate_top_m: int = 1,
    objective_weights: Optional[list[Optional[torch.Tensor]]] = None,
    support_search_method: str = "omp",
    ols_candidate_chunk: int = 1024,
    support_swap_sweeps: int = 0,
    support_swap_top_m: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """OMP with one shared support and per-layer coefficients."""
    if not xs or len(xs) != len(dictionaries):
        raise ValueError("xs and dictionaries must be non-empty lists of the same length")
    candidate_top_m = max(1, int(candidate_top_m))
    score_mode = (score_mode or "abs").strip().lower()
    if score_mode not in {"abs", "l2", "square", "squared"}:
        raise ValueError(f"Unknown shared support score_mode={score_mode!r}")
    support_search_method = (support_search_method or "omp").strip().lower()
    if support_search_method not in {
        "omp",
        "refit_topm",
        "refit_topm_swap",
        "swap",
        "ols",
        "ols_greedy",
        "ols_swap",
        "summed_schur",
        "summed_schur_swap",
        "schur",
        "schur_swap",
    }:
        raise ValueError(f"Unknown shared support_search_method={support_search_method!r}")
    swap_method = support_search_method in {
        "refit_topm_swap",
        "swap",
        "ols_swap",
        "summed_schur_swap",
        "schur_swap",
    }
    if support_search_method in {"refit_topm_swap", "swap"}:
        base_search_method = "refit_topm"
    elif support_search_method in {"ols_swap", "summed_schur_swap", "schur_swap"}:
        base_search_method = "summed_schur"
    else:
        base_search_method = support_search_method
    support_swap_sweeps = max(0, int(support_swap_sweeps))
    if swap_method and support_swap_sweeps <= 0:
        support_swap_sweeps = 1
    support_swap_top_m = max(1, int(support_swap_top_m or candidate_top_m))
    use_ols = base_search_method in {"ols", "ols_greedy", "summed_schur", "schur"}
    ols_candidate_chunk = max(1, int(ols_candidate_chunk))
    if objective_weights is None:
        objective_weights = [None for _ in xs]
    if len(objective_weights) != len(xs):
        raise ValueError("objective_weights must be absent or match xs length")
    objective_xs: list[torch.Tensor] = []
    objective_dictionaries: list[torch.Tensor] = []
    dictionary_norms: list[torch.Tensor] = []
    for x, dictionary, weight in zip(xs, dictionaries, objective_weights):
        if weight is not None:
            sqrt_weight = weight.to(device=x.device, dtype=x.dtype).sqrt()
            objective_x = x * sqrt_weight
            objective_dictionary = dictionary * sqrt_weight
        else:
            objective_x = x
            objective_dictionary = dictionary
        objective_xs.append(objective_x)
        objective_dictionaries.append(objective_dictionary)
        dictionary_norms.append(objective_dictionary.square().sum(dim=1).clamp_min(1e-8))
    num_layers = len(xs)
    num_rows = xs[0].shape[0]
    for x, dictionary in zip(xs, dictionaries):
        if x.shape[0] != num_rows:
            raise ValueError("all x tensors must have the same row count")
        if dictionary.shape[1] != x.shape[1]:
            raise ValueError("dictionary width must match x width")

    all_idx = torch.empty(num_rows, num_sparse, dtype=torch.long, device=xs[0].device)
    all_coefs = torch.empty(num_layers, num_rows, num_sparse, dtype=xs[0].dtype, device=xs[0].device)

    for start in range(0, num_rows, batch_size):
        stop = min(start + batch_size, num_rows)
        xb_list = [x[start:stop] for x in objective_xs]
        batch = xb_list[0].shape[0]
        residuals = [xb.clone() for xb in xb_list]
        supports = torch.empty(batch, num_sparse, dtype=torch.long, device=xs[0].device)
        coefs_by_layer = torch.zeros(num_layers, batch, num_sparse, dtype=xs[0].dtype, device=xs[0].device)

        for step in range(num_sparse):
            if use_ols:
                best = _select_ols_greedy_candidates(
                    residuals=residuals,
                    dictionaries=objective_dictionaries,
                    dictionary_norms=dictionary_norms,
                    support_prefix=supports[:, :step],
                    candidate_chunk=ols_candidate_chunk,
                )
            else:
                score = None
                for residual, dictionary, dictionary_norm in zip(
                    residuals,
                    objective_dictionaries,
                    dictionary_norms,
                ):
                    corr_abs = (residual @ dictionary.T).abs()
                    if score_mode in {"l2", "square", "squared"}:
                        layer_score = corr_abs.square() / dictionary_norm.unsqueeze(0)
                    else:
                        layer_score = corr_abs / dictionary_norm.sqrt().unsqueeze(0)
                    score = layer_score if score is None else score + layer_score
                if step:
                    score.scatter_(1, supports[:, :step], 0.0)
                if candidate_top_m <= 1:
                    best = score.argmax(dim=1)
                else:
                    top_m = min(candidate_top_m, dictionaries[0].shape[0] - step)
                    candidates = score.topk(top_m, dim=1).indices
                    objective = None
                    for xb, dictionary in zip(xb_list, objective_dictionaries):
                        layer_objective = _candidate_refit_objective(
                            xb,
                            dictionary,
                            supports[:, :step],
                            candidates,
                        )
                        objective = layer_objective if objective is None else objective + layer_objective
                    if objective is None:
                        raise AssertionError("missing shared-support objective")
                    best = candidates.gather(1, objective.argmax(dim=1, keepdim=True)).squeeze(1)
            supports[:, step] = best

            for layer_idx, (xb, dictionary) in enumerate(zip(xb_list, objective_dictionaries)):
                coefs, residuals[layer_idx] = _solve_support_coefficients(
                    xb,
                    dictionary,
                    supports[:, : step + 1],
                )
                coefs_by_layer[layer_idx, :, : step + 1] = coefs

        if support_swap_sweeps:
            supports, coefs_by_layer = _refine_shared_support_swaps(
                xb_list=xb_list,
                dictionaries=objective_dictionaries,
                dictionary_norms=dictionary_norms,
                supports=supports,
                score_mode=score_mode,
                candidate_top_m=support_swap_top_m,
                num_sweeps=support_swap_sweeps,
                use_ols_candidates=use_ols,
                ols_candidate_chunk=ols_candidate_chunk,
            )

        all_idx[start:stop] = supports
        all_coefs[:, start:stop] = coefs_by_layer

    return all_idx, all_coefs


def _normalize_num_sparse_schedule(
    schedule: Optional[Sequence[int]],
    *,
    num_support_blocks: int,
    max_num_sparse: int,
) -> Optional[list[int]]:
    if schedule is None:
        return None
    out = [int(value) for value in schedule]
    if len(out) != num_support_blocks:
        raise ValueError(
            f"num_sparse_by_support_block must have {num_support_blocks} entries, got {len(out)}"
        )
    for idx, value in enumerate(out):
        if value <= 0 or value > max_num_sparse:
            raise ValueError(
                f"num_sparse_by_support_block[{idx}]={value} must be in [1, {max_num_sparse}]"
            )
    return out


def _fit_space_objective_weight(
    objective_weight: Optional[torch.Tensor],
    *,
    tail_basis: Optional[torch.Tensor],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if objective_weight is None:
        return None
    weight = objective_weight.to(device=device, dtype=torch.float32).clamp_min(1e-8)
    if tail_basis is not None:
        weight = tail_basis.float().square() @ weight
    return (weight / weight.mean().clamp_min(1e-8)).clamp_min(1e-8)


@torch.no_grad()
def _adaptive_sparse_counts_from_coefs(
    coefs_by_layer: torch.Tensor,
    *,
    sample_weight: Optional[torch.Tensor],
    min_sparse: int,
    target_average: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Allocate per-row prefix lengths from weighted coefficient marginals.

    OMP support order is already a greedy ranking. This helper keeps a prefix
    per row, but lets important rows keep more prefix entries than unimportant
    rows under a target average support budget.
    """
    if coefs_by_layer.ndim != 3:
        raise ValueError(f"coefs_by_layer must be [layers, rows, sparse], got {tuple(coefs_by_layer.shape)}")
    _, num_rows, max_sparse = coefs_by_layer.shape
    min_sparse = max(1, min(int(min_sparse), int(max_sparse)))
    target_average = max(float(min_sparse), min(float(target_average), float(max_sparse)))
    if target_average >= float(max_sparse) - 1.0e-6:
        counts = torch.full((num_rows,), max_sparse, dtype=torch.int16, device=coefs_by_layer.device)
        return counts, {
            "enabled": True,
            "mode": "all_active",
            "min_sparse": int(min_sparse),
            "target_average": float(target_average),
            "mean_sparse": float(max_sparse),
            "max_sparse": int(max_sparse),
        }

    base_total = min_sparse * num_rows
    target_total = int(round(target_average * num_rows))
    extra_budget = max(0, min((max_sparse - min_sparse) * num_rows, target_total - base_total))
    counts = torch.full((num_rows,), min_sparse, dtype=torch.int16, device=coefs_by_layer.device)
    if extra_budget:
        extra_scores = coefs_by_layer.float().square().sum(dim=0)[:, min_sparse:max_sparse]
        if sample_weight is not None:
            weights = sample_weight.to(device=extra_scores.device, dtype=torch.float32).flatten()
            if weights.numel() != num_rows:
                raise ValueError(f"sample_weight has {weights.numel()} rows, expected {num_rows}")
            extra_scores = extra_scores * weights.clamp_min(1.0e-8).unsqueeze(1)
        # Enforce a prefix-compatible ordering before the global top-k.
        extra_scores = torch.cummax(extra_scores.flip(-1), dim=-1).values.flip(-1)
        selected = torch.zeros_like(extra_scores, dtype=torch.bool)
        flat_idx = torch.topk(extra_scores.reshape(-1), k=extra_budget, largest=True).indices
        selected_flat = selected.reshape(-1)
        selected_flat[flat_idx] = True
        counts = counts + selected.sum(dim=1).to(torch.int16)

    counts_float = counts.float()
    hist = torch.bincount(counts.to(torch.long).cpu(), minlength=max_sparse + 1)
    return counts, {
        "enabled": True,
        "mode": "weighted_coef_marginal_prefix",
        "min_sparse": int(min_sparse),
        "target_average": float(target_average),
        "mean_sparse": float(counts_float.mean().item()),
        "p50_sparse": float(counts_float.quantile(0.50).item()),
        "p90_sparse": float(counts_float.quantile(0.90).item()),
        "p99_sparse": float(counts_float.quantile(0.99).item()),
        "max_sparse": int(counts.max().item()),
        "histogram": {str(idx): int(value) for idx, value in enumerate(hist.tolist()) if value},
    }


@torch.no_grad()
def _adaptive_sparse_counts_from_row_weight(
    *,
    sample_weight: Optional[torch.Tensor],
    num_rows: int,
    max_sparse: int,
    min_sparse: int,
    target_average: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Allocate per-row prefix lengths directly from row/task importance."""
    num_rows = int(num_rows)
    max_sparse = int(max_sparse)
    min_sparse = max(1, min(int(min_sparse), max_sparse))
    target_average = max(float(min_sparse), min(float(target_average), float(max_sparse)))
    counts = torch.full((num_rows,), min_sparse, dtype=torch.int16, device=device)
    if target_average >= float(max_sparse) - 1.0e-6:
        counts.fill_(max_sparse)
    else:
        base_total = min_sparse * num_rows
        target_total = int(round(target_average * num_rows))
        extra_budget = max(0, min((max_sparse - min_sparse) * num_rows, target_total - base_total))
        if extra_budget:
            if sample_weight is None:
                scores = torch.ones(num_rows, dtype=torch.float32, device=device)
            else:
                scores = sample_weight.to(device=device, dtype=torch.float32).flatten()
                if scores.numel() != num_rows:
                    raise ValueError(f"sample_weight has {scores.numel()} rows, expected {num_rows}")
                scores = scores.clamp_min(1.0e-8)
            # Allocate each additional prefix slot independently. This makes
            # frequent/calibration-important rows saturate before tail rows.
            score_matrix = scores.unsqueeze(1).expand(num_rows, max_sparse - min_sparse).contiguous()
            flat_idx = torch.topk(score_matrix.reshape(-1), k=extra_budget, largest=True).indices
            selected = torch.zeros(num_rows * (max_sparse - min_sparse), dtype=torch.bool, device=device)
            selected[flat_idx] = True
            counts = counts + selected.view(num_rows, max_sparse - min_sparse).sum(dim=1).to(torch.int16)

    counts_float = counts.float()
    hist = torch.bincount(counts.to(torch.long).cpu(), minlength=max_sparse + 1)
    stats: dict[str, Any] = {
        "enabled": True,
        "mode": "row_weight_prefix",
        "min_sparse": int(min_sparse),
        "target_average": float(target_average),
        "mean_sparse": float(counts_float.mean().item()),
        "p50_sparse": float(counts_float.quantile(0.50).item()),
        "p90_sparse": float(counts_float.quantile(0.90).item()),
        "p99_sparse": float(counts_float.quantile(0.99).item()),
        "max_sparse": int(counts.max().item()),
        "histogram": {str(idx): int(value) for idx, value in enumerate(hist.tolist()) if value},
    }
    if sample_weight is not None:
        weights = sample_weight.to(device=device, dtype=torch.float32).flatten()
        high_mask = counts == int(counts.max().item())
        stats["mean_weight_all"] = float(weights.mean().item())
        stats["mean_weight_max_sparse"] = float(weights[high_mask].mean().item()) if high_mask.any() else None
    return counts, stats


@torch.no_grad()
def _refit_adaptive_sparse_prefixes(
    x_fits: Sequence[torch.Tensor],
    dictionaries: Sequence[torch.Tensor],
    supports: torch.Tensor,
    coefs_by_layer: torch.Tensor,
    row_counts: torch.Tensor,
    *,
    batch_size: int,
) -> torch.Tensor:
    """Resolve LS coefficients for each row's retained support prefix."""
    if coefs_by_layer.ndim != 3:
        raise ValueError(f"coefs_by_layer must be [layers, rows, sparse], got {tuple(coefs_by_layer.shape)}")
    num_layers, num_rows, max_sparse = coefs_by_layer.shape
    if len(x_fits) != num_layers or len(dictionaries) != num_layers:
        raise ValueError("x_fits/dictionaries length must match coefs_by_layer layer axis")
    row_counts = row_counts.to(device=supports.device, dtype=torch.long).flatten()
    if row_counts.numel() != num_rows:
        raise ValueError(f"row_counts has {row_counts.numel()} rows, expected {num_rows}")
    out = torch.zeros_like(coefs_by_layer)
    batch_size = max(1, int(batch_size))
    for sparse_count in row_counts.unique(sorted=True).tolist():
        sparse_count = int(sparse_count)
        if sparse_count <= 0:
            continue
        if sparse_count > max_sparse:
            raise ValueError(f"row sparse count {sparse_count} exceeds max_sparse={max_sparse}")
        rows = torch.nonzero(row_counts == sparse_count, as_tuple=False).flatten()
        if rows.numel() == 0:
            continue
        support_rows = supports.index_select(0, rows)[:, :sparse_count]
        for layer_idx, (x_fit, dictionary) in enumerate(zip(x_fits, dictionaries)):
            layer_out = out[layer_idx]
            for start in range(0, int(rows.numel()), batch_size):
                stop = min(start + batch_size, int(rows.numel()))
                local_rows = rows[start:stop]
                solved, _ = _solve_support_coefficients(
                    x_fit.index_select(0, local_rows),
                    dictionary,
                    support_rows[start:stop],
                )
                layer_out[local_rows, :sparse_count] = solved.to(layer_out.dtype)
    return out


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
        support_block_layers: int = 1,
        num_sparse_by_support_block: Optional[Sequence[int]] = None,
        index_storage_bits: Optional[int] = None,
        atom_dim: Optional[int] = None,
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
        fixed_basis: Optional[torch.Tensor] = None,
        fixed_coef_fp: Optional[torch.Tensor] = None,
        fixed_coef_q4: Optional[torch.Tensor] = None,
        fixed_coef_scales: Optional[torch.Tensor] = None,
        fixed_coef_offsets: Optional[torch.Tensor] = None,
        fixed_coef_group_size: Optional[int] = None,
        tail_basis: Optional[torch.Tensor] = None,
        quantization_mode: str = "affine",
        row_mu: Optional[torch.Tensor] = None,
        row_sigma: Optional[torch.Tensor] = None,
        row_sparse_counts: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if ple_dim != subdim * num_groups:
            raise ValueError("ple_dim must equal subdim * num_groups")
        support_block_layers = int(support_block_layers)
        if support_block_layers <= 0:
            raise ValueError(f"support_block_layers must be positive, got {support_block_layers}")
        num_support_blocks = math.ceil(num_layers / support_block_layers)
        if tuple(indices.shape) != (num_support_blocks, num_groups, vocab_size, num_sparse):
            raise ValueError(f"bad indices shape: {tuple(indices.shape)}")
        sparse_schedule = _normalize_num_sparse_schedule(
            num_sparse_by_support_block,
            num_support_blocks=num_support_blocks,
            max_num_sparse=num_sparse,
        )
        if index_storage_bits is not None:
            index_storage_bits = int(index_storage_bits)
            if index_storage_bits <= 0:
                raise ValueError(f"index_storage_bits must be positive, got {index_storage_bits}")
            if (1 << index_storage_bits) < num_atoms:
                raise ValueError(
                    f"index_storage_bits={index_storage_bits} cannot represent num_atoms={num_atoms}"
                )

        self.num_layers = num_layers
        self.num_groups = num_groups
        self.ple_dim = ple_dim
        self.subdim = subdim
        self.num_atoms = num_atoms
        self.num_sparse = num_sparse
        self.vocab_size = vocab_size
        self.support_block_layers = support_block_layers
        self.num_support_blocks = num_support_blocks
        self.index_storage_bits = index_storage_bits
        if sparse_schedule is None:
            self.num_sparse_by_support_block = None
        else:
            self.register_buffer(
                "num_sparse_by_support_block",
                torch.tensor(sparse_schedule, dtype=torch.int16),
                persistent=True,
            )
        if row_sparse_counts is not None:
            expected_counts_shape = (num_support_blocks, num_groups, vocab_size)
            if tuple(row_sparse_counts.shape) != expected_counts_shape:
                raise ValueError(
                    f"bad row_sparse_counts shape: {tuple(row_sparse_counts.shape)}, "
                    f"expected {expected_counts_shape}"
                )
            row_sparse_counts = row_sparse_counts.to(torch.int16).contiguous()
            min_count = int(row_sparse_counts.min().item())
            max_count = int(row_sparse_counts.max().item())
            if min_count <= 0 or max_count > num_sparse:
                raise ValueError(
                    f"row_sparse_counts values must be in [1, {num_sparse}], "
                    f"got min={min_count} max={max_count}"
                )
            self.register_buffer("row_sparse_counts", row_sparse_counts, persistent=True)
        else:
            self.row_sparse_counts = None
        self.atom_dim = int(atom_dim or subdim)
        if self.atom_dim <= 0:
            raise ValueError(f"atom_dim must be positive, got {self.atom_dim}")
        self.embed_scale = float(embed_scale)
        self.compute_dtype = compute_dtype
        self.quantization_mode = str(quantization_mode)

        idx_dtype = torch.int16 if num_atoms <= 32768 else torch.int32
        self.register_buffer("indices", indices.to(idx_dtype).contiguous(), persistent=True)

        if dict_q4 is not None:
            if dict_scales is None or dict_offsets is None or dict_group_size is None:
                if dict_scales is None or dict_group_size is None:
                    raise ValueError("dict_q4 requires dict_scales and dict_group_size")
            self.dict_quantized = True
            self.dict_group_size = int(dict_group_size)
            self.dict_symmetric = dict_offsets is None
            self.register_buffer("dict_q4", dict_q4.contiguous(), persistent=True)
            self.dict_scales = nn.Parameter(dict_scales.to(compute_dtype).contiguous(), requires_grad=False)
            self.dict_offsets = (
                None
                if dict_offsets is None
                else nn.Parameter(dict_offsets.to(compute_dtype).contiguous(), requires_grad=False)
            )
            self.dict_fp = None
        else:
            if dict_fp is None:
                raise ValueError("dict_fp is required when dict_q4 is absent")
            if int(dict_fp.shape[-1]) != self.atom_dim:
                raise ValueError(f"dict_fp width {int(dict_fp.shape[-1])} does not match atom_dim={self.atom_dim}")
            self.dict_quantized = False
            self.dict_group_size = None
            self.dict_symmetric = False
            self.dict_fp = nn.Parameter(dict_fp.to(compute_dtype).contiguous(), requires_grad=False)

        if tail_basis is not None:
            if tail_basis.ndim != 2 or tuple(tail_basis.shape) != (self.atom_dim, subdim):
                raise ValueError(
                    f"bad tail_basis shape: {tuple(tail_basis.shape)}, expected {(self.atom_dim, subdim)}"
                )
            self.register_buffer("tail_basis", tail_basis.to(compute_dtype).contiguous(), persistent=True)
            self.use_tail_basis = True
        else:
            if self.atom_dim != subdim:
                raise ValueError("tail_basis is required when atom_dim differs from output subdim")
            self.tail_basis = None
            self.use_tail_basis = False

        if coef_q4 is not None:
            if coef_scales is None or coef_group_size is None:
                raise ValueError("coef_q4 requires coef_scales and coef_group_size")
            self.coef_quantized = True
            self.coef_group_size = int(coef_group_size)
            self.coef_symmetric = coef_offsets is None
            self.register_buffer("coef_q4", coef_q4.contiguous(), persistent=True)
            self.coef_scales = nn.Parameter(coef_scales.to(compute_dtype).contiguous(), requires_grad=False)
            self.coef_offsets = (
                None
                if coef_offsets is None
                else nn.Parameter(coef_offsets.to(compute_dtype).contiguous(), requires_grad=False)
            )
            self.coef_fp = None
        else:
            if coef_fp is None:
                raise ValueError("coef_fp is required when coef_q4 is absent")
            self.coef_quantized = False
            self.coef_group_size = None
            self.coef_symmetric = False
            self.coef_fp = nn.Parameter(coef_fp.to(compute_dtype).contiguous(), requires_grad=False)

        if fixed_basis is not None:
            if fixed_basis.ndim != 2 or fixed_basis.shape[1] != subdim:
                raise ValueError(f"bad fixed_basis shape: {tuple(fixed_basis.shape)}")
            fixed_width = int(fixed_basis.shape[0])
            self.register_buffer("fixed_basis", fixed_basis.to(compute_dtype).contiguous(), persistent=True)
            self.fixed_width = fixed_width
        else:
            self.fixed_basis = None
            self.fixed_width = 0

        if self.fixed_width:
            if fixed_coef_q4 is not None:
                if fixed_coef_scales is None or fixed_coef_group_size is None:
                    raise ValueError("fixed_coef_q4 requires fixed_coef_scales and fixed_coef_group_size")
                self.fixed_coef_quantized = True
                self.fixed_coef_group_size = int(fixed_coef_group_size)
                self.fixed_coef_symmetric = fixed_coef_offsets is None
                self.register_buffer("fixed_coef_q4", fixed_coef_q4.contiguous(), persistent=True)
                self.fixed_coef_scales = nn.Parameter(
                    fixed_coef_scales.to(compute_dtype).contiguous(), requires_grad=False
                )
                self.fixed_coef_offsets = (
                    None
                    if fixed_coef_offsets is None
                    else nn.Parameter(fixed_coef_offsets.to(compute_dtype).contiguous(), requires_grad=False)
                )
                self.fixed_coef_fp = None
            else:
                if fixed_coef_fp is None:
                    raise ValueError("fixed_coef_fp is required when fixed_basis is provided")
                if tuple(fixed_coef_fp.shape) != (num_layers, num_groups, vocab_size, self.fixed_width):
                    raise ValueError(f"bad fixed_coef_fp shape: {tuple(fixed_coef_fp.shape)}")
                self.fixed_coef_quantized = False
                self.fixed_coef_group_size = None
                self.fixed_coef_symmetric = False
                self.fixed_coef_fp = nn.Parameter(
                    fixed_coef_fp.to(compute_dtype).contiguous(), requires_grad=False
                )
        else:
            self.fixed_coef_quantized = False
            self.fixed_coef_group_size = None
            self.fixed_coef_symmetric = False
            self.fixed_coef_fp = None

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
        fixed_basis: Optional[torch.Tensor] = None,
        fixed_coef_fp: Optional[torch.Tensor] = None,
        tail_basis: Optional[torch.Tensor] = None,
        support_block_layers: int = 1,
        num_sparse_by_support_block: Optional[Sequence[int]] = None,
        index_storage_bits: Optional[int] = None,
        row_sparse_counts: Optional[torch.Tensor] = None,
    ) -> "SparseCodedPLEEmbedding":
        num_layers, num_groups, num_atoms, subdim = dict_fp.shape
        vocab_size = coef_fp.shape[2]
        output_subdim = ple_dim // num_groups
        num_sparse = coef_fp.shape[3]
        return cls(
            indices=indices,
            num_layers=num_layers,
            num_groups=num_groups,
            ple_dim=ple_dim,
            subdim=output_subdim,
            num_atoms=num_atoms,
            num_sparse=num_sparse,
            vocab_size=vocab_size,
            embed_scale=embed_scale,
            compute_dtype=compute_dtype,
            support_block_layers=support_block_layers,
            num_sparse_by_support_block=num_sparse_by_support_block,
            index_storage_bits=index_storage_bits,
            atom_dim=subdim,
            dict_fp=dict_fp,
            coef_fp=coef_fp,
            row_mu=row_mu,
            row_sigma=row_sigma,
            fixed_basis=fixed_basis,
            fixed_coef_fp=fixed_coef_fp,
            tail_basis=tail_basis,
            row_sparse_counts=row_sparse_counts,
        )

    def to_int4(
        self,
        *,
        dict_group_size: int,
        coef_group_size: int,
        fixed_coef_group_size: Optional[int] = None,
        quantization_mode: str = "affine",
        scale_iters: int = 2,
    ) -> "SparseCodedPLEEmbedding":
        if self.dict_quantized or self.coef_quantized:
            raise RuntimeError("to_int4 expects fp dictionary and coefficients")
        device = self.dict_fp.device
        mode = quantization_mode.strip().lower()
        if mode == "affine":
            if self.atom_dim % dict_group_size != 0:
                raise ValueError("atom_dim must be divisible by dict_group_size for affine quantization")
            if self.num_sparse % coef_group_size != 0:
                raise ValueError("num_sparse must be divisible by coef_group_size for affine quantization")
            dict_q4, dict_scales, dict_offsets = quantize_uint4_affine_groupwise(
                self.dict_fp.detach().float(), group_size=dict_group_size
            )
            coef_q4, coef_scales, coef_offsets = quantize_uint4_affine_groupwise(
                self.coef_fp.detach().float(), group_size=coef_group_size
            )
        elif mode == "symmetric":
            dict_q4, dict_scales = quantize_int4_symmetric_groupwise(
                self.dict_fp.detach().float(), group_size=dict_group_size, scale_iters=scale_iters
            )
            dict_offsets = None
            coef_q4, coef_scales = quantize_int4_symmetric_groupwise(
                self.coef_fp.detach().float(), group_size=coef_group_size, scale_iters=scale_iters
            )
            coef_offsets = None
        else:
            raise ValueError(f"Unknown quantization_mode={quantization_mode!r}; expected affine or symmetric")

        fixed_coef_q4 = fixed_coef_scales = fixed_coef_offsets = None
        resolved_fixed_group = None
        if self.fixed_width:
            resolved_fixed_group = int(fixed_coef_group_size or self.fixed_width)
            if self.fixed_width % resolved_fixed_group != 0:
                raise ValueError("fixed_width must be divisible by fixed_coef_group_size")
            if mode == "affine":
                fixed_coef_q4, fixed_coef_scales, fixed_coef_offsets = quantize_uint4_affine_groupwise(
                    self.fixed_coef_fp.detach().float(), group_size=resolved_fixed_group
                )
            else:
                fixed_coef_q4, fixed_coef_scales = quantize_int4_symmetric_groupwise(
                    self.fixed_coef_fp.detach().float(),
                    group_size=resolved_fixed_group,
                    scale_iters=scale_iters,
                )
                fixed_coef_offsets = None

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
            support_block_layers=self.support_block_layers,
            num_sparse_by_support_block=(
                self.num_sparse_by_support_block.detach().cpu().tolist()
                if self.num_sparse_by_support_block is not None
                else None
            ),
            index_storage_bits=self.index_storage_bits,
            atom_dim=self.atom_dim,
            dict_q4=dict_q4,
            dict_scales=dict_scales,
            dict_offsets=dict_offsets,
            dict_group_size=dict_group_size,
            coef_q4=coef_q4,
            coef_scales=coef_scales,
            coef_offsets=coef_offsets,
            coef_group_size=coef_group_size,
            fixed_basis=self.fixed_basis.detach().clone() if self.fixed_width else None,
            fixed_coef_q4=fixed_coef_q4,
            fixed_coef_scales=fixed_coef_scales,
            fixed_coef_offsets=fixed_coef_offsets,
            fixed_coef_group_size=resolved_fixed_group,
            tail_basis=self.tail_basis.detach().clone() if self.use_tail_basis else None,
            quantization_mode=mode,
            row_mu=self.row_mu.detach().clone() if self.use_prenorm else None,
            row_sigma=self.row_sigma.detach().clone() if self.use_prenorm else None,
            row_sparse_counts=(
                self.row_sparse_counts.detach().clone() if self.row_sparse_counts is not None else None
            ),
        )
        converted.adaptive_sparse_stats = getattr(self, "adaptive_sparse_stats", None)
        return converted.to(device)

    def _gather_atoms(self, layer_idx: int, group_idx: int, flat_atom_idx: torch.LongTensor) -> torch.Tensor:
        if not self.dict_quantized:
            return self.dict_fp[layer_idx, group_idx].index_select(0, flat_atom_idx).to(self.compute_dtype)
        packed = self.dict_q4[layer_idx, group_idx].index_select(0, flat_atom_idx)
        scales = self.dict_scales[layer_idx, group_idx].index_select(0, flat_atom_idx)
        if self.dict_symmetric:
            return dequantize_int4_symmetric_groupwise(
                packed,
                scales,
                group_size=self.dict_group_size,
                width=self.atom_dim,
                dtype=self.compute_dtype,
            )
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
        if self.coef_symmetric:
            return dequantize_int4_symmetric_groupwise(
                packed,
                scales,
                group_size=self.coef_group_size,
                width=self.num_sparse,
                dtype=self.compute_dtype,
            )
        offsets = self.coef_offsets[layer_idx, group_idx].index_select(0, flat_token_idx)
        unpacked = unpack_uint4(packed).to(self.compute_dtype)
        rows, width = unpacked.shape
        grouped = unpacked.view(rows, width // self.coef_group_size, self.coef_group_size)
        deq = grouped * scales.unsqueeze(-1) + offsets.unsqueeze(-1)
        return deq.view(rows, width)

    def _gather_fixed_coefs(self, layer_idx: int, group_idx: int, flat_token_idx: torch.LongTensor) -> torch.Tensor:
        if not self.fixed_width:
            raise RuntimeError("fixed coefficients are not enabled")
        if not self.fixed_coef_quantized:
            return self.fixed_coef_fp[layer_idx, group_idx].index_select(0, flat_token_idx).to(self.compute_dtype)
        packed = self.fixed_coef_q4[layer_idx, group_idx].index_select(0, flat_token_idx)
        scales = self.fixed_coef_scales[layer_idx, group_idx].index_select(0, flat_token_idx)
        if self.fixed_coef_symmetric:
            return dequantize_int4_symmetric_groupwise(
                packed,
                scales,
                group_size=self.fixed_coef_group_size,
                width=self.fixed_width,
                dtype=self.compute_dtype,
            )
        offsets = self.fixed_coef_offsets[layer_idx, group_idx].index_select(0, flat_token_idx)
        unpacked = unpack_uint4(packed)[..., : self.fixed_width].to(self.compute_dtype)
        rows, width = unpacked.shape
        grouped = unpacked.view(rows, width // self.fixed_coef_group_size, self.fixed_coef_group_size)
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
            support_idx = min(layer_idx // self.support_block_layers, self.indices.shape[0] - 1)
            group_outs = []
            for group_idx in range(self.num_groups):
                idx = self.indices[support_idx, group_idx].index_select(0, flat_ids).to(torch.long)
                coefs = self._gather_coefs(layer_idx, group_idx, flat_ids)
                atoms = self._gather_atoms(layer_idx, group_idx, idx.reshape(-1))
                atoms = atoms.view(num_tokens, self.num_sparse, self.atom_dim)
                sub = (coefs.unsqueeze(-1) * atoms).sum(dim=1)
                if self.use_tail_basis:
                    sub = sub @ self.tail_basis.to(self.compute_dtype)
                if self.fixed_width:
                    fixed_coefs = self._gather_fixed_coefs(layer_idx, group_idx, flat_ids)
                    sub = sub + fixed_coefs @ self.fixed_basis.to(self.compute_dtype)
                if self.use_prenorm:
                    mu = self.row_mu[layer_idx, group_idx].index_select(0, flat_ids).to(self.compute_dtype)
                    sigma = self.row_sigma[layer_idx, group_idx].index_select(0, flat_ids).to(self.compute_dtype)
                    sub = sub * sigma.unsqueeze(-1) + mu.unsqueeze(-1)
                group_outs.append(sub)
            layer_outs.append(torch.cat(group_outs, dim=-1).view(batch, seq, self.ple_dim))

        out = torch.stack(layer_outs, dim=2)
        return (out * self.embed_scale).reshape(batch, seq, self.num_layers * self.ple_dim)

    def storage_bytes(self) -> dict[str, int]:
        sparse_schedule = (
            [int(value) for value in self.num_sparse_by_support_block.detach().cpu().tolist()]
            if self.num_sparse_by_support_block is not None
            else None
        )
        row_sparse_counts = (
            self.row_sparse_counts.detach().cpu().to(torch.int64)
            if self.row_sparse_counts is not None
            else None
        )
        if row_sparse_counts is not None:
            index_count = int(row_sparse_counts.sum().item())
        elif sparse_schedule is None:
            index_count = int(self.indices.numel())
        else:
            index_count = int(sum(sparse_schedule)) * self.num_groups * self.vocab_size
        if self.index_storage_bits is None:
            out: dict[str, int] = {"indices": index_count * self.indices.element_size()}
        else:
            out = {"indices": int(math.ceil(index_count * self.index_storage_bits / 8))}
        if row_sparse_counts is not None:
            # Store one 4-bit active prefix length per support-block/group/token.
            out["row_sparse_counts"] = int(math.ceil(row_sparse_counts.numel() * 4 / 8))
        if self.dict_quantized:
            out["dict_q4"] = self.dict_q4.numel() * self.dict_q4.element_size()
            out["dict_scales"] = self.dict_scales.numel() * self.dict_scales.element_size()
            if self.dict_offsets is not None:
                out["dict_offsets"] = self.dict_offsets.numel() * self.dict_offsets.element_size()
        else:
            out["dict_fp"] = self.dict_fp.numel() * self.dict_fp.element_size()
        if self.coef_quantized:
            if row_sparse_counts is not None:
                packed_coef_rows = 0
                coef_scale_rows = 0
                for block_idx in range(self.num_support_blocks):
                    block_start = block_idx * self.support_block_layers
                    block_stop = min(block_start + self.support_block_layers, self.num_layers)
                    block_layers = max(block_stop - block_start, 0)
                    counts = row_sparse_counts[block_idx].clamp_min(0)
                    packed_coef_rows += block_layers * int(torch.div(counts + 1, 2, rounding_mode="floor").sum().item())
                    coef_scale_rows += block_layers * int(
                        torch.div(
                            counts + int(self.coef_group_size) - 1,
                            int(self.coef_group_size),
                            rounding_mode="floor",
                        )
                        .sum()
                        .item()
                    )
                out["coef_q4"] = (
                    packed_coef_rows * self.coef_q4.element_size()
                )
                out["coef_scales"] = (
                    coef_scale_rows * self.coef_scales.element_size()
                )
                if self.coef_offsets is not None:
                    out["coef_offsets"] = coef_scale_rows * self.coef_offsets.element_size()
            elif sparse_schedule is None:
                out["coef_q4"] = self.coef_q4.numel() * self.coef_q4.element_size()
                out["coef_scales"] = self.coef_scales.numel() * self.coef_scales.element_size()
                if self.coef_offsets is not None:
                    out["coef_offsets"] = self.coef_offsets.numel() * self.coef_offsets.element_size()
            else:
                packed_coef_rows = 0
                coef_scale_rows = 0
                for block_idx, sparse_count in enumerate(sparse_schedule):
                    block_start = block_idx * self.support_block_layers
                    block_stop = min(block_start + self.support_block_layers, self.num_layers)
                    block_layers = max(block_stop - block_start, 0)
                    packed_coef_rows += block_layers * math.ceil(sparse_count / 2)
                    coef_scale_rows += block_layers * math.ceil(sparse_count / self.coef_group_size)
                out["coef_q4"] = (
                    packed_coef_rows * self.num_groups * self.vocab_size * self.coef_q4.element_size()
                )
                out["coef_scales"] = (
                    coef_scale_rows * self.num_groups * self.vocab_size * self.coef_scales.element_size()
                )
                if self.coef_offsets is not None:
                    out["coef_offsets"] = (
                        coef_scale_rows * self.num_groups * self.vocab_size * self.coef_offsets.element_size()
                    )
        else:
            if row_sparse_counts is not None:
                coef_values = 0
                for block_idx in range(self.num_support_blocks):
                    block_start = block_idx * self.support_block_layers
                    block_stop = min(block_start + self.support_block_layers, self.num_layers)
                    block_layers = max(block_stop - block_start, 0)
                    coef_values += block_layers * int(row_sparse_counts[block_idx].sum().item())
                out["coef_fp"] = coef_values * self.coef_fp.element_size()
            elif sparse_schedule is None:
                out["coef_fp"] = self.coef_fp.numel() * self.coef_fp.element_size()
            else:
                coef_values = 0
                for block_idx, sparse_count in enumerate(sparse_schedule):
                    block_start = block_idx * self.support_block_layers
                    block_stop = min(block_start + self.support_block_layers, self.num_layers)
                    coef_values += max(block_stop - block_start, 0) * sparse_count
                out["coef_fp"] = coef_values * self.num_groups * self.vocab_size * self.coef_fp.element_size()
        if self.fixed_width:
            out["fixed_basis"] = self.fixed_basis.numel() * self.fixed_basis.element_size()
            if self.fixed_coef_quantized:
                out["fixed_coef_q4"] = self.fixed_coef_q4.numel() * self.fixed_coef_q4.element_size()
                out["fixed_coef_scales"] = self.fixed_coef_scales.numel() * self.fixed_coef_scales.element_size()
                if self.fixed_coef_offsets is not None:
                    out["fixed_coef_offsets"] = (
                        self.fixed_coef_offsets.numel() * self.fixed_coef_offsets.element_size()
                    )
            else:
                out["fixed_coef_fp"] = self.fixed_coef_fp.numel() * self.fixed_coef_fp.element_size()
        if self.use_prenorm:
            out["row_mu"] = self.row_mu.numel() * self.row_mu.element_size()
            out["row_sigma"] = self.row_sigma.numel() * self.row_sigma.element_size()
        if self.use_tail_basis:
            out["tail_basis"] = self.tail_basis.numel() * self.tail_basis.element_size()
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
    fold_prenorm: bool = False,
    fixed_basis: str = "none",
    transform_domain: str = "none",
    dct_lowband_r: int = 0,
    support_block_layers: int = 1,
    num_sparse_by_support_block: Optional[Sequence[int]] = None,
    index_storage_bits: Optional[int] = None,
    shared_dictionary_over_support_block: bool = False,
    shared_support_score: str = "abs",
    support_search_method: str = "omp",
    support_candidate_top_m: int = 1,
    ols_candidate_chunk: int = 1024,
    support_swap_sweeps: int = 0,
    support_swap_top_m: Optional[int] = None,
    dictionary_residual_refresh_fraction: float = 0.0,
    dictionary_residual_refresh_batch: Optional[int] = None,
    dictionary_residual_refresh_iters: int = 1,
    dictionary_residual_refresh_method: str = "top_residual",
    dictionary_residual_refresh_oversample: int = 8,
    dictionary_residual_refresh_kmeans_iters: int = 8,
    dictionary_residual_refresh_diversity_strength: float = 0.5,
    dictionary_residual_refresh_shared_rows: bool = False,
    dictionary_refit_iters: int = 0,
    dictionary_refit_batch: Optional[int] = None,
    dictionary_refit_refresh_support: bool = False,
    dictionary_refit_refresh_top_m: Optional[int] = None,
    adaptive_sparse_budgeting: str = "none",
    adaptive_sparse_min: int = 0,
    adaptive_sparse_target_average: Optional[float] = None,
    objective_weights: Optional[torch.Tensor] = None,
    row_weights: Optional[torch.Tensor] = None,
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
    if fold_prenorm and not prenorm:
        raise ValueError("fold_prenorm requires prenorm=true")
    transform_domain = (transform_domain or "none").strip().lower()
    use_dct_tail = transform_domain in {"dct_tail", "dct_full", "dct"}
    if transform_domain in {"", "none", "off", "false"}:
        use_dct_tail = False
    elif not use_dct_tail:
        raise ValueError(f"Unknown transform_domain={transform_domain!r}; expected none or dct_tail")
    if use_dct_tail and prenorm and not fold_prenorm:
        raise ValueError("transform_domain=dct_tail with prenorm requires fold_prenorm=true")
    if (
        prenorm
        and not fold_prenorm
        and (fixed_basis or "none").strip().lower() not in {"", "none", "off", "false"}
    ):
        raise ValueError("fixed_basis with legacy prenorm would leave coefficients ambiguous; use fold_prenorm=true")
    if use_dct_tail and (fixed_basis or "none").strip().lower() not in {"", "none", "off", "false"}:
        raise ValueError("transform_domain=dct_tail owns the lowband basis; set fixed_basis=none")
    dct_lowband_r = int(dct_lowband_r)
    if use_dct_tail and not (0 <= dct_lowband_r < subdim):
        raise ValueError(f"dct_lowband_r must satisfy 0 <= r < {subdim}, got {dct_lowband_r}")
    support_block_layers = int(support_block_layers)
    if support_block_layers <= 0:
        raise ValueError(f"support_block_layers must be positive, got {support_block_layers}")
    num_support_blocks = math.ceil(num_layers / support_block_layers)
    if objective_weights is not None:
        if tuple(objective_weights.shape) != (num_layers, num_groups, subdim):
            raise ValueError(
                f"objective_weights shape {tuple(objective_weights.shape)} must be "
                f"{(num_layers, num_groups, subdim)}"
            )
        objective_weights = objective_weights.detach().cpu().float()
    row_weights_device = None
    if row_weights is not None:
        if tuple(row_weights.shape) != (vocab_size,):
            raise ValueError(f"row_weights shape {tuple(row_weights.shape)} must be {(vocab_size,)}")
        row_weights_device = row_weights.detach().to(device=device, dtype=torch.float32).clamp_min(1.0e-8)
        row_weights_device = row_weights_device / row_weights_device.mean().clamp_min(1.0e-8)
    sparse_schedule = _normalize_num_sparse_schedule(
        num_sparse_by_support_block,
        num_support_blocks=num_support_blocks,
        max_num_sparse=num_sparse,
    )
    active_sparse_by_block = sparse_schedule or [num_sparse for _ in range(num_support_blocks)]
    shared_dictionary_over_support_block = bool(shared_dictionary_over_support_block)
    shared_support_score = (shared_support_score or "abs").strip().lower()
    if shared_support_score not in {"abs", "l2", "square", "squared"}:
        raise ValueError(f"Unknown shared_support_score={shared_support_score!r}")
    support_search_method = (support_search_method or "omp").strip().lower()
    if support_search_method not in {
        "omp",
        "refit_topm",
        "refit_topm_swap",
        "swap",
        "ols",
        "ols_greedy",
        "ols_swap",
        "schur",
        "schur_greedy",
        "schur_swap",
        "summed_schur",
        "summed_schur_swap",
    }:
        raise ValueError(f"Unknown support_search_method={support_search_method!r}")
    support_candidate_top_m = max(1, int(support_candidate_top_m))
    ols_candidate_chunk = max(1, int(ols_candidate_chunk))
    support_swap_sweeps = max(0, int(support_swap_sweeps))
    support_swap_top_m = max(1, int(support_swap_top_m or support_candidate_top_m))
    dictionary_residual_refresh_fraction = max(0.0, float(dictionary_residual_refresh_fraction))
    dictionary_residual_refresh_iters = max(1, int(dictionary_residual_refresh_iters))
    dictionary_residual_refresh_method = (dictionary_residual_refresh_method or "top_residual").strip().lower()
    if dictionary_residual_refresh_method not in {
        "top_residual",
        "residual_kmeans",
        "kmeans_residual",
        "diverse_top_residual",
    }:
        raise ValueError(f"Unknown dictionary_residual_refresh_method={dictionary_residual_refresh_method!r}")
    dictionary_residual_refresh_oversample = max(1, int(dictionary_residual_refresh_oversample))
    dictionary_residual_refresh_kmeans_iters = max(1, int(dictionary_residual_refresh_kmeans_iters))
    dictionary_residual_refresh_diversity_strength = max(
        0.0,
        float(dictionary_residual_refresh_diversity_strength),
    )
    dictionary_residual_refresh_shared_rows = bool(dictionary_residual_refresh_shared_rows)
    dictionary_refit_iters = max(0, int(dictionary_refit_iters))
    dictionary_refit_batch = max(1, int(dictionary_refit_batch or omp_batch))
    dictionary_residual_refresh_batch = max(1, int(dictionary_residual_refresh_batch or dictionary_refit_batch))
    dictionary_refit_refresh_support = bool(dictionary_refit_refresh_support)
    dictionary_refit_refresh_top_m = max(1, int(dictionary_refit_refresh_top_m or support_candidate_top_m))
    if dictionary_refit_iters and shared_dictionary_over_support_block:
        raise ValueError("dictionary_refit_iters is not supported with shared_dictionary_over_support_block=true")
    adaptive_sparse_budgeting = (adaptive_sparse_budgeting or "none").strip().lower()
    adaptive_sparse_enabled = adaptive_sparse_budgeting not in {"", "none", "off", "false"}
    if adaptive_sparse_enabled and adaptive_sparse_budgeting not in {
        "coef_marginal",
        "marginal_coef",
        "weighted_coef_marginal",
        "weighted_marginal",
        "row_weight",
        "row_weight_rank",
        "token_weight",
        "token_frequency",
    }:
        raise ValueError(
            f"Unknown adaptive_sparse_budgeting={adaptive_sparse_budgeting!r}; "
            "expected none, weighted_coef_marginal, or row_weight"
        )
    if adaptive_sparse_enabled and adaptive_sparse_target_average is None:
        raise ValueError("adaptive_sparse_target_average is required when adaptive sparse budgeting is enabled")
    adaptive_sparse_min = int(adaptive_sparse_min)

    fixed_basis_tensor = (
        make_dct_basis(subdim, start=0, stop=dct_lowband_r, device=device, dtype=torch.float32)
        if use_dct_tail and dct_lowband_r
        else make_fixed_basis(fixed_basis, subdim, device=device, dtype=torch.float32)
    )
    tail_basis_tensor = (
        make_dct_basis(subdim, start=dct_lowband_r, stop=subdim, device=device, dtype=torch.float32)
        if use_dct_tail
        else None
    )
    atom_dim = int(tail_basis_tensor.shape[0]) if tail_basis_tensor is not None else subdim

    dict_full = torch.empty(num_layers, num_groups, num_atoms, atom_dim, dtype=output_dtype)
    coef_full = torch.zeros(num_layers, num_groups, vocab_size, num_sparse, dtype=output_dtype)
    idx_full = torch.zeros(num_support_blocks, num_groups, vocab_size, num_sparse, dtype=torch.int64)
    row_sparse_counts_full = (
        torch.zeros(num_support_blocks, num_groups, vocab_size, dtype=torch.int16)
        if adaptive_sparse_enabled
        else None
    )
    adaptive_sparse_stats: list[dict[str, Any]] = []
    fixed_width = 0 if fixed_basis_tensor is None else int(fixed_basis_tensor.shape[0])
    fixed_coef_full = (
        torch.empty(num_layers, num_groups, vocab_size, fixed_width, dtype=output_dtype)
        if fixed_width
        else None
    )
    if prenorm and not fold_prenorm:
        mu_full = torch.empty(num_layers, num_groups, vocab_size, dtype=output_dtype)
        sigma_full = torch.empty(num_layers, num_groups, vocab_size, dtype=output_dtype)
    else:
        mu_full = sigma_full = None

    if support_block_layers == 1:
        for layer_idx in range(num_layers):
            active_num_sparse = active_sparse_by_block[layer_idx]
            if verbose:
                print(f"PLE sparse layer {layer_idx + 1}/{num_layers}")
            layer_w = weight_cpu[:, layer_idx * ple_dim : (layer_idx + 1) * ple_dim]
            for group_idx in range(num_groups):
                x = layer_w[:, group_idx * subdim : (group_idx + 1) * subdim].to(
                    device=device, dtype=torch.float32
                )
                if use_dct_tail:
                    if fixed_basis_tensor is not None:
                        fixed_coef = x @ fixed_basis_tensor.T
                        fixed_coef_full[layer_idx, group_idx] = fixed_coef.to(output_dtype).cpu()
                    tail = x @ tail_basis_tensor.T
                    if fold_prenorm:
                        sigma = tail.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
                        x_fit = tail / sigma
                    else:
                        x_fit = tail
                elif fold_prenorm:
                    if fixed_basis_tensor is not None:
                        fixed_coef = x @ fixed_basis_tensor.T
                        residual = x - fixed_coef @ fixed_basis_tensor
                        fixed_coef_full[layer_idx, group_idx] = fixed_coef.to(output_dtype).cpu()
                    else:
                        residual = x
                    sigma = residual.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
                    x_fit = residual / sigma
                elif prenorm:
                    mu = x.mean(dim=1, keepdim=True)
                    sigma = x.std(dim=1, keepdim=True).clamp_min(1e-6)
                    x_fit = (x - mu) / sigma
                    mu_full[layer_idx, group_idx] = mu.squeeze(-1).to(output_dtype).cpu()
                    sigma_full[layer_idx, group_idx] = sigma.squeeze(-1).to(output_dtype).cpu()
                else:
                    if fixed_basis_tensor is not None:
                        fixed_coef = x @ fixed_basis_tensor.T
                        x_fit = x - fixed_coef @ fixed_basis_tensor
                        fixed_coef_full[layer_idx, group_idx] = fixed_coef.to(output_dtype).cpu()
                    else:
                        x_fit = x

                if verbose:
                    print(f"  group {group_idx + 1}/{num_groups}: kmeans K={num_atoms} atom_dim={atom_dim}")
                centers, _ = gpu_kmeans(
                    x_fit,
                    num_codes=num_atoms,
                    n_iter=kmeans_iters,
                    chunk=kmeans_chunk,
                    seed=seed + 1000 * layer_idx + group_idx,
                    sample_weight=row_weights_device,
                )
                dictionary = centers / centers.norm(dim=1, keepdim=True).clamp_min(1e-6)

                if verbose:
                    print(
                        f"  group {group_idx + 1}/{num_groups}: "
                        f"omp s={active_num_sparse}/{num_sparse} top_m={support_candidate_top_m}"
                    )
                fit_weight = _fit_space_objective_weight(
                    objective_weights[layer_idx, group_idx] if objective_weights is not None else None,
                    tail_basis=tail_basis_tensor,
                    device=device,
                )
                idx, coefs = batched_omp(
                    x_fit,
                    dictionary,
                    num_sparse=active_num_sparse,
                    batch_size=omp_batch,
                    candidate_top_m=support_candidate_top_m,
                    objective_weight=fit_weight,
                    support_search_method=support_search_method,
                    ols_candidate_chunk=ols_candidate_chunk,
                )
                if dictionary_residual_refresh_fraction > 0.0:
                    for refresh_iter in range(dictionary_residual_refresh_iters):
                        if verbose:
                            print(
                                f"  group {group_idx + 1}/{num_groups}: residual atom refresh "
                                f"{refresh_iter + 1}/{dictionary_residual_refresh_iters} "
                                f"method={dictionary_residual_refresh_method} "
                                f"fraction={dictionary_residual_refresh_fraction:g}"
                            )
                        dictionary, refresh_stats = _refresh_dictionary_from_residuals(
                            x_fit,
                            dictionary,
                            idx,
                            coefs,
                            replace_fraction=dictionary_residual_refresh_fraction,
                            batch_size=dictionary_residual_refresh_batch,
                            method=dictionary_residual_refresh_method,
                            oversample=dictionary_residual_refresh_oversample,
                            kmeans_iters=dictionary_residual_refresh_kmeans_iters,
                            kmeans_chunk=kmeans_chunk,
                            diversity_strength=dictionary_residual_refresh_diversity_strength,
                            seed=seed + 2000 * layer_idx + 97 * refresh_iter + group_idx,
                            sample_weight=row_weights_device,
                            objective_weight=fit_weight,
                        )
                        if verbose:
                            print(
                                f"    refreshed atoms={refresh_stats['num_replaced']} "
                                f"usage={refresh_stats['min_replaced_usage']:.0f}"
                                f"..{refresh_stats['max_replaced_usage']:.0f} "
                                f"source_resid={refresh_stats['mean_source_residual_norm']:.4f}"
                            )
                        idx, coefs = batched_omp(
                            x_fit,
                            dictionary,
                            num_sparse=active_num_sparse,
                            batch_size=omp_batch,
                            candidate_top_m=support_candidate_top_m,
                            objective_weight=fit_weight,
                            support_search_method=support_search_method,
                            ols_candidate_chunk=ols_candidate_chunk,
                        )
                if dictionary_refit_iters:
                    if verbose:
                        print(
                            f"  group {group_idx + 1}/{num_groups}: "
                            f"dictionary refit iters={dictionary_refit_iters} "
                            f"refresh_support={dictionary_refit_refresh_support}"
                        )
                    if dictionary_refit_refresh_support:
                        dictionary, idx, coefs = _refit_dictionary_then_refresh_support(
                            x_fit,
                            dictionary,
                            idx,
                            coefs,
                            num_iters=dictionary_refit_iters,
                            refit_batch_size=dictionary_refit_batch,
                            omp_batch_size=omp_batch,
                            num_sparse=active_num_sparse,
                            candidate_top_m=dictionary_refit_refresh_top_m,
                            objective_weight=fit_weight,
                            support_search_method=support_search_method,
                            ols_candidate_chunk=ols_candidate_chunk,
                            sample_weight=row_weights_device,
                        )
                    else:
                        dictionary, coefs = _refit_dictionary_fixed_support(
                            x_fit,
                            dictionary,
                            idx,
                            coefs,
                            num_iters=dictionary_refit_iters,
                            batch_size=dictionary_refit_batch,
                            sample_weight=row_weights_device,
                            objective_weight=fit_weight,
                        )
                if adaptive_sparse_enabled:
                    target_average = min(float(adaptive_sparse_target_average), float(active_num_sparse))
                    if adaptive_sparse_budgeting in {"row_weight", "row_weight_rank", "token_weight", "token_frequency"}:
                        row_counts, adaptive_stats = _adaptive_sparse_counts_from_row_weight(
                            sample_weight=row_weights_device,
                            num_rows=vocab_size,
                            max_sparse=active_num_sparse,
                            min_sparse=adaptive_sparse_min,
                            target_average=target_average,
                            device=device,
                        )
                    else:
                        row_counts, adaptive_stats = _adaptive_sparse_counts_from_coefs(
                            coefs.unsqueeze(0),
                            sample_weight=row_weights_device,
                            min_sparse=adaptive_sparse_min,
                            target_average=target_average,
                        )
                    coefs = _refit_adaptive_sparse_prefixes(
                        [x_fit],
                        [dictionary],
                        idx,
                        coefs.unsqueeze(0),
                        row_counts,
                        batch_size=dictionary_refit_batch,
                    )[0]
                    if row_sparse_counts_full is None:
                        raise AssertionError("missing adaptive row sparse count buffer")
                    row_sparse_counts_full[layer_idx, group_idx] = row_counts.cpu()
                    adaptive_stats.update(
                        {
                            "layer": int(layer_idx),
                            "group": int(group_idx),
                            "support_block": int(layer_idx),
                            "active_sparse": int(active_num_sparse),
                        }
                    )
                    adaptive_sparse_stats.append(adaptive_stats)
                    if verbose:
                        print(
                            f"  group {group_idx + 1}/{num_groups}: adaptive sparse "
                            f"avg={adaptive_stats['mean_sparse']:.2f} "
                            f"min={adaptive_stats['min_sparse']} max={adaptive_stats['max_sparse']}"
                        )
                if fold_prenorm:
                    coefs = coefs * sigma
                dict_full[layer_idx, group_idx] = dictionary.to(output_dtype).cpu()
                coef_full[layer_idx, group_idx, :, :active_num_sparse] = coefs.to(output_dtype).cpu()
                idx_full[layer_idx, group_idx, :, :active_num_sparse] = idx.cpu()

                del x, x_fit, centers, dictionary, idx, coefs
                if use_dct_tail:
                    del tail
                    if fixed_basis_tensor is not None:
                        del fixed_coef
                    if fold_prenorm:
                        del sigma
                elif fold_prenorm:
                    del sigma
                    if fixed_basis_tensor is not None:
                        del fixed_coef, residual
                    else:
                        del residual
                elif prenorm:
                    del mu, sigma
                elif fixed_basis_tensor is not None:
                    del fixed_coef
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    else:
        for group_idx in range(num_groups):
            if verbose:
                print(f"PLE sparse shared-support group {group_idx + 1}/{num_groups}")
            for block_start in range(0, num_layers, support_block_layers):
                block_stop = min(block_start + support_block_layers, num_layers)
                block_idx = block_start // support_block_layers
                active_num_sparse = active_sparse_by_block[block_idx]
                x_fits: list[torch.Tensor] = []
                dictionaries: list[torch.Tensor] = []
                fold_sigmas: list[torch.Tensor | None] = []
                block_layers = list(range(block_start, block_stop))
                if verbose:
                    layer_text = ",".join(str(layer + 1) for layer in block_layers)
                    print(f"  support block {block_idx + 1}/{num_support_blocks}: layers={layer_text}")

                for layer_idx in block_layers:
                    layer_w = weight_cpu[:, layer_idx * ple_dim : (layer_idx + 1) * ple_dim]
                    x = layer_w[:, group_idx * subdim : (group_idx + 1) * subdim].to(
                        device=device, dtype=torch.float32
                    )
                    if use_dct_tail:
                        if fixed_basis_tensor is not None:
                            fixed_coef = x @ fixed_basis_tensor.T
                            fixed_coef_full[layer_idx, group_idx] = fixed_coef.to(output_dtype).cpu()
                        tail = x @ tail_basis_tensor.T
                        if fold_prenorm:
                            sigma = tail.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
                            x_fit = tail / sigma
                            fold_sigmas.append(sigma)
                        else:
                            x_fit = tail
                            fold_sigmas.append(None)
                    elif fold_prenorm:
                        if fixed_basis_tensor is not None:
                            fixed_coef = x @ fixed_basis_tensor.T
                            residual = x - fixed_coef @ fixed_basis_tensor
                            fixed_coef_full[layer_idx, group_idx] = fixed_coef.to(output_dtype).cpu()
                        else:
                            residual = x
                        sigma = residual.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
                        x_fit = residual / sigma
                        fold_sigmas.append(sigma)
                    elif prenorm:
                        mu = x.mean(dim=1, keepdim=True)
                        sigma = x.std(dim=1, keepdim=True).clamp_min(1e-6)
                        x_fit = (x - mu) / sigma
                        mu_full[layer_idx, group_idx] = mu.squeeze(-1).to(output_dtype).cpu()
                        sigma_full[layer_idx, group_idx] = sigma.squeeze(-1).to(output_dtype).cpu()
                        fold_sigmas.append(None)
                    else:
                        if fixed_basis_tensor is not None:
                            fixed_coef = x @ fixed_basis_tensor.T
                            x_fit = x - fixed_coef @ fixed_basis_tensor
                            fixed_coef_full[layer_idx, group_idx] = fixed_coef.to(output_dtype).cpu()
                        else:
                            x_fit = x
                        fold_sigmas.append(None)

                    x_fits.append(x_fit)
                    del x
                    if use_dct_tail:
                        del tail
                        if fixed_basis_tensor is not None:
                            del fixed_coef
                    elif fold_prenorm:
                        if fixed_basis_tensor is not None:
                            del fixed_coef, residual
                        else:
                            del residual
                    elif prenorm:
                        del mu, sigma
                    elif fixed_basis_tensor is not None:
                        del fixed_coef

                    if not shared_dictionary_over_support_block:
                        if verbose:
                            print(
                                f"    layer {layer_idx + 1}/{num_layers}: "
                                f"kmeans K={num_atoms} atom_dim={atom_dim}"
                            )
                        centers, _ = gpu_kmeans(
                            x_fit,
                            num_codes=num_atoms,
                            n_iter=kmeans_iters,
                            chunk=kmeans_chunk,
                            seed=seed + 1000 * layer_idx + group_idx,
                            sample_weight=row_weights_device,
                        )
                        dictionary = centers / centers.norm(dim=1, keepdim=True).clamp_min(1e-6)
                        dict_full[layer_idx, group_idx] = dictionary.to(output_dtype).cpu()
                        dictionaries.append(dictionary)
                        del centers

                if shared_dictionary_over_support_block:
                    if verbose:
                        print(
                            f"    block dictionary: pooled_layers={len(block_layers)} "
                            f"kmeans K={num_atoms} atom_dim={atom_dim}"
                        )
                    pooled_fit = torch.cat(x_fits, dim=0)
                    centers, _ = gpu_kmeans(
                        pooled_fit,
                        num_codes=num_atoms,
                        n_iter=kmeans_iters,
                        chunk=kmeans_chunk,
                        seed=seed + 100000 + 1000 * block_idx + group_idx,
                        sample_weight=(
                            row_weights_device.repeat(len(block_layers))
                            if row_weights_device is not None
                            else None
                        ),
                    )
                    shared_dictionary = centers / centers.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    dictionaries = [shared_dictionary for _ in block_layers]
                    for layer_idx in block_layers:
                        dict_full[layer_idx, group_idx] = shared_dictionary.to(output_dtype).cpu()
                    del pooled_fit, centers

                if verbose:
                    print(
                        f"    shared-support omp L={len(block_layers)} s={active_num_sparse}/{num_sparse} "
                        f"score={shared_support_score} search={support_search_method} "
                        f"top_m={support_candidate_top_m} ols_chunk={ols_candidate_chunk} "
                        f"swap_sweeps={support_swap_sweeps} swap_top_m={support_swap_top_m}"
                    )
                idx, coefs_by_layer = batched_shared_support_omp(
                    x_fits,
                    dictionaries,
                    num_sparse=active_num_sparse,
                    batch_size=omp_batch,
                    score_mode=shared_support_score,
                    candidate_top_m=support_candidate_top_m,
                    support_search_method=support_search_method,
                    ols_candidate_chunk=ols_candidate_chunk,
                    support_swap_sweeps=support_swap_sweeps,
                    support_swap_top_m=support_swap_top_m,
                    objective_weights=[
                        _fit_space_objective_weight(
                            objective_weights[layer_idx, group_idx] if objective_weights is not None else None,
                            tail_basis=tail_basis_tensor,
                            device=device,
                        )
                        for layer_idx in block_layers
                    ],
                )
                if dictionary_residual_refresh_fraction > 0.0:
                    for refresh_iter in range(dictionary_residual_refresh_iters):
                        if verbose:
                            print(
                                f"    residual atom refresh {refresh_iter + 1}/"
                                f"{dictionary_residual_refresh_iters} "
                                f"method={dictionary_residual_refresh_method} "
                                f"fraction={dictionary_residual_refresh_fraction:g}"
                            )
                        refreshed_dictionaries: list[torch.Tensor] = []
                        for local_idx, (x_fit, dictionary) in enumerate(zip(x_fits, dictionaries)):
                            refreshed_dictionary, refresh_stats = _refresh_dictionary_from_residuals(
                                x_fit,
                                dictionary,
                                idx,
                                coefs_by_layer[local_idx],
                                replace_fraction=dictionary_residual_refresh_fraction,
                                batch_size=dictionary_residual_refresh_batch,
                                method=dictionary_residual_refresh_method,
                                oversample=dictionary_residual_refresh_oversample,
                                kmeans_iters=dictionary_residual_refresh_kmeans_iters,
                                kmeans_chunk=kmeans_chunk,
                                diversity_strength=dictionary_residual_refresh_diversity_strength,
                                seed=seed + 2000 * (block_layers[local_idx] + 1) + 97 * refresh_iter + group_idx,
                                sample_weight=row_weights_device,
                                objective_weight=_fit_space_objective_weight(
                                    objective_weights[block_layers[local_idx], group_idx]
                                    if objective_weights is not None
                                    else None,
                                    tail_basis=tail_basis_tensor,
                                    device=device,
                                ),
                            )
                            refreshed_dictionaries.append(refreshed_dictionary)
                            if verbose:
                                print(
                                    f"      layer {block_layers[local_idx] + 1}: "
                                    f"refreshed={refresh_stats['num_replaced']} "
                                    f"usage={refresh_stats['min_replaced_usage']:.0f}"
                                    f"..{refresh_stats['max_replaced_usage']:.0f} "
                                    f"source_resid={refresh_stats['mean_source_residual_norm']:.4f}"
                                )
                        dictionaries = refreshed_dictionaries
                        idx, coefs_by_layer = batched_shared_support_omp(
                            x_fits,
                            dictionaries,
                            num_sparse=active_num_sparse,
                            batch_size=omp_batch,
                            score_mode=shared_support_score,
                            candidate_top_m=support_candidate_top_m,
                            support_search_method=support_search_method,
                            ols_candidate_chunk=ols_candidate_chunk,
                            support_swap_sweeps=support_swap_sweeps,
                            support_swap_top_m=support_swap_top_m,
                            objective_weights=[
                                _fit_space_objective_weight(
                                    objective_weights[layer_idx, group_idx] if objective_weights is not None else None,
                                    tail_basis=tail_basis_tensor,
                                    device=device,
                                )
                                for layer_idx in block_layers
                            ],
                        )
                if dictionary_refit_iters:
                    if verbose:
                        print(
                            f"    dictionary refit iters={dictionary_refit_iters} "
                            f"refresh_support={dictionary_refit_refresh_support}"
                        )
                    for refit_iter in range(dictionary_refit_iters):
                        refit_dictionaries: list[torch.Tensor] = []
                        refit_coefs: list[torch.Tensor] = []
                        for local_idx, (x_fit, dictionary) in enumerate(zip(x_fits, dictionaries)):
                            refit_dictionary, refit_coef = _refit_dictionary_fixed_support(
                                x_fit,
                                dictionary,
                                idx,
                                coefs_by_layer[local_idx],
                                num_iters=1,
                                batch_size=dictionary_refit_batch,
                                sample_weight=row_weights_device,
                                objective_weight=_fit_space_objective_weight(
                                    objective_weights[block_layers[local_idx], group_idx]
                                    if objective_weights is not None
                                    else None,
                                    tail_basis=tail_basis_tensor,
                                    device=device,
                                ),
                            )
                            refit_dictionaries.append(refit_dictionary)
                            refit_coefs.append(refit_coef)
                        dictionaries = refit_dictionaries
                        coefs_by_layer = torch.stack(refit_coefs, dim=0)
                        if dictionary_refit_refresh_support:
                            if verbose:
                                print(
                                    f"    support refresh {refit_iter + 1}/{dictionary_refit_iters} "
                                    f"top_m={dictionary_refit_refresh_top_m}"
                                )
                            idx, coefs_by_layer = batched_shared_support_omp(
                                x_fits,
                                dictionaries,
                                num_sparse=active_num_sparse,
                                batch_size=omp_batch,
                                score_mode=shared_support_score,
                                candidate_top_m=dictionary_refit_refresh_top_m,
                                support_search_method=support_search_method,
                                ols_candidate_chunk=ols_candidate_chunk,
                                support_swap_sweeps=support_swap_sweeps,
                                support_swap_top_m=support_swap_top_m,
                                objective_weights=[
                                    _fit_space_objective_weight(
                                        objective_weights[layer_idx, group_idx]
                                        if objective_weights is not None
                                        else None,
                                        tail_basis=tail_basis_tensor,
                                        device=device,
                                    )
                                    for layer_idx in block_layers
                                ],
                            )
                if adaptive_sparse_enabled:
                    target_average = min(float(adaptive_sparse_target_average), float(active_num_sparse))
                    if adaptive_sparse_budgeting in {"row_weight", "row_weight_rank", "token_weight", "token_frequency"}:
                        row_counts, adaptive_stats = _adaptive_sparse_counts_from_row_weight(
                            sample_weight=row_weights_device,
                            num_rows=vocab_size,
                            max_sparse=active_num_sparse,
                            min_sparse=adaptive_sparse_min,
                            target_average=target_average,
                            device=device,
                        )
                    else:
                        row_counts, adaptive_stats = _adaptive_sparse_counts_from_coefs(
                            coefs_by_layer,
                            sample_weight=row_weights_device,
                            min_sparse=adaptive_sparse_min,
                            target_average=target_average,
                        )
                    coefs_by_layer = _refit_adaptive_sparse_prefixes(
                        x_fits,
                        dictionaries,
                        idx,
                        coefs_by_layer,
                        row_counts,
                        batch_size=dictionary_refit_batch,
                    )
                    if row_sparse_counts_full is None:
                        raise AssertionError("missing adaptive row sparse count buffer")
                    row_sparse_counts_full[block_idx, group_idx] = row_counts.cpu()
                    adaptive_stats.update(
                        {
                            "support_block": int(block_idx),
                            "group": int(group_idx),
                            "layers": [int(layer_idx) for layer_idx in block_layers],
                            "active_sparse": int(active_num_sparse),
                        }
                    )
                    adaptive_sparse_stats.append(adaptive_stats)
                    if verbose:
                        print(
                            f"    adaptive sparse avg={adaptive_stats['mean_sparse']:.2f} "
                            f"min={adaptive_stats['min_sparse']} max={adaptive_stats['max_sparse']}"
                        )
                idx_full[block_idx, group_idx, :, :active_num_sparse] = idx.cpu()
                for local_idx, layer_idx in enumerate(block_layers):
                    coefs = coefs_by_layer[local_idx]
                    if fold_prenorm:
                        sigma = fold_sigmas[local_idx]
                        if sigma is None:
                            raise AssertionError("missing fold sigma")
                        coefs = coefs * sigma
                    dict_full[layer_idx, group_idx] = dictionaries[local_idx].to(output_dtype).cpu()
                    coef_full[layer_idx, group_idx, :, :active_num_sparse] = coefs.to(output_dtype).cpu()

                del idx, coefs_by_layer, x_fits, dictionaries, fold_sigmas
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    result = SparseCodedPLEEmbedding.from_fp(
        indices=idx_full,
        dict_fp=dict_full,
        coef_fp=coef_full,
        ple_dim=ple_dim,
        embed_scale=math.sqrt(ple_dim),
        compute_dtype=output_dtype,
        row_mu=mu_full,
        row_sigma=sigma_full,
        fixed_basis=fixed_basis_tensor.cpu().to(output_dtype) if fixed_basis_tensor is not None else None,
        fixed_coef_fp=fixed_coef_full,
        tail_basis=tail_basis_tensor.cpu().to(output_dtype) if tail_basis_tensor is not None else None,
        support_block_layers=support_block_layers,
        num_sparse_by_support_block=sparse_schedule,
        index_storage_bits=index_storage_bits,
        row_sparse_counts=row_sparse_counts_full,
    )
    result.adaptive_sparse_stats = adaptive_sparse_stats if adaptive_sparse_enabled else None
    return result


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
    indices_cpu = compressed.indices.detach().cpu()
    sparse_schedule = (
        compressed.num_sparse_by_support_block.detach().cpu()
        if compressed.num_sparse_by_support_block is not None
        else None
    )
    payload: dict[str, Any] = {
        "embed_scale": compressed.embed_scale,
        "num_layers": compressed.num_layers,
        "num_groups": compressed.num_groups,
        "ple_dim": compressed.ple_dim,
        "subdim": compressed.subdim,
        "atom_dim": compressed.atom_dim,
        "num_atoms": compressed.num_atoms,
        "num_sparse": compressed.num_sparse,
        "vocab_size": compressed.vocab_size,
        "support_block_layers": compressed.support_block_layers,
        "num_support_blocks": compressed.num_support_blocks,
        "index_storage_bits": compressed.index_storage_bits,
        "num_sparse_by_support_block": sparse_schedule,
        "row_sparse_counts": (
            compressed.row_sparse_counts.detach().cpu()
            if compressed.row_sparse_counts is not None
            else None
        ),
        "dict_quantized": compressed.dict_quantized,
        "coef_quantized": compressed.coef_quantized,
        "use_prenorm": compressed.use_prenorm,
        "quantization_mode": compressed.quantization_mode,
        "fixed_width": compressed.fixed_width,
        "use_tail_basis": compressed.use_tail_basis,
    }
    if compressed.index_storage_bits == 14:
        active_indices = flatten_active_indices(indices_cpu, sparse_schedule)
        payload["indices_encoding"] = "packed_uint14_active"
        payload["indices_shape"] = tuple(int(value) for value in indices_cpu.shape)
        payload["indices_num_values"] = int(active_indices.numel())
        payload["indices_packed"] = pack_indices_14bit(active_indices)
    else:
        payload["indices_encoding"] = "tensor"
        payload["indices"] = indices_cpu
    if compressed.fixed_width:
        payload["fixed_basis"] = compressed.fixed_basis.detach().cpu()
    if compressed.use_tail_basis:
        payload["tail_basis"] = compressed.tail_basis.detach().cpu()
    if compressed.use_prenorm:
        payload["row_mu"] = compressed.row_mu.detach().cpu()
        payload["row_sigma"] = compressed.row_sigma.detach().cpu()
    if compressed.dict_quantized:
        payload["dict_q4"] = compressed.dict_q4.detach().cpu()
        payload["dict_scales"] = compressed.dict_scales.detach().cpu()
        payload["dict_symmetric"] = compressed.dict_symmetric
        if compressed.dict_offsets is not None:
            payload["dict_offsets"] = compressed.dict_offsets.detach().cpu()
        payload["dict_group_size"] = compressed.dict_group_size
    else:
        payload["dict_fp"] = compressed.dict_fp.detach().cpu()
    if compressed.coef_quantized:
        if sparse_schedule is not None and compressed.coef_symmetric:
            payload["coef_encoding"] = "scheduled_active"
            payload["coef_q4_shape"] = tuple(int(value) for value in compressed.coef_q4.shape)
            payload["coef_q4"] = flatten_active_scheduled_tensor(
                compressed.coef_q4,
                num_sparse_by_support_block=sparse_schedule,
                support_block_layers=compressed.support_block_layers,
                mode="q4",
            )
            payload["coef_scales_shape"] = tuple(int(value) for value in compressed.coef_scales.shape)
            payload["coef_scales"] = flatten_active_scheduled_tensor(
                compressed.coef_scales,
                num_sparse_by_support_block=sparse_schedule,
                support_block_layers=compressed.support_block_layers,
                mode="scale",
                group_size=compressed.coef_group_size,
            )
        else:
            payload["coef_encoding"] = "tensor"
            payload["coef_q4"] = compressed.coef_q4.detach().cpu()
            payload["coef_scales"] = compressed.coef_scales.detach().cpu()
        payload["coef_symmetric"] = compressed.coef_symmetric
        if compressed.coef_offsets is not None:
            if sparse_schedule is not None and compressed.coef_symmetric:
                payload["coef_offsets_shape"] = tuple(int(value) for value in compressed.coef_offsets.shape)
                payload["coef_offsets"] = flatten_active_scheduled_tensor(
                    compressed.coef_offsets,
                    num_sparse_by_support_block=sparse_schedule,
                    support_block_layers=compressed.support_block_layers,
                    mode="scale",
                    group_size=compressed.coef_group_size,
                )
            else:
                payload["coef_offsets"] = compressed.coef_offsets.detach().cpu()
        payload["coef_group_size"] = compressed.coef_group_size
    else:
        if sparse_schedule is not None:
            payload["coef_encoding"] = "scheduled_active"
            payload["coef_fp_shape"] = tuple(int(value) for value in compressed.coef_fp.shape)
            payload["coef_fp"] = flatten_active_scheduled_tensor(
                compressed.coef_fp,
                num_sparse_by_support_block=sparse_schedule,
                support_block_layers=compressed.support_block_layers,
                mode="values",
            )
        else:
            payload["coef_encoding"] = "tensor"
            payload["coef_fp"] = compressed.coef_fp.detach().cpu()
    if compressed.fixed_width:
        if compressed.fixed_coef_quantized:
            payload["fixed_coef_q4"] = compressed.fixed_coef_q4.detach().cpu()
            payload["fixed_coef_scales"] = compressed.fixed_coef_scales.detach().cpu()
            payload["fixed_coef_symmetric"] = compressed.fixed_coef_symmetric
            if compressed.fixed_coef_offsets is not None:
                payload["fixed_coef_offsets"] = compressed.fixed_coef_offsets.detach().cpu()
            payload["fixed_coef_group_size"] = compressed.fixed_coef_group_size
        else:
            payload["fixed_coef_fp"] = compressed.fixed_coef_fp.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def indices_from_sparse_ple_payload(payload: dict[str, Any]) -> torch.Tensor:
    """Decode indices from either legacy tensor payloads or packed idx14 payloads."""
    if "indices" in payload:
        return payload["indices"]
    encoding = str(payload.get("indices_encoding", ""))
    if encoding != "packed_uint14_active":
        raise ValueError(f"Unsupported sparse PLE indices encoding: {encoding!r}")
    flat = unpack_indices_14bit(payload["indices_packed"], count=int(payload["indices_num_values"]))
    return restore_active_indices(
        flat,
        indices_shape=payload["indices_shape"],
        num_sparse_by_support_block=payload.get("num_sparse_by_support_block"),
    )


def sparse_ple_from_payload(payload: dict[str, Any], *, compute_dtype: torch.dtype) -> SparseCodedPLEEmbedding:
    """Build a SparseCodedPLEEmbedding from a serialized payload."""
    common_kwargs = dict(
        indices=indices_from_sparse_ple_payload(payload),
        num_layers=int(payload["num_layers"]),
        num_groups=int(payload["num_groups"]),
        ple_dim=int(payload["ple_dim"]),
        subdim=int(payload["subdim"]),
        atom_dim=int(payload.get("atom_dim", payload["subdim"])),
        num_atoms=int(payload["num_atoms"]),
        num_sparse=int(payload["num_sparse"]),
        vocab_size=int(payload["vocab_size"]),
        embed_scale=float(payload["embed_scale"]),
        compute_dtype=compute_dtype,
        support_block_layers=int(payload.get("support_block_layers", 1)),
        num_sparse_by_support_block=payload.get("num_sparse_by_support_block"),
        row_sparse_counts=payload.get("row_sparse_counts"),
        index_storage_bits=payload.get("index_storage_bits"),
        fixed_basis=payload.get("fixed_basis"),
        tail_basis=payload.get("tail_basis"),
        quantization_mode=str(payload.get("quantization_mode", "affine")),
    )

    dict_kwargs: dict[str, Any]
    if payload.get("dict_quantized", False):
        dict_kwargs = dict(
            dict_q4=payload["dict_q4"],
            dict_scales=payload["dict_scales"],
            dict_offsets=payload.get("dict_offsets"),
            dict_group_size=int(payload["dict_group_size"]),
        )
    else:
        dict_kwargs = dict(dict_fp=payload["dict_fp"])

    coef_kwargs: dict[str, Any]
    if payload.get("coef_quantized", False):
        coef_encoding = str(payload.get("coef_encoding", "tensor"))
        coef_q4 = payload["coef_q4"]
        coef_scales = payload["coef_scales"]
        coef_offsets = payload.get("coef_offsets")
        if coef_encoding == "scheduled_active":
            coef_q4 = restore_active_scheduled_tensor(
                coef_q4,
                tensor_shape=payload["coef_q4_shape"],
                num_sparse_by_support_block=payload.get("num_sparse_by_support_block"),
                support_block_layers=int(payload.get("support_block_layers", 1)),
                mode="q4",
                fill_value=0x88 if bool(payload.get("coef_symmetric", False)) else 0,
            )
            coef_scales = restore_active_scheduled_tensor(
                coef_scales,
                tensor_shape=payload["coef_scales_shape"],
                num_sparse_by_support_block=payload.get("num_sparse_by_support_block"),
                support_block_layers=int(payload.get("support_block_layers", 1)),
                mode="scale",
                group_size=int(payload["coef_group_size"]),
            )
            if coef_offsets is not None:
                coef_offsets = restore_active_scheduled_tensor(
                    coef_offsets,
                    tensor_shape=payload["coef_offsets_shape"],
                    num_sparse_by_support_block=payload.get("num_sparse_by_support_block"),
                    support_block_layers=int(payload.get("support_block_layers", 1)),
                    mode="scale",
                    group_size=int(payload["coef_group_size"]),
                )
        elif coef_encoding != "tensor":
            raise ValueError(f"Unsupported sparse PLE coefficient encoding: {coef_encoding!r}")
        coef_kwargs = dict(
            coef_q4=coef_q4,
            coef_scales=coef_scales,
            coef_offsets=coef_offsets,
            coef_group_size=int(payload["coef_group_size"]),
        )
    else:
        coef_encoding = str(payload.get("coef_encoding", "tensor"))
        coef_fp = payload["coef_fp"]
        if coef_encoding == "scheduled_active":
            coef_fp = restore_active_scheduled_tensor(
                coef_fp,
                tensor_shape=payload["coef_fp_shape"],
                num_sparse_by_support_block=payload.get("num_sparse_by_support_block"),
                support_block_layers=int(payload.get("support_block_layers", 1)),
                mode="values",
            )
        elif coef_encoding != "tensor":
            raise ValueError(f"Unsupported sparse PLE coefficient encoding: {coef_encoding!r}")
        coef_kwargs = dict(coef_fp=coef_fp)

    fixed_coef_kwargs: dict[str, Any] = {}
    if int(payload.get("fixed_width", 0)):
        if "fixed_coef_q4" in payload:
            fixed_coef_kwargs = dict(
                fixed_coef_q4=payload["fixed_coef_q4"],
                fixed_coef_scales=payload["fixed_coef_scales"],
                fixed_coef_offsets=payload.get("fixed_coef_offsets"),
                fixed_coef_group_size=int(payload["fixed_coef_group_size"]),
            )
        else:
            fixed_coef_kwargs = dict(fixed_coef_fp=payload["fixed_coef_fp"])

    prenorm_kwargs: dict[str, Any] = {}
    if payload.get("use_prenorm", False):
        prenorm_kwargs = dict(row_mu=payload["row_mu"], row_sigma=payload["row_sigma"])

    return SparseCodedPLEEmbedding(
        **common_kwargs,
        **dict_kwargs,
        **coef_kwargs,
        **fixed_coef_kwargs,
        **prenorm_kwargs,
    )


def load_sparse_ple_payload(path: Path, *, compute_dtype: torch.dtype) -> SparseCodedPLEEmbedding:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return sparse_ple_from_payload(payload, compute_dtype=compute_dtype)
