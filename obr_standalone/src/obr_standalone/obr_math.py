"""Standalone OBR math helpers shared by backends."""

from __future__ import annotations

import math
from itertools import combinations

import torch


def resolve_obr_retained_split(retained_idx: torch.Tensor, obr_alpha: float):
    retained_count = retained_idx.numel()
    partition_point = int(math.floor(obr_alpha * retained_count))
    partition_point = max(0, min(partition_point, retained_count))
    idx_1 = torch.arange(partition_point, device=retained_idx.device)
    idx_2 = torch.arange(partition_point, retained_count, device=retained_idx.device)
    return partition_point, idx_1, idx_2


def resolve_obr_global_split(retained_idx: torch.Tensor, columns: int, obr_alpha: float):
    partition_point = torch.searchsorted(
        retained_idx,
        int(columns * obr_alpha),
        right=False,
    )
    idx_1 = torch.arange(partition_point, device=retained_idx.device)
    idx_2 = torch.arange(partition_point, retained_idx.numel(), device=retained_idx.device)
    return partition_point, idx_1, idx_2


def resolve_obr_row_split(
    retained_idx: torch.Tensor,
    columns: int,
    obr_alpha: float,
    split_mode: str,
):
    if split_mode == "retained":
        return resolve_obr_retained_split(retained_idx, obr_alpha)
    if split_mode == "global":
        return resolve_obr_global_split(retained_idx, columns, obr_alpha)
    raise ValueError(f"Unsupported OBR split mode: {split_mode}")


def resolve_obr_gptq_boundary(columns: int, obr_alpha_final: float) -> int:
    boundary = int(columns * obr_alpha_final)
    return max(0, min(boundary, columns))


def qep_linear_term(W: torch.Tensor, drift_cross: torch.Tensor) -> torch.Tensor:
    return -W.float().matmul(drift_cross.float())


def resolve_qep_dense_delta(
    qep_term: torch.Tensor,
    hessian: torch.Tensor,
    qep_alpha: float,
) -> torch.Tensor:
    if float(qep_alpha) == 0.0:
        return torch.zeros_like(qep_term)
    chol = torch.linalg.cholesky(hessian.float())
    solved_t = torch.cholesky_solve(qep_term.float().t(), chol)
    return (-float(qep_alpha) * solved_t.t()).to(qep_term.dtype)


def resolve_qep_prune_weight(
    W: torch.Tensor,
    hessian: torch.Tensor,
    qep_term: torch.Tensor,
    qep_alpha: float,
):
    delta_qep = resolve_qep_dense_delta(qep_term, hessian, qep_alpha)
    return W + delta_qep, delta_qep


def invert_permutation(perm: torch.Tensor) -> torch.Tensor:
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel(), device=perm.device)
    return inv_perm


def resolve_obr_permutation(
    W: torch.Tensor,
    XTX: torch.Tensor,
    quantizer,
    permutation_mode: str,
    reverse: bool = False,
) -> torch.Tensor:
    columns = W.shape[1]
    if permutation_mode == "none":
        return torch.arange(columns, device=W.device)

    diag_xtx = torch.diag(XTX).clamp(min=1e-12)
    if permutation_mode == "maxabs":
        scores = W.abs().amax(dim=0)
    elif permutation_mode == "q95abs":
        scores = torch.quantile(W.abs(), 0.95, dim=0)
    elif permutation_mode == "wanda":
        scores = (W.abs() * torch.sqrt(diag_xtx).unsqueeze(0)).sum(dim=0)
    elif permutation_mode == "sparsegpt":
        H = torch.linalg.cholesky(XTX)
        H = torch.cholesky_inverse(H)
        h_diag = torch.diag(H).clamp(min=1e-12)
        scores = (W.pow(2) / h_diag.unsqueeze(0)).sum(dim=0)
    elif permutation_mode == "rtn_error":
        q, _, _ = quantizer.fake_quantize(W)
        if q is None:
            raise ValueError("Quantizer must be ready before using rtn_error permutation")
        scores = ((W - q).abs() * torch.sqrt(diag_xtx).unsqueeze(0)).sum(dim=0)
    else:
        raise ValueError(f"Unsupported OBR permutation mode: {permutation_mode}")

    return torch.argsort(scores, descending=not reverse)


def wanda_pruning(
    weight: torch.Tensor,
    scaler_row: torch.Tensor,
    sparsity_ratio: float,
    prune_n: int = 0,
    prune_m: int = 0,
    score_mode: str = "wanda",
    ria_alpha: float = 0.5,
) -> torch.Tensor:
    prune_n = int(prune_n)
    prune_m = int(prune_m)

    weight_abs = torch.abs(weight.data)
    if score_mode == "wanda":
        activation = torch.sqrt(scaler_row.reshape((1, -1)))
        metric = weight_abs * activation
    elif score_mode == "magnitude":
        metric = weight_abs
    elif score_mode == "ria":
        row_sum = weight_abs.sum(dim=1, keepdim=True).clamp(min=1e-12)
        col_sum = weight_abs.sum(dim=0, keepdim=True).clamp(min=1e-12)
        activation = torch.sqrt(scaler_row.reshape((1, -1))).clamp(min=1e-12)
        relative_importance = weight_abs / row_sum + weight_abs / col_sum
        metric = relative_importance * activation.pow(float(ria_alpha))
    else:
        raise ValueError(f"Unsupported pruning score mode: {score_mode}")

    pruned_mask = torch.zeros_like(metric) == 1
    if prune_n != 0:
        for col in range(metric.shape[1]):
            if col % prune_m == 0:
                block = metric[:, col : (col + prune_m)].float()
                pruned_mask.scatter_(
                    1,
                    col + torch.topk(block, prune_n, dim=1, largest=False)[1],
                    True,
                )
    else:
        sort_res = torch.sort(metric, dim=-1, stable=True)
        indices = sort_res[1][:, : int(metric.shape[1] * sparsity_ratio)]
        pruned_mask.scatter_(1, indices, True)

    return (~pruned_mask).to(weight_abs)


def hessian_nm_pruning(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    prune_n: int,
    prune_m: int,
    *,
    score_mode: str,
    row_chunk: int = 512,
    damp: float = 1e-4,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a dense keep-mask for Hessian-aware N:M pruning scores.

    ``prune_n`` follows the existing OBR convention: number of columns pruned
    per ``prune_m`` block. ``schur`` scores candidate pruned columns with the
    Schur complement conditioned on the retained columns. ``schur_pair`` does
    the same exhaustive search over two adjacent N:M blocks at a time.
    """
    prune_n = int(prune_n)
    prune_m = int(prune_m)
    if score_mode not in {"no_comp", "schur", "maxdet", "schur_pair", "schur_pair_adjacent"}:
        raise ValueError(f"Unsupported Hessian N:M score mode: {score_mode}")
    if prune_n <= 0 or prune_m <= 0 or prune_n >= prune_m:
        raise ValueError(f"Expected 0 < prune_n < prune_m, got {prune_n}:{prune_m}")

    rows, columns = weight.shape
    if int(row_chunk) <= 0:
        raise ValueError(f"Expected positive row_chunk, got {row_chunk}")
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1] or hessian.shape[0] != columns:
        raise ValueError(
            f"Expected Hessian with shape ({columns}, {columns}), got {tuple(hessian.shape)}"
        )
    if columns % prune_m != 0:
        raise ValueError(
            f"Hessian N:M pruning requires columns divisible by prune_m, got {columns} and {prune_m}"
        )
    if score_mode in {"schur_pair", "schur_pair_adjacent"}:
        return _hessian_nm_pair_pruning(
            weight=weight,
            hessian=hessian,
            prune_n=prune_n,
            prune_m=prune_m,
            row_chunk=min(int(row_chunk), 128),
            group_chunk=4,
            damp=damp,
            dtype=dtype,
        )

    groups = columns // prune_m
    keep_count = prune_m - prune_n
    device = weight.device
    weight_grouped = weight.to(dtype).reshape(rows, groups, prune_m)
    hessian_blocks = _hessian_group_blocks(hessian.to(device=device, dtype=dtype), prune_m)
    hessian_blocks = 0.5 * (hessian_blocks + hessian_blocks.transpose(-1, -2))

    keep_masks = _nm_keep_masks(keep_count, prune_m, device=device, dtype=dtype)
    candidate_count = keep_masks.shape[0]
    keep_idx = keep_masks.bool()
    prune_idx = ~keep_idx
    retained_ix = keep_idx.nonzero(as_tuple=False)[:, 1].view(candidate_count, keep_count)
    pruned_ix = prune_idx.nonzero(as_tuple=False)[:, 1].view(candidate_count, prune_n)

    if score_mode == "maxdet":
        eye = torch.eye(keep_count, device=device, dtype=dtype)
        retained_blocks = _candidate_subblocks(hessian_blocks, retained_ix, retained_ix)
        retained_blocks = retained_blocks + float(damp) * eye
        logdet = torch.linalg.slogdet(retained_blocks).logabsdet
        best_candidate = logdet.argmax(0)
        chosen = keep_masks[best_candidate]
        return chosen.bool().expand(rows, -1, -1).reshape(rows, columns).to(weight.dtype)

    pruned_blocks = _candidate_subblocks(hessian_blocks, pruned_ix, pruned_ix)
    if score_mode == "schur":
        retained_blocks = _candidate_subblocks(hessian_blocks, retained_ix, retained_ix)
        cross_blocks = _candidate_subblocks(hessian_blocks, pruned_ix, retained_ix)
        eye = torch.eye(keep_count, device=device, dtype=dtype)
        retained_blocks = retained_blocks + float(damp) * eye
        solved = torch.linalg.solve(retained_blocks, cross_blocks.transpose(-1, -2))
        kernels = pruned_blocks - cross_blocks @ solved
    else:
        kernels = pruned_blocks
    kernels = 0.5 * (kernels + kernels.transpose(-1, -2))

    selected = torch.empty(rows, groups, dtype=torch.long, device=device)
    for row_start in range(0, rows, int(row_chunk)):
        row_end = min(row_start + int(row_chunk), rows)
        batch = weight_grouped[row_start:row_end].unsqueeze(0).expand(
            candidate_count, -1, -1, -1
        )
        gathered = torch.gather(
            batch,
            -1,
            pruned_ix[:, None, None, :].expand(
                -1,
                row_end - row_start,
                groups,
                -1,
            ),
        )
        scores = torch.einsum("cbgi,cgij,cbgj->cbg", gathered, kernels, gathered)
        selected[row_start:row_end] = scores.argmin(0)

    chosen = keep_masks[selected]
    return chosen.bool().reshape(rows, columns).to(weight.dtype)


def _nm_keep_masks(
    keep_count: int,
    block_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    choices = torch.tensor(
        list(combinations(range(block_size), keep_count)),
        device=device,
        dtype=torch.long,
    )
    masks = torch.zeros(choices.shape[0], block_size, device=device, dtype=dtype)
    masks.scatter_(1, choices, 1.0)
    return masks


def _hessian_group_blocks(hessian: torch.Tensor, block_size: int) -> torch.Tensor:
    groups = hessian.shape[0] // block_size
    reshaped = hessian.reshape(groups, block_size, groups, block_size)
    group_idx = torch.arange(groups, device=hessian.device)
    return reshaped[group_idx, :, group_idx, :]


def _hessian_nm_pair_pruning(
    *,
    weight: torch.Tensor,
    hessian: torch.Tensor,
    prune_n: int,
    prune_m: int,
    row_chunk: int,
    group_chunk: int,
    damp: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    rows, columns = weight.shape
    groups = columns // prune_m
    if groups < 2:
        return hessian_nm_pruning(
            weight,
            hessian,
            prune_n=prune_n,
            prune_m=prune_m,
            score_mode="schur",
            row_chunk=row_chunk,
            damp=damp,
            dtype=dtype,
        )

    keep_count = prune_m - prune_n
    device = weight.device
    pair_block_size = 2 * prune_m
    pair_keep_count = 2 * keep_count
    pair_prune_count = 2 * prune_n
    paired_groups = groups - (groups % 2)
    pair_count = paired_groups // 2
    paired_columns = paired_groups * prune_m

    keep_masks = _nm_keep_masks(keep_count, prune_m, device=device, dtype=dtype)
    candidate_count = keep_masks.shape[0]
    keep_idx = keep_masks.bool()
    prune_idx = ~keep_idx
    retained_ix = keep_idx.nonzero(as_tuple=False)[:, 1].view(candidate_count, keep_count)
    pruned_ix = prune_idx.nonzero(as_tuple=False)[:, 1].view(candidate_count, prune_n)

    left_candidate = torch.arange(candidate_count, device=device).repeat_interleave(candidate_count)
    right_candidate = torch.arange(candidate_count, device=device).repeat(candidate_count)
    pair_candidate_count = int(left_candidate.numel())
    pair_retained_ix = torch.cat(
        [
            retained_ix[left_candidate],
            retained_ix[right_candidate] + prune_m,
        ],
        dim=1,
    )
    pair_pruned_ix = torch.cat(
        [
            pruned_ix[left_candidate],
            pruned_ix[right_candidate] + prune_m,
        ],
        dim=1,
    )
    pair_keep_masks = torch.zeros(
        pair_candidate_count,
        pair_block_size,
        device=device,
        dtype=dtype,
    )
    pair_keep_masks.scatter_(1, pair_retained_ix, 1.0)

    weight_pairs = weight.to(dtype)[:, :paired_columns].reshape(
        rows,
        pair_count,
        pair_block_size,
    )
    pair_blocks = _hessian_pair_blocks(
        hessian.to(device=device, dtype=dtype)[:paired_columns, :paired_columns],
        pair_block_size,
    )
    pair_blocks = 0.5 * (pair_blocks + pair_blocks.transpose(-1, -2))

    selected = torch.empty(rows, pair_count, dtype=torch.long, device=device)
    row_chunk = max(1, int(row_chunk))
    group_chunk = max(1, int(group_chunk))
    eye = torch.eye(pair_keep_count, device=device, dtype=dtype)
    gather_index = pair_pruned_ix[:, None, None, :].expand(
        pair_candidate_count,
        row_chunk,
        group_chunk,
        pair_prune_count,
    )

    for group_start in range(0, pair_count, group_chunk):
        group_end = min(group_start + group_chunk, pair_count)
        current_group_chunk = group_end - group_start
        blocks = pair_blocks[group_start:group_end]
        retained_blocks = _candidate_subblocks_batched(
            blocks,
            pair_retained_ix,
            pair_retained_ix,
        )
        cross_blocks = _candidate_subblocks_batched(
            blocks,
            pair_pruned_ix,
            pair_retained_ix,
        )
        pruned_blocks = _candidate_subblocks_batched(
            blocks,
            pair_pruned_ix,
            pair_pruned_ix,
        )
        retained_blocks = retained_blocks + float(damp) * eye
        solved = torch.linalg.solve(retained_blocks, cross_blocks.transpose(-1, -2))
        kernels = pruned_blocks - cross_blocks @ solved
        kernels = 0.5 * (kernels + kernels.transpose(-1, -2))

        for row_start in range(0, rows, row_chunk):
            row_end = min(row_start + row_chunk, rows)
            current_row_chunk = row_end - row_start
            chunk = weight_pairs[row_start:row_end, group_start:group_end]
            expanded = chunk.unsqueeze(0).expand(pair_candidate_count, -1, -1, -1)
            if current_row_chunk == row_chunk and current_group_chunk == group_chunk:
                index = gather_index
            else:
                index = pair_pruned_ix[:, None, None, :].expand(
                    pair_candidate_count,
                    current_row_chunk,
                    current_group_chunk,
                    pair_prune_count,
                )
            gathered = torch.gather(expanded, -1, index)
            scores = torch.einsum("crgi,cgij,crgj->crg", gathered, kernels, gathered)
            selected[row_start:row_end, group_start:group_end] = scores.argmin(dim=0)

    chosen = pair_keep_masks[selected].reshape(rows, paired_columns)
    if paired_groups == groups:
        return chosen.bool().to(weight.dtype)

    tail = hessian_nm_pruning(
        weight[:, paired_columns:],
        hessian[paired_columns:, paired_columns:],
        prune_n=prune_n,
        prune_m=prune_m,
        score_mode="schur",
        row_chunk=row_chunk,
        damp=damp,
        dtype=dtype,
    )
    return torch.cat([chosen.bool().to(weight.dtype), tail], dim=1)


def _hessian_pair_blocks(hessian: torch.Tensor, pair_block_size: int) -> torch.Tensor:
    pair_count = hessian.shape[0] // pair_block_size
    reshaped = hessian.reshape(pair_count, pair_block_size, pair_count, pair_block_size)
    pair_idx = torch.arange(pair_count, device=hessian.device)
    return reshaped[pair_idx, :, pair_idx, :]


def _candidate_subblocks_batched(
    blocks: torch.Tensor,
    row_indices: torch.Tensor,
    col_indices: torch.Tensor,
) -> torch.Tensor:
    candidate_count = int(row_indices.shape[0])
    block_count = int(blocks.shape[0])
    expanded = blocks.unsqueeze(0).expand(candidate_count, -1, -1, -1)
    row_gather = row_indices[:, None, :, None].expand(
        candidate_count,
        block_count,
        int(row_indices.shape[1]),
        int(blocks.shape[-1]),
    )
    rows = torch.gather(expanded, 2, row_gather)
    col_gather = col_indices[:, None, None, :].expand(
        candidate_count,
        block_count,
        int(row_indices.shape[1]),
        int(col_indices.shape[1]),
    )
    return torch.gather(rows, 3, col_gather)


def _candidate_subblocks(
    blocks: torch.Tensor,
    row_indices: torch.Tensor,
    col_indices: torch.Tensor,
) -> torch.Tensor:
    return torch.stack(
        [
            blocks.index_select(1, rows).index_select(2, cols)
            for rows, cols in zip(row_indices, col_indices)
        ]
    )
