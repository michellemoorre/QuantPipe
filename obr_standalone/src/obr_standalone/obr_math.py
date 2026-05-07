"""Standalone OBR math helpers shared by backends."""

from __future__ import annotations

import math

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
