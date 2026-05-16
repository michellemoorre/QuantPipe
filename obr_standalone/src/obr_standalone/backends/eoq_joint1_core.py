# coding=utf-8
"""Tensor-only EOQ-Joint-1 solver utilities."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any

import torch

from ..obr_math import hessian_nm_pruning, qep_linear_term, resolve_qep_prune_weight, wanda_pruning
from ._pcg_hvp_helpers import masked_pcg_solve_buffered, resolve_preconditioner_inv


BACKEND_NAME = "eoq_joint1"


@dataclass(frozen=True)
class EOQJoint1TensorResult:
    weight: torch.Tensor
    stats: dict[str, Any]


@torch.no_grad()
def prepare_weight_and_hessian(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    percdamp: float,
    qep_cross: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    W = weight.detach().float().clone()
    H = hessian.detach().float()
    dead = H.diagonal() == 0
    H = H.clone()
    H.diagonal().masked_fill_(dead, 1)
    W.mul_((~dead).to(dtype=W.dtype).unsqueeze(0))
    prepared_qep_cross = None
    if qep_cross is not None:
        prepared_qep_cross = qep_cross.detach().float().clone()
        alive = (~dead).to(dtype=prepared_qep_cross.dtype)
        prepared_qep_cross.mul_(alive.unsqueeze(0))
        prepared_qep_cross.mul_(alive.unsqueeze(1))
    damp = float(percdamp) * torch.mean(torch.diag(H))
    H.add_(damp * torch.eye(H.size(0), device=H.device, dtype=H.dtype))
    return W, H, prepared_qep_cross, {
        "dead_columns": int(dead.sum().item()),
        "damp": float(damp.item()),
        "diag_mean_after_dead_fill": float(torch.mean(torch.diag(H)).item()),
    }


@torch.no_grad()
def initial_keep_mask(
    W: torch.Tensor,
    H: torch.Tensor,
    scaler_row: torch.Tensor,
    *,
    sparsity_ratio: float,
    prune_n: int,
    prune_m: int,
    prune_score_mode: str,
    ria_alpha: float,
) -> torch.Tensor:
    if prune_score_mode in {"no_comp", "schur", "maxdet", "schur_pair", "schur_pair_adjacent"}:
        return hessian_nm_pruning(
            weight=W,
            hessian=H,
            prune_n=prune_n,
            prune_m=prune_m,
            score_mode=prune_score_mode,
        ).bool()
    return wanda_pruning(
        weight=W,
        scaler_row=scaler_row,
        sparsity_ratio=sparsity_ratio,
        prune_n=prune_n,
        prune_m=prune_m,
        score_mode=prune_score_mode,
        ria_alpha=ria_alpha,
    ).bool()


def _topk_mask(logits: torch.Tensor, *, keep: int = 4, block: int = 8) -> torch.Tensor:
    rows, columns = logits.shape
    grouped = logits.reshape(rows, columns // block, block)
    indices = torch.topk(grouped, keep, dim=-1, largest=True).indices
    mask = torch.zeros_like(grouped, dtype=torch.bool)
    mask.scatter_(-1, indices, True)
    return mask.reshape_as(logits)


def _hypersimplex_relaxation(
    logits: torch.Tensor,
    *,
    keep: int = 4,
    block: int = 8,
    iters: int = 24,
) -> torch.Tensor:
    rows, columns = logits.shape
    grouped = logits.reshape(rows, columns // block, block)
    low = torch.full(grouped.shape[:-1] + (1,), -32.0, device=logits.device, dtype=logits.dtype)
    high = torch.full_like(low, 32.0)
    for _ in range(iters):
        mid = 0.5 * (low + high)
        probs = torch.sigmoid(grouped + mid)
        too_large = probs.sum(dim=-1, keepdim=True) > float(keep)
        high = torch.where(too_large, mid, high)
        low = torch.where(too_large, low, mid)
    lam = 0.5 * (low + high)
    return torch.sigmoid(grouped + lam).reshape_as(logits)


def _ste_mask(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hard = _topk_mask(logits).to(dtype=logits.dtype)
    soft = _hypersimplex_relaxation(logits)
    return hard + soft - soft.detach(), hard.bool()


def _subset_patterns(
    device: torch.device,
    dtype: torch.dtype,
    *,
    keep: int = 4,
    block: int = 8,
) -> torch.Tensor:
    patterns = torch.zeros((math.comb(block, keep), block), device=device, dtype=dtype)
    for row, indices in enumerate(combinations(range(block), keep)):
        patterns[row, list(indices)] = 1
    return patterns


def _subset_pattern_lookup(
    device: torch.device,
    *,
    keep: int = 4,
    block: int = 8,
) -> torch.Tensor:
    patterns = _subset_patterns(device, torch.long, keep=keep, block=block)
    powers = (2 ** torch.arange(block, device=device, dtype=torch.long)).reshape(1, block)
    codes = (patterns * powers).sum(dim=-1)
    lookup = torch.full((2**block,), -1, device=device, dtype=torch.long)
    lookup[codes] = torch.arange(patterns.shape[0], device=device, dtype=torch.long)
    return lookup


def _subset_indices_from_mask(mask: torch.Tensor, *, keep: int = 4, block: int = 8) -> torch.Tensor:
    rows, columns = mask.shape
    grouped = mask.reshape(rows, columns // block, block).to(dtype=torch.long)
    powers = (2 ** torch.arange(block, device=mask.device, dtype=torch.long)).reshape(1, 1, block)
    codes = (grouped * powers).sum(dim=-1)
    lookup = _subset_pattern_lookup(mask.device, keep=keep, block=block)
    indices = lookup[codes]
    if bool((indices < 0).any().item()):
        raise ValueError("EOQ subset70 requires exactly 4 active coordinates per 8-wide group.")
    return indices


def _initial_subset_logits(
    mask: torch.Tensor,
    *,
    gap: float,
    keep: int = 4,
    block: int = 8,
) -> torch.Tensor:
    indices = _subset_indices_from_mask(mask, keep=keep, block=block)
    subset_count = math.comb(block, keep)
    logits = torch.full(
        indices.shape + (subset_count,),
        -0.5 * float(gap),
        device=mask.device,
        dtype=torch.float32,
    )
    logits.scatter_(-1, indices.unsqueeze(-1), 0.5 * float(gap))
    return logits


def _subset_hard_mask(logits: torch.Tensor, patterns: torch.Tensor) -> torch.Tensor:
    indices = torch.argmax(logits, dim=-1)
    grouped = patterns.to(dtype=torch.bool)[indices]
    return grouped.reshape(logits.shape[0], logits.shape[1] * patterns.shape[1])


def _subset_soft_mask(
    logits: torch.Tensor,
    patterns: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    probs = torch.softmax(logits / max(float(temperature), 1e-6), dim=-1)
    grouped = probs.matmul(patterns.to(dtype=logits.dtype))
    return grouped.reshape(logits.shape[0], logits.shape[1] * patterns.shape[1])


def _subset_ste_mask(
    logits: torch.Tensor,
    patterns: torch.Tensor,
    *,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    hard_bool = _subset_hard_mask(logits, patterns)
    hard = hard_bool.to(dtype=logits.dtype)
    soft = _subset_soft_mask(logits, patterns, temperature=temperature)
    return hard + soft - soft.detach(), hard_bool


@torch.no_grad()
def _subset_margin_stats(
    logits: torch.Tensor,
    *,
    switchable_threshold: float = 0.1,
) -> dict[str, float]:
    top2 = torch.topk(logits.reshape(-1, logits.shape[-1]), 2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    return {
        "mean_top4_margin": float(margin.mean().item()),
        "p05_top4_margin": float(torch.quantile(margin.float(), 0.05).item()),
        "p50_top4_margin": float(torch.quantile(margin.float(), 0.50).item()),
        "p95_top4_margin": float(torch.quantile(margin.float(), 0.95).item()),
        "switchable_group_frac": float((margin < switchable_threshold).float().mean().item()),
    }


def _pearson_from_sums(
    count: int,
    sum_x: float,
    sum_y: float,
    sum_x2: float,
    sum_y2: float,
    sum_xy: float,
) -> float | None:
    if count <= 1:
        return None
    cov = sum_xy - sum_x * sum_y / float(count)
    var_x = sum_x2 - sum_x * sum_x / float(count)
    var_y = sum_y2 - sum_y * sum_y / float(count)
    if var_x <= 0 or var_y <= 0:
        return None
    return float(cov / math.sqrt(var_x * var_y))


def _corr_update(
    accum: dict[str, float | int],
    x: torch.Tensor,
    y: torch.Tensor,
) -> None:
    x64 = x.reshape(-1).double()
    y64 = y.reshape(-1).double()
    accum["count"] = int(accum["count"]) + int(x64.numel())
    accum["sum_x"] = float(accum["sum_x"]) + float(x64.sum().item())
    accum["sum_y"] = float(accum["sum_y"]) + float(y64.sum().item())
    accum["sum_x2"] = float(accum["sum_x2"]) + float((x64 * x64).sum().item())
    accum["sum_y2"] = float(accum["sum_y2"]) + float((y64 * y64).sum().item())
    accum["sum_xy"] = float(accum["sum_xy"]) + float((x64 * y64).sum().item())


def _empty_corr_accum() -> dict[str, float | int]:
    return {
        "count": 0,
        "sum_x": 0.0,
        "sum_y": 0.0,
        "sum_x2": 0.0,
        "sum_y2": 0.0,
        "sum_xy": 0.0,
    }


def _normalize_oracle_target_mode(mode: str) -> str:
    normalized = str(mode).lower()
    if normalized in {"raw", "w", "old"}:
        return "raw"
    if normalized in {"postquant_diag", "diag", "newton_diag", "obr_add_diag"}:
        return "postquant_diag"
    if normalized in {"postquant_block8", "block8", "block_8", "newton_block8"}:
        return "postquant_block8"
    raise ValueError(f"Unsupported EOQ oracle target mode: {mode!r}")


def _normalize_oracle_teacher_mode(mode: str) -> str:
    normalized = str(mode).lower()
    if normalized in {"softmax", "ce", "raw_softmax"}:
        return "softmax"
    if normalized in {"mirror_normalized", "mirror", "normalized_mirror"}:
        return "mirror_normalized"
    raise ValueError(f"Unsupported EOQ oracle teacher mode: {mode!r}")


def _normalize_postquant_polish_mode(mode: str) -> str:
    normalized = str(mode).lower()
    if normalized in {"none", "off", "false", "0"}:
        return "none"
    if normalized in {
        "diag",
        "postquant_diag",
        "diag_same_mask",
        "postquant_diag_same_mask",
    }:
        return "postquant_diag_same_mask"
    if normalized in {
        "block8",
        "block_8",
        "postquant_block8",
        "block8_same_mask",
        "postquant_block8_same_mask",
    }:
        return "postquant_block8_same_mask"
    raise ValueError(f"Unsupported EOQ postquant polish mode: {mode!r}")


def _normalize_discrete_polish_mode(mode: str) -> str:
    normalized = str(mode).lower()
    if normalized in {"none", "off", "false", "0"}:
        return "none"
    if normalized in {"code", "codes", "code_block", "block_code", "fixed_mask_code"}:
        return "code_block"
    if normalized in {"support", "support70", "mask", "mask70", "local_support70"}:
        return "support70"
    if normalized in {"code_then_support", "codes_then_support", "code_support"}:
        return "code_then_support"
    if normalized in {"support_then_code", "support_code"}:
        return "support_then_code"
    raise ValueError(f"Unsupported EOQ discrete polish mode: {mode!r}")


@torch.no_grad()
def _oracle_candidate_values(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    quantized: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    target_mode: str,
    h_blocks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block = 8
    rows, columns = W.shape
    groups = columns // block
    scale_expanded = _expand_group_values(scales, group_size).clamp_min(1e-8)
    residual = _objective_residual(W, quantized, H, qep_term=qep_term, qep_alpha=qep_alpha)
    q_current = quantized.to(dtype=W.dtype)

    mode = _normalize_oracle_target_mode(target_mode)
    if mode == "raw":
        target = W + delta
    elif mode == "postquant_diag":
        h_diag = H.diagonal().to(device=W.device, dtype=W.dtype).clamp_min(1e-8)
        target = q_current - residual / h_diag.reshape(1, columns)
    else:
        residual_g = residual.reshape(rows, groups, block).float()
        q_current_g = q_current.reshape(rows, groups, block).float()
        h = h_blocks.to(device=W.device, dtype=torch.float32)
        diag = torch.diagonal(h, dim1=-2, dim2=-1)
        damp = diag.mean(dim=-1).clamp_min(1e-8) * 1e-8
        eye = torch.eye(block, device=W.device, dtype=torch.float32).reshape(1, block, block)
        h = h + damp.reshape(groups, 1, 1) * eye
        correction = torch.linalg.solve(
            h.unsqueeze(0),
            residual_g.unsqueeze(-1),
        ).squeeze(-1)
        target = (q_current_g - correction).reshape(rows, columns).to(dtype=W.dtype)

    candidate_codes = _nearest_nonzero_codes(target / scale_expanded, bits=bits)
    q_candidate = scale_expanded * candidate_codes
    q_swap = torch.where(mask.bool(), q_current, q_candidate)
    return q_swap, q_candidate, residual


@torch.no_grad()
def _oracle_delta_from_values(
    q_values: torch.Tensor,
    q_current: torch.Tensor,
    residual: torch.Tensor,
    h_blocks: torch.Tensor,
    patterns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    block = patterns.shape[1]
    rows, columns = q_current.shape
    groups = columns // block
    q_candidates = q_values.reshape(rows, groups, block)
    d = patterns.reshape(1, 1, patterns.shape[0], block) * q_candidates.unsqueeze(2)
    d = d - q_current.reshape(rows, groups, block).unsqueeze(2)
    residual_g = residual.reshape(rows, groups, block)
    linear = (residual_g.unsqueeze(2) * d).sum(dim=-1)
    quadratic = torch.einsum("bgse,gef,bgsf->bgs", d, h_blocks, d)
    return linear + 0.5 * quadratic, linear


@torch.no_grad()
def _oracle_delta_loss_table(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    quantized: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    patterns: torch.Tensor | None = None,
    h_blocks: torch.Tensor | None = None,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    target_mode: str = "raw",
    include_recode_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor, dict[str, float]]:
    block = 8
    if int(group_size) % block != 0:
        raise ValueError("EOQ oracle delta table requires group_size divisible by 8.")
    rows, columns = W.shape
    groups = columns // block
    if patterns is None:
        patterns = _subset_patterns(W.device, W.dtype, block=block)
    else:
        patterns = patterns.to(device=W.device, dtype=W.dtype)
    if h_blocks is None:
        h_blocks = torch.stack(
            [H[start : start + block, start : start + block] for start in range(0, columns, block)],
            dim=0,
        ).to(device=W.device, dtype=W.dtype)
    else:
        h_blocks = h_blocks.to(device=W.device, dtype=W.dtype)

    q_swap, q_candidate, residual = _oracle_candidate_values(
        W,
        H,
        mask,
        delta,
        quantized,
        scales,
        group_size,
        bits=bits,
        qep_term=qep_term,
        qep_alpha=qep_alpha,
        target_mode=target_mode,
        h_blocks=h_blocks,
    )
    delta_loss, linear = _oracle_delta_from_values(
        q_swap,
        quantized.to(dtype=W.dtype),
        residual,
        h_blocks,
        patterns,
    )
    current_indices = _subset_indices_from_mask(mask, block=block)
    current_delta = delta_loss.gather(-1, current_indices.unsqueeze(-1)).squeeze(-1)
    current_delta_abs_max = float(current_delta.abs().max().item())
    delta_loss.scatter_(-1, current_indices.unsqueeze(-1), 0.0)
    recode_stats: dict[str, float] = {}
    if include_recode_stats:
        min_swap = torch.min(delta_loss, dim=-1).values
        delta_recode, _linear_recode = _oracle_delta_from_values(
            q_candidate,
            quantized.to(dtype=W.dtype),
            residual,
            h_blocks,
            patterns,
        )
        same_mask_delta = delta_recode.gather(-1, current_indices.unsqueeze(-1)).squeeze(-1)
        min_recode = torch.min(delta_recode, dim=-1).values
        recode_stats = {
            "oracle_swap_only_best_gain_sum": float(torch.clamp(-min_swap, min=0.0).sum().item()),
            "oracle_same_mask_recode_gain_sum": float(
                torch.clamp(-same_mask_delta, min=0.0).sum().item()
            ),
            "oracle_all_active_recode_best_gain_sum": float(
                torch.clamp(-min_recode, min=0.0).sum().item()
            ),
        }
    return delta_loss, current_indices, current_delta_abs_max, linear, recode_stats


@torch.no_grad()
def _oracle_teacher_distribution(
    delta_loss: torch.Tensor,
    logits: torch.Tensor,
    *,
    teacher_mode: str,
    oracle_tau: float,
    model_tau: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    mode = _normalize_oracle_teacher_mode(teacher_mode)
    tau = max(float(oracle_tau), 1e-12)
    model_log_probs = torch.log_softmax(logits.detach() / max(float(model_tau), 1e-6), dim=-1)
    model_probs = model_log_probs.exp()
    gain = -delta_loss.detach()
    gain_std = gain.float().std(dim=-1, unbiased=False)
    if mode == "softmax":
        p_teacher = torch.softmax(gain / tau, dim=-1)
    else:
        centered_gain = gain - gain.mean(dim=-1, keepdim=True)
        gain_norm = centered_gain / gain_std.clamp_min(1e-12).unsqueeze(-1).to(dtype=gain.dtype)
        p_teacher = torch.softmax(model_log_probs + gain_norm / tau, dim=-1)
    teacher_log_probs = p_teacher.clamp_min(1e-12).log()
    kl = (p_teacher * (teacher_log_probs - model_log_probs)).sum(dim=-1)
    return p_teacher, {
        "oracle_gain_std_mean": float(gain_std.mean().item()),
        "oracle_teacher_kl_from_model": float(kl.mean().item()),
        "oracle_teacher_top1_changed_frac": float(
            (p_teacher.argmax(dim=-1) != model_probs.argmax(dim=-1)).float().mean().item()
        ),
    }


@torch.no_grad()
def _oracle_subset_diagnostics(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    quantized: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    logits: torch.Tensor,
    *,
    mask_parameterization: str,
    group_size: int,
    row_batch_size: int,
    eps: float,
    subset_temperature: float,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    target_mode: str = "raw",
) -> dict[str, float | int | None]:
    block = 8
    if int(group_size) % block != 0:
        raise ValueError("EOQ oracle diagnostics require group_size divisible by 8.")
    rows, columns = W.shape
    groups = columns // block
    patterns = _subset_patterns(W.device, W.dtype, block=block)
    patterns_t = patterns.t().contiguous()
    h_blocks = torch.stack(
        [H[start : start + block, start : start + block] for start in range(0, columns, block)],
        dim=0,
    ).to(dtype=W.dtype)
    batch_size = max(1, int(row_batch_size))
    oracle_gain_chunks: list[torch.Tensor] = []
    model_rank_chunks: list[torch.Tensor] = []
    model_prob_chunks: list[torch.Tensor] = []
    total_groups = rows * groups
    improvable = 0
    top1_current = 0
    model_top1_matches = 0
    current_delta_abs_max = 0.0
    invariant_violations = 0
    swap_only_gain_sum = 0.0
    same_mask_recode_gain_sum = 0.0
    all_active_recode_gain_sum = 0.0
    model_corr = _empty_corr_accum()
    linear_corr = _empty_corr_accum()
    for start in range(0, rows, batch_size):
        end = min(start + batch_size, rows)
        row_slice = slice(start, end)
        delta_loss, current_idx, batch_current_delta_abs_max, linear, recode_stats = (
            _oracle_delta_loss_table(
                W[row_slice],
                H,
                mask[row_slice],
                delta[row_slice],
                quantized[row_slice],
                scales[row_slice],
                group_size,
                patterns=patterns,
                h_blocks=h_blocks,
                bits=bits,
                qep_term=qep_term[row_slice] if qep_term is not None else None,
                qep_alpha=qep_alpha,
                target_mode=target_mode,
                include_recode_stats=True,
            )
        )
        current_delta_abs_max = max(current_delta_abs_max, batch_current_delta_abs_max)
        swap_only_gain_sum += float(recode_stats.get("oracle_swap_only_best_gain_sum", 0.0))
        same_mask_recode_gain_sum += float(
            recode_stats.get("oracle_same_mask_recode_gain_sum", 0.0)
        )
        all_active_recode_gain_sum += float(
            recode_stats.get("oracle_all_active_recode_best_gain_sum", 0.0)
        )
        gain = -delta_loss
        min_delta, oracle_idx = torch.min(delta_loss, dim=-1)
        best_gain = torch.clamp(-min_delta, min=0.0)
        oracle_gain_chunks.append(best_gain.detach().float().cpu())
        improvable += int((min_delta < -float(eps)).sum().item())
        top1_current += int((oracle_idx == current_idx).sum().item())
        invariant_violations += int(
            ((min_delta < -float(eps)) & (oracle_idx == current_idx)).sum().item()
        )
        if mask_parameterization == "subset70" and logits.ndim == 3:
            model_scores = logits[row_slice].detach().float()
        else:
            coord_logits = logits[row_slice].detach().float().reshape(end - start, groups, block)
            model_scores = coord_logits.matmul(patterns_t.float())
        oracle_score = model_scores.gather(-1, oracle_idx.unsqueeze(-1)).squeeze(-1)
        model_rank = 1 + (model_scores > oracle_score.unsqueeze(-1)).sum(dim=-1)
        model_prob = torch.softmax(
            model_scores / max(float(subset_temperature), 1e-6),
            dim=-1,
        ).gather(-1, oracle_idx.unsqueeze(-1)).squeeze(-1)
        model_top1_matches += int((model_scores.argmax(dim=-1) == oracle_idx).sum().item())
        model_rank_chunks.append(model_rank.detach().float().cpu())
        model_prob_chunks.append(model_prob.detach().float().cpu())
        _corr_update(model_corr, model_scores, gain)
        _corr_update(linear_corr, -linear, gain)
    best_gain_all = torch.cat(oracle_gain_chunks).float()
    rank_all = torch.cat(model_rank_chunks).float()
    prob_all = torch.cat(model_prob_chunks).float()
    model_corr_value = _pearson_from_sums(**model_corr)
    linear_corr_value = _pearson_from_sums(**linear_corr)
    return {
        "oracle_improvable_group_frac": float(improvable / max(total_groups, 1)),
        "oracle_best_gain_sum": float(best_gain_all.sum().item()),
        "oracle_best_gain_mean": float(best_gain_all.mean().item()),
        "oracle_best_gain_median": float(torch.quantile(best_gain_all, 0.50).item()),
        "oracle_best_gain_p95": float(torch.quantile(best_gain_all, 0.95).item()),
        "oracle_best_gain_p99": float(torch.quantile(best_gain_all, 0.99).item()),
        "oracle_swap_only_best_gain_sum": swap_only_gain_sum,
        "oracle_same_mask_recode_gain_sum": same_mask_recode_gain_sum,
        "oracle_all_active_recode_best_gain_sum": all_active_recode_gain_sum,
        "oracle_top1_subset_is_current_frac": float(top1_current / max(total_groups, 1)),
        "oracle_current_delta_abs_max": current_delta_abs_max,
        "oracle_invariant_violation_frac": float(invariant_violations / max(total_groups, 1)),
        "oracle_model_rank_of_oracle_subset_mean": float(rank_all.mean().item()),
        "oracle_model_rank_of_oracle_subset_median": float(torch.quantile(rank_all, 0.50).item()),
        "oracle_model_prob_on_oracle_subset_mean": float(prob_all.mean().item()),
        "oracle_model_top1_matches_oracle_frac": float(model_top1_matches / max(total_groups, 1)),
        "oracle_corr_model_logits_gain": model_corr_value,
        "oracle_corr_soft_mask_direction_gain": linear_corr_value,
    }


@torch.no_grad()
def _pcg_delta(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    *,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
    row_batch_size: int,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    if rows is None:
        rows = torch.arange(W.shape[0], device=W.device)
    rows = rows.to(device=W.device, dtype=torch.long)
    out = torch.zeros((rows.numel(), W.shape[1]), device=W.device, dtype=W.dtype)
    batch_size = max(1, int(row_batch_size))
    for start in range(0, rows.numel(), batch_size):
        end = min(start + batch_size, rows.numel())
        row_idx = rows[start:end]
        keep_mask = mask[row_idx].bool()
        keep_mask_f = keep_mask.to(dtype=W.dtype)
        pruned_weights = W[row_idx] * (~keep_mask).to(dtype=W.dtype)
        rhs = pruned_weights.matmul(H)
        if qep_term is not None and float(qep_alpha) != 0.0:
            rhs = rhs - float(qep_alpha) * qep_term[row_idx].to(device=W.device, dtype=W.dtype)
        rhs.mul_(keep_mask_f)
        out[start:end] = masked_pcg_solve_buffered(
            H,
            rhs,
            keep_mask,
            int(pcg_iters),
            preconditioner_inv=preconditioner_inv,
        )
    return out


@torch.no_grad()
def _safe_cholesky_solve(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    if bool((info != 0).any().item()):
        eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
        jitter = torch.mean(matrix.diagonal()).abs().clamp_min(1e-6) * 1e-5
        factor = torch.linalg.cholesky(matrix + jitter * eye)
    return torch.cholesky_solve(rhs.unsqueeze(-1), factor).squeeze(-1)


@torch.no_grad()
def _exact_delta_full(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    *,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    progress_label: str,
) -> torch.Tensor:
    rows, columns = W.shape
    delta = torch.zeros_like(W)
    cols = torch.arange(columns, device=W.device)
    started = time.perf_counter()
    for row in range(rows):
        row_mask = mask[row].bool()
        retained = cols[row_mask]
        pruned = cols[~row_mask]
        if retained.numel() == 0 or pruned.numel() == 0:
            continue
        h_ii = H[retained[:, None], retained[None, :]]
        h_iz = H[retained[:, None], pruned[None, :]]
        rhs = h_iz.matmul(W[row, pruned])
        if qep_term is not None and float(qep_alpha) != 0.0:
            rhs = rhs - float(qep_alpha) * qep_term[row, retained].to(dtype=rhs.dtype)
        delta[row, retained] = _safe_cholesky_solve(h_ii, rhs)
        if row and row % 64 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"EOQ_JOINT1_EXACT {progress_label} row={row}/{rows} elapsed_s={elapsed:.1f}",
                flush=True,
            )
    return delta


def _expand_group_values(values: torch.Tensor, group_size: int) -> torch.Tensor:
    return values.repeat_interleave(group_size, dim=1)


def _max_nonzero_code(bits: int) -> int:
    bits = int(bits)
    if bits < 2:
        raise ValueError(f"EOQ requires at least 2 weight bits, got {bits}")
    return (1 << (bits - 1)) - 1


def _nonzero_codes_tuple(bits: int) -> tuple[int, ...]:
    max_code = _max_nonzero_code(bits)
    return (*range(-max_code, 0), *range(1, max_code + 1))


@torch.no_grad()
def _initial_scales(
    target: torch.Tensor,
    mask: torch.Tensor,
    group_size: int,
    *,
    bits: int,
) -> torch.Tensor:
    rows, columns = target.shape
    groups = columns // group_size
    grouped = target.abs().reshape(rows, groups, group_size)
    grouped_mask = mask.reshape(rows, groups, group_size)
    active_abs = grouped.masked_fill(~grouped_mask, 0)
    max_abs = active_abs.amax(dim=-1).clamp_min(1e-6)
    return max_abs / float(_max_nonzero_code(bits))


def _nearest_nonzero_codes(values: torch.Tensor, *, bits: int = 4) -> torch.Tensor:
    codes = torch.tensor(_nonzero_codes_tuple(bits), device=values.device, dtype=values.dtype)
    nearest = torch.argmin((values.unsqueeze(-1) - codes).abs(), dim=-1)
    return codes[nearest]


def _nonzero_codebook(device: torch.device, dtype: torch.dtype, *, bits: int = 4) -> torch.Tensor:
    return torch.tensor(_nonzero_codes_tuple(bits), device=device, dtype=dtype)


def _nonzero_code_indices(codes: torch.Tensor, *, bits: int = 4) -> torch.Tensor:
    max_code = _max_nonzero_code(bits)
    rounded = codes.round().to(dtype=torch.long)
    indices = torch.where(rounded < 0, rounded + max_code, rounded + max_code - 1)
    return indices.clamp(min=0, max=(2 * max_code) - 1)


def _code_neighbor_offsets(device: torch.device) -> torch.Tensor:
    return torch.tensor(list(product((-1, 0, 1), repeat=4)), device=device, dtype=torch.long)


def _soft_nonzero_codes(values: torch.Tensor, tau: float, *, bits: int = 4) -> torch.Tensor:
    codes = torch.tensor(_nonzero_codes_tuple(bits), device=values.device, dtype=values.dtype)
    logits = -((values.unsqueeze(-1) - codes) ** 2) / (2.0 * max(float(tau), 1e-6) ** 2)
    probs = torch.softmax(logits, dim=-1)
    return (probs * codes).sum(dim=-1)


def _ste_nonzero_codes(values: torch.Tensor, tau: float, *, bits: int = 4) -> torch.Tensor:
    hard = _nearest_nonzero_codes(values, bits=bits)
    if int(bits) > 4:
        return hard
    soft = _soft_nonzero_codes(values, tau, bits=bits)
    return hard + soft - soft.detach()


@torch.no_grad()
def _quantize_nonzero(
    target: torch.Tensor,
    mask: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    bits: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale_expanded = _expand_group_values(scales, group_size).clamp_min(1e-8)
    codes = _nearest_nonzero_codes(target / scale_expanded, bits=bits)
    codes = codes * mask.to(dtype=target.dtype)
    quantized = scale_expanded * codes
    return quantized, codes


def _compose_quantized(
    mask: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    return mask.to(dtype=scales.dtype) * _expand_group_values(scales, group_size) * codes


def _h_loss(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    error = Q.float() - W.float()
    return 0.5 * (error.matmul(H.float()) * error).sum()


def _objective_loss(
    W: torch.Tensor,
    Q: torch.Tensor,
    H: torch.Tensor,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> torch.Tensor:
    loss = _h_loss(W, Q, H)
    if qep_term is not None and float(qep_alpha) != 0.0:
        error = Q.float() - W.float()
        loss = loss + float(qep_alpha) * (error * qep_term.float()).sum()
    return loss


def _objective_residual(
    W: torch.Tensor,
    Q: torch.Tensor,
    H: torch.Tensor,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> torch.Tensor:
    residual = (Q.float() - W.float()).matmul(H.float())
    if qep_term is not None and float(qep_alpha) != 0.0:
        residual = residual + float(qep_alpha) * qep_term.float()
    return residual.to(dtype=W.dtype)


@torch.no_grad()
def _scale_refit(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    sweeps: int,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    scales = scales.clone().clamp_min(1e-8)
    codes = codes.to(dtype=W.dtype) * mask.to(dtype=W.dtype)
    Q = _compose_quantized(mask, codes, scales, group_size)
    groups = W.shape[1] // group_size
    eps = torch.finfo(W.dtype).eps
    for _sweep in range(max(0, int(sweeps))):
        residual = W - Q
        for group in range(groups):
            start = group * group_size
            end = start + group_size
            v = codes[:, start:end]
            if not bool((v != 0).any().item()):
                continue
            v_h = v.matmul(H[start:end, :])
            denom = (v_h[:, start:end] * v).sum(dim=1).clamp_min(eps)
            old_scale = scales[:, group]
            numerator = (v_h * residual).sum(dim=1) + old_scale * denom
            if qep_term is not None and float(qep_alpha) != 0.0:
                numerator = numerator - float(qep_alpha) * (
                    v * qep_term[:, start:end].to(device=W.device, dtype=W.dtype)
                ).sum(dim=1)
            new_scale = (numerator / denom).clamp_min(1e-8)
            delta_scale = new_scale - old_scale
            Q[:, start:end].add_(delta_scale[:, None] * v)
            residual[:, start:end].sub_(delta_scale[:, None] * v)
            scales[:, group] = new_scale
    return scales, Q


@torch.no_grad()
def _postquant_newton_target(
    W: torch.Tensor,
    H: torch.Tensor,
    quantized: torch.Tensor,
    *,
    mode: str,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    h_blocks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized_mode = _normalize_postquant_polish_mode(mode)
    if normalized_mode == "none":
        raise ValueError("Postquant Newton target requires a non-none polish mode.")
    rows, columns = W.shape
    residual = _objective_residual(W, quantized, H, qep_term=qep_term, qep_alpha=qep_alpha)
    q_current = quantized.to(dtype=W.dtype)
    if normalized_mode == "postquant_diag_same_mask":
        h_diag = H.diagonal().to(device=W.device, dtype=W.dtype).clamp_min(1e-8)
        return q_current - residual / h_diag.reshape(1, columns), residual

    block = 8
    if columns % block != 0:
        raise ValueError("Block8 postquant polish requires columns divisible by 8.")
    groups = columns // block
    if h_blocks is None:
        h = torch.stack(
            [H[start : start + block, start : start + block] for start in range(0, columns, block)],
            dim=0,
        ).to(device=W.device, dtype=torch.float32)
    else:
        h = h_blocks.to(device=W.device, dtype=torch.float32)
    diag = torch.diagonal(h, dim1=-2, dim2=-1)
    damp = diag.mean(dim=-1).clamp_min(1e-8) * 1e-8
    eye = torch.eye(block, device=W.device, dtype=torch.float32).reshape(1, block, block)
    h = h + damp.reshape(groups, 1, 1) * eye
    residual_g = residual.reshape(rows, groups, block).float()
    q_current_g = q_current.reshape(rows, groups, block).float()
    correction = torch.linalg.solve(
        h.unsqueeze(0),
        residual_g.unsqueeze(-1),
    ).squeeze(-1)
    return (q_current_g - correction).reshape(rows, columns).to(dtype=W.dtype), residual


@torch.no_grad()
def _postquant_residual_diagnostics(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    quantized: torch.Tensor,
    *,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> dict[str, float]:
    mask_f = mask.to(device=W.device, dtype=torch.float32)
    h = H.float()
    e_cont = mask_f * delta.float() - (1.0 - mask_f) * W.float()
    r_cont = e_cont.matmul(h)
    r_full = (quantized.float() - W.float()).matmul(h)
    if qep_term is not None and float(qep_alpha) != 0.0:
        qep = float(qep_alpha) * qep_term.float()
        r_cont = r_cont + qep
        r_full = r_full + qep
    r_cont_active = r_cont * mask_f
    r_quant_active = r_full * mask_f
    full_norm = torch.linalg.vector_norm(r_full).clamp_min(torch.finfo(torch.float32).eps)
    cont_norm = torch.linalg.vector_norm(r_cont_active)
    quant_active_norm = torch.linalg.vector_norm(r_quant_active)
    mismatch_norm = torch.linalg.vector_norm(r_quant_active - r_cont_active)
    return {
        "postquant_residual_full_norm": float(full_norm.item()),
        "postquant_obr_foc_norm": float(cont_norm.item()),
        "postquant_active_residual_norm": float(quant_active_norm.item()),
        "postquant_obr_foc_ratio": float((cont_norm / full_norm).item()),
        "postquant_active_residual_ratio": float((quant_active_norm / full_norm).item()),
        "postquant_mismatch_ratio": float((mismatch_norm / full_norm).item()),
    }


@torch.no_grad()
def _postquant_same_mask_polish(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    quantized: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    mode: str,
    steps: int,
    scale_refit_sweeps: int,
    accept_if_improves: bool,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, dict[str, Any]]:
    normalized_mode = _normalize_postquant_polish_mode(mode)
    current_quantized = quantized.detach().clone()
    current_codes = codes.detach().clone()
    current_scales = scales.detach().clone().clamp_min(1e-8)
    initial_codes = current_codes.detach().clone()
    initial_scales = current_scales.detach().clone()
    initial_loss = float(
        _objective_loss(W, current_quantized, H, qep_term=qep_term, qep_alpha=qep_alpha).item()
    )
    current_loss = initial_loss
    stats: dict[str, Any] = {
        "postquant_polish_mode": normalized_mode,
        "postquant_polish_steps": int(max(0, steps)),
        "postquant_polish_accept": bool(accept_if_improves),
        "postquant_polish_attempted_steps": 0,
        "postquant_polish_accepted_steps": 0,
        "postquant_polish_loss_before": initial_loss,
        "postquant_polish_loss_after": initial_loss,
        "postquant_polish_gain_sum": 0.0,
        "postquant_polish_relative_gain": 0.0,
        "postquant_polish_active_code_changed_frac": 0.0,
        "postquant_polish_scale_rel_change": 0.0,
    }
    if normalized_mode == "none" or int(steps) <= 0:
        return current_quantized, current_codes, current_scales, current_loss, stats

    h_blocks = None
    if normalized_mode == "postquant_block8_same_mask":
        h_blocks = torch.stack(
            [H[start : start + 8, start : start + 8] for start in range(0, W.shape[1], 8)],
            dim=0,
        ).to(device=W.device, dtype=torch.float32)
    mask_f = mask.to(dtype=W.dtype)
    for _step in range(int(steps)):
        stats["postquant_polish_attempted_steps"] = int(stats["postquant_polish_attempted_steps"]) + 1
        target, _residual = _postquant_newton_target(
            W,
            H,
            current_quantized,
            mode=normalized_mode,
            qep_term=qep_term,
            qep_alpha=qep_alpha,
            h_blocks=h_blocks,
        )
        expanded_scales = _expand_group_values(current_scales, group_size).clamp_min(1e-8)
        proposal_codes = _nearest_nonzero_codes(target / expanded_scales, bits=bits) * mask_f
        proposal_scales, proposal_quantized = _scale_refit(
            W,
            H,
            mask,
            proposal_codes,
            current_scales,
            group_size,
            sweeps=scale_refit_sweeps,
            qep_term=qep_term,
            qep_alpha=qep_alpha,
        )
        proposal_loss = float(
            _objective_loss(
                W,
                proposal_quantized,
                H,
                qep_term=qep_term,
                qep_alpha=qep_alpha,
            ).item()
        )
        if accept_if_improves and proposal_loss > current_loss + 1e-8:
            break
        current_quantized = proposal_quantized.detach().clone()
        current_codes = proposal_codes.detach().clone()
        current_scales = proposal_scales.detach().clone()
        current_loss = proposal_loss
        stats["postquant_polish_accepted_steps"] = int(stats["postquant_polish_accepted_steps"]) + 1

    active = mask.bool()
    if bool(active.any().item()):
        active_code_changed_frac = float(
            (current_codes[active] != initial_codes[active]).float().mean().item()
        )
    else:
        active_code_changed_frac = 0.0
    gain = initial_loss - current_loss
    stats.update(
        {
            "postquant_polish_loss_after": current_loss,
            "postquant_polish_gain_sum": float(gain),
            "postquant_polish_relative_gain": float(
                gain / max(initial_loss, torch.finfo(torch.float32).eps)
            ),
            "postquant_polish_active_code_changed_frac": active_code_changed_frac,
            "postquant_polish_scale_rel_change": _scale_rel_change(current_scales, initial_scales),
        }
    )
    return current_quantized, current_codes, current_scales, current_loss, stats


@torch.no_grad()
def _postquant_pre_refit_state(
    W: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    bits: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = mask.to(dtype=W.dtype) * (W + delta)
    return _quantize_nonzero(target, mask, scales, group_size, bits=bits)


@torch.no_grad()
def _scale_kkt_diagnostics(
    residual: torch.Tensor,
    mask: torch.Tensor,
    codes: torch.Tensor,
    *,
    group_size: int,
) -> dict[str, float]:
    rows, columns = residual.shape
    groups = columns // group_size
    mask_f = mask.to(dtype=residual.dtype)
    active_residual = residual * mask_f
    active_norm = torch.linalg.vector_norm(active_residual).clamp_min(
        torch.finfo(torch.float32).eps
    )
    grouped_residual = residual.reshape(rows, groups, group_size)
    grouped_codes = (codes.to(dtype=residual.dtype) * mask_f).reshape(rows, groups, group_size)
    dot = (grouped_residual * grouped_codes).sum(dim=-1)
    denom = (grouped_codes * grouped_codes).sum(dim=-1).clamp_min(1e-12)
    projection_norm = torch.sqrt((dot * dot / denom).sum())
    return {
        "scale_foc_rms": float(torch.sqrt((dot * dot).mean()).item()),
        "scale_foc_max_abs": float(dot.abs().max().item()),
        "scale_projection_ratio_to_active": float((projection_norm / active_norm).item()),
    }


@torch.no_grad()
def _active_code_kkt_diagnostics(
    H: torch.Tensor,
    mask: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    residual: torch.Tensor,
    group_size: int,
    *,
    bits: int = 4,
    eps: float = 1e-12,
) -> dict[str, float]:
    codebook = _nonzero_codebook(codes.device, codes.dtype, bits=bits)
    active = mask.bool()
    if not bool(active.any().item()):
        return {
            "active_code_improvable_frac": 0.0,
            "active_code_best_gain_sum": 0.0,
            "active_code_adjacent_gain_sum": 0.0,
            "active_code_saturation_frac": 0.0,
            "active_code_margin_median": 0.0,
            "active_code_gain_p99": 0.0,
        }
    scale_expanded = _expand_group_values(scales, group_size).clamp_min(1e-8)
    current_codes = codes.to(dtype=scale_expanded.dtype)
    deltas = scale_expanded.unsqueeze(-1) * (codebook.reshape(1, 1, -1) - current_codes.unsqueeze(-1))
    h_diag = H.diagonal().to(device=codes.device, dtype=scale_expanded.dtype).reshape(1, -1)
    delta_loss = residual.to(dtype=scale_expanded.dtype).unsqueeze(-1) * deltas
    delta_loss = delta_loss + 0.5 * h_diag.unsqueeze(-1) * deltas * deltas
    current_idx = _nonzero_code_indices(codes, bits=bits)
    delta_loss.scatter_(-1, current_idx.unsqueeze(-1), 0.0)
    best_delta = delta_loss.min(dim=-1).values[active]
    best_gain = torch.clamp(-best_delta, min=0.0)

    previous_idx = (current_idx - 1).clamp_min(0)
    next_idx = (current_idx + 1).clamp_max(_nonzero_codebook(codes.device, codes.dtype, bits=bits).numel() - 1)
    adjacent_idx = torch.stack((previous_idx, next_idx), dim=-1)
    adjacent_delta = delta_loss.gather(-1, adjacent_idx).min(dim=-1).values[active]
    adjacent_gain = torch.clamp(-adjacent_delta, min=0.0)
    active_codes = current_codes[active]
    return {
        "active_code_improvable_frac": float((best_delta < -float(eps)).float().mean().item()),
        "active_code_best_gain_sum": float(best_gain.sum().item()),
        "active_code_adjacent_gain_sum": float(adjacent_gain.sum().item()),
        "active_code_saturation_frac": float(
            (active_codes.abs() == _max_nonzero_code(bits)).float().mean().item()
        ),
        "active_code_margin_median": float(torch.quantile(best_delta.float(), 0.50).item()),
        "active_code_gain_p99": float(torch.quantile(best_gain.float(), 0.99).item()),
    }


@torch.no_grad()
def _fixed_mask_block_code_candidates(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    quantized: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    row_batch_size: int,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    h_blocks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    block = 8
    rows, columns = W.shape
    groups = columns // block
    if h_blocks is None:
        h_blocks = torch.stack(
            [H[start : start + block, start : start + block] for start in range(0, columns, block)],
            dim=0,
        ).to(device=W.device, dtype=torch.float32)
    else:
        h_blocks = h_blocks.to(device=W.device, dtype=torch.float32)
    offsets = _code_neighbor_offsets(W.device)
    codebook = _nonzero_codebook(W.device, W.dtype, bits=bits)
    best_delta = torch.empty((rows, groups), device=W.device, dtype=torch.float32)
    best_codes = torch.empty((rows, groups, block), device=W.device, dtype=W.dtype)
    scale_expanded = _expand_group_values(scales, group_size).clamp_min(1e-8)
    residual = _objective_residual(W, quantized, H, qep_term=qep_term, qep_alpha=qep_alpha)
    batch_size = max(1, int(row_batch_size))
    for start in range(0, rows, batch_size):
        end = min(start + batch_size, rows)
        mask_g = mask[start:end].reshape(end - start, groups, block).bool()
        codes_g = codes[start:end].reshape(end - start, groups, block).to(dtype=W.dtype)
        scales_g = scale_expanded[start:end].reshape(end - start, groups, block)
        residual_g = residual[start:end].reshape(end - start, groups, block)
        active_rank = mask_g.long().cumsum(dim=-1).sub(1).clamp(min=0, max=3)
        flat_rank = active_rank.reshape(-1)
        offset_by_coord = offsets[:, flat_rank]
        offset_by_coord = offset_by_coord.t().reshape(end - start, groups, block, -1)
        offset_by_coord = offset_by_coord.permute(0, 1, 3, 2)
        offset_by_coord = torch.where(mask_g.unsqueeze(2), offset_by_coord, 0)
        current_idx = _nonzero_code_indices(codes_g, bits=bits)
        candidate_idx = (current_idx.unsqueeze(2) + offset_by_coord).clamp(
            min=0,
            max=codebook.numel() - 1,
        )
        candidate_codes = codebook[candidate_idx] * mask_g.unsqueeze(2).to(dtype=W.dtype)
        d = (candidate_codes - codes_g.unsqueeze(2)) * scales_g.unsqueeze(2)
        linear = (residual_g.unsqueeze(2) * d).sum(dim=-1)
        quadratic = torch.einsum("bgse,gef,bgsf->bgs", d.float(), h_blocks, d.float())
        delta_loss = linear.float() + 0.5 * quadratic
        batch_best_delta, batch_best_idx = delta_loss.min(dim=-1)
        gather_idx = batch_best_idx.reshape(end - start, groups, 1, 1).expand(-1, -1, 1, block)
        batch_best_codes = candidate_codes.gather(2, gather_idx).squeeze(2)
        best_delta[start:end] = batch_best_delta
        best_codes[start:end] = batch_best_codes
    return best_delta, best_codes


@torch.no_grad()
def _support70_candidates(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    quantized: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    row_batch_size: int,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    target_mode: str,
    h_blocks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block = 8
    rows, columns = W.shape
    groups = columns // block
    patterns = _subset_patterns(W.device, W.dtype, block=block)
    if h_blocks is None:
        h_blocks = torch.stack(
            [H[start : start + block, start : start + block] for start in range(0, columns, block)],
            dim=0,
        ).to(device=W.device, dtype=W.dtype)
    else:
        h_blocks = h_blocks.to(device=W.device, dtype=W.dtype)
    best_delta = torch.empty((rows, groups), device=W.device, dtype=torch.float32)
    best_mask = torch.empty((rows, groups, block), device=W.device, dtype=torch.bool)
    best_codes = torch.empty((rows, groups, block), device=W.device, dtype=W.dtype)
    batch_size = max(1, int(row_batch_size))
    for start in range(0, rows, batch_size):
        end = min(start + batch_size, rows)
        q_swap, _q_candidate, residual = _oracle_candidate_values(
            W[start:end],
            H,
            mask[start:end],
            delta[start:end],
            quantized[start:end],
            scales[start:end],
            group_size,
            bits=bits,
            qep_term=qep_term[start:end] if qep_term is not None else None,
            qep_alpha=qep_alpha,
            target_mode=target_mode,
            h_blocks=h_blocks,
        )
        delta_loss, _linear = _oracle_delta_from_values(
            q_swap,
            quantized[start:end].to(dtype=W.dtype),
            residual,
            h_blocks,
            patterns,
        )
        current_indices = _subset_indices_from_mask(mask[start:end], block=block)
        delta_loss.scatter_(-1, current_indices.unsqueeze(-1), 0.0)
        batch_best_delta, batch_best_idx = delta_loss.min(dim=-1)
        batch_best_mask = patterns[batch_best_idx.reshape(-1)].reshape(end - start, groups, block)
        q_values = q_swap.reshape(end - start, groups, block)
        scale_values = _expand_group_values(scales[start:end], group_size).reshape(
            end - start,
            groups,
            block,
        )
        batch_best_codes = _nearest_nonzero_codes(q_values / scale_values, bits=bits)
        batch_best_codes = batch_best_codes * batch_best_mask.to(dtype=W.dtype)
        best_delta[start:end] = batch_best_delta.float()
        best_mask[start:end] = batch_best_mask.bool()
        best_codes[start:end] = batch_best_codes
    return best_delta, best_mask, best_codes


@torch.no_grad()
def _discrete_stationarity_diagnostics(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    quantized: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    row_batch_size: int,
    reference_zero_loss: float,
    support_target_mode: str,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    eps: float = 1e-12,
    prefix: str = "",
) -> dict[str, float]:
    residual = _objective_residual(W, quantized, H, qep_term=qep_term, qep_alpha=qep_alpha)
    h_blocks = torch.stack(
        [H[start : start + 8, start : start + 8] for start in range(0, W.shape[1], 8)],
        dim=0,
    ).to(device=W.device, dtype=torch.float32)
    stats: dict[str, float] = {}
    stats.update(_scale_kkt_diagnostics(residual, mask, codes, group_size=group_size))
    stats.update(
        _active_code_kkt_diagnostics(
            H,
            mask,
            codes,
            scales,
            residual,
            group_size,
            bits=bits,
            eps=eps,
        )
    )
    stats["active_code_best_gain_norm"] = _normalized_loss(
        float(stats["active_code_best_gain_sum"]),
        reference_zero_loss,
    )
    stats["active_code_adjacent_gain_norm"] = _normalized_loss(
        float(stats["active_code_adjacent_gain_sum"]),
        reference_zero_loss,
    )
    block_delta, _block_codes = _fixed_mask_block_code_candidates(
        W,
        H,
        mask,
        quantized,
        codes,
        scales,
        group_size,
        row_batch_size=row_batch_size,
        bits=bits,
        qep_term=qep_term,
        qep_alpha=qep_alpha,
        h_blocks=h_blocks,
    )
    block_gain = torch.clamp(-block_delta, min=0.0)
    stats.update(
        {
            "fixed_mask_block_code_improvable_frac": float(
                (block_delta < -float(eps)).float().mean().item()
            ),
            "fixed_mask_block_code_gain_sum": float(block_gain.sum().item()),
            "fixed_mask_block_code_gain_norm": _normalized_loss(
                float(block_gain.sum().item()),
                reference_zero_loss,
            ),
            "fixed_mask_block_code_gain_p99": float(torch.quantile(block_gain.float(), 0.99).item()),
        }
    )
    support_delta, _support_mask, _support_codes = _support70_candidates(
        W,
        H,
        mask,
        delta,
        quantized,
        scales,
        group_size,
        row_batch_size=row_batch_size,
        bits=bits,
        qep_term=qep_term,
        qep_alpha=qep_alpha,
        target_mode=support_target_mode,
        h_blocks=h_blocks.to(dtype=W.dtype),
    )
    support_gain = torch.clamp(-support_delta, min=0.0)
    stats.update(
        {
            "support70_improvable_group_frac": float(
                (support_delta < -float(eps)).float().mean().item()
            ),
            "support70_best_gain_sum": float(support_gain.sum().item()),
            "support70_best_gain_norm": _normalized_loss(
                float(support_gain.sum().item()),
                reference_zero_loss,
            ),
            "support70_best_gain_p99": float(torch.quantile(support_gain.float(), 0.99).item()),
        }
    )
    if prefix:
        return {f"{prefix}{key}": value for key, value in stats.items()}
    return stats


def _select_positive_blocks(delta: torch.Tensor, budget_frac: float, eps: float) -> torch.Tensor:
    gain = torch.clamp(-delta.reshape(-1), min=0.0)
    positive = gain > float(eps)
    count = int(positive.sum().item())
    if count <= 0:
        return torch.empty(0, device=delta.device, dtype=torch.long)
    budget = max(1, int(delta.numel() * max(0.0, float(budget_frac))))
    budget = min(budget, count)
    return torch.topk(gain, k=budget, largest=True).indices


@torch.no_grad()
def _apply_block_updates(
    mask: torch.Tensor,
    codes: torch.Tensor,
    selected_flat: torch.Tensor,
    candidate_mask_g: torch.Tensor | None,
    candidate_codes_g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    block = candidate_codes_g.shape[-1]
    rows, groups, _block = candidate_codes_g.shape
    del rows, _block
    proposed_mask = mask.detach().bool().clone()
    proposed_codes = codes.detach().clone()
    if selected_flat.numel() == 0:
        return proposed_mask, proposed_codes
    row_idx = torch.div(selected_flat, groups, rounding_mode="floor")
    group_idx = selected_flat - row_idx * groups
    proposed_codes_g = proposed_codes.reshape(proposed_codes.shape[0], groups, block)
    proposed_codes_g[row_idx, group_idx] = candidate_codes_g[row_idx, group_idx]
    if candidate_mask_g is not None:
        proposed_mask_g = proposed_mask.reshape(proposed_mask.shape[0], groups, block)
        proposed_mask_g[row_idx, group_idx] = candidate_mask_g[row_idx, group_idx]
    return proposed_mask, proposed_codes


@torch.no_grad()
def _discrete_polish_once(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    quantized: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    mode: str,
    delta: torch.Tensor,
    row_batch_size: int,
    budget_frac: float,
    scale_refit_sweeps: int,
    support_target_mode: str,
    current_loss: float,
    accept_if_improves: bool,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, dict[str, float | int]]:
    h_blocks = torch.stack(
        [H[start : start + 8, start : start + 8] for start in range(0, W.shape[1], 8)],
        dim=0,
    ).to(device=W.device, dtype=torch.float32)
    if mode == "code_block":
        delta_table, candidate_codes = _fixed_mask_block_code_candidates(
            W,
            H,
            mask,
            quantized,
            codes,
            scales,
            group_size,
            row_batch_size=row_batch_size,
            bits=bits,
            qep_term=qep_term,
            qep_alpha=qep_alpha,
            h_blocks=h_blocks,
        )
        candidate_mask = None
    elif mode == "support70":
        delta_table, candidate_mask, candidate_codes = _support70_candidates(
            W,
            H,
            mask,
            delta,
            quantized,
            scales,
            group_size,
            row_batch_size=row_batch_size,
            bits=bits,
            qep_term=qep_term,
            qep_alpha=qep_alpha,
            target_mode=support_target_mode,
            h_blocks=h_blocks.to(dtype=W.dtype),
        )
    else:
        raise ValueError(f"Unsupported discrete polish submode: {mode!r}")

    selected = _select_positive_blocks(delta_table, budget_frac, eps)
    initial_selected = int(selected.numel())
    if initial_selected == 0:
        return mask, quantized, codes, scales, current_loss, {
            f"discrete_{mode}_candidate_blocks": 0,
            f"discrete_{mode}_accepted_blocks": 0,
            f"discrete_{mode}_backoff_steps": 0,
        }

    backoff_steps = 0
    while selected.numel() > 0:
        proposed_mask, proposed_codes = _apply_block_updates(
            mask,
            codes,
            selected,
            candidate_mask,
            candidate_codes,
        )
        proposed_scales, proposed_quantized = _scale_refit(
            W,
            H,
            proposed_mask,
            proposed_codes,
            scales,
            group_size,
            sweeps=scale_refit_sweeps,
            qep_term=qep_term,
            qep_alpha=qep_alpha,
        )
        proposed_loss = float(
            _objective_loss(
                W,
                proposed_quantized,
                H,
                qep_term=qep_term,
                qep_alpha=qep_alpha,
            ).item()
        )
        if (not accept_if_improves) or proposed_loss <= current_loss + 1e-8:
            return (
                proposed_mask,
                proposed_quantized,
                proposed_codes,
                proposed_scales,
                proposed_loss,
                {
                    f"discrete_{mode}_candidate_blocks": initial_selected,
                    f"discrete_{mode}_accepted_blocks": int(selected.numel()),
                    f"discrete_{mode}_backoff_steps": backoff_steps,
                },
            )
        backoff_steps += 1
        selected = selected[: max(0, int(selected.numel()) // 2)]

    return mask, quantized, codes, scales, current_loss, {
        f"discrete_{mode}_candidate_blocks": initial_selected,
        f"discrete_{mode}_accepted_blocks": 0,
        f"discrete_{mode}_backoff_steps": backoff_steps,
    }


@torch.no_grad()
def _discrete_polish(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    quantized: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    mode: str,
    rounds: int,
    row_batch_size: int,
    budget_frac: float,
    scale_refit_sweeps: int,
    support_target_mode: str,
    accept_if_improves: bool,
    eps: float = 1e-12,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, dict[str, Any]]:
    normalized_mode = _normalize_discrete_polish_mode(mode)
    current_mask = mask.detach().bool().clone()
    current_quantized = quantized.detach().clone()
    current_codes = codes.detach().clone()
    current_scales = scales.detach().clone()
    initial_mask = current_mask.detach().clone()
    initial_codes = current_codes.detach().clone()
    initial_loss = float(
        _objective_loss(W, current_quantized, H, qep_term=qep_term, qep_alpha=qep_alpha).item()
    )
    current_loss = initial_loss
    stats: dict[str, Any] = {
        "discrete_polish_mode": normalized_mode,
        "discrete_polish_rounds": int(max(0, rounds)),
        "discrete_polish_budget_frac": float(budget_frac),
        "discrete_polish_scale_refit_sweeps": int(scale_refit_sweeps),
        "discrete_polish_eps": float(eps),
        "discrete_polish_accept": bool(accept_if_improves),
        "discrete_polish_attempted_rounds": 0,
        "discrete_polish_accepted_rounds": 0,
        "discrete_polish_accepted_blocks": 0,
        "discrete_polish_loss_before": initial_loss,
        "discrete_polish_loss_after": initial_loss,
        "discrete_polish_gain_sum": 0.0,
        "discrete_polish_relative_gain": 0.0,
        "discrete_polish_mask_changed_frac": 0.0,
        "discrete_polish_active_code_changed_frac": 0.0,
    }
    if normalized_mode == "none" or int(rounds) <= 0:
        return current_mask, current_quantized, current_codes, current_scales, current_loss, stats

    submodes = {
        "code_block": ("code_block",),
        "support70": ("support70",),
        "code_then_support": ("code_block", "support70"),
        "support_then_code": ("support70", "code_block"),
    }[normalized_mode]
    per_mode_stats: dict[str, float | int] = {}
    for _round in range(int(rounds)):
        accepted_this_round = 0
        for submode in submodes:
            stats["discrete_polish_attempted_rounds"] = int(
                stats["discrete_polish_attempted_rounds"]
            ) + 1
            (
                proposed_mask,
                proposed_quantized,
                proposed_codes,
                proposed_scales,
                proposed_loss,
                sub_stats,
            ) = _discrete_polish_once(
                W,
                H,
                current_mask,
                current_quantized,
                current_codes,
                current_scales,
                group_size,
                mode=submode,
                delta=delta,
                row_batch_size=row_batch_size,
                budget_frac=budget_frac,
                scale_refit_sweeps=scale_refit_sweeps,
                support_target_mode=support_target_mode,
                current_loss=current_loss,
                accept_if_improves=accept_if_improves,
                eps=float(eps),
                bits=bits,
                qep_term=qep_term,
                qep_alpha=qep_alpha,
            )
            per_mode_stats.update(sub_stats)
            accepted_blocks = int(sub_stats.get(f"discrete_{submode}_accepted_blocks", 0))
            if accepted_blocks > 0:
                current_mask = proposed_mask.detach().bool().clone()
                current_quantized = proposed_quantized.detach().clone()
                current_codes = proposed_codes.detach().clone()
                current_scales = proposed_scales.detach().clone()
                current_loss = float(proposed_loss)
                accepted_this_round += 1
                stats["discrete_polish_accepted_blocks"] = int(
                    stats["discrete_polish_accepted_blocks"]
                ) + accepted_blocks
        if accepted_this_round == 0:
            break
        stats["discrete_polish_accepted_rounds"] = int(stats["discrete_polish_accepted_rounds"]) + 1

    active = current_mask.bool()
    if bool(active.any().item()):
        active_code_changed_frac = float(
            (current_codes[active] != initial_codes[active]).float().mean().item()
        )
    else:
        active_code_changed_frac = 0.0
    gain = initial_loss - current_loss
    stats.update(per_mode_stats)
    stats.update(
        {
            "discrete_polish_loss_after": current_loss,
            "discrete_polish_gain_sum": float(gain),
            "discrete_polish_relative_gain": float(
                gain / max(initial_loss, torch.finfo(torch.float32).eps)
            ),
            "discrete_polish_mask_changed_frac": float(
                (current_mask != initial_mask).float().mean().item()
            ),
            "discrete_polish_active_code_changed_frac": active_code_changed_frac,
        }
    )
    return current_mask, current_quantized, current_codes, current_scales, current_loss, stats


@torch.no_grad()
def _evaluate_mask(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    group_size: int,
    *,
    scale_refit_sweeps: int,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    target = mask.to(dtype=W.dtype) * (W + delta)
    scales = _initial_scales(target, mask, group_size, bits=bits)
    _q_initial, codes = _quantize_nonzero(target, mask, scales, group_size, bits=bits)
    scales, quantized = _scale_refit(
        W,
        H,
        mask,
        codes,
        scales,
        group_size,
        sweeps=scale_refit_sweeps,
        qep_term=qep_term,
        qep_alpha=qep_alpha,
    )
    return quantized, codes, scales, float(
        _objective_loss(W, quantized, H, qep_term=qep_term, qep_alpha=qep_alpha).item()
    )


@torch.no_grad()
def _evaluate_mask_with_scales(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    *,
    scale_refit_sweeps: int,
    bits: int = 4,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    target = mask.to(dtype=W.dtype) * (W + delta)
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size, bits=bits)
    scales, quantized = _scale_refit(
        W,
        H,
        mask,
        codes,
        scales,
        group_size,
        sweeps=scale_refit_sweeps,
        qep_term=qep_term,
        qep_alpha=qep_alpha,
    )
    return quantized, codes, scales, float(
        _objective_loss(W, quantized, H, qep_term=qep_term, qep_alpha=qep_alpha).item()
    )


def _tau_at_step(start: float, end: float, step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return float(end)
    ratio = float(step) / float(total_steps - 1)
    return float(start) * ((float(end) / float(start)) ** ratio)


def _batch_rows(step: int, rows: int, batch_size: int, device: torch.device) -> torch.Tensor:
    batch_size = min(max(1, int(batch_size)), rows)
    start = (step * batch_size) % rows
    end = start + batch_size
    if end <= rows:
        return torch.arange(start, end, device=device)
    first = torch.arange(start, rows, device=device)
    second = torch.arange(0, end - rows, device=device)
    return torch.cat([first, second], dim=0)


def _normalized_loss(value: float | None, reference: float) -> float | None:
    if value is None:
        return None
    return float(value) / max(float(reference), torch.finfo(torch.float32).eps)


def _grad_norm(grad: torch.Tensor | None) -> float:
    if grad is None:
        return 0.0
    return float(torch.linalg.vector_norm(grad.detach()).item())


@torch.no_grad()
def _mask_margin_stats(
    logits: torch.Tensor,
    hard_mask: torch.Tensor,
    *,
    keep: int = 4,
    block: int = 8,
    switchable_threshold: float = 0.1,
) -> dict[str, float]:
    grouped = logits.reshape(logits.shape[0], logits.shape[1] // block, block)
    grouped_hard = hard_mask.reshape_as(grouped).bool()
    active_min = grouped.masked_fill(~grouped_hard, float("inf")).amin(dim=-1)
    inactive_max = grouped.masked_fill(grouped_hard, -float("inf")).amax(dim=-1)
    margin = active_min - inactive_max
    return {
        "mean_top4_margin": float(margin.mean().item()),
        "p05_top4_margin": float(torch.quantile(margin.float(), 0.05).item()),
        "p50_top4_margin": float(torch.quantile(margin.float(), 0.50).item()),
        "p95_top4_margin": float(torch.quantile(margin.float(), 0.95).item()),
        "switchable_group_frac": float((margin < switchable_threshold).float().mean().item()),
    }


@torch.no_grad()
def _changed_group_frac(mask: torch.Tensor, reference: torch.Tensor, *, block: int = 8) -> float:
    changed = mask.bool() != reference.bool()
    grouped = changed.reshape(changed.shape[0], changed.shape[1] // block, block)
    return float(grouped.any(dim=-1).float().mean().item())


@torch.no_grad()
def _scale_rel_change(scales: torch.Tensor, reference: torch.Tensor) -> float:
    denom = reference.detach().abs().clamp_min(1e-8)
    return float(((scales.detach() - reference.detach()).abs() / denom).mean().item())


@torch.no_grad()
def _training_candidate(
    W: torch.Tensor,
    H: torch.Tensor,
    hard_mask: torch.Tensor,
    batch_delta: torch.Tensor,
    rows: torch.Tensor,
    *,
    mode: str,
    qep_term: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hard = hard_mask[rows].bool()
    y_active = W[rows] + batch_delta
    normalized_mode = str(mode).lower()
    if normalized_mode in {"raw", "w", "old"}:
        return y_active, hard, y_active
    if normalized_mode not in {"obr_add_diag", "obs_add_diag", "diag_add"}:
        raise ValueError(f"Unsupported EOQ inactive target mode: {mode!r}")

    hard_f = hard.to(dtype=W.dtype)
    e_cont = hard_f * batch_delta - (1.0 - hard_f) * W[rows]
    g_cont = e_cont.matmul(H)
    if qep_term is not None and float(qep_alpha) != 0.0:
        g_cont = g_cont + float(qep_alpha) * qep_term[rows].to(device=W.device, dtype=W.dtype)
    h_diag = H.diagonal().clamp_min(1e-8)
    y_inactive = -g_cont / h_diag
    candidate = torch.where(hard, y_active, y_inactive)
    return candidate, hard, y_inactive


@torch.no_grad()
def _inactive_target_stats(
    candidate: torch.Tensor,
    inactive_target: torch.Tensor,
    hard: torch.Tensor,
    scales: torch.Tensor,
    *,
    bits: int = 4,
) -> dict[str, float]:
    inactive = ~hard.bool()
    if not bool(inactive.any().item()):
        return {
            "inactive_code_saturation_rate": 0.0,
            "inactive_y_add_rms": 0.0,
        }
    inactive_u = (candidate / scales)[inactive]
    inactive_codes = _nearest_nonzero_codes(inactive_u, bits=bits)
    inactive_values = inactive_target[inactive]
    return {
        "inactive_code_saturation_rate": float(
            (inactive_codes.abs() == _max_nonzero_code(bits)).float().mean().item()
        ),
        "inactive_y_add_rms": float(inactive_values.pow(2).mean().sqrt().item()),
    }


def run_eoq_joint1_tensors(
    *,
    weight: torch.Tensor,
    hessian: torch.Tensor,
    scaler_row: torch.Tensor,
    qep_cross: torch.Tensor | None = None,
    qep_alpha: float = 0.0,
    backend_config: Any,
    group_size: int,
    bits: int = 4,
    percdamp: float = 0.01,
    sparsity_ratio: float = 0.5,
    prune_n: int = 4,
    prune_m: int = 8,
    prune_score_mode: str = "schur",
    ria_alpha: float = 0.5,
    compute_exact_baseline: bool = True,
    progress_label: str = "unknown",
    debug_sync: bool = False,
) -> EOQJoint1TensorResult:
    started = time.perf_counter()
    W, H, qep_cross, prep_stats = prepare_weight_and_hessian(
        weight,
        hessian,
        percdamp=percdamp,
        qep_cross=qep_cross,
    )
    qep_scale = float(qep_alpha)
    qep_term = None
    mask_weight = W
    if qep_cross is not None and qep_scale != 0.0:
        qep_term = qep_linear_term(W, qep_cross).to(device=W.device, dtype=W.dtype)
        mask_weight, _qep_dense_delta = resolve_qep_prune_weight(W, H, qep_term, qep_scale)
    scaler = scaler_row.detach().to(device=W.device, dtype=W.dtype)
    rows, columns = W.shape
    row_batch_size = max(1, int(backend_config.eoq_row_batch_size))
    pcg_iters = int(backend_config.pcg_iters)
    preconditioner_inv = resolve_preconditioner_inv(H, backend_config.pcg_preconditioner)
    scale_refit_sweeps = int(backend_config.eoq_scale_refit_sweeps)
    inactive_target_mode = str(getattr(backend_config, "eoq_inactive_target", "raw"))
    oracle_diagnostics = bool(getattr(backend_config, "eoq_oracle_diagnostics", False))
    oracle_row_batch_size = int(getattr(backend_config, "eoq_oracle_row_batch_size", 64))
    oracle_eps = float(getattr(backend_config, "eoq_oracle_eps", 1e-12))
    mask_parameterization = str(getattr(backend_config, "eoq_mask_parameterization", "coord"))
    mask_parameterization = mask_parameterization.lower()
    if mask_parameterization in {"coordinate", "coordinates"}:
        mask_parameterization = "coord"
    if mask_parameterization in {"subset", "subset_70", "exact70", "exact_70"}:
        mask_parameterization = "subset70"
    if mask_parameterization not in {"coord", "subset70"}:
        raise ValueError(f"Unsupported EOQ mask parameterization: {mask_parameterization!r}")
    subset_temperature = float(getattr(backend_config, "eoq_subset_temperature", 1.0))
    objective_mode = str(getattr(backend_config, "eoq_objective", "reconstruction")).lower()
    if objective_mode in {"recon", "reconstruction_loss"}:
        objective_mode = "reconstruction"
    if objective_mode in {"oracle", "oracle_ce", "oracle_distillation"}:
        objective_mode = "oracle_distill"
    if objective_mode in {"mirror", "oracle_mirror", "mirror_descent", "oracle_mirror_descent"}:
        objective_mode = "oracle_mirror"
    if objective_mode not in {"reconstruction", "oracle_distill", "oracle_mirror"}:
        raise ValueError(f"Unsupported EOQ objective: {objective_mode!r}")
    if objective_mode in {"oracle_distill", "oracle_mirror"} and mask_parameterization != "subset70":
        raise ValueError(f"EOQ {objective_mode} objective requires subset70 mask parameterization.")
    oracle_distill_tau_start = float(
        getattr(backend_config, "eoq_oracle_distill_tau_start", 0.1)
    )
    oracle_distill_tau_end = float(getattr(backend_config, "eoq_oracle_distill_tau_end", 0.1))
    oracle_distill_model_tau = float(
        getattr(backend_config, "eoq_oracle_distill_model_tau", 1.0)
    )
    oracle_distill_scale_loss_weight = float(
        getattr(backend_config, "eoq_oracle_distill_scale_loss_weight", 0.0)
    )
    oracle_mirror_eta_scale = float(getattr(backend_config, "eoq_oracle_mirror_eta_scale", 1.0))
    oracle_target_mode = _normalize_oracle_target_mode(
        getattr(backend_config, "eoq_oracle_target_mode", "raw")
    )
    oracle_teacher_mode = _normalize_oracle_teacher_mode(
        getattr(backend_config, "eoq_oracle_teacher_mode", "softmax")
    )
    postquant_diagnostics = bool(getattr(backend_config, "eoq_postquant_diagnostics", False))
    postquant_polish_mode = _normalize_postquant_polish_mode(
        getattr(backend_config, "eoq_postquant_polish_mode", "none")
    )
    postquant_polish_steps = int(getattr(backend_config, "eoq_postquant_polish_steps", 0))
    postquant_polish_accept = bool(
        getattr(backend_config, "eoq_postquant_polish_accept", True)
    )
    discrete_diagnostics = bool(getattr(backend_config, "eoq_discrete_diagnostics", False))
    discrete_diagnostics_row_batch_size = int(
        getattr(backend_config, "eoq_discrete_diagnostics_row_batch_size", 64)
    )
    discrete_polish_mode = _normalize_discrete_polish_mode(
        getattr(backend_config, "eoq_discrete_polish_mode", "none")
    )
    discrete_polish_rounds = int(getattr(backend_config, "eoq_discrete_polish_rounds", 0))
    discrete_polish_budget_frac = float(
        getattr(backend_config, "eoq_discrete_polish_budget_frac", 0.001)
    )
    discrete_polish_scale_refit_sweeps_raw = getattr(
        backend_config,
        "eoq_discrete_polish_scale_refit_sweeps",
        None,
    )
    discrete_polish_scale_refit_sweeps = (
        scale_refit_sweeps
        if discrete_polish_scale_refit_sweeps_raw is None
        else int(discrete_polish_scale_refit_sweeps_raw)
    )
    discrete_polish_eps = float(getattr(backend_config, "eoq_discrete_polish_eps", 1e-12))
    discrete_polish_accept = bool(getattr(backend_config, "eoq_discrete_polish_accept", True))
    discrete_support_target_mode = _normalize_oracle_target_mode(
        getattr(backend_config, "eoq_discrete_support_target_mode", "postquant_block8")
    )

    mask_start = time.perf_counter()
    initial_mask = initial_keep_mask(
        mask_weight,
        H,
        scaler,
        sparsity_ratio=float(sparsity_ratio),
        prune_n=int(prune_n),
        prune_m=int(prune_m),
        prune_score_mode=str(prune_score_mode),
        ria_alpha=float(ria_alpha),
    )
    mask_s = time.perf_counter() - mask_start

    pcg_start = time.perf_counter()
    initial_pcg_delta = _pcg_delta(
        W,
        H,
        initial_mask,
        pcg_iters=pcg_iters,
        preconditioner_inv=preconditioner_inv,
        row_batch_size=row_batch_size,
        qep_term=qep_term,
        qep_alpha=qep_scale,
    )
    _initial_pcg_q, _initial_pcg_codes, initial_scales, initial_pcg_loss = _evaluate_mask(
        W,
        H,
        initial_mask,
        initial_pcg_delta,
        group_size,
        scale_refit_sweeps=scale_refit_sweeps,
        bits=bits,
        qep_term=qep_term,
        qep_alpha=qep_scale,
    )
    pcg_s = time.perf_counter() - pcg_start

    initial_exact_loss = None
    exact_s = 0.0
    if compute_exact_baseline:
        exact_start = time.perf_counter()
        initial_exact_delta = _exact_delta_full(
            W,
            H,
            initial_mask,
            qep_term=qep_term,
            qep_alpha=qep_scale,
            progress_label=progress_label,
        )
        _initial_exact_q, _initial_exact_codes, _initial_exact_scales, initial_exact_loss = (
            _evaluate_mask(
                W,
                H,
                initial_mask,
                initial_exact_delta,
                group_size,
                scale_refit_sweeps=scale_refit_sweeps,
                bits=bits,
                qep_term=qep_term,
                qep_alpha=qep_scale,
            )
        )
        exact_s = time.perf_counter() - exact_start
        del initial_exact_delta

    subset_patterns = None
    if mask_parameterization == "subset70":
        subset_patterns = _subset_patterns(W.device, W.dtype)
        logits = torch.nn.Parameter(
            _initial_subset_logits(
                initial_mask,
                gap=float(backend_config.eoq_init_logit_gap),
            )
        )
    else:
        logits = torch.nn.Parameter(
            torch.where(
                initial_mask,
                torch.full_like(W, 0.5 * float(backend_config.eoq_init_logit_gap)),
                torch.full_like(W, -0.5 * float(backend_config.eoq_init_logit_gap)),
            )
        )
    oracle_h_blocks = None
    if objective_mode in {"oracle_distill", "oracle_mirror"}:
        oracle_h_blocks = torch.stack(
            [H[start : start + 8, start : start + 8] for start in range(0, columns, 8)],
            dim=0,
        ).to(device=W.device, dtype=W.dtype)
    noise = float(backend_config.eoq_logit_noise)
    if noise > 0:
        with torch.no_grad():
            logits.add_(noise * torch.randn_like(logits))
    log_scales = torch.nn.Parameter(initial_scales.clamp_min(1e-8).log())
    optimizer_params: list[dict[str, Any]] = []
    if objective_mode != "oracle_mirror":
        optimizer_params.append({"params": [logits], "lr": float(backend_config.eoq_lr_mask)})
    optimizer_params.append({"params": [log_scales], "lr": float(backend_config.eoq_lr_scale)})
    optimizer = torch.optim.Adam(optimizer_params)

    reference_zero_loss = float(_h_loss(W, torch.zeros_like(W), H).item())

    train_start = time.perf_counter()
    loss_trace: list[dict[str, float]] = []
    mask_trace: list[dict[str, Any]] = []
    steps = max(0, int(backend_config.eoq_steps))
    trace_interval = int(getattr(backend_config, "eoq_trace_interval", 0) or 0)
    if steps > 0 and trace_interval <= 0:
        trace_interval = max(1, steps // 8)
    trace_hard_eval = bool(getattr(backend_config, "eoq_trace_hard_eval", False))
    finalize_best_trace = bool(getattr(backend_config, "eoq_finalize_best_trace", False))
    visited_rows = torch.zeros(rows, device=W.device, dtype=torch.bool)
    previous_trace_mask = initial_mask.detach().bool().clone()
    previous_trace_scales = initial_scales.detach().clone()
    previous_trace_hard_loss = float(initial_pcg_loss)
    best_trace_mask: torch.Tensor | None = None
    best_trace_scales: torch.Tensor | None = None
    best_trace_logits: torch.Tensor | None = None
    best_trace_step: int | None = None
    best_trace_hard_loss: float | None = None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        row_idx = _batch_rows(step, rows, row_batch_size, W.device)
        visited_rows[row_idx] = True
        batch_logits = logits[row_idx]
        training_stats: dict[str, float] = {}
        if objective_mode in {"oracle_distill", "oracle_mirror"}:
            with torch.no_grad():
                full_hard_mask = _subset_hard_mask(logits, subset_patterns).bool()
                batch_delta = _pcg_delta(
                    W,
                    H,
                    full_hard_mask,
                    pcg_iters=pcg_iters,
                    preconditioner_inv=preconditioner_inv,
                    row_batch_size=row_batch_size,
                    qep_term=qep_term,
                    qep_alpha=qep_scale,
                    rows=row_idx,
                )
            batch_hard = full_hard_mask[row_idx]
            scale_groups = log_scales[row_idx].exp().clamp_min(1e-8)
            scales = _expand_group_values(scale_groups, group_size).clamp_min(1e-8)
            with torch.no_grad():
                target = batch_hard.to(dtype=W.dtype) * (W[row_idx] + batch_delta)
                hard_codes = _nearest_nonzero_codes(target / scales.detach(), bits=bits)
                hard_codes = hard_codes * batch_hard.to(dtype=W.dtype)
            quantized = scales * hard_codes
            scale_loss = _objective_loss(
                W[row_idx],
                quantized,
                H,
                qep_term=qep_term[row_idx] if qep_term is not None else None,
                qep_alpha=qep_scale,
            ) / float(row_idx.numel())
            with torch.no_grad():
                candidate, _candidate_hard, inactive_target = _training_candidate(
                    W,
                    H,
                    full_hard_mask,
                    batch_delta,
                    row_idx,
                    mode=inactive_target_mode,
                    qep_term=qep_term,
                    qep_alpha=qep_scale,
                )
                inactive_stats = _inactive_target_stats(
                    candidate,
                    inactive_target,
                    batch_hard,
                    scales.detach(),
                    bits=bits,
                )
                delta_loss, current_idx, current_delta_abs_max, _linear, _recode_stats = (
                    _oracle_delta_loss_table(
                        W[row_idx],
                        H,
                        batch_hard,
                        batch_delta,
                        quantized.detach(),
                        scale_groups.detach(),
                        group_size,
                        patterns=subset_patterns,
                        h_blocks=oracle_h_blocks,
                        bits=bits,
                        qep_term=qep_term[row_idx] if qep_term is not None else None,
                        qep_alpha=qep_scale,
                        target_mode=oracle_target_mode,
                    )
                )
                oracle_tau = _tau_at_step(
                    oracle_distill_tau_start,
                    oracle_distill_tau_end,
                    step,
                    steps,
                )
                min_delta, oracle_idx = torch.min(delta_loss, dim=-1)
            tau = float(oracle_tau)
            if objective_mode == "oracle_mirror":
                with torch.no_grad():
                    old_logits = batch_logits.detach()
                    old_log_probs = torch.log_softmax(
                        old_logits / max(float(oracle_distill_model_tau), 1e-6),
                        dim=-1,
                    )
                    old_probs = old_log_probs.exp()
                    gain = -delta_loss.detach()
                    centered_gain = gain - gain.mean(dim=-1, keepdim=True)
                    gain_std = gain.float().std(dim=-1, unbiased=False).clamp_min(1e-12)
                    gain_norm = centered_gain / gain_std.unsqueeze(-1).to(dtype=gain.dtype)
                    mirror_eta = float(oracle_mirror_eta_scale) / max(float(oracle_tau), 1e-12)
                    mirror_update = mirror_eta * gain_norm.to(dtype=old_logits.dtype)
                    updated_logits = old_logits + mirror_update
                    logits.index_copy_(0, row_idx, updated_logits.to(dtype=logits.dtype))
                    new_log_probs = torch.log_softmax(
                        updated_logits / max(float(oracle_distill_model_tau), 1e-6),
                        dim=-1,
                    )
                    new_probs = new_log_probs.exp()
                    mirror_kl = (new_probs * (new_log_probs - old_log_probs)).sum(dim=-1)
                    oracle_entropy = -(new_probs * new_log_probs).sum(dim=-1)
                    teacher_stats = {
                        "oracle_gain_std_mean": float(gain_std.mean().item()),
                        "oracle_teacher_kl_from_model": float(mirror_kl.mean().item()),
                        "oracle_teacher_top1_changed_frac": float(
                            (new_probs.argmax(dim=-1) != old_probs.argmax(dim=-1))
                            .float()
                            .mean()
                            .item()
                        ),
                    }
                    update_norm = torch.linalg.vector_norm(mirror_update.float(), dim=-1)
                    mirror_top1 = updated_logits.argmax(dim=-1)
                loss = oracle_distill_scale_loss_weight * scale_loss
                training_stats = {
                    "oracle_mirror_eta": float(mirror_eta),
                    "oracle_mirror_update_rms": float(
                        mirror_update.float().pow(2).mean().sqrt().item()
                    ),
                    "oracle_mirror_update_norm_mean": float(update_norm.mean().item()),
                    "oracle_mirror_update_norm_max": float(update_norm.max().item()),
                    "oracle_mirror_top1_matches_oracle_frac": float(
                        (mirror_top1 == oracle_idx).float().mean().item()
                    ),
                    "oracle_distill_mask_loss": 0.0,
                    "oracle_distill_scale_loss": float(scale_loss.detach().item()),
                    "oracle_distill_tau": float(oracle_tau),
                    "oracle_distill_entropy": float(oracle_entropy.mean().item()),
                    "oracle_distill_current_delta_abs_max": float(current_delta_abs_max),
                    "oracle_distill_improvable_group_frac": float(
                        (min_delta < -float(oracle_eps)).float().mean().item()
                    ),
                    "oracle_distill_current_is_oracle_frac": float(
                        (oracle_idx == current_idx).float().mean().item()
                    ),
                    **teacher_stats,
                }
            else:
                with torch.no_grad():
                    p_oracle, teacher_stats = _oracle_teacher_distribution(
                        delta_loss,
                        batch_logits.detach(),
                        teacher_mode=oracle_teacher_mode,
                        oracle_tau=oracle_tau,
                        model_tau=oracle_distill_model_tau,
                    )
                    oracle_entropy = -(p_oracle * p_oracle.clamp_min(1e-12).log()).sum(dim=-1)
                log_probs = torch.log_softmax(
                    batch_logits / max(float(oracle_distill_model_tau), 1e-6),
                    dim=-1,
                )
                mask_loss = -(p_oracle * log_probs).sum(dim=-1).mean()
                loss = mask_loss + oracle_distill_scale_loss_weight * scale_loss
                training_stats = {
                    "oracle_distill_mask_loss": float(mask_loss.detach().item()),
                    "oracle_distill_scale_loss": float(scale_loss.detach().item()),
                    "oracle_distill_tau": float(oracle_tau),
                    "oracle_distill_entropy": float(oracle_entropy.mean().item()),
                    "oracle_distill_current_delta_abs_max": float(current_delta_abs_max),
                    "oracle_distill_improvable_group_frac": float(
                        (min_delta < -float(oracle_eps)).float().mean().item()
                    ),
                    "oracle_distill_current_is_oracle_frac": float(
                        (oracle_idx == current_idx).float().mean().item()
                    ),
                    **teacher_stats,
                }
        else:
            if mask_parameterization == "subset70":
                relaxed_mask, _hard_mask = _subset_ste_mask(
                    batch_logits,
                    subset_patterns,
                    temperature=subset_temperature,
                )
            else:
                relaxed_mask, _hard_mask = _ste_mask(batch_logits)
            with torch.no_grad():
                if mask_parameterization == "subset70":
                    full_hard_mask = _subset_hard_mask(logits, subset_patterns).bool()
                else:
                    full_hard_mask = _topk_mask(logits).bool()
                batch_delta = _pcg_delta(
                    W,
                    H,
                    full_hard_mask,
                    pcg_iters=pcg_iters,
                    preconditioner_inv=preconditioner_inv,
                    row_batch_size=row_batch_size,
                    qep_term=qep_term,
                    qep_alpha=qep_scale,
                    rows=row_idx,
                )
            scales = _expand_group_values(log_scales[row_idx].exp(), group_size).clamp_min(1e-8)
            with torch.no_grad():
                candidate, batch_hard, inactive_target = _training_candidate(
                    W,
                    H,
                    full_hard_mask,
                    batch_delta,
                    row_idx,
                    mode=inactive_target_mode,
                    qep_term=qep_term,
                    qep_alpha=qep_scale,
                )
                inactive_stats = _inactive_target_stats(
                    candidate,
                    inactive_target,
                    batch_hard,
                    scales.detach(),
                    bits=bits,
                )
            tau = _tau_at_step(
                float(backend_config.eoq_tau_start),
                float(backend_config.eoq_tau_end),
                step,
                steps,
            )
            u = candidate / scales
            codes = _ste_nonzero_codes(u, tau, bits=bits)
            quantized = relaxed_mask * scales * codes
            loss = _objective_loss(
                W[row_idx],
                quantized,
                H,
                qep_term=qep_term[row_idx] if qep_term is not None else None,
                qep_alpha=qep_scale,
            ) / float(row_idx.numel())
        loss.backward()
        mask_grad_norm = _grad_norm(logits.grad)
        scale_grad_norm = _grad_norm(log_scales.grad)
        grad_clip = float(backend_config.eoq_grad_clip)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([logits, log_scales], grad_clip)
        optimizer.step()
        with torch.no_grad():
            log_scales.clamp_(min=math.log(1e-8), max=math.log(1e4))
            if trace_interval > 0 and (step == steps - 1 or step % trace_interval == 0):
                if mask_parameterization == "subset70":
                    current_mask = _subset_hard_mask(logits, subset_patterns).detach().bool()
                    soft_mask = _subset_soft_mask(
                        logits.detach(),
                        subset_patterns,
                        temperature=subset_temperature,
                    )
                    margin_stats = _subset_margin_stats(logits.detach())
                else:
                    current_mask = _topk_mask(logits).detach().bool()
                    soft_mask = _hypersimplex_relaxation(logits.detach())
                    margin_stats = _mask_margin_stats(logits.detach(), current_mask)
                current_scales = log_scales.detach().exp().clone()
                batch_loss = float(loss.detach().item()) * float(row_idx.numel())
                loss_trace.append(
                    {
                        "step": float(step),
                        "batch_loss": batch_loss,
                        "tau": float(tau),
                    }
                )
                trace_row: dict[str, Any] = {
                    "step": int(step),
                    "tau": float(tau),
                    "visited_rows_frac": float(visited_rows.float().mean().item()),
                    "soft_batch_loss": batch_loss,
                    "mask_grad_norm": mask_grad_norm,
                    "scale_grad_norm": scale_grad_norm,
                    "mask_scale_grad_ratio": mask_grad_norm / max(scale_grad_norm, 1e-12),
                    **inactive_stats,
                    **training_stats,
                    "changed_coord_frac_vs_init": float(
                        (current_mask != initial_mask).float().mean().item()
                    ),
                    "changed_group_frac_vs_init": _changed_group_frac(
                        current_mask,
                        initial_mask,
                    ),
                    "mask_turnover_group_frac_vs_prev": _changed_group_frac(
                        current_mask,
                        previous_trace_mask,
                    ),
                    "scale_rel_update_vs_prev": _scale_rel_change(
                        current_scales,
                        previous_trace_scales,
                    ),
                    "scale_rel_change_vs_init": _scale_rel_change(
                        current_scales,
                        initial_scales,
                    ),
                    "soft_hard_mask_l1": float(
                        (soft_mask - current_mask.to(dtype=soft_mask.dtype)).abs().mean().item()
                    ),
                    **margin_stats,
                }
                if trace_hard_eval:
                    current_delta = _pcg_delta(
                        W,
                        H,
                        current_mask,
                        pcg_iters=pcg_iters,
                        preconditioner_inv=preconditioner_inv,
                        row_batch_size=row_batch_size,
                        qep_term=qep_term,
                        qep_alpha=qep_scale,
                    )
                    _trace_q, _trace_codes, _trace_scales, hard_loss = _evaluate_mask_with_scales(
                        W,
                        H,
                        current_mask,
                        current_delta,
                        current_scales,
                        group_size,
                        scale_refit_sweeps=scale_refit_sweeps,
                        bits=bits,
                        qep_term=qep_term,
                        qep_alpha=qep_scale,
                    )
                    trace_row.update(
                        {
                            "hard_loss": hard_loss,
                            "hard_loss_norm": hard_loss
                            / max(reference_zero_loss, torch.finfo(torch.float32).eps),
                            "hard_gain_vs_initial_pcg": (
                                (initial_pcg_loss - hard_loss)
                                / max(
                                    initial_pcg_loss,
                                    torch.finfo(torch.float32).eps,
                                )
                            ),
                            "hard_gain_vs_prev_eval": (
                                (previous_trace_hard_loss - hard_loss)
                                / max(
                                    previous_trace_hard_loss,
                                    torch.finfo(torch.float32).eps,
                                )
                            ),
                        }
                    )
                    if best_trace_hard_loss is None or hard_loss < best_trace_hard_loss:
                        best_trace_hard_loss = float(hard_loss)
                        best_trace_step = int(step)
                        best_trace_mask = current_mask.detach().clone()
                        best_trace_scales = current_scales.detach().clone()
                        if oracle_diagnostics:
                            best_trace_logits = logits.detach().clone()
                    previous_trace_hard_loss = hard_loss
                    del current_delta, _trace_q, _trace_codes, _trace_scales
                mask_trace.append(trace_row)
                previous_trace_mask = current_mask.detach().clone()
                previous_trace_scales = current_scales.detach().clone()
    train_s = time.perf_counter() - train_start

    finalized_from_best_trace = False
    if steps == 0:
        best_mask = initial_mask.detach().bool().clone()
        best_scales = initial_scales.detach().clone()
        best_logits = logits.detach()
        best_step = -1
        final_quantized = _initial_pcg_q.detach().clone()
        final_codes = _initial_pcg_codes.detach().clone()
        final_scales = initial_scales.detach().clone()
        final_delta = initial_pcg_delta.detach().clone()
        final_loss = initial_pcg_loss
        final_s = 0.0
    else:
        with torch.no_grad():
            if mask_parameterization == "subset70":
                last_mask = _subset_hard_mask(logits, subset_patterns).detach().bool().clone()
            else:
                last_mask = _topk_mask(logits).detach().bool().clone()
            last_scales = log_scales.detach().exp().clone()
            if finalize_best_trace and best_trace_mask is not None and best_trace_scales is not None:
                best_mask = best_trace_mask.detach().bool().clone()
                best_scales = best_trace_scales.detach().clone()
                best_logits = (
                    best_trace_logits.detach().clone()
                    if best_trace_logits is not None
                    else logits.detach()
                )
                best_step = int(best_trace_step)
                finalized_from_best_trace = True
            else:
                best_mask = last_mask
                best_scales = last_scales
                best_logits = logits.detach()
                best_step = steps - 1

        final_start = time.perf_counter()
        final_delta = _pcg_delta(
            W,
            H,
            best_mask,
            pcg_iters=pcg_iters,
            preconditioner_inv=preconditioner_inv,
            row_batch_size=row_batch_size,
            qep_term=qep_term,
            qep_alpha=qep_scale,
        )
        final_quantized, final_codes, final_scales, final_loss = _evaluate_mask_with_scales(
            W,
            H,
            best_mask,
            final_delta,
            best_scales,
            group_size,
            scale_refit_sweeps=scale_refit_sweeps,
            bits=bits,
            qep_term=qep_term,
            qep_alpha=qep_scale,
        )
        final_s = time.perf_counter() - final_start

    polish_start = time.perf_counter()
    final_quantized, final_codes, final_scales, final_loss, postquant_polish_stats = (
        _postquant_same_mask_polish(
            W,
            H,
            best_mask,
            final_quantized,
            final_codes,
            final_scales,
            group_size,
            mode=postquant_polish_mode,
            steps=postquant_polish_steps,
            scale_refit_sweeps=scale_refit_sweeps,
            accept_if_improves=postquant_polish_accept,
            bits=bits,
            qep_term=qep_term,
            qep_alpha=qep_scale,
        )
    )
    polish_s = time.perf_counter() - polish_start

    discrete_pre_refit_stats: dict[str, float] = {}
    if discrete_diagnostics:
        pre_refit_q, pre_refit_codes = _postquant_pre_refit_state(
            W,
            best_mask,
            final_delta,
            best_scales,
            group_size,
            bits=bits,
        )
        pre_refit_loss = float(
            _objective_loss(W, pre_refit_q, H, qep_term=qep_term, qep_alpha=qep_scale).item()
        )
        discrete_pre_refit_stats = {
            "pre_refit_loss": pre_refit_loss,
            "pre_refit_loss_norm": _normalized_loss(pre_refit_loss, reference_zero_loss),
        }
        discrete_pre_refit_stats.update(
            _discrete_stationarity_diagnostics(
                W,
                H,
                best_mask,
                final_delta,
                pre_refit_q,
                pre_refit_codes,
                best_scales,
                group_size,
                row_batch_size=discrete_diagnostics_row_batch_size,
                reference_zero_loss=reference_zero_loss,
                support_target_mode=discrete_support_target_mode,
                bits=bits,
                qep_term=qep_term,
                qep_alpha=qep_scale,
                prefix="pre_refit_",
            )
        )

    discrete_start = time.perf_counter()
    (
        best_mask,
        final_quantized,
        final_codes,
        final_scales,
        final_loss,
        discrete_polish_stats,
    ) = _discrete_polish(
        W,
        H,
        best_mask,
        final_delta,
        final_quantized,
        final_codes,
        final_scales,
        group_size,
        mode=discrete_polish_mode,
        rounds=discrete_polish_rounds,
        row_batch_size=discrete_diagnostics_row_batch_size,
        budget_frac=discrete_polish_budget_frac,
        scale_refit_sweeps=discrete_polish_scale_refit_sweeps,
        support_target_mode=discrete_support_target_mode,
        accept_if_improves=discrete_polish_accept,
        eps=discrete_polish_eps,
        bits=bits,
        qep_term=qep_term,
        qep_alpha=qep_scale,
    )
    discrete_s = time.perf_counter() - discrete_start
    if bool((best_mask != initial_mask).any().item()) and discrete_polish_mode != "none":
        final_delta = _pcg_delta(
            W,
            H,
            best_mask,
            pcg_iters=pcg_iters,
            preconditioner_inv=preconditioner_inv,
            row_batch_size=row_batch_size,
            qep_term=qep_term,
            qep_alpha=qep_scale,
        )

    discrete_stats: dict[str, float] = {}
    if discrete_diagnostics or discrete_polish_mode != "none":
        discrete_stats = _discrete_stationarity_diagnostics(
            W,
            H,
            best_mask,
            final_delta,
            final_quantized,
            final_codes,
            final_scales,
            group_size,
            row_batch_size=discrete_diagnostics_row_batch_size,
            reference_zero_loss=reference_zero_loss,
            support_target_mode=discrete_support_target_mode,
            bits=bits,
            qep_term=qep_term,
            qep_alpha=qep_scale,
        )

    postquant_residual_stats: dict[str, float] = {}
    if (
        postquant_diagnostics
        or postquant_polish_mode != "none"
        or discrete_diagnostics
        or discrete_polish_mode != "none"
        or oracle_diagnostics
    ):
        postquant_residual_stats = _postquant_residual_diagnostics(
            W,
            H,
            best_mask,
            final_delta,
            final_quantized,
            qep_term=qep_term,
            qep_alpha=qep_scale,
        )

    oracle_stats: dict[str, float | int | None] = {}
    if oracle_diagnostics:
        oracle_start = time.perf_counter()
        oracle_stats = _oracle_subset_diagnostics(
            W,
            H,
            best_mask,
            final_delta,
            final_quantized,
            final_codes,
            final_scales,
            best_logits,
            mask_parameterization=mask_parameterization,
            group_size=group_size,
            row_batch_size=oracle_row_batch_size,
            eps=oracle_eps,
            subset_temperature=subset_temperature,
            bits=bits,
            qep_term=qep_term,
            qep_alpha=qep_scale,
            target_mode=oracle_target_mode,
        )
        oracle_stats["oracle_best_gain_norm"] = _normalized_loss(
            float(oracle_stats["oracle_best_gain_sum"]),
            reference_zero_loss,
        )
        for sum_key, norm_key in (
            ("oracle_swap_only_best_gain_sum", "oracle_swap_only_best_gain_norm"),
            ("oracle_same_mask_recode_gain_sum", "oracle_same_mask_recode_gain_norm"),
            (
                "oracle_all_active_recode_best_gain_sum",
                "oracle_all_active_recode_best_gain_norm",
            ),
        ):
            oracle_stats[norm_key] = _normalized_loss(
                float(oracle_stats.get(sum_key) or 0.0),
                reference_zero_loss,
            )
        oracle_stats["oracle_diagnostics_s"] = time.perf_counter() - oracle_start

    active_zero_count = int((final_codes[best_mask] == 0).sum().item())
    final_zero_count = int((final_quantized == 0).sum().item())
    params = int(final_quantized.numel())
    exact_gap = None
    if initial_exact_loss is not None:
        exact_gap = initial_pcg_loss - initial_exact_loss
    stats = {
        "backend": BACKEND_NAME,
        "strict_nonzero_symmetric": True,
        "nonzero_code_bits": int(bits),
        "qep_alpha": float(qep_scale),
        "qep_enabled": bool(qep_term is not None and qep_scale != 0.0),
        "loss_reference_zero": reference_zero_loss,
        "loss_initial_pcg_nonzero_refit": initial_pcg_loss,
        "loss_initial_exact_nonzero_refit": initial_exact_loss,
        "loss_eoq_pcg_final": final_loss,
        "loss_initial_pcg_nonzero_refit_norm": _normalized_loss(
            initial_pcg_loss,
            reference_zero_loss,
        ),
        "loss_initial_exact_nonzero_refit_norm": _normalized_loss(
            initial_exact_loss,
            reference_zero_loss,
        ),
        "loss_eoq_pcg_final_norm": _normalized_loss(final_loss, reference_zero_loss),
        "relative_gain_vs_initial_pcg": (
            (initial_pcg_loss - final_loss) / max(initial_pcg_loss, torch.finfo(torch.float32).eps)
        ),
        "exact_gap_initial": exact_gap,
        "fraction_mask_changed": float((best_mask != initial_mask).float().mean().item()),
        "effective_sparsity": float(final_zero_count / max(params, 1)),
        "active_zero_count": active_zero_count,
        "pcg_iters": pcg_iters,
        "pcg_preconditioner": str(backend_config.pcg_preconditioner),
        "objective": objective_mode,
        "mask_parameterization": mask_parameterization,
        "subset_temperature": subset_temperature if mask_parameterization == "subset70" else None,
        "oracle_distill_tau_start": (
            oracle_distill_tau_start if objective_mode in {"oracle_distill", "oracle_mirror"} else None
        ),
        "oracle_distill_tau_end": (
            oracle_distill_tau_end if objective_mode in {"oracle_distill", "oracle_mirror"} else None
        ),
        "oracle_distill_model_tau": (
            oracle_distill_model_tau if objective_mode in {"oracle_distill", "oracle_mirror"} else None
        ),
        "oracle_distill_scale_loss_weight": (
            oracle_distill_scale_loss_weight if objective_mode in {"oracle_distill", "oracle_mirror"} else None
        ),
        "oracle_mirror_eta_scale": (
            oracle_mirror_eta_scale if objective_mode == "oracle_mirror" else None
        ),
        "oracle_target_mode": oracle_target_mode,
        "oracle_teacher_mode": oracle_teacher_mode,
        "oracle_diagnostics": oracle_diagnostics,
        "postquant_diagnostics": postquant_diagnostics,
        "discrete_diagnostics": discrete_diagnostics,
        "discrete_diagnostics_row_batch_size": discrete_diagnostics_row_batch_size,
        "discrete_support_target_mode": discrete_support_target_mode,
        "inactive_target_mode": inactive_target_mode,
        "inactive_code_saturation_rate": (
            float(mask_trace[-1]["inactive_code_saturation_rate"]) if mask_trace else None
        ),
        "inactive_y_add_rms": float(mask_trace[-1]["inactive_y_add_rms"]) if mask_trace else None,
        "eoq_steps": steps,
        "finalize_best_trace": finalize_best_trace,
        "finalized_from_best_trace": finalized_from_best_trace,
        "best_trace_step": best_trace_step,
        "best_trace_hard_loss": best_trace_hard_loss,
        "best_trace_hard_loss_norm": _normalized_loss(best_trace_hard_loss, reference_zero_loss),
        "best_step": int(best_step),
        "row_batch_size": row_batch_size,
        "scale_refit_sweeps": scale_refit_sweeps,
        "loss_trace": loss_trace,
        "mask_trace": mask_trace,
        "prepare": prep_stats,
        "timing": {
            "mask_init_s": mask_s,
            "initial_pcg_s": pcg_s,
            "initial_exact_s": exact_s,
            "train_s": train_s,
            "final_pcg_refit_s": final_s,
            "postquant_polish_s": polish_s,
            "discrete_polish_s": discrete_s,
            "total_s": time.perf_counter() - started,
        },
    }
    stats.update(postquant_polish_stats)
    stats.update(discrete_polish_stats)
    stats.update(discrete_pre_refit_stats)
    stats.update(discrete_stats)
    stats.update(postquant_residual_stats)
    stats.update(oracle_stats)
    if debug_sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    return EOQJoint1TensorResult(weight=final_quantized, stats=stats)
