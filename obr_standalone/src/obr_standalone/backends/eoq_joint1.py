# coding=utf-8
"""Experimental EOQ-Joint-1 backend.

This backend is intentionally isolated from the existing OBR implementations.
It optimizes a 4:8 carrier mask and signed nonzero int4 group scales against
the same layer Hessian statistics collected by ``OBRWrapper``.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from ..obr_math import hessian_nm_pruning, wanda_pruning
from ._pcg_hvp_helpers import masked_pcg_solve_buffered, resolve_preconditioner_inv


BACKEND_NAME = "eoq_joint1"
_NONZERO_INT4_CODES = (-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7)


def run_backend(wrapper, backend_config, **kwargs):
    return optimal_eoq_joint1(wrapper, backend_config, **kwargs)


@torch.no_grad()
def _validate_config(wrapper, kwargs: dict[str, Any]) -> None:
    quantizer = wrapper.quantizer
    bits = int(getattr(quantizer, "bits", 0))
    group_size = int(getattr(quantizer, "weight_groupsize", 0))
    if bits != 4:
        raise ValueError(f"eoq_joint1 requires w_bits=4, got {bits}")
    if not bool(getattr(quantizer, "sym", False)):
        raise ValueError("eoq_joint1 v1 requires strict symmetric scale-only quantization")
    if group_size <= 0:
        raise ValueError(f"eoq_joint1 requires group-wise scales, got group_size={group_size}")
    if int(kwargs.get("prune_n", 0)) != 4 or int(kwargs.get("prune_m", 0)) != 8:
        raise ValueError("eoq_joint1 v1 requires prune_n=4 and prune_m=8")
    if float(kwargs.get("qep_alpha", 0.0)) != 0.0:
        raise ValueError("eoq_joint1 v1 does not include the QEP cross term; set qep_alpha=0.0")
    columns = int(wrapper.columns)
    if columns % 8 != 0:
        raise ValueError(f"eoq_joint1 requires columns divisible by 8, got {columns}")
    if columns % group_size != 0:
        raise ValueError(
            f"eoq_joint1 requires columns divisible by group_size, got {columns} and {group_size}"
        )


@torch.no_grad()
def _prepare_weight_and_hessian(wrapper, percdamp: float) -> tuple[torch.Tensor, torch.Tensor]:
    W = wrapper.layer.weight.detach().float().clone()
    H = wrapper.H.float()
    dead = H.diagonal() == 0
    H = H.clone()
    H.diagonal().masked_fill_(dead, 1)
    W.mul_((~dead).to(dtype=W.dtype).unsqueeze(0))
    damp = float(percdamp) * torch.mean(torch.diag(H))
    H.add_(damp * torch.eye(H.size(0), device=H.device, dtype=H.dtype))
    return W, H


@torch.no_grad()
def _initial_keep_mask(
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
    if prune_score_mode in {"no_comp", "schur", "maxdet"}:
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


@torch.no_grad()
def _pcg_delta(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    *,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
    row_batch_size: int,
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


@torch.no_grad()
def _initial_scales(target: torch.Tensor, mask: torch.Tensor, group_size: int) -> torch.Tensor:
    rows, columns = target.shape
    groups = columns // group_size
    grouped = target.abs().reshape(rows, groups, group_size)
    grouped_mask = mask.reshape(rows, groups, group_size)
    active_abs = grouped.masked_fill(~grouped_mask, 0)
    max_abs = active_abs.amax(dim=-1).clamp_min(1e-6)
    return max_abs / 7.0


def _nearest_nonzero_codes(values: torch.Tensor) -> torch.Tensor:
    codes = torch.tensor(_NONZERO_INT4_CODES, device=values.device, dtype=values.dtype)
    nearest = torch.argmin((values.unsqueeze(-1) - codes).abs(), dim=-1)
    return codes[nearest]


def _soft_nonzero_codes(values: torch.Tensor, tau: float) -> torch.Tensor:
    codes = torch.tensor(_NONZERO_INT4_CODES, device=values.device, dtype=values.dtype)
    logits = -((values.unsqueeze(-1) - codes) ** 2) / (2.0 * max(float(tau), 1e-6) ** 2)
    probs = torch.softmax(logits, dim=-1)
    return (probs * codes).sum(dim=-1)


def _ste_nonzero_codes(values: torch.Tensor, tau: float) -> torch.Tensor:
    hard = _nearest_nonzero_codes(values)
    soft = _soft_nonzero_codes(values, tau)
    return hard + soft - soft.detach()


@torch.no_grad()
def _quantize_nonzero(
    target: torch.Tensor,
    mask: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale_expanded = _expand_group_values(scales, group_size).clamp_min(1e-8)
    codes = _nearest_nonzero_codes(target / scale_expanded)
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
            new_scale = (numerator / denom).clamp_min(1e-8)
            delta_scale = new_scale - old_scale
            Q[:, start:end].add_(delta_scale[:, None] * v)
            residual[:, start:end].sub_(delta_scale[:, None] * v)
            scales[:, group] = new_scale
    return scales, Q


@torch.no_grad()
def _evaluate_mask(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    group_size: int,
    *,
    scale_refit_sweeps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    target = mask.to(dtype=W.dtype) * (W + delta)
    scales = _initial_scales(target, mask, group_size)
    _q_initial, codes = _quantize_nonzero(target, mask, scales, group_size)
    scales, quantized = _scale_refit(
        W,
        H,
        mask,
        codes,
        scales,
        group_size,
        sweeps=scale_refit_sweeps,
    )
    return quantized, codes, scales, float(_h_loss(W, quantized, H).item())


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


def optimal_eoq_joint1(
    wrapper,
    backend_config,
    *,
    percdamp=.01,
    sparsity_ratio=0.5,
    prune_n=4,
    prune_m=8,
    obr_rtn=False,
    obr_alpha=0.5,
    obr_alpha_final=None,
    blocksize=128,
    split_mode="retained",
    gptq_quant_mode="full",
    permutation_mode="none",
    permutation_reverse=False,
    quant_fit_mode="post_prune_comp",
    qep_alpha=0.0,
    prune_score_mode="schur",
    ria_alpha=0.5,
    debug_sync=False,
    **_unused,
):
    del obr_rtn, obr_alpha, obr_alpha_final, blocksize, split_mode
    del gptq_quant_mode, permutation_reverse, quant_fit_mode
    if permutation_mode != "none":
        raise ValueError("eoq_joint1 v1 requires permutation=none")
    kwargs = {
        "prune_n": prune_n,
        "prune_m": prune_m,
        "qep_alpha": qep_alpha,
    }
    _validate_config(wrapper, kwargs)
    started = time.perf_counter()

    W, H = _prepare_weight_and_hessian(wrapper, percdamp)
    group_size = int(wrapper.quantizer.weight_groupsize)
    rows, columns = W.shape
    row_batch_size = max(1, int(backend_config.eoq_row_batch_size))
    pcg_iters = int(backend_config.pcg_iters)
    preconditioner_inv = resolve_preconditioner_inv(H, backend_config.pcg_preconditioner)

    mask_start = time.perf_counter()
    initial_mask = _initial_keep_mask(
        W,
        H,
        wrapper.scaler_row.to(device=W.device)[...],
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
    )
    initial_pcg_q, _initial_pcg_codes, initial_scales, initial_pcg_loss = _evaluate_mask(
        W,
        H,
        initial_mask,
        initial_pcg_delta,
        group_size,
        scale_refit_sweeps=int(backend_config.eoq_scale_refit_sweeps),
    )
    pcg_s = time.perf_counter() - pcg_start

    exact_start = time.perf_counter()
    initial_exact_delta = _exact_delta_full(
        W,
        H,
        initial_mask,
        progress_label=str(getattr(wrapper, "name", "unknown")),
    )
    _initial_exact_q, _initial_exact_codes, _initial_exact_scales, initial_exact_loss = (
        _evaluate_mask(
            W,
            H,
            initial_mask,
            initial_exact_delta,
            group_size,
            scale_refit_sweeps=int(backend_config.eoq_scale_refit_sweeps),
        )
    )
    exact_s = time.perf_counter() - exact_start
    del initial_exact_delta

    logits = torch.nn.Parameter(
        torch.where(
            initial_mask,
            torch.full_like(W, 0.5 * float(backend_config.eoq_init_logit_gap)),
            torch.full_like(W, -0.5 * float(backend_config.eoq_init_logit_gap)),
        )
    )
    noise = float(backend_config.eoq_logit_noise)
    if noise > 0:
        with torch.no_grad():
            logits.add_(noise * torch.randn_like(logits))
    log_scales = torch.nn.Parameter(initial_scales.clamp_min(1e-8).log())
    optimizer = torch.optim.Adam(
        [
            {"params": [logits], "lr": float(backend_config.eoq_lr_mask)},
            {"params": [log_scales], "lr": float(backend_config.eoq_lr_scale)},
        ]
    )

    train_start = time.perf_counter()
    loss_trace: list[dict[str, float]] = []
    steps = max(0, int(backend_config.eoq_steps))
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        row_idx = _batch_rows(step, rows, row_batch_size, W.device)
        batch_logits = logits[row_idx]
        relaxed_mask, hard_mask = _ste_mask(batch_logits)
        with torch.no_grad():
            batch_delta = _pcg_delta(
                W,
                H,
                _topk_mask(logits).bool(),
                pcg_iters=pcg_iters,
                preconditioner_inv=preconditioner_inv,
                row_batch_size=row_batch_size,
                rows=row_idx,
            )
        scales = _expand_group_values(log_scales[row_idx].exp(), group_size).clamp_min(1e-8)
        target = relaxed_mask * (W[row_idx] + batch_delta.detach())
        u = target / scales
        tau = _tau_at_step(
            float(backend_config.eoq_tau_start),
            float(backend_config.eoq_tau_end),
            step,
            steps,
        )
        codes = _ste_nonzero_codes(u, tau)
        quantized = relaxed_mask * scales * codes
        loss = _h_loss(W[row_idx], quantized, H) / float(row_idx.numel())
        loss.backward()
        grad_clip = float(backend_config.eoq_grad_clip)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([logits, log_scales], grad_clip)
        optimizer.step()
        with torch.no_grad():
            log_scales.clamp_(min=math.log(1e-8), max=math.log(1e4))
            if step == steps - 1 or step % max(1, steps // 8) == 0:
                hard_loss = float(loss.detach().item()) * float(row_idx.numel())
                loss_trace.append(
                    {
                        "step": float(step),
                        "batch_loss": hard_loss,
                        "tau": float(tau),
                    }
                )
    train_s = time.perf_counter() - train_start

    with torch.no_grad():
        best_mask = _topk_mask(logits).detach().bool().clone()
        best_scales = log_scales.detach().exp().clone()
        best_step = steps - 1

    final_start = time.perf_counter()
    final_delta = _pcg_delta(
        W,
        H,
        best_mask,
        pcg_iters=pcg_iters,
        preconditioner_inv=preconditioner_inv,
        row_batch_size=row_batch_size,
    )
    final_target = best_mask.to(dtype=W.dtype) * (W + final_delta)
    final_quantized, final_codes = _quantize_nonzero(final_target, best_mask, best_scales, group_size)
    final_scales, final_quantized = _scale_refit(
        W,
        H,
        best_mask,
        final_codes,
        best_scales,
        group_size,
        sweeps=int(backend_config.eoq_scale_refit_sweeps),
    )
    final_loss = float(_h_loss(W, final_quantized, H).item())
    final_s = time.perf_counter() - final_start

    active_zero_count = int((final_codes[best_mask] == 0).sum().item())
    final_zero_count = int((final_quantized == 0).sum().item())
    params = int(final_quantized.numel())
    stats = {
        "backend": BACKEND_NAME,
        "strict_nonzero_int4": True,
        "loss_initial_pcg_nonzero_refit": initial_pcg_loss,
        "loss_initial_exact_nonzero_refit": initial_exact_loss,
        "loss_eoq_pcg_final": final_loss,
        "exact_gap_initial": initial_pcg_loss - initial_exact_loss,
        "fraction_mask_changed": float((best_mask != initial_mask).float().mean().item()),
        "effective_sparsity": float(final_zero_count / max(params, 1)),
        "active_zero_count": active_zero_count,
        "pcg_iters": pcg_iters,
        "pcg_preconditioner": str(backend_config.pcg_preconditioner),
        "eoq_steps": steps,
        "best_step": int(best_step),
        "row_batch_size": row_batch_size,
        "scale_refit_sweeps": int(backend_config.eoq_scale_refit_sweeps),
        "loss_trace": loss_trace,
        "timing": {
            "mask_init_s": mask_s,
            "initial_pcg_s": pcg_s,
            "initial_exact_s": exact_s,
            "train_s": train_s,
            "final_pcg_refit_s": final_s,
            "total_s": time.perf_counter() - started,
        },
    }

    wrapper.layer.weight.data = final_quantized.reshape(wrapper.layer.weight.shape).to(
        dtype=wrapper.layer.weight.data.dtype
    )
    wrapper.experimental_sparse_quantopt_stats = stats
    wrapper.eoq_joint1_stats = stats
    if debug_sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    if torch.isnan(wrapper.layer.weight.data).any():
        raise ValueError("NaN in eoq_joint1 weights")
