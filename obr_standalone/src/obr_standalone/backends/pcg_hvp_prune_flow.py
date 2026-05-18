# coding=utf-8
"""Experimental pruning-only PCG-OBR backend with conservative Schur scores.

This backend intentionally lives beside, not inside, the production
``pcg_hvp`` path.  It is a research path for isolating 4:8 pruning plus
PCG-OBR restoration without quantization, QEP, or residual compensation.
"""

from __future__ import annotations

import logging
from itertools import combinations

import torch

from ..obr_math import (
    hessian_nm_pruning,
    invert_permutation,
    resolve_obr_permutation,
    wanda_pruning,
)
from ._pcg_hvp_helpers import masked_pcg_solve_buffered, resolve_preconditioner_inv
from .exact_quantopt import _prepare_external_mask


BACKEND_NAME = "pcg_hvp_prune_flow"


def run_backend(wrapper, backend_config, **kwargs):
    return optimal_brain_restoration_pcg_hvp_prune_flow(
        wrapper,
        **kwargs,
        row_batch_size=backend_config.row_batch_size,
        pcg_iters=backend_config.pcg_iters,
        pcg_preconditioner=backend_config.pcg_preconditioner,
        score_alpha=backend_config.prune_score_alpha,
        flow_mode=backend_config.prune_flow_mode,
        flow_steps=backend_config.prune_flow_steps,
        flow_eta=backend_config.prune_flow_eta,
        flow_refresh_every=backend_config.prune_flow_refresh_every,
        flow_inner_pcg_iters=backend_config.prune_flow_inner_pcg_iters,
        flow_log_interval=backend_config.prune_flow_log_interval,
    )


@torch.no_grad()
def optimal_brain_restoration_pcg_hvp_prune_flow(
    wrapper,
    percdamp=.01,
    sparsity_ratio=0.5,
    prune_n=0,
    prune_m=0,
    obr_rtn=False,
    obr_alpha=0.5,
    obr_alpha_final=None,
    blocksize=128,
    split_mode="retained",
    gptq_quant_mode="full",
    permutation_mode="none",
    permutation_reverse=False,
    quant_fit_mode="dense",
    qep_alpha=0.0,
    pruning_only=True,
    prune_score_mode="schur",
    ria_alpha=0.5,
    debug_sync=False,
    row_batch_size=4096,
    pcg_iters=24,
    pcg_preconditioner="jacobi",
    score_alpha=1.0,
    flow_mode="none",
    flow_steps=0,
    flow_eta=0.1,
    flow_refresh_every=1,
    flow_inner_pcg_iters=None,
    flow_log_interval=0,
    external_mask=None,
):
    del (
        obr_rtn,
        obr_alpha,
        obr_alpha_final,
        blocksize,
        split_mode,
        gptq_quant_mode,
        quant_fit_mode,
        debug_sync,
    )
    if not bool(pruning_only):
        raise ValueError("pcg_hvp_prune_flow is pruning-only; set compression.pruning_only=true.")
    if float(qep_alpha) != 0.0:
        raise ValueError("pcg_hvp_prune_flow requires compression.qep_alpha=0.0.")
    if int(prune_n) <= 0 or int(prune_m) <= 0 or int(prune_n) >= int(prune_m):
        raise ValueError(f"Expected legal N:M pruning, got prune_n={prune_n}, prune_m={prune_m}.")

    flow_mode = str(flow_mode or "none")
    if flow_mode not in {"none", "fixed", "refresh"}:
        raise ValueError(f"Unsupported prune flow mode: {flow_mode!r}")
    flow_steps = int(flow_steps)
    if flow_mode == "none":
        flow_steps = 0
    if flow_steps < 0:
        raise ValueError(f"prune_flow_steps must be >= 0, got {flow_steps}.")
    if float(flow_eta) <= 0.0:
        raise ValueError(f"prune_flow_eta must be positive, got {flow_eta}.")
    flow_refresh_every = max(1, int(flow_refresh_every))
    flow_log_interval = max(0, int(flow_log_interval))
    row_batch_size = max(1, int(row_batch_size))
    pcg_iters = int(pcg_iters)
    inner_pcg_iters = pcg_iters if flow_inner_pcg_iters is None else int(flow_inner_pcg_iters)
    if inner_pcg_iters < 1:
        raise ValueError(f"prune_flow_inner_pcg_iters must be >= 1, got {inner_pcg_iters}.")

    module_name = getattr(wrapper, "name", "unknown")
    W = wrapper.layer.weight.data.detach().clone().float()
    reference = W.clone()
    H = wrapper.H.float()
    dead = H.diagonal() == 0
    H.diagonal().masked_fill_(dead, 1)
    alive = (~dead).to(dtype=W.dtype)
    W.mul_(alive.unsqueeze(0))
    reference.mul_(alive.unsqueeze(0))
    del wrapper.H
    wrapper.qep_cross = None

    damp = float(percdamp) * torch.mean(torch.diag(H))
    H = H + damp * torch.eye(H.size(0), device=H.device)
    perm = resolve_obr_permutation(
        W,
        H,
        wrapper.quantizer,
        permutation_mode,
        reverse=permutation_reverse,
    )
    inv_perm = invert_permutation(perm)
    W = W[:, perm]
    reference = reference[:, perm]
    H = H[perm][:, perm]
    scaler_row = wrapper.scaler_row[perm]
    preconditioner_inv = resolve_preconditioner_inv(H, pcg_preconditioner)

    external_W_mask = _prepare_external_mask(
        external_mask,
        W,
        prune_n=prune_n,
        prune_m=prune_m,
        module_name=module_name,
    )
    if external_W_mask is not None:
        initial_mask = external_W_mask[:, perm].to(device=W.device, dtype=torch.bool)
        initial_score_stats = {"score_source": "external_mask"}
    else:
        initial_mask, initial_score_stats = _select_prune_mask_with_stats(
            W,
            H,
            scaler_row=scaler_row,
            sparsity_ratio=float(sparsity_ratio),
            prune_n=int(prune_n),
            prune_m=int(prune_m),
            score_mode=str(prune_score_mode),
            alpha=float(score_alpha),
            ria_alpha=float(ria_alpha),
        )
    initial_mask = initial_mask.bool()
    alpha1_mask = _safe_alpha1_mask(
        W,
        H,
        prune_n=int(prune_n),
        prune_m=int(prune_m),
        alpha=float(score_alpha),
        score_mode=str(prune_score_mode),
    )

    initial_pruned = W * initial_mask.to(dtype=W.dtype)
    initial_pruned_loss = _h_loss(initial_pruned, reference, H)
    one_shot, one_shot_restore = _restore_after_prune(
        W,
        H,
        initial_mask,
        pcg_iters=pcg_iters,
        row_batch_size=row_batch_size,
        preconditioner_inv=preconditioner_inv,
    )
    one_shot_loss = _h_loss(one_shot, reference, H)

    current = W.clone()
    current_mask = initial_mask
    flow_rows = []
    if flow_steps > 0:
        for step in range(flow_steps):
            refreshed = False
            if flow_mode == "refresh" and step > 0 and step % flow_refresh_every == 0:
                next_mask, _score_stats = _select_prune_mask_with_stats(
                    current,
                    H,
                    scaler_row=scaler_row,
                    sparsity_ratio=float(sparsity_ratio),
                    prune_n=int(prune_n),
                    prune_m=int(prune_m),
                    score_mode=str(prune_score_mode),
                    alpha=float(score_alpha),
                    ria_alpha=float(ria_alpha),
                )
                next_mask = next_mask.bool()
                mask_churn = _group_churn(current_mask, next_mask, prune_m=int(prune_m))
                current_mask = next_mask
                refreshed = True
            else:
                mask_churn = 0.0

            before_loss = _h_loss(current, reference, H)
            dropped_norm = float((current * (~current_mask).to(dtype=current.dtype)).norm().item())
            current, step_stats = _partial_obr_flow_step(
                current,
                H,
                current_mask,
                eta=float(flow_eta),
                pcg_iters=inner_pcg_iters,
                row_batch_size=row_batch_size,
                preconditioner_inv=preconditioner_inv,
            )
            after_loss = _h_loss(current, reference, H)
            if _should_log_flow_step(step, flow_steps, flow_log_interval):
                flow_rows.append(
                    {
                        "step": float(step + 1),
                        "refreshed": float(refreshed),
                        "mask_churn": float(mask_churn),
                        "h_loss_before": float(before_loss),
                        "h_loss_after": float(after_loss),
                        "dropped_norm_before": float(dropped_norm),
                        **step_stats,
                    }
                )

    if flow_mode == "refresh" and flow_steps > 0:
        final_mask, final_score_stats = _select_prune_mask_with_stats(
            current,
            H,
            scaler_row=scaler_row,
            sparsity_ratio=float(sparsity_ratio),
            prune_n=int(prune_n),
            prune_m=int(prune_m),
            score_mode=str(prune_score_mode),
            alpha=float(score_alpha),
            ria_alpha=float(ria_alpha),
        )
        final_mask = final_mask.bool()
    else:
        final_mask = current_mask
        final_score_stats = dict(initial_score_stats)

    final_pruned = current * final_mask.to(dtype=current.dtype)
    final_pruned_loss = _h_loss(final_pruned, reference, H)
    if flow_steps > 0:
        final, final_restore = _restore_after_prune(
            current,
            H,
            final_mask,
            pcg_iters=pcg_iters,
            row_batch_size=row_batch_size,
            preconditioner_inv=preconditioner_inv,
        )
    else:
        final = one_shot
        final_restore = one_shot_restore
    final_loss = _h_loss(final, reference, H)

    q = final[:, inv_perm]
    final_mask_unperm = final_mask[:, inv_perm]
    wrapper._obr_structural_mask = final_mask_unperm.detach().clone()
    wrapper.layer.weight.data = q.reshape(wrapper.layer.weight.shape).to(wrapper.layer.weight.data.dtype)
    wrapper._obr_quantopt_v2_nan_flag = torch.isnan(wrapper.layer.weight.data).any()
    if bool(wrapper._obr_quantopt_v2_nan_flag.item()):
        logging.warning("NaN in weights")
        raise ValueError("NaN in weights")

    wrapper.experimental_sparse_quantopt_stats = {
        "backend": BACKEND_NAME,
        "pruning_only": True,
        "qep_enabled": False,
        "qep_alpha": 0.0,
        "prune_score_mode": str(prune_score_mode),
        "prune_score_alpha": float(score_alpha),
        "flow_mode": flow_mode,
        "flow_steps": float(flow_steps),
        "flow_eta": float(flow_eta),
        "flow_refresh_every": float(flow_refresh_every),
        "flow_inner_pcg_iters": float(inner_pcg_iters),
        "pcg_iters": float(pcg_iters),
        "pcg_preconditioner": str(pcg_preconditioner),
        "initial_post_prune_h_loss": float(initial_pruned_loss),
        "initial_post_obr_h_loss": float(one_shot_loss),
        "final_post_prune_h_loss": float(final_pruned_loss),
        "final_post_obr_h_loss": float(final_loss),
        "flow_gain_vs_one_shot_h_loss": float(one_shot_loss - final_loss),
        "final_mask_overlap_with_initial": _group_overlap(initial_mask, final_mask, prune_m=int(prune_m)),
        "final_mask_element_overlap_with_initial": _element_overlap(initial_mask, final_mask),
        "final_mask_overlap_with_alpha1": _group_overlap(final_mask, alpha1_mask, prune_m=int(prune_m))
        if alpha1_mask is not None
        else None,
        "initial_restore_delta_norm": float(one_shot_restore["delta_norm"]),
        "final_restore_delta_norm": float(final_restore["delta_norm"]),
        "initial_restore_relative_residual": float(one_shot_restore["relative_residual"]),
        "final_restore_relative_residual": float(final_restore["relative_residual"]),
        "flow_trace": flow_rows,
        "initial_score": initial_score_stats,
        "final_score": final_score_stats,
    }


def _select_prune_mask_with_stats(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    scaler_row: torch.Tensor,
    sparsity_ratio: float,
    prune_n: int,
    prune_m: int,
    score_mode: str,
    alpha: float,
    ria_alpha: float,
) -> tuple[torch.Tensor, dict[str, float | str]]:
    if score_mode in {"schur_alpha", "conservative_schur", "damage_minus_alpha_recover"}:
        return _conservative_hessian_nm_pruning(
            weight,
            hessian,
            prune_n=prune_n,
            prune_m=prune_m,
            alpha=alpha,
            return_stats=True,
        )
    if score_mode in {"no_comp", "schur"}:
        score_alpha = 0.0 if score_mode == "no_comp" else 1.0
        mask, stats = _conservative_hessian_nm_pruning(
            weight,
            hessian,
            prune_n=prune_n,
            prune_m=prune_m,
            alpha=score_alpha,
            return_stats=True,
        )
        stats["score_source"] = score_mode
        return mask, stats
    if score_mode in {"maxdet", "schur_pair", "schur_pair_adjacent"}:
        mask = hessian_nm_pruning(
            weight=weight,
            hessian=hessian,
            prune_n=prune_n,
            prune_m=prune_m,
            score_mode=score_mode,
        ).bool()
        return mask, {"score_source": score_mode}
    if score_mode in {"wanda", "magnitude", "ria"}:
        mask = wanda_pruning(
            weight=weight,
            scaler_row=scaler_row,
            sparsity_ratio=sparsity_ratio,
            prune_n=prune_n,
            prune_m=prune_m,
            score_mode=score_mode,
            ria_alpha=ria_alpha,
        ).bool()
        return mask, {"score_source": score_mode}
    raise ValueError(f"Unsupported prune_score_mode for {BACKEND_NAME}: {score_mode!r}")


def _safe_alpha1_mask(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    prune_n: int,
    prune_m: int,
    alpha: float,
    score_mode: str,
) -> torch.Tensor | None:
    if score_mode not in {"schur_alpha", "conservative_schur", "damage_minus_alpha_recover"}:
        return None
    if abs(float(alpha) - 1.0) < 1.0e-12:
        return None
    mask, _stats = _conservative_hessian_nm_pruning(
        weight,
        hessian,
        prune_n=prune_n,
        prune_m=prune_m,
        alpha=1.0,
        return_stats=False,
    )
    return mask.bool()


def _conservative_hessian_nm_pruning(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    prune_n: int,
    prune_m: int,
    alpha: float,
    row_chunk: int = 512,
    damp: float = 1e-4,
    dtype: torch.dtype = torch.float32,
    return_stats: bool,
) -> tuple[torch.Tensor, dict[str, float | str]]:
    rows, columns = weight.shape
    prune_n = int(prune_n)
    prune_m = int(prune_m)
    if columns % prune_m != 0:
        raise ValueError(
            f"Conservative pruning requires columns divisible by prune_m, got {columns}:{prune_m}."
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

    pruned_blocks = _candidate_subblocks(hessian_blocks, pruned_ix, pruned_ix)
    retained_blocks = _candidate_subblocks(hessian_blocks, retained_ix, retained_ix)
    cross_blocks = _candidate_subblocks(hessian_blocks, pruned_ix, retained_ix)
    eye = torch.eye(keep_count, device=device, dtype=dtype)
    retained_blocks = retained_blocks + float(damp) * eye
    solved = torch.linalg.solve(retained_blocks, cross_blocks.transpose(-1, -2))
    recover_kernels = cross_blocks @ solved
    score_kernels = pruned_blocks - float(alpha) * recover_kernels
    score_kernels = 0.5 * (score_kernels + score_kernels.transpose(-1, -2))
    recover_kernels = 0.5 * (recover_kernels + recover_kernels.transpose(-1, -2))
    pruned_blocks = 0.5 * (pruned_blocks + pruned_blocks.transpose(-1, -2))

    selected = torch.empty(rows, groups, dtype=torch.long, device=device)
    selected_damage_sum = 0.0
    selected_recover_sum = 0.0
    selected_score_sum = 0.0
    selected_recover_ratio_sum = 0.0
    alpha1_same = 0
    group_count = rows * groups
    eps = torch.finfo(dtype).eps
    row_chunk = max(1, int(row_chunk))

    for row_start in range(0, rows, row_chunk):
        row_end = min(row_start + row_chunk, rows)
        batch = weight_grouped[row_start:row_end].unsqueeze(0).expand(
            candidate_count,
            -1,
            -1,
            -1,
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
        damage = torch.einsum("cbgi,cgij,cbgj->cbg", gathered, pruned_blocks, gathered)
        recover = torch.einsum("cbgi,cgij,cbgj->cbg", gathered, recover_kernels, gathered)
        scores = torch.einsum("cbgi,cgij,cbgj->cbg", gathered, score_kernels, gathered)
        best = scores.argmin(0)
        selected[row_start:row_end] = best
        if return_stats:
            gather_best = best.unsqueeze(0)
            chosen_damage = torch.gather(damage, 0, gather_best).squeeze(0)
            chosen_recover = torch.gather(recover, 0, gather_best).squeeze(0)
            chosen_score = torch.gather(scores, 0, gather_best).squeeze(0)
            selected_damage_sum += float(0.5 * chosen_damage.sum().item())
            selected_recover_sum += float(0.5 * chosen_recover.sum().item())
            selected_score_sum += float(0.5 * chosen_score.sum().item())
            selected_recover_ratio_sum += float(
                (chosen_recover / chosen_damage.abs().clamp_min(eps)).sum().item()
            )
            alpha1_best = (damage - recover).argmin(0)
            alpha1_same += int((alpha1_best == best).sum().item())

    chosen = keep_masks[selected].bool().reshape(rows, columns)
    stats: dict[str, float | str] = {}
    if return_stats:
        denom = float(max(group_count, 1))
        stats = {
            "score_source": "damage_minus_alpha_recover",
            "alpha": float(alpha),
            "mean_damage": selected_damage_sum / denom,
            "mean_recover": selected_recover_sum / denom,
            "mean_score": selected_score_sum / denom,
            "mean_recover_ratio": selected_recover_ratio_sum / denom,
            "group_overlap_with_alpha1": float(alpha1_same) / denom,
        }
    return chosen, stats


def _restore_after_prune(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    mask: torch.Tensor,
    *,
    pcg_iters: int,
    row_batch_size: int,
    preconditioner_inv: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    restored, stats = _partial_obr_flow_step(
        weight,
        hessian,
        mask,
        eta=1.0,
        pcg_iters=pcg_iters,
        row_batch_size=row_batch_size,
        preconditioner_inv=preconditioner_inv,
    )
    restored = restored * mask.to(dtype=restored.dtype)
    return restored, stats


def _partial_obr_flow_step(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    mask: torch.Tensor,
    *,
    eta: float,
    pcg_iters: int,
    row_batch_size: int,
    preconditioner_inv: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    rows = weight.shape[0]
    updated = weight.clone()
    mask_bool = mask.bool()
    mask_f = mask_bool.to(dtype=weight.dtype)
    pruned_f = (~mask_bool).to(dtype=weight.dtype)
    total_delta_norm_sq = 0.0
    total_rhs_norm_sq = 0.0
    total_residual_norm_sq = 0.0
    for start in range(0, rows, int(row_batch_size)):
        end = min(start + int(row_batch_size), rows)
        retained_mask = mask_bool[start:end]
        retained_f = mask_f[start:end]
        shrink = float(eta) * weight[start:end] * pruned_f[start:end]
        rhs = shrink.matmul(hessian) * retained_f
        delta = masked_pcg_solve_buffered(
            hessian,
            rhs,
            retained_mask,
            int(pcg_iters),
            preconditioner_inv=preconditioner_inv,
        )
        delta = delta * retained_f
        updated[start:end] = weight[start:end] - shrink + delta
        residual = (delta.matmul(hessian) - rhs) * retained_f
        total_delta_norm_sq += float(delta.pow(2).sum().item())
        total_rhs_norm_sq += float(rhs.pow(2).sum().item())
        total_residual_norm_sq += float(residual.pow(2).sum().item())
    return updated, {
        "delta_norm": total_delta_norm_sq**0.5,
        "rhs_norm": total_rhs_norm_sq**0.5,
        "relative_residual": (
            (total_residual_norm_sq**0.5) / max(total_rhs_norm_sq**0.5, 1.0e-12)
        ),
    }


def _h_loss(weight: torch.Tensor, reference: torch.Tensor, hessian: torch.Tensor) -> float:
    error = (weight - reference).float()
    return float((error.matmul(hessian.float()) * error).sum().item())


def _should_log_flow_step(step: int, total_steps: int, interval: int) -> bool:
    if step == 0 or step + 1 == total_steps:
        return True
    return interval > 0 and (step + 1) % interval == 0


def _element_overlap(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.bool() == right.bool()).float().mean().item())


def _group_overlap(left: torch.Tensor, right: torch.Tensor, *, prune_m: int) -> float:
    if left.shape != right.shape:
        return 0.0
    rows, columns = left.shape
    groups = columns // int(prune_m)
    same = (
        left.bool().reshape(rows, groups, int(prune_m))
        == right.bool().reshape(rows, groups, int(prune_m))
    ).all(dim=-1)
    return float(same.float().mean().item())


def _group_churn(left: torch.Tensor, right: torch.Tensor, *, prune_m: int) -> float:
    return 1.0 - _group_overlap(left, right, prune_m=prune_m)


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
