# coding=utf-8
"""Standalone buffered masked-HVP PCG quantopt backend."""

from __future__ import annotations

import logging

import torch

from ..obr_math import (
    hessian_nm_pruning,
    invert_permutation,
    qep_linear_term,
    resolve_obr_permutation,
    resolve_obr_row_split,
    resolve_qep_prune_weight,
    wanda_pruning,
)
from ._exact_gptq import (
    apply_obr_gptq_quantization_no_sync,
    obr_rtn_quantization_no_sync,
)
from ._exact_quantizer_no_sync import install_no_sync_quantizer_methods
from ._pcg_hvp_helpers import (
    indices_to_mask,
    masked_pcg_solve_buffered,
    resolve_preconditioner_inv,
)
from .exact_quantopt import (
    _batched_quantize_row_subsets,
    _nvtx_range,
    _precompute_row_indices,
    _prepare_external_mask,
    _profile_label,
    optimal_brain_restoration_exact_quantopt,
)


BACKEND_NAME = "pcg_hvp_quantopt"


def _precompute_structured_row_indices(W_mask, sparsity_ratio, prune_n, prune_m):
    rows, columns = W_mask.shape
    prune_n = int(prune_n)
    prune_m = int(prune_m)
    if prune_n == 0:
        return _precompute_row_indices(W_mask, sparsity_ratio, prune_n, prune_m)
    if prune_m <= 0 or columns % prune_m != 0:
        return None

    groups = columns // prune_m
    retained_per_group = prune_m - prune_n
    if retained_per_group < 0:
        return None

    mask = W_mask.bool().reshape(rows, groups, prune_m)
    cols = torch.arange(columns, device=W_mask.device).reshape(1, groups, prune_m)
    cols = cols.expand(rows, groups, prune_m)

    retained = cols.masked_fill(~mask, columns).sort(dim=2).values
    retained = retained[:, :, :retained_per_group].reshape(rows, groups * retained_per_group)
    pruned = cols.masked_fill(mask, columns).sort(dim=2).values
    pruned = pruned[:, :, :prune_n].reshape(rows, groups * prune_n)
    return retained, pruned


def _apply_dead_columns_no_compact(W, XTX, qep_cross, use_qep):
    dead = XTX.diagonal() == 0
    XTX.diagonal().masked_fill_(dead, 1)
    alive = (~dead).to(dtype=W.dtype)
    W.mul_(alive.unsqueeze(0))
    if use_qep:
        qep_cross.mul_(alive.unsqueeze(0))
        qep_cross.mul_(alive.unsqueeze(1))


def _fallback_exact_quantopt(
    wrapper,
    percdamp,
    sparsity_ratio,
    prune_n,
    prune_m,
    obr_rtn,
    obr_alpha,
    obr_alpha_final,
    blocksize,
    split_mode,
    gptq_quant_mode,
    permutation_mode,
    permutation_reverse,
    quant_fit_mode,
    qep_alpha,
    pruning_only,
    prune_score_mode,
    ria_alpha,
    debug_sync,
    external_mask=None,
):
    if pruning_only:
        raise ValueError("pcg_hvp pruning_only requires quant_fit_mode=post_prune_comp and split_mode=retained.")
    return optimal_brain_restoration_exact_quantopt(
        wrapper,
        percdamp=percdamp,
        sparsity_ratio=sparsity_ratio,
        prune_n=prune_n,
        prune_m=prune_m,
        obr_rtn=obr_rtn,
        obr_alpha=obr_alpha,
        obr_alpha_final=obr_alpha_final,
        blocksize=blocksize,
        split_mode=split_mode,
        gptq_quant_mode=gptq_quant_mode,
        permutation_mode=permutation_mode,
        permutation_reverse=permutation_reverse,
        quant_fit_mode=quant_fit_mode,
        qep_alpha=qep_alpha,
        prune_score_mode=prune_score_mode,
        ria_alpha=ria_alpha,
        debug_sync=debug_sync,
        external_mask=external_mask,
    )


@torch.no_grad()
def _optimal_brain_restoration_pcg_hvp_buffered_quantopt(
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
    qep_alpha=0.5,
    pruning_only=False,
    prune_score_mode="wanda",
    ria_alpha=0.5,
    debug_sync=False,
    row_batch_size=1,
    identity_quantizer_smoke=False,
    pcg_iters=64,
    pcg_preconditioner="identity",
    nvtx=False,
    nvtx_detail=False,
    nvtx_detail_rows=False,
    nvtx_layer_idx="unknown",
    _pcg_solve_fn=None,
    _pcg_rhs_transform_fn=None,
    _pcg_rhs_transpose=False,
    _pcg_hard_mask_delta=False,
    _pcg_global_full_rows=False,
    external_mask=None,
):
    del nvtx_detail_rows
    if quant_fit_mode != "post_prune_comp" or split_mode != "retained":
        return _fallback_exact_quantopt(
            wrapper,
            percdamp,
            sparsity_ratio,
            prune_n,
            prune_m,
            obr_rtn,
            obr_alpha,
            obr_alpha_final,
            blocksize,
            split_mode,
            gptq_quant_mode,
            permutation_mode,
            permutation_reverse,
            quant_fit_mode,
            qep_alpha,
            pruning_only,
            prune_score_mode,
            ria_alpha,
            debug_sync,
            external_mask=external_mask,
        )
    if int(row_batch_size) < 1:
        raise ValueError(f"row_batch_size must be >= 1, got {row_batch_size}")
    row_batch_size = int(row_batch_size)
    detail_nvtx = bool(nvtx and nvtx_detail)
    module_name = getattr(wrapper, "name", "unknown")
    pcg_solve_fn = _pcg_solve_fn or masked_pcg_solve_buffered

    W = wrapper.layer.weight.data.clone()
    W = W.float()
    XTX = wrapper.H
    qep_cross = wrapper.qep_cross
    qep_scale = float(qep_alpha)
    use_qep = qep_scale != 0.0 and qep_cross is not None
    if _pcg_global_full_rows and use_qep:
        raise ValueError("Full K-FAC global PCG intentionally rejects qep_alpha != 0")
    _apply_dead_columns_no_compact(W, XTX, qep_cross, use_qep)
    del wrapper.H
    wrapper.qep_cross = None
    damp = percdamp * torch.mean(torch.diag(XTX))
    XTX += damp * torch.eye(XTX.size(0), device=XTX.device)
    if obr_alpha_final is None:
        obr_alpha_final = obr_alpha
    external_W_mask = _prepare_external_mask(
        external_mask,
        W,
        prune_n=prune_n,
        prune_m=prune_m,
        module_name=module_name,
    )

    with _nvtx_range(
        _profile_label(
            "permutation",
            nvtx_layer_idx,
            module_name,
            "setup",
            mode=permutation_mode,
            columns=W.shape[1],
        ),
        detail_nvtx,
    ):
        perm = resolve_obr_permutation(
            W,
            XTX,
            wrapper.quantizer,
            permutation_mode,
            reverse=permutation_reverse,
        )
    inv_perm = invert_permutation(perm)
    W = W[:, perm]
    XTX = XTX[perm][:, perm]
    rhs_hessian = XTX.t() if _pcg_rhs_transpose else XTX
    preconditioner_inv = resolve_preconditioner_inv(XTX, pcg_preconditioner)
    scaler_row = wrapper.scaler_row[perm]
    if use_qep:
        with _nvtx_range(
            _profile_label("qep_s", nvtx_layer_idx, module_name, "qep_weight", columns=W.shape[1]),
            detail_nvtx,
        ):
            qep_cross = qep_cross[perm][:, perm]
            qep_term = qep_linear_term(W, qep_cross)
            mask_weight, _ = resolve_qep_prune_weight(
                W,
                XTX,
                qep_term,
                qep_scale,
            )
    else:
        qep_term = None
        mask_weight = W
    with _nvtx_range(
        _profile_label(
            "mask_s",
            nvtx_layer_idx,
            module_name,
            f"{prune_score_mode}_pruning",
            shape=f"{W.shape[0]}x{W.shape[1]}",
        ),
        detail_nvtx,
    ):
        if external_W_mask is not None:
            W_mask = external_W_mask[:, perm].to(dtype=W.dtype)
        elif prune_score_mode in {"no_comp", "schur", "maxdet", "schur_pair", "schur_pair_adjacent"}:
            W_mask = hessian_nm_pruning(
                weight=mask_weight,
                hessian=XTX,
                prune_n=prune_n,
                prune_m=prune_m,
                score_mode=prune_score_mode,
            )
        else:
            W_mask = wanda_pruning(
                weight=mask_weight,
                scaler_row=scaler_row,
                sparsity_ratio=sparsity_ratio,
                prune_n=prune_n,
                prune_m=prune_m,
                score_mode=prune_score_mode,
                ria_alpha=ria_alpha,
            )
    W_mask_bool = W_mask.bool()
    W_bar = W * W_mask
    row_indices = _precompute_structured_row_indices(W_mask, sparsity_ratio, prune_n, prune_m)
    if row_indices is None:
        raise ValueError("pcg_hvp_quantopt requires fixed retained/pruned row counts")
    retained_all, pruned_all = row_indices

    if retained_all.shape[1] == 0 or pruned_all.shape[1] == 0:
        W_prune = W_bar
    elif _pcg_global_full_rows:
        retained_mask = W_mask_bool
        retained_mask_f = retained_mask.to(dtype=W.dtype)
        pruned_weights = W * (~W_mask_bool).to(dtype=W.dtype)
        b_full = pruned_weights.matmul(rhs_hessian)
        if _pcg_rhs_transform_fn is not None:
            b_full = _pcg_rhs_transform_fn(
                b_full,
                batch_start=0,
                batch_rows=wrapper.rows,
                phase="prune_comp_s",
            )
        b_full = b_full * retained_mask_f
        Delta_prune = pcg_solve_fn(
            XTX,
            b_full,
            retained_mask,
            pcg_iters,
            preconditioner_inv=preconditioner_inv,
            nvtx=nvtx,
            nvtx_detail=nvtx_detail,
            nvtx_layer_idx=nvtx_layer_idx,
            module_name=module_name,
            phase="prune_comp_s",
            batch_start=0,
            batch_rows=wrapper.rows,
        )
        if _pcg_hard_mask_delta:
            Delta_prune.mul_(retained_mask_f)
        W_prune = W_bar + Delta_prune
    else:
        Delta_prune = torch.zeros_like(W)
        with _nvtx_range(
            _profile_label("prune_comp_s", nvtx_layer_idx, module_name, "masked_hvp_primary", rows=wrapper.rows),
            detail_nvtx,
        ):
            for start in range(0, wrapper.rows, row_batch_size):
                end = min(start + row_batch_size, wrapper.rows)
                rows = torch.arange(start, end, device=W.device)
                with _nvtx_range(
                    _profile_label(
                        "prune_comp_s",
                        nvtx_layer_idx,
                        module_name,
                        "mask_rhs_gemm",
                        batch_start=start,
                        batch_rows=end - start,
                    ),
                    detail_nvtx,
                ):
                    retained_mask = W_mask_bool[start:end]
                    pruned_weights = W[rows] * (~W_mask_bool[rows]).to(dtype=W.dtype)
                    retained_mask_f = retained_mask.to(dtype=W.dtype)
                    b_full = pruned_weights.matmul(rhs_hessian)
                    if qep_term is not None:
                        b_full = b_full - qep_scale * qep_term[rows]
                    if _pcg_rhs_transform_fn is not None:
                        b_full = _pcg_rhs_transform_fn(
                            b_full,
                            batch_start=start,
                            batch_rows=end - start,
                            phase="prune_comp_s",
                        )
                    b_full = b_full * retained_mask_f
                delta_prune = pcg_solve_fn(
                    XTX,
                    b_full,
                    retained_mask,
                    pcg_iters,
                    preconditioner_inv=preconditioner_inv,
                    nvtx=nvtx,
                    nvtx_detail=nvtx_detail,
                    nvtx_layer_idx=nvtx_layer_idx,
                    module_name=module_name,
                    phase="prune_comp_s",
                    batch_start=start,
                    batch_rows=end - start,
                )
                if _pcg_hard_mask_delta:
                    delta_prune.mul_(retained_mask_f)
                Delta_prune[rows] = delta_prune

        W_prune = W_bar + Delta_prune
    if pruning_only:
        q = (W_prune * W_mask_bool.to(dtype=W.dtype))[:, inv_perm]
        final_mask = W_mask_bool[:, inv_perm]
        wrapper._obr_structural_mask = final_mask.detach().clone()
        wrapper.experimental_sparse_quantopt_stats = {
            "pruning_only": True,
            "qep_enabled": bool(use_qep),
            "qep_alpha": float(qep_scale if use_qep else 0.0),
            "prune_score_mode": str(prune_score_mode),
            "pcg_iters": int(pcg_iters),
            "pcg_preconditioner": str(pcg_preconditioner),
        }
        wrapper.layer.weight.data = q.reshape(wrapper.layer.weight.shape).to(
            wrapper.layer.weight.data.dtype
        )
        wrapper._obr_quantopt_v2_nan_flag = torch.isnan(wrapper.layer.weight.data).any()
        if bool(wrapper._obr_quantopt_v2_nan_flag.item()):
            logging.warning("NaN in weights")
            raise ValueError("NaN in weights")
        return
    with _nvtx_range(
        _profile_label("quant_fit_s", nvtx_layer_idx, module_name, "find_params", shape=f"{W_prune.shape[0]}x{W_prune.shape[1]}"),
        detail_nvtx,
    ):
        wrapper.quantizer.find_params(W_prune)

    _, idx_1, idx_2 = resolve_obr_row_split(
        retained_all[0],
        W.shape[1],
        obr_alpha,
        split_mode,
    )
    Delta_quant = torch.zeros_like(W)
    if idx_1.numel() > 0 and idx_2.numel() > 0:
        all_rows = torch.arange(wrapper.rows, device=W.device)
        with _nvtx_range(
            _profile_label("quant_comp_s", nvtx_layer_idx, module_name, "retained_quant_error", rows=wrapper.rows),
            detail_nvtx,
        ):
            w_retained = W_prune[all_rows[:, None], retained_all]
            if identity_quantizer_smoke:
                retained_error = torch.zeros_like(w_retained)
            else:
                quantized_retained = _batched_quantize_row_subsets(
                    wrapper.quantizer,
                    w_retained,
                    all_rows,
                    retained_all,
                )
                retained_error = w_retained - quantized_retained

        with _nvtx_range(
            _profile_label("quant_comp_s", nvtx_layer_idx, module_name, "masked_hvp_quant", rows=wrapper.rows),
            detail_nvtx,
        ):
            if _pcg_global_full_rows:
                I = retained_all
                I1 = I[:, idx_1]
                I2 = I[:, idx_2]
                solve_mask = indices_to_mask(I2, W.shape[1])
                solve_mask_f = solve_mask.to(dtype=W.dtype)
                e1_full = torch.zeros_like(W)
                e1_full.scatter_(1, I1, retained_error[:, idx_1])
                b2_full = e1_full.matmul(rhs_hessian)
                if _pcg_rhs_transform_fn is not None:
                    b2_full = _pcg_rhs_transform_fn(
                        b2_full,
                        batch_start=0,
                        batch_rows=wrapper.rows,
                        phase="quant_comp_s",
                    )
                b2_full = b2_full * solve_mask_f
                Delta_quant = pcg_solve_fn(
                    XTX,
                    b2_full,
                    solve_mask,
                    pcg_iters,
                    preconditioner_inv=preconditioner_inv,
                    nvtx=nvtx,
                    nvtx_detail=nvtx_detail,
                    nvtx_layer_idx=nvtx_layer_idx,
                    module_name=module_name,
                    phase="quant_comp_s",
                    batch_start=0,
                    batch_rows=wrapper.rows,
                )
                if _pcg_hard_mask_delta:
                    Delta_quant.mul_(solve_mask_f)
            else:
                for start in range(0, wrapper.rows, row_batch_size):
                    end = min(start + row_batch_size, wrapper.rows)
                    rows = torch.arange(start, end, device=W.device)
                    with _nvtx_range(
                        _profile_label(
                            "quant_comp_s",
                            nvtx_layer_idx,
                            module_name,
                            "scatter_rhs_gemm",
                            batch_start=start,
                            batch_rows=end - start,
                        ),
                        detail_nvtx,
                    ):
                        I = retained_all[start:end]
                        I1 = I[:, idx_1]
                        I2 = I[:, idx_2]
                        solve_mask = indices_to_mask(I2, W.shape[1])
                        solve_mask_f = solve_mask.to(dtype=W.dtype)
                        e1_full = torch.zeros((end - start, W.shape[1]), device=W.device, dtype=W.dtype)
                        e1_full.scatter_(1, I1, retained_error[start:end, idx_1])
                        b2_full = e1_full.matmul(rhs_hessian)
                        if _pcg_rhs_transform_fn is not None:
                            b2_full = _pcg_rhs_transform_fn(
                                b2_full,
                                batch_start=start,
                                batch_rows=end - start,
                                phase="quant_comp_s",
                            )
                        b2_full = b2_full * solve_mask_f
                    delta_quant = pcg_solve_fn(
                        XTX,
                        b2_full,
                        solve_mask,
                        pcg_iters,
                        preconditioner_inv=preconditioner_inv,
                        nvtx=nvtx,
                        nvtx_detail=nvtx_detail,
                        nvtx_layer_idx=nvtx_layer_idx,
                        module_name=module_name,
                        phase="quant_comp_s",
                        batch_start=start,
                        batch_rows=end - start,
                    )
                    if _pcg_hard_mask_delta:
                        delta_quant.mul_(solve_mask_f)
                    Delta_quant[rows] = delta_quant

    W = W_prune + Delta_quant
    if debug_sync:
        torch.cuda.synchronize()

    if obr_rtn:
        with _nvtx_range(
            _profile_label("final_quant_s", nvtx_layer_idx, module_name, "rtn", shape=f"{W.shape[0]}x{W.shape[1]}"),
            detail_nvtx,
        ):
            q = obr_rtn_quantization_no_sync(W, wrapper.quantizer)
    else:
        with _nvtx_range(
            _profile_label(
                "final_quant_s",
                nvtx_layer_idx,
                module_name,
                "gptq_apply",
                shape=f"{W.shape[0]}x{W.shape[1]}",
                blocksize=blocksize,
                mode=gptq_quant_mode,
            ),
            detail_nvtx,
        ):
            q = apply_obr_gptq_quantization_no_sync(
                W,
                wrapper.quantizer,
                XTX,
                blocksize,
                W_mask,
                obr_alpha_final,
                gptq_quant_mode,
            )

    q_scale = getattr(wrapper.quantizer, "scale", None)
    if isinstance(q_scale, torch.Tensor) and q_scale.shape == q.shape:
        final_scale = q_scale.to(device=q.device, dtype=q.dtype)[:, inv_perm]
    else:
        final_scale = None
    q = q[:, inv_perm]
    final_mask = W_mask_bool[:, inv_perm]
    wrapper._obr_structural_mask = final_mask.detach().clone()
    if final_scale is not None and bool(getattr(wrapper.quantizer, "sym", False)):
        safe_scale = final_scale.clamp_min(torch.finfo(final_scale.dtype).eps)
        wrapper._obr_quant_scale = final_scale.detach().clone()
        wrapper._obr_quant_code = torch.round(q / safe_scale).detach().clone()
    wrapper.layer.weight.data = q.reshape(wrapper.layer.weight.shape).to(
        wrapper.layer.weight.data.dtype
    )
    wrapper._obr_quantopt_v2_nan_flag = torch.isnan(wrapper.layer.weight.data).any()
    if bool(wrapper._obr_quantopt_v2_nan_flag.item()):
        logging.warning("NaN in weights")
        raise ValueError("NaN in weights")


def optimal_brain_restoration_pcg_hvp_buffered_quantopt(wrapper, *args, **kwargs):
    with install_no_sync_quantizer_methods(wrapper.quantizer):
        return _optimal_brain_restoration_pcg_hvp_buffered_quantopt(
            wrapper,
            *args,
            **kwargs,
        )


def optimal_brain_restoration_pcg_hvp_buffered_quantopt_strict_rhs(
    wrapper,
    *args,
    **kwargs,
):
    kwargs = dict(kwargs)
    kwargs["_pcg_rhs_transpose"] = True
    kwargs["_pcg_hard_mask_delta"] = True
    with install_no_sync_quantizer_methods(wrapper.quantizer):
        return _optimal_brain_restoration_pcg_hvp_buffered_quantopt(
            wrapper,
            *args,
            **kwargs,
        )
