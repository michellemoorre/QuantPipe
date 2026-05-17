# coding=utf-8
"""Standalone exact-safe non-PCG OBR backend.

This module keeps the current exact ``post_prune_comp`` math local to
``obr_standalone``. It still reuses SpinQuant's OBR utility functions and
quantizer object shape at this stage.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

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


BACKEND_NAME = "exact_quantopt"


def run_backend(wrapper, backend_config, **kwargs):
    with install_no_sync_quantizer_methods(wrapper.quantizer):
        return optimal_brain_restoration_exact_quantopt(wrapper, **kwargs)


def _expected_row_counts(columns, sparsity_ratio, prune_n, prune_m):
    prune_n = int(prune_n)
    prune_m = int(prune_m)
    if prune_n != 0:
        if prune_m <= 0 or columns % prune_m != 0:
            return None
        pruned = (columns // prune_m) * prune_n
    else:
        pruned = int(columns * sparsity_ratio)
    retained = columns - pruned
    if retained < 0 or pruned < 0:
        return None
    return retained, pruned


def _precompute_row_indices(W_mask, sparsity_ratio, prune_n, prune_m):
    rows, columns = W_mask.shape
    expected = _expected_row_counts(columns, sparsity_ratio, prune_n, prune_m)
    if expected is None:
        return None

    retained_count, pruned_count = expected
    mask = W_mask.bool()
    cols = torch.arange(columns, device=W_mask.device).expand(rows, columns)

    try:
        retained = cols[mask].reshape(rows, retained_count)
        pruned = cols[~mask].reshape(rows, pruned_count)
    except RuntimeError:
        return None
    return retained, pruned


def _row_indices(W_mask, precomputed, row):
    if precomputed is not None:
        retained, pruned = precomputed
        return retained[row], pruned[row]
    mask_row = W_mask[row]
    return (
        torch.nonzero(mask_row, as_tuple=False).squeeze(1),
        torch.nonzero(~mask_row.bool(), as_tuple=False).squeeze(1),
    )


def _prepare_external_mask(external_mask, W, *, prune_n, prune_m, module_name):
    if external_mask is None:
        return None
    mask = external_mask.detach().to(device=W.device)
    if tuple(mask.shape) != tuple(W.shape):
        raise ValueError(
            f"{module_name}: external_mask shape {tuple(mask.shape)} does not match "
            f"weight shape {tuple(W.shape)}"
        )
    mask = mask.bool()
    prune_n = int(prune_n)
    prune_m = int(prune_m)
    if prune_n > 0:
        if prune_m <= 0 or mask.shape[1] % prune_m != 0:
            raise ValueError(
                f"{module_name}: external structured mask requires columns divisible by prune_m={prune_m}"
            )
        retained_per_group = prune_m - prune_n
        counts = mask.reshape(mask.shape[0], mask.shape[1] // prune_m, prune_m).sum(dim=-1)
        if not torch.all(counts == retained_per_group):
            min_count = int(counts.min().item())
            max_count = int(counts.max().item())
            raise ValueError(
                f"{module_name}: external_mask is not legal {retained_per_group}:{prune_m}; "
                f"group active count range is [{min_count}, {max_count}]"
            )
    return mask


def _cholesky_ex_no_check(input_tensor):
    factor, _info = torch.linalg.cholesky_ex(input_tensor, check_errors=False)
    return factor


@contextmanager
def _nvtx_range(name, enabled):
    if enabled and torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield


def _profile_label(prefix, layer_idx, module_name, phase, row=None, include_rows=False, **kwargs):
    parts = [
        f"{prefix} layer={layer_idx}",
        f"module={module_name}",
        f"phase={phase}",
    ]
    if row is not None and include_rows:
        parts.append(f"row={row}")
    parts.extend(f"{key}={value}" for key, value in kwargs.items())
    return " ".join(parts)


def _index_square(matrix, idx):
    return matrix[idx[:, None], idx[None, :]]


def _index_rect(matrix, row_idx, col_idx):
    return matrix[row_idx[:, None], col_idx[None, :]]


def _legacy_index_square(matrix, idx):
    return matrix[idx][:, idx]


def _legacy_index_rect(matrix, row_idx, col_idx):
    return matrix[row_idx][:, col_idx]


def _index_helpers(index_mode):
    if index_mode == "single_pass":
        return _index_square, _index_rect
    if index_mode == "legacy":
        return _legacy_index_square, _legacy_index_rect
    raise ValueError(f"Unsupported exact_quantopt index mode: {index_mode}")


def _gather_rowwise_param(param, row_idx, col_idx, values):
    param = param.to(values.device)
    rows_param = param[row_idx]
    if rows_param.ndim == 1:
        rows_param = rows_param.unsqueeze(1)
    rows_param = rows_param.reshape(rows_param.shape[0], -1)
    if rows_param.shape[1] == 1:
        return rows_param.expand_as(values)
    return torch.gather(rows_param, 1, col_idx)


def _batched_quantize_row_subsets(quantizer, values, row_idx, col_idx):
    x_dtype = values.dtype
    if quantizer.bits >= 16:
        return values

    scale = _gather_rowwise_param(quantizer.scale, row_idx, col_idx, values)
    zero = _gather_rowwise_param(quantizer.zero, row_idx, col_idx, values)
    maxq = quantizer.maxq.to(values.device) if torch.is_tensor(quantizer.maxq) else quantizer.maxq

    if quantizer.sym:
        q = torch.clamp(torch.round(values / scale), -(maxq + 1), maxq)
        return (scale * q).to(x_dtype)

    q = torch.clamp(torch.round(values / scale) + zero, 0, maxq)
    return (scale * (q - zero)).to(x_dtype)


def _unsupported_exact_mode(*, quant_fit_mode, split_mode):
    raise NotImplementedError(
        "obr_standalone exact_quantopt currently owns only the exact "
        f"post_prune_comp + retained path, got quant_fit_mode={quant_fit_mode!r} "
        f"and split_mode={split_mode!r}"
    )


@torch.no_grad()
def optimal_brain_restoration_exact_quantopt(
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
    prune_score_mode="wanda",
    ria_alpha=0.5,
    debug_sync=False,
    index_mode="legacy",
    nvtx=False,
    nvtx_detail=False,
    nvtx_detail_rows=False,
    nvtx_layer_idx="unknown",
    external_mask=None,
):
    if quant_fit_mode != "post_prune_comp" or split_mode != "retained":
        return _unsupported_exact_mode(quant_fit_mode=quant_fit_mode, split_mode=split_mode)

    index_square, index_rect = _index_helpers(index_mode)
    detail_nvtx = bool(nvtx and nvtx_detail)
    module_name = getattr(wrapper, "name", "unknown")
    W = wrapper.layer.weight.data.clone()
    W = W.float()
    XTX = wrapper.H
    qep_cross = wrapper.qep_cross
    qep_scale = float(qep_alpha)
    use_qep = qep_scale != 0.0 and qep_cross is not None
    dead = torch.diag(XTX) == 0
    XTX[dead, dead] = 1
    if use_qep:
        qep_cross[dead, :] = 0
        qep_cross[:, dead] = 0
    W[:, dead] = 0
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
            rows=W.shape[0],
            columns=W.shape[1],
            prune_n=prune_n,
            prune_m=prune_m,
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
        W_bar = W * W_mask
        row_indices = _precompute_row_indices(W_mask, sparsity_ratio, prune_n, prune_m)
    if row_indices is None:
        raise NotImplementedError(
            "exact_quantopt could not precompute fixed retained/pruned row indices "
            "for this sparsity pattern"
        )
    if debug_sync:
        torch.cuda.synchronize()

    retained_all, _pruned_all = row_indices
    Delta_prune = torch.zeros_like(W)
    with _nvtx_range(
        _profile_label(
            "prune_comp_s",
            nvtx_layer_idx,
            module_name,
            "post_prune_primary",
            rows=wrapper.rows,
        ),
        detail_nvtx,
    ):
        for c in range(wrapper.rows):
            I, Z = _row_indices(W_mask, row_indices, c)
            if I.numel() == 0 or Z.numel() == 0:
                continue

            row = c if nvtx_detail_rows else None
            with _nvtx_range(
                _profile_label(
                    "gather_HII_HIZ",
                    nvtx_layer_idx,
                    module_name,
                    "post_prune_primary",
                    row=row,
                    include_rows=nvtx_detail_rows,
                    nR=I.numel(),
                    nZ=Z.numel(),
                ),
                detail_nvtx,
            ):
                H_II = index_square(XTX, I)
                H_IZ = index_rect(XTX, I, Z)
                W_z = W[c, Z]
            with _nvtx_range(
                _profile_label(
                    "rhs",
                    nvtx_layer_idx,
                    module_name,
                    "post_prune_primary",
                    row=row,
                    include_rows=nvtx_detail_rows,
                    nR=I.numel(),
                    nZ=Z.numel(),
                ),
                detail_nvtx,
            ):
                compression_rhs = H_IZ.matmul(W_z)
                b = compression_rhs
                if qep_term is not None:
                    b = b - qep_scale * qep_term[c, I]

            with _nvtx_range(
                _profile_label(
                    "potrf",
                    nvtx_layer_idx,
                    module_name,
                    "post_prune_primary",
                    row=row,
                    include_rows=nvtx_detail_rows,
                    nR=I.numel(),
                    dtype=H_II.dtype,
                ),
                detail_nvtx,
            ):
                L = _cholesky_ex_no_check(H_II)
            with _nvtx_range(
                _profile_label(
                    "potrs",
                    nvtx_layer_idx,
                    module_name,
                    "post_prune_primary",
                    row=row,
                    include_rows=nvtx_detail_rows,
                    nR=I.numel(),
                    nrhs=1,
                    dtype=b.dtype,
                ),
                detail_nvtx,
            ):
                delta_w = torch.cholesky_solve(b.unsqueeze(-1), L).squeeze(-1)
            Delta_prune[c, I] = delta_w

    with _nvtx_range(
        _profile_label(
            "quant_fit_s",
            nvtx_layer_idx,
            module_name,
            "find_params",
            shape=f"{W.shape[0]}x{W.shape[1]}",
        ),
        detail_nvtx,
    ):
        W_prune = W_bar + Delta_prune
        wrapper.quantizer.find_params(W_prune)

    _, idx_1, idx_2 = resolve_obr_row_split(
        retained_all[0],
        W.shape[1],
        obr_alpha,
        split_mode,
    )
    Delta_quant = torch.zeros_like(W)
    with _nvtx_range(
        _profile_label(
            "quant_comp_s",
            nvtx_layer_idx,
            module_name,
            "post_prune_quant",
            rows=wrapper.rows,
        ),
        detail_nvtx,
    ):
        if idx_1.numel() > 0 and idx_2.numel() > 0:
            rows = torch.arange(wrapper.rows, device=W.device)
            with _nvtx_range(
                _profile_label(
                    "quant_row_subset_batch",
                    nvtx_layer_idx,
                    module_name,
                    "post_prune_quant",
                    rows=wrapper.rows,
                    nR=retained_all.shape[1],
                ),
                detail_nvtx,
            ):
                w_retained = W_prune[rows[:, None], retained_all]
                quantized_retained = _batched_quantize_row_subsets(
                    wrapper.quantizer,
                    w_retained,
                    rows,
                    retained_all,
                )
                retained_error = w_retained - quantized_retained

            for c in range(wrapper.rows):
                I, Z = _row_indices(W_mask, row_indices, c)
                if I.numel() == 0 or Z.numel() == 0:
                    continue

                row = c if nvtx_detail_rows else None
                with _nvtx_range(
                    _profile_label(
                        "gather_HII",
                        nvtx_layer_idx,
                        module_name,
                        "post_prune_quant",
                        row=row,
                        include_rows=nvtx_detail_rows,
                        nR=I.numel(),
                    ),
                    detail_nvtx,
                ):
                    H_II = index_square(XTX, I)
                e_e2 = retained_error[c, idx_1]
                with _nvtx_range(
                    _profile_label(
                        "gather_HII_split_rhs",
                        nvtx_layer_idx,
                        module_name,
                        "post_prune_quant_split",
                        row=row,
                        include_rows=nvtx_detail_rows,
                        nE=idx_1.numel(),
                        nR=idx_2.numel(),
                    ),
                    detail_nvtx,
                ):
                    HII_1 = index_rect(H_II, idx_2, idx_1)
                    HII_2 = index_square(H_II, idx_2)
                    b2 = HII_1.matmul(e_e2)
                with _nvtx_range(
                    _profile_label(
                        "potrf",
                        nvtx_layer_idx,
                        module_name,
                        "post_prune_quant_split",
                        row=row,
                        include_rows=nvtx_detail_rows,
                        nR=idx_2.numel(),
                        dtype=HII_2.dtype,
                    ),
                    detail_nvtx,
                ):
                    L2 = _cholesky_ex_no_check(HII_2)
                with _nvtx_range(
                    _profile_label(
                        "potrs",
                        nvtx_layer_idx,
                        module_name,
                        "post_prune_quant_split",
                        row=row,
                        include_rows=nvtx_detail_rows,
                        nR=idx_2.numel(),
                        nrhs=1,
                        dtype=b2.dtype,
                    ),
                    detail_nvtx,
                ):
                    delta_w1 = torch.cholesky_solve(b2.unsqueeze(-1), L2).squeeze(-1)
                Delta_quant[c, I[idx_2]] = delta_w1

    W = W_prune + Delta_quant
    if debug_sync:
        torch.cuda.synchronize()

    if obr_rtn:
        with _nvtx_range(
            _profile_label(
                "final_quant_s",
                nvtx_layer_idx,
                module_name,
                "rtn",
                shape=f"{W.shape[0]}x{W.shape[1]}",
            ),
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

    q = q[:, inv_perm]
    wrapper._obr_structural_mask = W_mask.bool()[:, inv_perm].detach().clone()
    wrapper.layer.weight.data = q.reshape(wrapper.layer.weight.shape).to(
        wrapper.layer.weight.data.dtype
    )
    if torch.any(torch.isnan(wrapper.layer.weight.data)):
        logging.warning("NaN in weights")
        raise ValueError("NaN in weights")
