# coding=utf-8
"""Standalone masked-HVP PCG helper kernels."""

from __future__ import annotations

import torch


def indices_to_mask(indices, columns):
    mask = torch.zeros((indices.shape[0], columns), device=indices.device, dtype=torch.bool)
    mask.scatter_(1, indices, True)
    return mask


def resolve_preconditioner_inv(hessian, mode):
    if mode == "identity":
        return None
    if mode == "jacobi":
        eps = torch.finfo(hessian.dtype).eps
        return hessian.diagonal().clamp_min(eps).reciprocal()
    raise ValueError(f"Unsupported PCG preconditioner: {mode}")


def apply_preconditioner_out(residual, mask_f, preconditioner_inv, out):
    if preconditioner_inv is None:
        out.copy_(residual)
    else:
        if preconditioner_inv.ndim == 1:
            preconditioner_inv = preconditioner_inv.unsqueeze(0)
        elif preconditioner_inv.ndim != 2:
            raise ValueError(
                "preconditioner_inv must be a vector or row-batched matrix, "
                f"got shape {tuple(preconditioner_inv.shape)}"
            )
        torch.mul(residual, preconditioner_inv, out=out)
    out.mul_(mask_f)
    return out


def rowwise_dot_out(left, right, work, out):
    torch.mul(left, right, out=work)
    torch.sum(work, dim=1, out=out)
    return out


def safe_divide_out(
    numerator,
    denominator,
    eps,
    out,
    denom_work,
    valid_work,
    denom_valid_work,
    *,
    require_nonzero_numerator,
    invalid_work=None,
):
    torch.abs(denominator, out=denom_work)
    torch.gt(denom_work, eps, out=denom_valid_work)
    if require_nonzero_numerator:
        torch.abs(numerator, out=denom_work)
        torch.gt(denom_work, eps, out=valid_work)
        valid_work.logical_and_(denom_valid_work)
    else:
        valid_work.copy_(denom_valid_work)

    denom_work.copy_(denominator)
    if invalid_work is None:
        denom_invalid = ~denom_valid_work
    else:
        torch.logical_not(denom_valid_work, out=invalid_work)
        denom_invalid = invalid_work
    denom_work.masked_fill_(denom_invalid, 1)
    torch.div(numerator, denom_work, out=out)
    if invalid_work is None:
        invalid = ~valid_work
    else:
        torch.logical_not(valid_work, out=invalid_work)
        invalid = invalid_work
    out.masked_fill_(invalid, 0)
    return out


def masked_pcg_solve_buffered(
    hessian,
    rhs_full,
    mask,
    max_iter,
    preconditioner_inv=None,
    nvtx=False,
    nvtx_detail=False,
    nvtx_layer_idx="unknown",
    module_name="unknown",
    phase="pcg",
    batch_start=0,
    batch_rows=None,
):
    del nvtx, nvtx_detail, nvtx_layer_idx, module_name, phase, batch_start, batch_rows
    if int(max_iter) < 1:
        raise ValueError(f"pcg_iters must be >= 1, got {max_iter}")

    max_iter = int(max_iter)
    batch = rhs_full.shape[0]
    dtype = rhs_full.dtype
    device = rhs_full.device
    eps = torch.finfo(dtype).eps

    mask_f = mask.to(dtype=dtype)
    preconditioner_inv_f = (
        None if preconditioner_inv is None else preconditioner_inv.to(dtype=dtype)
    )

    x = torch.zeros_like(rhs_full)
    r = torch.empty_like(rhs_full)
    z = torch.empty_like(rhs_full)
    p = torch.empty_like(rhs_full)
    Ap = torch.empty_like(rhs_full)
    work = torch.empty_like(rhs_full)

    rz_old = torch.empty((batch,), device=device, dtype=dtype)
    rz_new = torch.empty_like(rz_old)
    pAp = torch.empty_like(rz_old)
    alpha = torch.empty_like(rz_old)
    beta = torch.empty_like(rz_old)
    scalar_work = torch.empty_like(rz_old)
    valid = torch.empty((batch,), device=device, dtype=torch.bool)
    denominator_valid = torch.empty_like(valid)

    r.copy_(rhs_full)
    r.mul_(mask_f)
    apply_preconditioner_out(r, mask_f, preconditioner_inv_f, z)
    p.copy_(z)
    rowwise_dot_out(r, z, work, rz_old)

    for _iter_idx in range(max_iter):
        torch.mul(p, mask_f, out=work)
        torch.mm(work, hessian, out=Ap)
        Ap.mul_(mask_f)

        rowwise_dot_out(p, Ap, work, pAp)
        safe_divide_out(
            rz_old,
            pAp,
            eps,
            alpha,
            scalar_work,
            valid,
            denominator_valid,
            require_nonzero_numerator=True,
        )

        x.addcmul_(p, alpha[:, None])
        r.addcmul_(Ap, alpha[:, None], value=-1.0)
        r.mul_(mask_f)

        apply_preconditioner_out(r, mask_f, preconditioner_inv_f, z)
        rowwise_dot_out(r, z, work, rz_new)
        safe_divide_out(
            rz_new,
            rz_old,
            eps,
            beta,
            scalar_work,
            valid,
            denominator_valid,
            require_nonzero_numerator=False,
        )
        p.mul_(beta[:, None])
        p.add_(z)
        p.mul_(mask_f)
        rz_old.copy_(rz_new)

    x.mul_(mask_f)
    return x
