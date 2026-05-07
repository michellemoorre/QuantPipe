# coding=utf-8
"""Gradient/K-FAC PCG backend scaffold.

The first research step uses identity output curvature, so the K-FAC operator

    Z -> G Z H

reduces to the existing masked-HVP PCG operator. Keeping this as a separate
backend lets us validate exact compatibility before collecting or applying a
real output-gradient covariance.
"""

from __future__ import annotations

import math

import torch


BACKEND_NAME = "grad_kfac_pcg"
SOURCE_MODULE = "obr_standalone.backends.pcg_hvp_quantopt"
SOURCE_FUNCTION = "optimal_brain_restoration_pcg_hvp_buffered_quantopt"
_EXPLICIT_IDENTITY = "explicit_identity"
_SYNTHETIC_DIAG = "synthetic_diag"


def load_backend():
    module = __import__(SOURCE_MODULE, fromlist=[SOURCE_FUNCTION])
    return getattr(module, SOURCE_FUNCTION)


def run_backend(wrapper, backend_config, **kwargs):
    backend = load_backend()
    output_curvature = _resolve_output_curvature(wrapper, backend_config)
    system_output_curvature = _canonicalize_output_curvature_for_system(output_curvature)
    use_global_full_rows = (
        isinstance(system_output_curvature, torch.Tensor)
        and system_output_curvature.ndim == 2
    )
    return backend(
        wrapper,
        **kwargs,
        row_batch_size=backend_config.row_batch_size,
        pcg_iters=backend_config.pcg_iters,
        pcg_preconditioner=backend_config.pcg_preconditioner,
        _pcg_solve_fn=_make_kfac_pcg_solve_fn(system_output_curvature, backend_config),
        _pcg_rhs_transform_fn=_make_kfac_rhs_transform_fn(system_output_curvature),
        _pcg_global_full_rows=use_global_full_rows,
    )


def _resolve_output_curvature(wrapper, backend_config):
    mode = getattr(backend_config, "kfac_g_mode", "identity")
    if mode == "identity":
        return None
    if mode == _EXPLICIT_IDENTITY:
        return _EXPLICIT_IDENTITY
    if mode == _SYNTHETIC_DIAG:
        output_curvature = _synthetic_diag_output_curvature(wrapper.rows)
        return _regularize_output_curvature(output_curvature, backend_config, wrapper.rows)
    if mode == "diag":
        output_curvature = getattr(wrapper, "kfac_output_curvature_diag", None)
        if output_curvature is None:
            raise ValueError(
                "kfac_g_mode='diag' requires wrapper.kfac_output_curvature_diag"
            )
        _validate_output_curvature_diag(
            output_curvature,
            wrapper.rows,
            "wrapper.kfac_output_curvature_diag",
        )
        return _regularize_output_curvature(output_curvature, backend_config, wrapper.rows)
    if mode == "explicit":
        output_curvature = getattr(wrapper, "kfac_output_curvature", None)
        if output_curvature is None:
            raise ValueError("kfac_g_mode='explicit' requires wrapper.kfac_output_curvature")
        if isinstance(output_curvature, str) and output_curvature == _EXPLICIT_IDENTITY:
            return output_curvature
        if output_curvature.shape != (wrapper.rows, wrapper.rows):
            raise ValueError(
                "wrapper.kfac_output_curvature must have shape "
                f"({wrapper.rows}, {wrapper.rows}), got {tuple(output_curvature.shape)}"
            )
        return _regularize_output_curvature(output_curvature, backend_config, wrapper.rows)
    raise ValueError(
        "Unsupported grad_kfac_pcg kfac_g_mode "
        f"{mode!r}; expected identity, explicit_identity, synthetic_diag, diag, or explicit"
    )


def _synthetic_diag_output_curvature(rows, *, device=None, dtype=torch.float32):
    """Deterministic positive diagonal output curvature for plumbing tests."""

    return torch.exp(
        torch.linspace(
            math.log(0.5),
            math.log(2.0),
            int(rows),
            device=device,
            dtype=dtype,
        )
    )


def _validate_output_curvature_diag(output_curvature, rows, label):
    if not isinstance(output_curvature, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor")
    if output_curvature.shape != (rows,):
        raise ValueError(
            f"{label} must have shape ({rows},), got {tuple(output_curvature.shape)}"
        )


def _regularize_output_curvature(output_curvature, backend_config, rows):
    transform = getattr(backend_config, "kfac_g_transform", "raw")
    if transform == "raw":
        return _regularize_raw_output_curvature(output_curvature, backend_config, rows)
    if transform == "correlation":
        return _regularize_correlation_output_curvature(
            output_curvature,
            backend_config,
            rows,
        )
    raise ValueError(
        "Unsupported kfac_g_transform "
        f"{transform!r}; expected raw or correlation"
    )


def _regularize_raw_output_curvature(output_curvature, backend_config, rows):
    alpha = float(getattr(backend_config, "kfac_g_alpha", 1.0))
    damping = float(getattr(backend_config, "kfac_g_damping", 0.0))
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"kfac_g_alpha must be in [0, 1], got {alpha}")
    if damping < 0.0:
        raise ValueError(f"kfac_g_damping must be >= 0, got {damping}")
    if alpha == 0.0 and damping == 0.0:
        return None
    if not isinstance(output_curvature, torch.Tensor):
        return output_curvature
    if output_curvature.ndim == 1:
        if alpha == 1.0 and damping == 0.0:
            return output_curvature
        result = output_curvature.mul(alpha)
        result = result + (1.0 - alpha + damping)
        return result
    if output_curvature.ndim == 2:
        if output_curvature.shape != (rows, rows):
            raise ValueError(
                "Full output curvature must have shape "
                f"({rows}, {rows}), got {tuple(output_curvature.shape)}"
            )
        if alpha == 1.0 and damping == 0.0:
            return output_curvature
        result = output_curvature.mul(alpha)
        diag = result.diagonal()
        diag.add_(1.0 - alpha + damping)
        return result
    raise ValueError(
        "output_curvature must be a diagonal vector or full matrix, "
        f"got shape {tuple(output_curvature.shape)}"
    )


def _regularize_correlation_output_curvature(output_curvature, backend_config, rows):
    rho = float(getattr(backend_config, "kfac_g_rho", 1.0))
    damping = float(getattr(backend_config, "kfac_g_damping", 0.0))
    corr_clip = getattr(backend_config, "kfac_g_corr_clip", None)
    spectral_clip_min = getattr(backend_config, "kfac_g_spectral_clip_min", None)
    spectral_clip_max = getattr(backend_config, "kfac_g_spectral_clip_max", None)
    spectral_delta_neg = getattr(backend_config, "kfac_g_spectral_delta_neg", None)
    spectral_delta_pos = getattr(backend_config, "kfac_g_spectral_delta_pos", None)
    has_spectral_clip = any(
        value is not None
        for value in (
            spectral_clip_min,
            spectral_clip_max,
            spectral_delta_neg,
            spectral_delta_pos,
        )
    )
    if rho < 0.0 or rho > 1.0:
        raise ValueError(f"kfac_g_rho must be in [0, 1], got {rho}")
    if damping < 0.0:
        raise ValueError(f"kfac_g_damping must be >= 0, got {damping}")
    if corr_clip is not None and float(corr_clip) < 0.0:
        raise ValueError(f"kfac_g_corr_clip must be >= 0, got {corr_clip}")
    if corr_clip is not None and has_spectral_clip:
        raise ValueError("kfac_g_corr_clip cannot be combined with spectral clipping")
    _validate_spectral_clip(
        spectral_clip_min,
        spectral_clip_max,
        spectral_delta_neg,
        spectral_delta_pos,
    )
    if rho == 0.0 and damping == 0.0:
        return None
    if not isinstance(output_curvature, torch.Tensor):
        return output_curvature
    if output_curvature.ndim == 1:
        return None if damping == 0.0 else torch.ones_like(output_curvature) + damping
    if output_curvature.ndim != 2:
        raise ValueError(
            "output_curvature must be a diagonal vector or full matrix, "
            f"got shape {tuple(output_curvature.shape)}"
        )
    if output_curvature.shape != (rows, rows):
        raise ValueError(
            "Full output curvature must have shape "
            f"({rows}, {rows}), got {tuple(output_curvature.shape)}"
        )

    eps = torch.finfo(output_curvature.dtype).eps
    diag = output_curvature.diagonal().clamp_min(eps)
    diag_inv_sqrt = torch.rsqrt(diag)
    correlation = output_curvature * diag_inv_sqrt[:, None]
    correlation = correlation * diag_inv_sqrt[None, :]
    correlation = 0.5 * (correlation + correlation.t())
    if corr_clip is not None:
        correlation = _clip_correlation_offdiag(correlation, float(corr_clip))

    identity = torch.eye(rows, device=output_curvature.device, dtype=output_curvature.dtype)
    if has_spectral_clip:
        result = _spectral_clip_correlation(
            correlation,
            rho,
            clip_min=spectral_clip_min,
            clip_max=spectral_clip_max,
            delta_neg=spectral_delta_neg,
            delta_pos=spectral_delta_pos,
        )
    else:
        result = identity + rho * (correlation - identity)
    if damping != 0.0:
        result.diagonal().add_(damping)
    return result


def _clip_correlation_offdiag(correlation, clip):
    clipped = correlation.clamp(min=-clip, max=clip)
    clipped.diagonal().fill_(1.0)
    return clipped


def _validate_spectral_clip(clip_min, clip_max, delta_neg, delta_pos):
    if clip_min is not None and float(clip_min) <= 0.0:
        raise ValueError(f"kfac_g_spectral_clip_min must be > 0, got {clip_min}")
    if clip_max is not None and float(clip_max) <= 0.0:
        raise ValueError(f"kfac_g_spectral_clip_max must be > 0, got {clip_max}")
    if clip_min is not None and clip_max is not None and float(clip_min) > float(clip_max):
        raise ValueError(
            "kfac_g_spectral_clip_min must be <= kfac_g_spectral_clip_max, "
            f"got {clip_min} > {clip_max}"
        )
    if delta_neg is not None:
        delta_neg = float(delta_neg)
        if delta_neg < 0.0 or delta_neg >= 1.0:
            raise ValueError(
                "kfac_g_spectral_delta_neg must be in [0, 1), "
                f"got {delta_neg}"
            )
    if delta_pos is not None and float(delta_pos) < 0.0:
        raise ValueError(f"kfac_g_spectral_delta_pos must be >= 0, got {delta_pos}")


def _spectral_clip_correlation(
    correlation,
    rho,
    *,
    clip_min,
    clip_max,
    delta_neg,
    delta_pos,
):
    eig_dtype = (
        torch.float32
        if correlation.dtype in (torch.float16, torch.bfloat16)
        else correlation.dtype
    )
    correlation_for_eigh = correlation.to(dtype=eig_dtype)
    eigvals, eigvecs = torch.linalg.eigh(correlation_for_eigh)
    eig_delta = rho * (eigvals - 1.0)
    if delta_neg is not None or delta_pos is not None:
        eig_delta = eig_delta.clamp(
            min=None if delta_neg is None else -float(delta_neg),
            max=None if delta_pos is None else float(delta_pos),
        )
    eigvals_eff = 1.0 + eig_delta
    if clip_min is not None or clip_max is not None:
        eigvals_eff = eigvals_eff.clamp(
            min=None if clip_min is None else float(clip_min),
            max=None if clip_max is None else float(clip_max),
        )
    result = (eigvecs * eigvals_eff.unsqueeze(0)) @ eigvecs.t()
    result = 0.5 * (result + result.t())
    return result.to(dtype=correlation.dtype)


def _canonicalize_output_curvature_for_system(output_curvature):
    # Pure diagonal G only rescales independent row equations, so it should not
    # change the OBR optimum. Drop it from the solve to preserve exact PCG parity.
    output_curvature = _canonicalize_output_curvature_for_solve(output_curvature)
    if isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 1:
        return None
    return output_curvature


def _canonicalize_output_curvature_for_solve(output_curvature):
    if not (isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 2):
        return output_curvature
    if output_curvature.shape[0] != output_curvature.shape[1]:
        return output_curvature
    if _is_exact_diagonal_matrix(output_curvature):
        return output_curvature.diagonal()
    return output_curvature


def _is_exact_diagonal_matrix(matrix):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    return bool(
        torch.count_nonzero(matrix).item()
        == torch.count_nonzero(matrix.diagonal()).item()
    )


def _make_kfac_pcg_solve_fn(output_curvature, backend_config=None):
    output_curvature = _canonicalize_output_curvature_for_solve(output_curvature)
    output_curvature_is_full = (
        isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 2
    )
    warm_start = getattr(backend_config, "kfac_warm_start", "none")
    warm_start_iters = getattr(backend_config, "kfac_warm_start_iters", 24)
    log_residual = bool(getattr(backend_config, "kfac_pcg_log_residual", False))

    def solve(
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
        return _masked_kfac_pcg_solve(
            hessian,
            rhs_full,
            mask,
            max_iter,
            output_curvature=output_curvature,
            preconditioner_inv=preconditioner_inv,
            nvtx=nvtx,
            nvtx_detail=nvtx_detail,
            nvtx_layer_idx=nvtx_layer_idx,
            module_name=module_name,
            phase=phase,
            batch_start=batch_start,
            batch_rows=batch_rows,
            warm_start=warm_start,
            warm_start_iters=warm_start_iters,
            log_residual=log_residual,
            output_curvature_is_full=output_curvature_is_full,
        )

    return solve


def _make_kfac_rhs_transform_fn(output_curvature):
    if output_curvature is None:
        return None

    def transform(
        rhs_full,
        *,
        batch_start=0,
        batch_rows=None,
        phase="pcg",
    ):
        del batch_rows, phase
        return _kfac_rhs_transform(
            output_curvature,
            rhs_full,
            batch_start=batch_start,
        )

    return transform


def _load_buffered_helpers():
    module = __import__(
        "obr_standalone.backends._pcg_hvp_helpers",
        fromlist=["apply_preconditioner_out", "rowwise_dot_out", "safe_divide_out"],
    )
    return (
        module.apply_preconditioner_out,
        module.rowwise_dot_out,
        module.safe_divide_out,
    )


def _validate_warm_start(warm_start):
    if warm_start in (None, "none"):
        return "none"
    if warm_start == "identity":
        return "identity"
    raise ValueError(
        "Unsupported kfac_warm_start "
        f"{warm_start!r}; expected none or identity"
    )


def _is_nonidentity_output_curvature(output_curvature):
    return not (
        output_curvature is None
        or (isinstance(output_curvature, str) and output_curvature == _EXPLICIT_IDENTITY)
    )


def _masked_kfac_identity_pcg_solve(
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
    """Solve masked K-FAC PCG with ``G = I``."""

    return _masked_kfac_pcg_solve(
        hessian,
        rhs_full,
        mask,
        max_iter,
        output_curvature=None,
        preconditioner_inv=preconditioner_inv,
        nvtx=nvtx,
        nvtx_detail=nvtx_detail,
        nvtx_layer_idx=nvtx_layer_idx,
        module_name=module_name,
        phase=phase,
        batch_start=batch_start,
        batch_rows=batch_rows,
    )


def _masked_kfac_cholesky_solve(
    hessian,
    rhs_full,
    mask,
    *,
    output_curvature,
    batch_start=0,
    solve_dtype=torch.float64,
):
    """Solve the masked K-FAC system exactly for small diagnostic crops.

    This materializes the restricted operator

        M * (G @ (M * Z) @ H)

    on the free entries of ``mask`` and solves it with Cholesky. It is intended
    for small solver diagnostics, not production-size layers.
    """

    if rhs_full.shape != mask.shape:
        raise ValueError(
            "rhs_full and mask must have identical shapes, got "
            f"{tuple(rhs_full.shape)} and {tuple(mask.shape)}"
        )
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError(f"hessian must be square, got shape {tuple(hessian.shape)}")
    if hessian.shape[0] != rhs_full.shape[1]:
        raise ValueError(
            "hessian width must match rhs columns, got "
            f"{hessian.shape[0]} and {rhs_full.shape[1]}"
        )

    device = rhs_full.device
    batch, columns = rhs_full.shape
    hessian_d = hessian.to(device=device, dtype=solve_dtype)
    rhs_d = rhs_full.to(device=device, dtype=solve_dtype)
    mask_b = mask.to(device=device, dtype=torch.bool)
    output_curvature_d = _prepare_output_curvature(
        output_curvature,
        device,
        solve_dtype,
    )
    g_matrix = _output_curvature_matrix(
        output_curvature_d,
        batch,
        batch_start=batch_start,
        device=device,
        dtype=solve_dtype,
    )

    free = torch.nonzero(mask_b, as_tuple=False)
    if free.numel() == 0:
        return torch.zeros_like(rhs_full)

    row_index = free[:, 0]
    col_index = free[:, 1]
    system = g_matrix[row_index[:, None], row_index[None, :]]
    system = system * hessian_d[col_index[None, :], col_index[:, None]]
    system = 0.5 * (system + system.t())
    rhs_vec = rhs_d[row_index, col_index].unsqueeze(1)

    chol = torch.linalg.cholesky(system)
    solution_vec = torch.cholesky_solve(rhs_vec, chol).squeeze(1)
    solution = torch.zeros((batch, columns), device=device, dtype=solve_dtype)
    solution[row_index, col_index] = solution_vec
    return solution.to(dtype=rhs_full.dtype)


def _output_curvature_matrix(output_curvature, batch, *, batch_start, device, dtype):
    if output_curvature is None:
        return torch.eye(batch, device=device, dtype=dtype)
    if isinstance(output_curvature, str) and output_curvature == _EXPLICIT_IDENTITY:
        return torch.eye(batch, device=device, dtype=dtype)
    if isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 1:
        diag = _output_curvature_diag_slice(output_curvature, batch_start, batch)
        return torch.diag(diag.to(device=device, dtype=dtype))
    if isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 2:
        if batch_start != 0 or output_curvature.shape != (batch, batch):
            raise ValueError(
                "Full explicit K-FAC output curvature requires a full row block "
                "for exact Cholesky diagnostics."
            )
        return output_curvature.to(device=device, dtype=dtype)
    raise TypeError(
        "output_curvature must be None, explicit_identity, a diagonal vector, "
        "or a full matrix"
    )


def _masked_kfac_pcg_solve(
    hessian,
    rhs_full,
    mask,
    max_iter,
    *,
    output_curvature,
    preconditioner_inv=None,
    nvtx=False,
    nvtx_detail=False,
    nvtx_layer_idx="unknown",
    module_name="unknown",
    phase="pcg",
    batch_start=0,
    batch_rows=None,
    warm_start="none",
    warm_start_iters=24,
    log_residual=False,
    output_curvature_is_full=None,
):
    """Solve masked K-FAC PCG for one coupled row block."""

    del nvtx, nvtx_detail, nvtx_layer_idx
    max_iter = int(max_iter)
    warm_start = _validate_warm_start(warm_start)
    warm_start_iters = int(warm_start_iters)
    if max_iter < 0:
        raise ValueError(f"pcg_iters must be >= 0, got {max_iter}")
    if warm_start_iters < 1:
        raise ValueError(f"kfac_warm_start_iters must be >= 1, got {warm_start_iters}")

    if output_curvature_is_full is None:
        output_curvature = _canonicalize_output_curvature_for_solve(output_curvature)
        output_curvature_is_full = (
            isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 2
        )

    if output_curvature_is_full:
        return _masked_kfac_global_pcg_solve(
            hessian,
            rhs_full,
            mask,
            max_iter,
            output_curvature=output_curvature,
            preconditioner_inv=preconditioner_inv,
            batch_start=batch_start,
            batch_rows=batch_rows,
            warm_start=warm_start,
            warm_start_iters=warm_start_iters,
            log_residual=log_residual,
            module_name=module_name,
            phase=phase,
        )

    apply_preconditioner_out, rowwise_dot_out, safe_divide_out = _load_buffered_helpers()

    batch = rhs_full.shape[0]
    dtype = rhs_full.dtype
    device = rhs_full.device
    eps = torch.finfo(dtype).eps
    output_curvature = _prepare_output_curvature(output_curvature, device, dtype)
    use_identity_warm_start = (
        warm_start == "identity"
        and _is_nonidentity_output_curvature(output_curvature)
    )
    if max_iter < 1 and not use_identity_warm_start:
        raise ValueError(f"pcg_iters must be >= 1 without an active warm start, got {max_iter}")

    mask_f = mask.to(dtype=dtype)
    base_preconditioner_inv_f = (
        None if preconditioner_inv is None else preconditioner_inv.to(dtype=dtype)
    )
    preconditioner_inv_f = _prepare_kfac_preconditioner_inv(
        base_preconditioner_inv_f,
        output_curvature,
        batch_start=batch_start,
        batch=batch,
        device=device,
        dtype=dtype,
    )

    x = torch.zeros_like(rhs_full)
    r = torch.empty_like(rhs_full)
    z = torch.empty_like(rhs_full)
    p = torch.empty_like(rhs_full)
    Ap = torch.empty_like(rhs_full)
    work = torch.empty_like(rhs_full)
    g_work = None if output_curvature is None else torch.empty_like(rhs_full)

    rz_old = torch.empty((batch,), device=device, dtype=dtype)
    rz_new = torch.empty_like(rz_old)
    pAp = torch.empty_like(rz_old)
    alpha = torch.empty_like(rz_old)
    beta = torch.empty_like(rz_old)
    scalar_work = torch.empty_like(rz_old)
    valid = torch.empty((batch,), device=device, dtype=torch.bool)
    denominator_valid = torch.empty_like(valid)

    if use_identity_warm_start:
        x.copy_(
            _masked_kfac_pcg_solve(
                hessian,
                rhs_full,
                mask,
                warm_start_iters,
                output_curvature=None,
                preconditioner_inv=base_preconditioner_inv_f,
                batch_start=batch_start,
                warm_start="none",
                warm_start_iters=warm_start_iters,
                log_residual=False,
            )
        )
        if max_iter == 0:
            x.mul_(mask_f)
            return x
        _kfac_hvp_out(
            hessian,
            output_curvature,
            x,
            mask_f,
            Ap,
            work,
            g_work,
            batch_start=batch_start,
        )
        r.copy_(rhs_full)
        r.add_(Ap, alpha=-1.0)
        r.mul_(mask_f)
    else:
        x.zero_()
        r.copy_(rhs_full)
        r.mul_(mask_f)
    apply_preconditioner_out(r, mask_f, preconditioner_inv_f, z)
    p.copy_(z)
    rowwise_dot_out(r, z, work, rz_old)

    for _iter_idx in range(max_iter):
        _kfac_hvp_out(
            hessian,
            output_curvature,
            p,
            mask_f,
            Ap,
            work,
            g_work,
            batch_start=batch_start,
        )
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
    if log_residual:
        _log_pcg_residual(
            r,
            rhs_full,
            mask_f,
            solver="rowwise",
            max_iter=max_iter,
            module_name=module_name,
            phase=phase,
            batch_start=batch_start,
            batch_rows=batch if batch_rows is None else batch_rows,
        )
    return x


def _masked_kfac_global_pcg_solve(
    hessian,
    rhs_full,
    mask,
    max_iter,
    *,
    output_curvature,
    preconditioner_inv=None,
    batch_start=0,
    batch_rows=None,
    warm_start="none",
    warm_start_iters=24,
    log_residual=False,
    module_name="unknown",
    phase="pcg",
):
    """Solve one full-row coupled K-FAC system with scalar CG recurrences."""

    max_iter = int(max_iter)
    warm_start = _validate_warm_start(warm_start)
    if max_iter < 1 and warm_start != "identity":
        raise ValueError(f"pcg_iters must be >= 1 without an active warm start, got {max_iter}")

    dtype = rhs_full.dtype
    device = rhs_full.device
    batch = rhs_full.shape[0]
    eps = torch.finfo(dtype).eps
    tiny = torch.finfo(dtype).tiny
    if batch_start != 0 or output_curvature.shape != (batch, batch):
        raise ValueError(
            "Full explicit K-FAC output curvature requires solving all rows "
            "in one global PCG block; set row_batch_size >= output rows."
        )

    mask_f = mask.to(dtype=dtype)
    output_curvature = _prepare_output_curvature(output_curvature, device, dtype)
    base_preconditioner_inv_f = (
        None if preconditioner_inv is None else preconditioner_inv.to(dtype=dtype)
    )
    preconditioner_inv_f = _prepare_kfac_preconditioner_inv(
        base_preconditioner_inv_f,
        output_curvature,
        batch_start=batch_start,
        batch=batch,
        device=device,
        dtype=dtype,
    )

    x = torch.zeros_like(rhs_full)
    r = torch.empty_like(rhs_full)
    z = torch.empty_like(rhs_full)
    p = torch.empty_like(rhs_full)
    Ap = torch.empty_like(rhs_full)
    work = torch.empty_like(rhs_full)
    g_work = torch.empty_like(rhs_full)

    if warm_start == "identity":
        x.copy_(
            _masked_kfac_pcg_solve(
                hessian,
                rhs_full,
                mask,
                warm_start_iters,
                output_curvature=None,
                preconditioner_inv=base_preconditioner_inv_f,
                batch_start=batch_start,
                warm_start="none",
                warm_start_iters=warm_start_iters,
                log_residual=False,
            )
        )
        if max_iter == 0:
            x.mul_(mask_f)
            return x
        _kfac_hvp_out(
            hessian,
            output_curvature,
            x,
            mask_f,
            Ap,
            work,
            g_work,
            batch_start=batch_start,
        )
        r.copy_(rhs_full)
        r.add_(Ap, alpha=-1.0)
        r.mul_(mask_f)
    else:
        r.copy_(rhs_full)
        r.mul_(mask_f)

    if preconditioner_inv_f is None:
        z.copy_(r)
        z.mul_(mask_f)
    else:
        z.copy_(r)
        z.mul_(preconditioner_inv_f)
        z.mul_(mask_f)
    p.copy_(z)
    rz_old = torch.sum(r * z)
    rz_initial = torch.abs(rz_old).clamp_min(tiny)
    rz_tolerance = eps * rz_initial

    for _iter_idx in range(max_iter):
        if bool((~torch.isfinite(rz_old) | (torch.abs(rz_old) <= rz_tolerance)).item()):
            break
        _kfac_hvp_out(
            hessian,
            output_curvature,
            p,
            mask_f,
            Ap,
            work,
            g_work,
            batch_start=batch_start,
        )
        pAp = torch.sum(p * Ap)
        if bool((~torch.isfinite(pAp) | (pAp <= tiny)).item()):
            break
        alpha = rz_old / pAp
        x.add_(p * alpha)
        r.add_(Ap * (-alpha))
        r.mul_(mask_f)

        if preconditioner_inv_f is None:
            z.copy_(r)
            z.mul_(mask_f)
        else:
            z.copy_(r)
            z.mul_(preconditioner_inv_f)
            z.mul_(mask_f)
        rz_new = torch.sum(r * z)
        if not bool(torch.isfinite(rz_new).item()):
            break
        beta = rz_new / rz_old
        p.mul_(beta)
        p.add_(z)
        p.mul_(mask_f)
        rz_old = rz_new

    x.mul_(mask_f)
    if log_residual:
        _kfac_hvp_out(
            hessian,
            output_curvature,
            x,
            mask_f,
            Ap,
            work,
            g_work,
            batch_start=batch_start,
        )
        Ap.sub_(rhs_full)
        Ap.mul_(mask_f)
        _log_pcg_residual(
            Ap,
            rhs_full,
            mask_f,
            solver="global",
            max_iter=max_iter,
            module_name=module_name,
            phase=phase,
            batch_start=batch_start,
            batch_rows=batch if batch_rows is None else batch_rows,
        )
    return x


def _log_pcg_residual(
    residual,
    rhs_full,
    mask_f,
    *,
    solver,
    max_iter,
    module_name,
    phase,
    batch_start,
    batch_rows,
):
    residual_f = residual.detach().float()
    rhs_f = (rhs_full.detach() * mask_f).float()
    residual_norm = torch.linalg.vector_norm(residual_f, dim=1)
    rhs_norm = torch.linalg.vector_norm(rhs_f, dim=1)
    denom = rhs_norm.clamp_min(torch.finfo(rhs_norm.dtype).eps)
    rel_residual = residual_norm / denom
    finite_rel = rel_residual[torch.isfinite(rel_residual)]
    if finite_rel.numel() == 0:
        rel_max = float("nan")
        rel_mean = float("nan")
    else:
        rel_max = float(finite_rel.max().item())
        rel_mean = float(finite_rel.mean().item())
    global_residual_norm = torch.linalg.vector_norm(residual_f)
    global_rhs_norm = torch.linalg.vector_norm(rhs_f)
    global_rel = global_residual_norm / global_rhs_norm.clamp_min(
        torch.finfo(global_rhs_norm.dtype).eps
    )
    print(
        "OBR_STANDALONE_KFAC_PCG_RESIDUAL "
        f"solver={solver} module={module_name} phase={phase} batch_start={batch_start} "
        f"batch_rows={batch_rows} iters={max_iter} "
        f"rel_global={float(global_rel.item()):.9g} "
        f"rel_max={rel_max:.9g} rel_mean={rel_mean:.9g} "
        f"abs_global={float(global_residual_norm.item()):.9g} "
        f"abs_max={float(residual_norm.max().item()):.9g} "
        f"rhs_norm_min={float(rhs_norm.min().item()):.9g} "
        f"rhs_norm_max={float(rhs_norm.max().item()):.9g} "
        f"rhs_norm_global={float(global_rhs_norm.item()):.9g}",
        flush=True,
    )


def _prepare_output_curvature(output_curvature, device, dtype):
    if output_curvature is None or isinstance(output_curvature, str):
        return output_curvature
    return output_curvature.to(device=device, dtype=dtype)


def _prepare_kfac_preconditioner_inv(
    preconditioner_inv,
    output_curvature,
    *,
    batch_start,
    batch,
    device,
    dtype,
):
    if preconditioner_inv is None or output_curvature is None:
        return preconditioner_inv
    output_diag = _output_curvature_diag(
        output_curvature,
        batch_start,
        batch,
        device=device,
        dtype=dtype,
    )
    eps = torch.finfo(dtype).eps
    if preconditioner_inv.ndim == 1:
        preconditioner_inv = preconditioner_inv.unsqueeze(0)
    elif preconditioner_inv.ndim != 2:
        raise ValueError(
            "preconditioner_inv must be a vector or row-batched matrix, "
            f"got shape {tuple(preconditioner_inv.shape)}"
        )
    return preconditioner_inv / output_diag.clamp_min(eps)[:, None]


def _kfac_rhs_transform(output_curvature, rhs_full, *, batch_start):
    """Apply the K-FAC left curvature to an unmasked RHS block."""

    if output_curvature is None:
        return rhs_full
    output_curvature = _prepare_output_curvature(
        output_curvature,
        rhs_full.device,
        rhs_full.dtype,
    )
    out = torch.empty_like(rhs_full)
    return _output_curvature_left_multiply_out(
        output_curvature,
        rhs_full,
        out,
        batch_start=batch_start,
    )


def _identity_kfac_hvp_out(hessian, direction, mask_f, out, work):
    """Apply ``M * (I @ (M * direction) @ H)`` into ``out``."""

    return _kfac_hvp_out(
        hessian,
        None,
        direction,
        mask_f,
        out,
        work,
        None,
        batch_start=0,
    )


def _kfac_hvp_out(
    hessian,
    output_curvature,
    direction,
    mask_f,
    out,
    work,
    g_work,
    *,
    batch_start,
):
    """Apply ``M * (G @ (M * direction) @ H)`` into ``out``."""

    torch.mul(direction, mask_f, out=work)
    if output_curvature is None:
        left = work
    else:
        if g_work is None:
            raise ValueError("g_work buffer is required for explicit output curvature")
        left = _output_curvature_left_multiply_out(
            output_curvature,
            work,
            g_work,
            batch_start=batch_start,
        )
    torch.mm(left, hessian, out=out)
    out.mul_(mask_f)
    return out


def _output_curvature_left_multiply_out(output_curvature, values, out, *, batch_start):
    if isinstance(output_curvature, str) and output_curvature == _EXPLICIT_IDENTITY:
        eye = torch.eye(values.shape[0], device=values.device, dtype=values.dtype)
        torch.mm(eye, values, out=out)
    elif isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 1:
        output_curvature_diag = _output_curvature_diag_slice(
            output_curvature,
            batch_start,
            values.shape[0],
        )
        torch.mul(values, output_curvature_diag[:, None], out=out)
    elif isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 2:
        if batch_start != 0 or output_curvature.shape != (
            values.shape[0],
            values.shape[0],
        ):
            raise ValueError(
                "Full explicit K-FAC output curvature requires solving all rows "
                "in one PCG block; set row_batch_size >= output rows."
            )
        torch.mm(output_curvature, values, out=out)
    else:
        raise TypeError(
            "output_curvature must be explicit_identity, a diagonal vector, "
            "or a full matrix"
        )
    return out


def _output_curvature_diag(output_curvature, batch_start, batch, *, device, dtype):
    if isinstance(output_curvature, str) and output_curvature == _EXPLICIT_IDENTITY:
        return torch.ones((batch,), device=device, dtype=dtype)
    if isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 1:
        return _output_curvature_diag_slice(output_curvature, batch_start, batch)
    if isinstance(output_curvature, torch.Tensor) and output_curvature.ndim == 2:
        if batch_start != 0 or output_curvature.shape != (batch, batch):
            raise ValueError(
                "Full explicit K-FAC output curvature requires solving all rows "
                "in one PCG block; set row_batch_size >= output rows."
            )
        return output_curvature.diagonal()
    raise TypeError(
        "output_curvature must be explicit_identity, a diagonal vector, "
        "or a full matrix"
    )


def _output_curvature_diag_slice(output_curvature, batch_start, batch):
    if output_curvature.ndim != 1:
        raise ValueError("Diagonal output curvature must be a vector")
    if batch_start == 0 and output_curvature.shape[0] == batch:
        return output_curvature
    end = batch_start + batch
    if batch_start < 0 or end > output_curvature.shape[0]:
        raise ValueError(
            "Diagonal output curvature is too short for row block "
            f"[{batch_start}, {end}); got length {output_curvature.shape[0]}"
        )
    return output_curvature[batch_start:end]
