import torch

from obr_standalone.backends.grad_kfac_pcg import (
    _EXPLICIT_IDENTITY,
    _kfac_hvp_out,
    _kfac_rhs_transform,
    _masked_kfac_cholesky_solve,
    _masked_kfac_pcg_solve,
    _regularize_output_curvature,
    _resolve_output_curvature,
    _synthetic_diag_output_curvature,
)
from obr_standalone.runtime import install_paths


def test_explicit_identity_hvp_matches_fast_identity_hvp():
    torch.manual_seed(0)
    hessian = _spd_matrix(4)
    direction = torch.randn(3, 4)
    mask_f = torch.tensor(
        [[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]],
        dtype=direction.dtype,
    )

    fast_out = torch.empty_like(direction)
    explicit_out = torch.empty_like(direction)
    fast_work = torch.empty_like(direction)
    explicit_work = torch.empty_like(direction)
    explicit_g_work = torch.empty_like(direction)

    _kfac_hvp_out(
        hessian,
        None,
        direction,
        mask_f,
        fast_out,
        fast_work,
        None,
        batch_start=0,
    )
    _kfac_hvp_out(
        hessian,
        _EXPLICIT_IDENTITY,
        direction,
        mask_f,
        explicit_out,
        explicit_work,
        explicit_g_work,
        batch_start=0,
    )

    torch.testing.assert_close(explicit_out, fast_out, rtol=0, atol=0)


def test_explicit_identity_pcg_matches_fast_identity_pcg():
    install_paths()
    torch.manual_seed(1)
    hessian = _spd_matrix(5)
    rhs = torch.randn(4, 5)
    mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, False, True, False],
            [False, True, False, True, True],
        ]
    )
    preconditioner_inv = torch.diag(hessian).reciprocal()

    fast = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        6,
        output_curvature=None,
        preconditioner_inv=preconditioner_inv,
    )
    explicit = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        6,
        output_curvature=_EXPLICIT_IDENTITY,
        preconditioner_inv=preconditioner_inv,
    )

    torch.testing.assert_close(explicit, fast, rtol=1e-6, atol=1e-6)


def test_explicit_mode_accepts_per_module_identity_fallback():
    class Wrapper:
        rows = 3
        kfac_output_curvature = _EXPLICIT_IDENTITY

    class Config:
        kfac_g_mode = "explicit"

    assert _resolve_output_curvature(Wrapper(), Config()) == _EXPLICIT_IDENTITY


def test_identity_warm_start_allows_zero_outer_iters_for_tensor_identity_g():
    install_paths()
    torch.manual_seed(11)
    hessian = _spd_matrix(5)
    rhs = torch.randn(4, 5)
    mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, False, True, False],
            [False, True, False, True, True],
        ]
    )
    preconditioner_inv = torch.diag(hessian).reciprocal()

    warmed = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        0,
        output_curvature=torch.eye(rhs.shape[0]),
        preconditioner_inv=preconditioner_inv,
        warm_start="identity",
        warm_start_iters=6,
    )
    identity = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        6,
        output_curvature=None,
        preconditioner_inv=preconditioner_inv,
    )

    torch.testing.assert_close(warmed, identity, rtol=1e-6, atol=1e-6)


def test_zero_outer_iters_without_active_warm_start_fails():
    install_paths()
    hessian = _spd_matrix(3)
    rhs = torch.randn(2, 3)
    mask = torch.ones_like(rhs, dtype=torch.bool)

    try:
        _masked_kfac_pcg_solve(
            hessian,
            rhs,
            mask,
            0,
            output_curvature=None,
        )
    except ValueError as exc:
        assert "without an active warm start" in str(exc)
    else:
        raise AssertionError("expected zero cold-start PCG iterations to fail")


def test_synthetic_diag_hvp_matches_explicit_diagonal_hvp():
    torch.manual_seed(2)
    hessian = _spd_matrix(4)
    direction = torch.randn(5, 4)
    mask_f = torch.tensor(
        [
            [1, 0, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 1, 1],
        ],
        dtype=direction.dtype,
    )
    diag = _synthetic_diag_output_curvature(
        direction.shape[0],
        device=direction.device,
        dtype=direction.dtype,
    )
    explicit = torch.diag(diag)

    diag_out = torch.empty_like(direction)
    explicit_out = torch.empty_like(direction)
    diag_work = torch.empty_like(direction)
    explicit_work = torch.empty_like(direction)
    diag_g_work = torch.empty_like(direction)
    explicit_g_work = torch.empty_like(direction)

    _kfac_hvp_out(
        hessian,
        diag,
        direction,
        mask_f,
        diag_out,
        diag_work,
        diag_g_work,
        batch_start=0,
    )
    _kfac_hvp_out(
        hessian,
        explicit,
        direction,
        mask_f,
        explicit_out,
        explicit_work,
        explicit_g_work,
        batch_start=0,
    )

    torch.testing.assert_close(diag_out, explicit_out, rtol=1e-6, atol=1e-6)


def test_synthetic_diag_rhs_transform_matches_explicit_diagonal_rhs():
    torch.manual_seed(5)
    rhs = torch.randn(5, 4)
    diag = _synthetic_diag_output_curvature(
        rhs.shape[0],
        device=rhs.device,
        dtype=rhs.dtype,
    )
    explicit = torch.diag(diag)

    actual = _kfac_rhs_transform(diag, rhs, batch_start=0)
    expected = _kfac_rhs_transform(explicit, rhs, batch_start=0)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_synthetic_diag_hvp_supports_row_blocks_without_full_g():
    torch.manual_seed(3)
    hessian = _spd_matrix(4)
    full_diag = _synthetic_diag_output_curvature(7)
    direction = torch.randn(3, 4)
    mask_f = torch.tensor(
        [[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]],
        dtype=direction.dtype,
    )
    batch_start = 2

    actual = torch.empty_like(direction)
    work = torch.empty_like(direction)
    g_work = torch.empty_like(direction)
    _kfac_hvp_out(
        hessian,
        full_diag,
        direction,
        mask_f,
        actual,
        work,
        g_work,
        batch_start=batch_start,
    )

    diag_block = full_diag[batch_start : batch_start + direction.shape[0]]
    expected = ((direction * mask_f) * diag_block[:, None]) @ hessian
    expected *= mask_f

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_synthetic_diag_rhs_transform_supports_row_blocks_without_full_g():
    torch.manual_seed(6)
    rhs = torch.randn(3, 4)
    full_diag = _synthetic_diag_output_curvature(7, dtype=rhs.dtype)
    batch_start = 2

    actual = _kfac_rhs_transform(full_diag, rhs, batch_start=batch_start)
    diag_block = full_diag[batch_start : batch_start + rhs.shape[0]]
    expected = rhs * diag_block[:, None]

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_synthetic_diag_pcg_matches_explicit_diagonal_pcg():
    install_paths()
    torch.manual_seed(4)
    hessian = _spd_matrix(5)
    rhs = torch.randn(4, 5)
    mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, False, True, False],
            [False, True, False, True, True],
        ]
    )
    diag = _synthetic_diag_output_curvature(rhs.shape[0], dtype=rhs.dtype)
    explicit = torch.diag(diag)
    preconditioner_inv = torch.diag(hessian).reciprocal()

    diag_solution = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        7,
        output_curvature=diag,
        preconditioner_inv=preconditioner_inv,
    )
    explicit_solution = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        7,
        output_curvature=explicit,
        preconditioner_inv=preconditioner_inv,
    )

    torch.testing.assert_close(
        diag_solution,
        explicit_solution,
        rtol=1e-5,
        atol=1e-5,
    )


def test_synthetic_diag_pcg_with_transformed_rhs_matches_fast_identity_pcg():
    install_paths()
    torch.manual_seed(7)
    hessian = _spd_matrix(5)
    rhs = torch.randn(4, 5)
    mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, False, True, False],
            [False, True, False, True, True],
        ]
    )
    diag = _synthetic_diag_output_curvature(rhs.shape[0], dtype=rhs.dtype)
    preconditioner_inv = torch.diag(hessian).reciprocal()

    fast = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        7,
        output_curvature=None,
        preconditioner_inv=preconditioner_inv,
    )
    diag_solution = _masked_kfac_pcg_solve(
        hessian,
        _kfac_rhs_transform(diag, rhs, batch_start=0),
        mask,
        7,
        output_curvature=diag,
        preconditioner_inv=preconditioner_inv,
    )

    torch.testing.assert_close(diag_solution, fast, rtol=1e-5, atol=1e-5)


def test_masked_kfac_cholesky_solves_full_output_curvature_system():
    torch.manual_seed(13)
    hessian = _spd_matrix(6)
    output_curvature = _spd_matrix(4)
    rhs = torch.randn(4, 6)
    mask = torch.tensor(
        [
            [True, False, True, True, False, True],
            [False, True, True, False, True, True],
            [True, True, False, True, False, True],
            [False, True, False, True, True, False],
        ]
    )

    exact = _masked_kfac_cholesky_solve(
        hessian,
        rhs,
        mask,
        output_curvature=output_curvature,
    )
    mask_f = mask.to(dtype=rhs.dtype)
    actual = torch.empty_like(rhs)
    work = torch.empty_like(rhs)
    g_work = torch.empty_like(rhs)
    _kfac_hvp_out(
        hessian,
        output_curvature,
        exact,
        mask_f,
        actual,
        work,
        g_work,
        batch_start=0,
    )

    torch.testing.assert_close(actual, rhs * mask_f, rtol=2e-5, atol=2e-5)


def test_masked_kfac_global_pcg_matches_cholesky_on_full_output_curvature():
    torch.manual_seed(15)
    hessian = _spd_matrix(6).double()
    output_curvature = _spd_matrix(4).double()
    rhs = torch.randn(4, 6, dtype=torch.float64)
    mask = torch.tensor(
        [
            [True, False, True, True, False, True],
            [False, True, True, False, True, True],
            [True, True, False, True, False, True],
            [False, True, False, True, True, False],
        ]
    )
    preconditioner_inv = torch.diag(hessian).reciprocal()

    pcg = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        64,
        output_curvature=output_curvature,
        preconditioner_inv=preconditioner_inv,
    )
    exact = _masked_kfac_cholesky_solve(
        hessian,
        rhs,
        mask,
        output_curvature=output_curvature,
    )

    torch.testing.assert_close(pcg, exact, rtol=1e-8, atol=1e-8)


def test_masked_kfac_global_pcg_uses_relative_convergence_for_small_rhs():
    torch.manual_seed(17)
    hessian = _spd_matrix(5)
    output_curvature = _spd_matrix(3)
    rhs = 1e-5 * torch.randn(3, 5)
    mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, False, True, False],
        ]
    )

    pcg = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        64,
        output_curvature=output_curvature,
        preconditioner_inv=torch.diag(hessian).reciprocal(),
    )
    exact = _masked_kfac_cholesky_solve(
        hessian,
        rhs,
        mask,
        output_curvature=output_curvature,
    )

    assert torch.linalg.vector_norm(exact) > 0
    torch.testing.assert_close(pcg, exact, rtol=1e-4, atol=1e-9)


def test_masked_kfac_global_pcg_residual_log_reports_global_solver(capsys):
    torch.manual_seed(16)
    hessian = _spd_matrix(5)
    output_curvature = _spd_matrix(3)
    rhs = torch.randn(3, 5)
    mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, False, True, False],
        ]
    )

    _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        4,
        output_curvature=output_curvature,
        preconditioner_inv=torch.diag(hessian).reciprocal(),
        log_residual=True,
        module_name="test_module",
        phase="test_phase",
    )

    captured = capsys.readouterr().out
    assert "OBR_STANDALONE_KFAC_PCG_RESIDUAL" in captured
    assert "solver=global" in captured
    assert "module=test_module" in captured
    assert "phase=test_phase" in captured
    assert "rel_global=" in captured
    assert "rhs_norm_global=" in captured


def test_masked_kfac_cholesky_matches_pcg_on_identity_output_curvature():
    install_paths()
    torch.manual_seed(14)
    hessian = _spd_matrix(5)
    rhs = torch.randn(3, 5)
    mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, False, True, False],
        ]
    )
    preconditioner_inv = torch.diag(hessian).reciprocal()

    pcg = _masked_kfac_pcg_solve(
        hessian,
        rhs,
        mask,
        32,
        output_curvature=None,
        preconditioner_inv=preconditioner_inv,
    )
    exact = _masked_kfac_cholesky_solve(
        hessian,
        rhs,
        mask,
        output_curvature=None,
    )

    torch.testing.assert_close(pcg, exact, rtol=1e-5, atol=1e-5)


def test_full_output_curvature_alpha_zero_returns_identity_system():
    output_curvature = torch.randn(4, 4)
    config = _backend_config(kfac_g_alpha=0.0, kfac_g_damping=0.0)

    actual = _regularize_output_curvature(output_curvature, config, rows=4)

    assert actual is None


def test_full_output_curvature_alpha_and_damping_blend_with_identity():
    output_curvature = torch.tensor(
        [
            [2.0, 0.5, 0.0],
            [0.5, 4.0, -1.0],
            [0.0, -1.0, 8.0],
        ]
    )
    config = _backend_config(kfac_g_alpha=0.25, kfac_g_damping=0.1)

    actual = _regularize_output_curvature(output_curvature, config, rows=3)
    expected = 0.25 * output_curvature + 0.85 * torch.eye(3)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(output_curvature.diagonal(), torch.tensor([2.0, 4.0, 8.0]))


def test_diagonal_output_curvature_alpha_and_damping_stays_diagonal():
    output_curvature = torch.tensor([0.5, 2.0, 4.0])
    config = _backend_config(kfac_g_alpha=0.5, kfac_g_damping=0.2)

    actual = _regularize_output_curvature(output_curvature, config, rows=3)
    expected = 0.5 * output_curvature + 0.7

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_correlation_output_curvature_removes_diagonal_scale():
    diag_sqrt = torch.diag(torch.tensor([2.0, 3.0, 5.0]))
    correlation = torch.tensor(
        [
            [1.0, 0.25, -0.5],
            [0.25, 1.0, 0.125],
            [-0.5, 0.125, 1.0],
        ]
    )
    output_curvature = diag_sqrt @ correlation @ diag_sqrt
    config = _backend_config(kfac_g_transform="correlation", kfac_g_rho=1.0)

    actual = _regularize_output_curvature(output_curvature, config, rows=3)

    torch.testing.assert_close(actual, correlation, rtol=1e-6, atol=1e-6)


def test_correlation_output_curvature_rho_blends_with_identity():
    correlation = torch.tensor(
        [
            [1.0, 0.4, 0.0],
            [0.4, 1.0, -0.2],
            [0.0, -0.2, 1.0],
        ]
    )
    output_curvature = torch.diag(torch.tensor([4.0, 9.0, 16.0]))
    output_curvature = output_curvature.sqrt() @ correlation @ output_curvature.sqrt()
    config = _backend_config(kfac_g_transform="correlation", kfac_g_rho=0.25)

    actual = _regularize_output_curvature(output_curvature, config, rows=3)
    expected = torch.eye(3) + 0.25 * (correlation - torch.eye(3))

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_correlation_output_curvature_clips_offdiag_only():
    correlation = torch.tensor(
        [
            [1.0, 0.8, -0.7],
            [0.8, 1.0, 0.1],
            [-0.7, 0.1, 1.0],
        ]
    )
    output_curvature = correlation.clone()
    config = _backend_config(
        kfac_g_transform="correlation",
        kfac_g_rho=1.0,
        kfac_g_corr_clip=0.2,
    )

    actual = _regularize_output_curvature(output_curvature, config, rows=3)
    expected = torch.tensor(
        [
            [1.0, 0.2, -0.2],
            [0.2, 1.0, 0.1],
            [-0.2, 0.1, 1.0],
        ]
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_correlation_output_curvature_spectral_delta_clip_preserves_psd():
    correlation = torch.tensor([[1.0, 0.9], [0.9, 1.0]])
    config = _backend_config(
        kfac_g_transform="correlation",
        kfac_g_rho=1.0,
        kfac_g_spectral_delta_neg=0.1,
        kfac_g_spectral_delta_pos=0.25,
    )

    actual = _regularize_output_curvature(correlation, config, rows=2)

    torch.testing.assert_close(
        torch.linalg.eigvalsh(actual),
        torch.tensor([0.9, 1.25]),
        rtol=1e-6,
        atol=1e-6,
    )
    assert torch.all(torch.linalg.eigvalsh(actual) > 0.0)


def test_correlation_output_curvature_spectral_absolute_clip_bounds_eigenvalues():
    correlation = torch.tensor([[1.0, 0.9], [0.9, 1.0]])
    config = _backend_config(
        kfac_g_transform="correlation",
        kfac_g_rho=1.0,
        kfac_g_spectral_clip_min=0.5,
        kfac_g_spectral_clip_max=1.5,
    )

    actual = _regularize_output_curvature(correlation, config, rows=2)

    torch.testing.assert_close(
        torch.linalg.eigvalsh(actual),
        torch.tensor([0.5, 1.5]),
        rtol=1e-6,
        atol=1e-6,
    )


def test_correlation_output_curvature_rejects_entrywise_and_spectral_clip_mix():
    correlation = torch.eye(2)
    config = _backend_config(
        kfac_g_transform="correlation",
        kfac_g_corr_clip=0.2,
        kfac_g_spectral_delta_pos=0.25,
    )

    try:
        _regularize_output_curvature(correlation, config, rows=2)
    except ValueError as exc:
        assert "cannot be combined" in str(exc)
    else:
        raise AssertionError("expected clipping mode mix to fail")


def test_correlation_output_curvature_rho_zero_returns_identity_system():
    output_curvature = torch.randn(4, 4)
    config = _backend_config(kfac_g_transform="correlation", kfac_g_rho=0.0)

    actual = _regularize_output_curvature(output_curvature, config, rows=4)

    assert actual is None


def _spd_matrix(size):
    base = torch.randn(size, size)
    return base @ base.t() + 0.25 * torch.eye(size)


def _backend_config(**kwargs):
    class Config:
        kfac_g_transform = "raw"
        kfac_g_alpha = 1.0
        kfac_g_damping = 0.0
        kfac_g_rho = 1.0
        kfac_g_corr_clip = None
        kfac_g_spectral_clip_min = None
        kfac_g_spectral_clip_max = None
        kfac_g_spectral_delta_neg = None
        kfac_g_spectral_delta_pos = None
        kfac_warm_start = "none"
        kfac_warm_start_iters = 24

    config = Config()
    for key, value in kwargs.items():
        setattr(config, key, value)
    return config
