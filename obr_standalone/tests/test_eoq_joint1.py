import torch

from obr_standalone.backends import load_backend_runner
from obr_standalone.backends.eoq_joint1 import (
    _exact_delta_full,
    _h_loss,
    _hypersimplex_relaxation,
    _nearest_nonzero_codes,
    _pcg_delta,
    _quantize_nonzero,
    _scale_refit,
    _subset_hard_mask,
    _subset_patterns,
    _subset_ste_mask,
    _topk_mask,
)
from obr_standalone.backends.eoq_joint1_core import _oracle_subset_diagnostics, run_eoq_joint1_tensors
from obr_standalone.config import BackendConfig
from obr_standalone.backends._pcg_hvp_helpers import resolve_preconditioner_inv


def test_eoq_backend_is_registered():
    assert callable(load_backend_runner("eoq_joint1"))


def test_topk_mask_keeps_four_per_eight():
    torch.manual_seed(0)
    logits = torch.randn(5, 16)
    mask = _topk_mask(logits)

    assert mask.shape == logits.shape
    assert torch.equal(mask.reshape(5, 2, 8).sum(dim=-1), torch.full((5, 2), 4))


def test_hypersimplex_relaxation_sums_to_four():
    torch.manual_seed(1)
    logits = torch.randn(4, 24)
    relaxed = _hypersimplex_relaxation(logits)

    torch.testing.assert_close(
        relaxed.reshape(4, 3, 8).sum(dim=-1),
        torch.full((4, 3), 4.0),
        rtol=1e-5,
        atol=1e-5,
    )


def test_nonzero_quantizer_never_emits_active_zero():
    values = torch.linspace(-3.0, 3.0, 31)
    codes = _nearest_nonzero_codes(values)

    assert not bool((codes == 0).any())


def test_subset70_relaxation_uses_valid_four_of_eight_masks():
    torch.manual_seed(6)
    logits = torch.randn(2, 3, 70)
    patterns = _subset_patterns(logits.device, logits.dtype)

    relaxed, hard = _subset_ste_mask(logits, patterns, temperature=1.0)

    assert patterns.shape == (70, 8)
    assert relaxed.shape == (2, 24)
    assert hard.shape == (2, 24)
    torch.testing.assert_close(
        relaxed.reshape(2, 3, 8).sum(dim=-1),
        torch.full((2, 3), 4.0),
        rtol=1e-5,
        atol=1e-5,
    )
    assert torch.equal(hard.reshape(2, 3, 8).sum(dim=-1), torch.full((2, 3), 4))


def test_subset70_hard_mask_keeps_current_subset_with_gap():
    mask = _topk_mask(torch.arange(32, dtype=torch.float32).reshape(2, 16))
    config = BackendConfig(name="eoq_joint1", eoq_mask_parameterization="subset70")
    assert config.eoq_mask_parameterization == "subset70"

    from obr_standalone.backends.eoq_joint1_core import _initial_subset_logits

    logits = _initial_subset_logits(mask, gap=6.0)
    hard = _subset_hard_mask(logits, _subset_patterns(logits.device, logits.dtype))

    assert torch.equal(hard, mask)


def test_scale_refit_does_not_increase_h_loss():
    torch.manual_seed(2)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(3, 16))
    scales = torch.full((3, 4), 0.25)
    target = mask.to(W.dtype) * W
    Q, codes = _quantize_nonzero(target, mask, scales, group_size=4)
    before = _h_loss(W, Q, H)

    _scales, refit = _scale_refit(W, H, mask, codes, scales, group_size=4, sweeps=2)
    after = _h_loss(W, refit, H)

    assert float(after.item()) <= float(before.item()) + 1e-5


def test_exact_delta_matches_pcg_on_small_system():
    torch.manual_seed(3)
    W = torch.randn(2, 8)
    H = _spd_matrix(8)
    mask = _topk_mask(torch.randn(2, 8))
    preconditioner_inv = resolve_preconditioner_inv(H, "jacobi")

    exact = _exact_delta_full(W, H, mask, progress_label="unit")
    pcg = _pcg_delta(
        W,
        H,
        mask,
        pcg_iters=64,
        preconditioner_inv=preconditioner_inv,
        row_batch_size=2,
    )

    torch.testing.assert_close(pcg, exact, rtol=1e-4, atol=1e-4)


def test_tensor_core_runs_without_exact_baseline():
    torch.manual_seed(4)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=16,
        eoq_steps=2,
        eoq_row_batch_size=2,
        eoq_logit_noise=0.0,
    )

    result = run_eoq_joint1_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        group_size=4,
        compute_exact_baseline=False,
    )

    assert result.weight.shape == W.shape
    assert result.stats["loss_initial_exact_nonzero_refit"] is None
    assert result.stats["active_zero_count"] == 0
    assert torch.isfinite(result.weight).all()


def test_tensor_core_can_finalize_best_trace():
    torch.manual_seed(5)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=16,
        eoq_steps=3,
        eoq_row_batch_size=2,
        eoq_logit_noise=0.0,
        eoq_trace_interval=1,
        eoq_trace_hard_eval=True,
        eoq_finalize_best_trace=True,
    )

    result = run_eoq_joint1_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        group_size=4,
        compute_exact_baseline=False,
    )

    assert len(result.stats["mask_trace"]) == 3
    assert result.stats["finalized_from_best_trace"] is True
    assert result.stats["best_trace_step"] is not None
    assert result.stats["best_step"] == result.stats["best_trace_step"]
    assert (
        abs(result.stats["loss_eoq_pcg_final_norm"] - result.stats["best_trace_hard_loss_norm"])
        <= 1e-8
    )


def test_tensor_core_runs_with_subset70_parameterization():
    torch.manual_seed(7)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=16,
        eoq_steps=2,
        eoq_row_batch_size=2,
        eoq_mask_parameterization="subset70",
        eoq_init_logit_gap=6.0,
        eoq_logit_noise=0.0,
        eoq_trace_interval=1,
        eoq_trace_hard_eval=True,
        eoq_finalize_best_trace=True,
    )

    result = run_eoq_joint1_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        group_size=4,
        compute_exact_baseline=False,
    )

    assert result.weight.shape == W.shape
    assert result.stats["mask_parameterization"] == "subset70"
    assert result.stats["active_zero_count"] == 0
    assert torch.isfinite(result.weight).all()


def test_oracle_subset_diagnostics_reports_alignment_metrics():
    torch.manual_seed(8)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.zeros_like(W)
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size=8)
    logits = torch.randn(2, 2, 70)

    stats = _oracle_subset_diagnostics(
        W,
        H,
        mask,
        delta,
        quantized,
        codes,
        scales,
        logits,
        mask_parameterization="subset70",
        group_size=8,
        row_batch_size=1,
        eps=1e-12,
        subset_temperature=1.0,
    )

    assert 0.0 <= stats["oracle_improvable_group_frac"] <= 1.0
    assert stats["oracle_best_gain_sum"] >= 0.0
    assert stats["oracle_current_delta_abs_max"] <= 1e-6
    assert stats["oracle_invariant_violation_frac"] == 0.0
    assert (
        stats["oracle_improvable_group_frac"]
        <= 1.0 - stats["oracle_top1_subset_is_current_frac"] + 1e-6
    )
    assert stats["oracle_model_rank_of_oracle_subset_mean"] >= 1.0
    assert 0.0 <= stats["oracle_model_prob_on_oracle_subset_mean"] <= 1.0


def test_tensor_core_runs_with_oracle_diagnostics():
    torch.manual_seed(9)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=16,
        eoq_steps=1,
        eoq_row_batch_size=2,
        eoq_mask_parameterization="subset70",
        eoq_init_logit_gap=6.0,
        eoq_logit_noise=0.0,
        eoq_trace_interval=1,
        eoq_trace_hard_eval=True,
        eoq_finalize_best_trace=True,
        eoq_oracle_diagnostics=True,
        eoq_oracle_row_batch_size=1,
    )

    result = run_eoq_joint1_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        group_size=8,
        compute_exact_baseline=False,
    )

    assert result.stats["oracle_diagnostics"] is True
    assert result.stats["oracle_best_gain_sum"] >= 0.0
    assert result.stats["oracle_best_gain_norm"] is not None


def test_tensor_core_runs_with_oracle_distill_objective():
    torch.manual_seed(10)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=16,
        eoq_steps=2,
        eoq_row_batch_size=2,
        eoq_mask_parameterization="subset70",
        eoq_objective="oracle_distill",
        eoq_lr_mask=0.02,
        eoq_lr_scale=0.0,
        eoq_init_logit_gap=6.0,
        eoq_logit_noise=0.0,
        eoq_trace_interval=1,
        eoq_trace_hard_eval=True,
        eoq_finalize_best_trace=True,
        eoq_oracle_distill_tau_start=0.1,
        eoq_oracle_distill_tau_end=0.1,
    )

    result = run_eoq_joint1_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        group_size=8,
        compute_exact_baseline=False,
    )

    last_trace = result.stats["mask_trace"][-1]
    assert result.stats["objective"] == "oracle_distill"
    assert result.stats["mask_parameterization"] == "subset70"
    assert "oracle_distill_mask_loss" in last_trace
    assert last_trace["oracle_distill_current_delta_abs_max"] <= 1e-6
    assert (
        last_trace["oracle_distill_improvable_group_frac"]
        <= 1.0 - last_trace["oracle_distill_current_is_oracle_frac"] + 1e-6
    )
    assert torch.isfinite(result.weight).all()


def _spd_matrix(size: int) -> torch.Tensor:
    base = torch.randn(size, size)
    return base @ base.t() + 0.1 * torch.eye(size)
