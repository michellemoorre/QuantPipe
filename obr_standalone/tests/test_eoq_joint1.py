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
from obr_standalone.backends.eoq_joint1_core import (
    _discrete_polish,
    _discrete_stationarity_diagnostics,
    _oracle_delta_loss_table,
    _oracle_subset_diagnostics,
    _oracle_teacher_distribution,
    _postquant_residual_diagnostics,
    _postquant_same_mask_polish,
    run_eoq_joint1_tensors,
)
from obr_standalone.backends.eoq_quality_core import run_eoq_quality_tensors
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


def test_oracle_target_modes_preserve_current_subset_invariant():
    torch.manual_seed(11)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.zeros_like(W)
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, _codes = _quantize_nonzero(target, mask, scales, group_size=8)

    for target_mode in ("raw", "postquant_diag", "postquant_block8"):
        delta_loss, current_idx, current_delta_abs_max, _linear, recode_stats = (
            _oracle_delta_loss_table(
                W,
                H,
                mask,
                delta,
                quantized,
                scales,
                group_size=8,
                target_mode=target_mode,
                include_recode_stats=True,
            )
        )
        min_delta, oracle_idx = torch.min(delta_loss, dim=-1)

        assert current_delta_abs_max <= 1e-6
        assert not bool(((min_delta < -1e-12) & (oracle_idx == current_idx)).any())
        assert recode_stats["oracle_swap_only_best_gain_sum"] >= 0.0
        assert recode_stats["oracle_same_mask_recode_gain_sum"] >= 0.0
        assert recode_stats["oracle_all_active_recode_best_gain_sum"] >= 0.0


def test_block8_oracle_matches_diag_oracle_for_diagonal_hessian():
    torch.manual_seed(12)
    W = torch.randn(2, 16)
    diag = torch.linspace(0.5, 2.0, 16)
    H = torch.diag(diag)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.zeros_like(W)
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, _codes = _quantize_nonzero(target, mask, scales, group_size=8)

    diag_loss, diag_current, diag_current_abs, _diag_linear, _diag_stats = (
        _oracle_delta_loss_table(
            W,
            H,
            mask,
            delta,
            quantized,
            scales,
            group_size=8,
            target_mode="postquant_diag",
        )
    )
    block_loss, block_current, block_current_abs, _block_linear, _block_stats = (
        _oracle_delta_loss_table(
            W,
            H,
            mask,
            delta,
            quantized,
            scales,
            group_size=8,
            target_mode="postquant_block8",
        )
    )

    torch.testing.assert_close(block_loss, diag_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(block_current.float(), diag_current.float())
    assert block_current_abs <= 1e-6
    assert diag_current_abs <= 1e-6


def test_postquant_residual_diagnostics_are_finite():
    torch.manual_seed(15)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.randn_like(W) * mask.to(dtype=W.dtype) * 0.01
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * (W + delta)
    quantized, _codes = _quantize_nonzero(target, mask, scales, group_size=8)

    stats = _postquant_residual_diagnostics(W, H, mask, delta, quantized)

    for key in (
        "postquant_residual_full_norm",
        "postquant_obr_foc_ratio",
        "postquant_active_residual_ratio",
        "postquant_mismatch_ratio",
    ):
        assert torch.isfinite(torch.tensor(stats[key]))
        assert stats[key] >= 0.0


def test_postquant_same_mask_polish_does_not_increase_h_loss_when_accepted():
    torch.manual_seed(16)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size=8)
    before = float(_h_loss(W, quantized, H).item())

    polished, polished_codes, _polished_scales, after, stats = _postquant_same_mask_polish(
        W,
        H,
        mask,
        quantized,
        codes,
        scales,
        group_size=8,
        mode="postquant_diag_same_mask",
        steps=1,
        scale_refit_sweeps=2,
        accept_if_improves=True,
    )

    assert after <= before + 1e-6
    assert stats["postquant_polish_accepted_steps"] in {0, 1}
    assert 0.0 <= stats["postquant_polish_active_code_changed_frac"] <= 1.0
    assert not bool((polished_codes[mask] == 0).any())
    assert torch.isfinite(polished).all()


def test_postquant_block8_polish_matches_diag_polish_for_diagonal_hessian():
    torch.manual_seed(17)
    W = torch.randn(2, 16)
    H = torch.diag(torch.linspace(0.5, 2.0, 16))
    mask = _topk_mask(torch.randn(2, 16))
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size=8)

    diag = _postquant_same_mask_polish(
        W,
        H,
        mask,
        quantized,
        codes,
        scales,
        group_size=8,
        mode="postquant_diag_same_mask",
        steps=1,
        scale_refit_sweeps=1,
        accept_if_improves=True,
    )
    block8 = _postquant_same_mask_polish(
        W,
        H,
        mask,
        quantized,
        codes,
        scales,
        group_size=8,
        mode="postquant_block8_same_mask",
        steps=1,
        scale_refit_sweeps=1,
        accept_if_improves=True,
    )

    torch.testing.assert_close(block8[0], diag[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(block8[1], diag[1], rtol=1e-5, atol=1e-5)
    assert abs(block8[3] - diag[3]) <= 1e-5


def test_discrete_stationarity_diagnostics_report_kkt_metrics():
    torch.manual_seed(19)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.zeros_like(W)
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size=8)
    reference = float(_h_loss(W, torch.zeros_like(W), H).item())

    stats = _discrete_stationarity_diagnostics(
        W,
        H,
        mask,
        delta,
        quantized,
        codes,
        scales,
        group_size=8,
        row_batch_size=1,
        reference_zero_loss=reference,
        support_target_mode="postquant_block8",
    )

    assert 0.0 <= stats["scale_projection_ratio_to_active"]
    assert 0.0 <= stats["active_code_improvable_frac"] <= 1.0
    assert 0.0 <= stats["fixed_mask_block_code_improvable_frac"] <= 1.0
    assert 0.0 <= stats["support70_improvable_group_frac"] <= 1.0
    assert stats["active_code_best_gain_norm"] >= 0.0
    assert stats["fixed_mask_block_code_gain_norm"] >= 0.0
    assert stats["support70_best_gain_norm"] >= 0.0


def test_discrete_code_block_polish_does_not_increase_h_loss_when_accepted():
    torch.manual_seed(20)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.zeros_like(W)
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size=8)
    before = float(_h_loss(W, quantized, H).item())

    _mask, polished, polished_codes, _scales, after, stats = _discrete_polish(
        W,
        H,
        mask,
        delta,
        quantized,
        codes,
        scales,
        group_size=8,
        mode="code_block",
        rounds=1,
        row_batch_size=1,
        budget_frac=1.0,
        scale_refit_sweeps=1,
        support_target_mode="postquant_block8",
        accept_if_improves=True,
    )

    assert after <= before + 1e-6
    assert stats["discrete_polish_accepted_blocks"] >= 0
    assert not bool((polished_codes[_mask] == 0).any())
    assert torch.isfinite(polished).all()


def test_discrete_support70_polish_keeps_four_per_eight_and_nonzero_codes():
    torch.manual_seed(21)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.zeros_like(W)
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size=8)
    before = float(_h_loss(W, quantized, H).item())

    polished_mask, polished, polished_codes, _scales, after, stats = _discrete_polish(
        W,
        H,
        mask,
        delta,
        quantized,
        codes,
        scales,
        group_size=8,
        mode="support70",
        rounds=1,
        row_batch_size=1,
        budget_frac=1.0,
        scale_refit_sweeps=1,
        support_target_mode="postquant_block8",
        accept_if_improves=True,
    )

    assert after <= before + 1e-6
    assert torch.equal(
        polished_mask.reshape(2, 2, 8).sum(dim=-1),
        torch.full((2, 2), 4),
    )
    assert not bool((polished_codes[polished_mask] == 0).any())
    assert stats["discrete_polish_mode"] == "support70"
    assert torch.isfinite(polished).all()


def test_discrete_support70_polish_can_skip_scale_refit():
    torch.manual_seed(32)
    W = torch.randn(2, 16)
    H = _spd_matrix(16)
    mask = _topk_mask(torch.randn(2, 16))
    delta = torch.zeros_like(W)
    scales = torch.full((2, 2), 0.25)
    target = mask.to(W.dtype) * W
    quantized, codes = _quantize_nonzero(target, mask, scales, group_size=8)
    before = float(_h_loss(W, quantized, H).item())

    polished_mask, polished, polished_codes, polished_scales, after, stats = _discrete_polish(
        W,
        H,
        mask,
        delta,
        quantized,
        codes,
        scales,
        group_size=8,
        mode="support70",
        rounds=1,
        row_batch_size=1,
        budget_frac=0.5,
        scale_refit_sweeps=0,
        support_target_mode="postquant_block8",
        accept_if_improves=True,
        eps=1e-12,
    )

    assert after <= before + 1e-6
    assert stats["discrete_polish_scale_refit_sweeps"] == 0
    assert torch.equal(polished_scales, scales)
    assert torch.equal(
        polished_mask.reshape(2, 2, 8).sum(dim=-1),
        torch.full((2, 2), 4),
    )
    assert not bool((polished_codes[polished_mask] == 0).any())
    assert torch.isfinite(polished).all()


def test_mirror_teacher_preserves_model_when_gains_are_flat():
    torch.manual_seed(13)
    logits = torch.randn(2, 3, 70)
    delta_loss = torch.zeros_like(logits)

    teacher, stats = _oracle_teacher_distribution(
        delta_loss,
        logits,
        teacher_mode="mirror_normalized",
        oracle_tau=0.2,
        model_tau=1.0,
    )
    model_probs = torch.softmax(logits, dim=-1)

    torch.testing.assert_close(teacher, model_probs, rtol=1e-5, atol=1e-5)
    assert stats["oracle_teacher_kl_from_model"] <= 1e-6
    assert stats["oracle_teacher_top1_changed_frac"] == 0.0


def test_mirror_teacher_shifts_toward_high_gain_subset():
    logits = torch.zeros(1, 1, 70)
    delta_loss = torch.zeros_like(logits)
    delta_loss[..., 7] = -10.0

    teacher, stats = _oracle_teacher_distribution(
        delta_loss,
        logits,
        teacher_mode="mirror_normalized",
        oracle_tau=0.2,
        model_tau=1.0,
    )

    assert int(teacher.argmax(dim=-1).item()) == 7
    assert stats["oracle_teacher_kl_from_model"] > 0.0
    assert stats["oracle_teacher_top1_changed_frac"] == 1.0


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


def test_tensor_core_runs_with_block8_mirror_oracle_distill():
    torch.manual_seed(14)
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
        eoq_lr_scale=0.01,
        eoq_init_logit_gap=2.0,
        eoq_logit_noise=0.0,
        eoq_trace_interval=1,
        eoq_trace_hard_eval=True,
        eoq_finalize_best_trace=True,
        eoq_oracle_distill_tau_start=0.2,
        eoq_oracle_distill_tau_end=0.2,
        eoq_oracle_distill_scale_loss_weight=1.0,
        eoq_oracle_target_mode="postquant_block8",
        eoq_oracle_teacher_mode="mirror_normalized",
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

    last_trace = result.stats["mask_trace"][-1]
    assert result.stats["oracle_target_mode"] == "postquant_block8"
    assert result.stats["oracle_teacher_mode"] == "mirror_normalized"
    assert result.stats["oracle_swap_only_best_gain_norm"] is not None
    assert "oracle_teacher_kl_from_model" in last_trace
    assert "oracle_teacher_top1_changed_frac" in last_trace
    assert torch.isfinite(result.weight).all()


def test_tensor_core_runs_with_postquant_polish_and_diagnostics():
    torch.manual_seed(18)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=16,
        eoq_steps=0,
        eoq_logit_noise=0.0,
        eoq_postquant_diagnostics=True,
        eoq_postquant_polish_mode="postquant_block8_same_mask",
        eoq_postquant_polish_steps=1,
        eoq_postquant_polish_accept=True,
    )

    result = run_eoq_joint1_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        group_size=8,
        compute_exact_baseline=False,
    )

    assert result.stats["postquant_diagnostics"] is True
    assert result.stats["postquant_polish_mode"] == "postquant_block8_same_mask"
    assert result.stats["postquant_polish_accepted_steps"] in {0, 1}
    assert result.stats["postquant_active_residual_ratio"] >= 0.0
    assert result.stats["postquant_mismatch_ratio"] >= 0.0
    assert result.stats["active_zero_count"] == 0
    assert torch.isfinite(result.weight).all()


def test_tensor_core_runs_with_discrete_diagnostics_and_polish():
    torch.manual_seed(22)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=16,
        eoq_steps=0,
        eoq_logit_noise=0.0,
        eoq_discrete_diagnostics=True,
        eoq_discrete_diagnostics_row_batch_size=1,
        eoq_discrete_polish_mode="code_then_support",
        eoq_discrete_polish_rounds=1,
        eoq_discrete_polish_budget_frac=0.25,
        eoq_discrete_polish_accept=True,
    )

    result = run_eoq_joint1_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        group_size=8,
        compute_exact_baseline=False,
    )

    assert result.stats["discrete_diagnostics"] is True
    assert result.stats["discrete_polish_mode"] == "code_then_support"
    assert result.stats["active_code_best_gain_norm"] >= 0.0
    assert result.stats["fixed_mask_block_code_gain_norm"] >= 0.0
    assert result.stats["support70_best_gain_norm"] >= 0.0
    assert result.stats["active_zero_count"] == 0
    assert torch.isfinite(result.weight).all()


def test_quality_oracle_runs_with_subset70_and_adaround():
    torch.manual_seed(23)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=8,
        pcg_preconditioner="jacobi",
        row_batch_size=2,
    )

    result = run_eoq_quality_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        quality_config={
            "steps": 2,
            "train_pcg_iters": 2,
            "final_pcg_iters": 8,
            "row_batch_size": 2,
            "scale_refit_sweeps": 1,
            "trace_interval": 1,
            "top_c": 2,
            "use_adaround": True,
            "logit_noise": 0.0,
        },
        group_size=8,
        compute_exact_baseline=False,
    )

    assert result.weight.shape == W.shape
    assert result.stats["backend"] == "eoq_quality"
    assert result.stats["objective"] == "quality_oracle"
    assert result.stats["mask_parameterization"] == "subset70"
    assert result.stats["quality_use_adaround"] is True
    assert result.stats["quality_train_scales"] is True
    assert result.stats["quality_top_c"] == 2
    assert result.stats["active_zero_count"] == 0
    assert result.stats["quality_pcg_residual_final"] >= 0.0
    assert torch.isfinite(result.weight).all()


def test_quality_oracle_can_train_mask_logits_only():
    torch.manual_seed(29)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=4,
        pcg_preconditioner="jacobi",
        row_batch_size=2,
    )

    result = run_eoq_quality_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        quality_config={
            "steps": 2,
            "train_scales": False,
            "use_adaround": False,
            "train_pcg_iters": 2,
            "final_pcg_iters": 4,
            "row_batch_size": 2,
            "scale_refit_sweeps": 1,
            "trace_interval": 1,
            "top_c": 1,
            "init_logit_gap": 1.0,
            "logit_noise": 0.0,
        },
        group_size=8,
        compute_exact_baseline=False,
    )

    assert result.weight.shape == W.shape
    assert result.stats["quality_use_adaround"] is False
    assert result.stats["quality_train_scales"] is False
    assert result.stats["active_zero_count"] == 0
    assert torch.isfinite(result.weight).all()


def test_quality_oracle_can_optimize_local_kl_objective():
    torch.manual_seed(31)
    W = torch.randn(3, 16)
    H = _spd_matrix(16)
    X = torch.randn(11, 16)
    scaler_row = torch.ones(16)
    config = BackendConfig(
        name="eoq_joint1",
        pcg_iters=4,
        pcg_preconditioner="jacobi",
        row_batch_size=2,
    )

    result = run_eoq_quality_tensors(
        weight=W,
        hessian=H,
        scaler_row=scaler_row,
        backend_config=config,
        quality_config={
            "steps": 2,
            "objective": "local_kl",
            "train_scales": False,
            "use_adaround": False,
            "train_pcg_iters": 2,
            "final_pcg_iters": 4,
            "row_batch_size": 2,
            "scale_refit_sweeps": 1,
            "trace_interval": 1,
            "top_c": 2,
            "local_kl_batch_tokens": 5,
            "local_kl_temperature": 1.0,
            "init_logit_gap": 1.0,
            "logit_noise": 0.0,
        },
        group_size=8,
        compute_exact_baseline=False,
        local_output_inputs=X,
    )

    assert result.weight.shape == W.shape
    assert result.stats["quality_objective"] == "local_kl"
    assert result.stats["quality_local_kl_tokens"] == X.shape[0]
    assert result.stats["quality_local_kl_final"] >= 0.0
    assert result.stats["quality_objective_loss_final"] >= 0.0
    assert result.stats["active_zero_count"] == 0
    assert torch.isfinite(result.weight).all()


def _spd_matrix(size: int) -> torch.Tensor:
    base = torch.randn(size, size)
    return base @ base.t() + 0.1 * torch.eye(size)
