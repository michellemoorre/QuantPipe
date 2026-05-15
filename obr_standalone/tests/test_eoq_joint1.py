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
    _topk_mask,
)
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


def _spd_matrix(size: int) -> torch.Tensor:
    base = torch.randn(size, size)
    return base @ base.t() + 0.1 * torch.eye(size)
