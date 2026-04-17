from __future__ import annotations

import torch

from pipeline.quantization.qlip import _unpack_ptq_setup_result
from pipeline.sparsity.stats import ModuleActivationNormStats, ModuleSecondOrderStats
from pipeline.transforms.obr import (
    LiveWeightsQuantizerView,
    apply_obr_to_weight,
    prepare_xtx_inverse_cholesky,
    solve_spd,
)
from tests.reference.obr_spinquant_reference import (
    ReferenceObrStats,
    ReferenceWeightQuantizer,
    reference_optimal_brain_restoration,
)


class _TinyLinear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(out_features, in_features))


class ReferenceLiveQuantizer:
    def __init__(self, *, bits: int = 4, symmetric: bool = True) -> None:
        self.reference = ReferenceWeightQuantizer()
        self.reference.configure(bits, perchannel=True, sym=symmetric)
        self.scale = torch.zeros(1, dtype=torch.float32)
        self.offset = torch.zeros(1, dtype=torch.float32)
        self.enabled = False

    def enable(self, value: bool) -> None:
        self.enabled = bool(value)

    def init_scale_offset(self, weight: torch.Tensor) -> None:
        self.reference.find_params(weight.to(dtype=torch.float32))
        self.scale = self.reference.scale.detach().clone()
        self.offset = torch.zeros_like(self.scale)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "scale": self.scale.clone(),
            "offset": self.offset.clone(),
        }

    def __call__(self, weight: torch.Tensor) -> torch.Tensor:
        return self.reference.quantize(weight)


class _TinyBlockLinear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(128, 64, bias=False)


def _toy_weight() -> torch.Tensor:
    return torch.tensor(
        [
            [1.20, -0.85, 0.35, 0.95, -0.60, 0.42, 1.05, -1.15],
            [-0.55, 0.70, 1.10, -1.30, 0.48, -0.92, 0.65, 0.88],
            [0.33, -1.05, 0.77, 0.58, -0.44, 1.18, -0.73, 0.29],
        ],
        dtype=torch.float32,
    )


def _toy_activations() -> torch.Tensor:
    return torch.tensor(
        [
            [
                [0.15, -0.82, 0.55, 0.73, -0.44, 0.27, 1.12, -0.31],
                [-0.21, 0.34, 0.91, -0.66, 0.52, -0.11, 0.48, 0.64],
                [0.72, -0.58, 0.14, 0.88, -0.35, 0.94, -0.27, 0.41],
            ],
            [
                [-0.65, 0.29, 0.47, -0.92, 0.31, -0.77, 0.85, 0.16],
                [0.58, -0.13, 0.69, 0.22, -0.91, 0.37, -0.49, 1.03],
                [-0.17, 0.95, -0.24, 0.61, 0.28, -0.53, 0.74, -0.68],
            ],
        ],
        dtype=torch.float32,
    )


def _reference_stats() -> ReferenceObrStats:
    stats = ReferenceObrStats(columns=8)
    stats.add_batch(_toy_activations())
    return stats


def _live_view(weight_shape: tuple[int, ...]) -> tuple[ReferenceLiveQuantizer, LiveWeightsQuantizerView]:
    quantizer = ReferenceLiveQuantizer(bits=4, symmetric=True)
    view = LiveWeightsQuantizerView(
        quantizer=quantizer,
        weight_shape=weight_shape,
    )
    return quantizer, view


def _pruning_only_restoration(
    *,
    weight: torch.Tensor,
    mask: torch.Tensor,
    xtx: torch.Tensor,
    percdamp: float,
) -> torch.Tensor:
    weight = weight.clone().to(dtype=torch.float32)
    mask = mask.to(dtype=torch.bool)
    xtx_damped, _ = prepare_xtx_inverse_cholesky(xtx, percdamp=percdamp)
    sparse_weight = weight * mask.to(dtype=weight.dtype)
    delta = torch.zeros_like(weight)

    for row_idx in range(weight.shape[0]):
        mask_row = mask[row_idx]
        retained = torch.nonzero(mask_row, as_tuple=False).squeeze(1)
        evicted = torch.nonzero(~mask_row, as_tuple=False).squeeze(1)
        if retained.numel() == 0 or evicted.numel() == 0:
            continue

        h_ii = xtx_damped.index_select(0, retained).index_select(1, retained)
        h_iz = xtx_damped.index_select(0, retained).index_select(1, evicted)
        w_z = weight[row_idx].index_select(0, evicted)
        delta_row = solve_spd(h_ii, h_iz.matmul(w_z))
        delta[row_idx].index_copy_(0, retained, delta_row)

    return sparse_weight + delta


def test_apply_obr_to_weight_matches_spinquant_reference_rtn() -> None:
    weight = _toy_weight()
    stats = _reference_stats()
    reference_quantizer = ReferenceWeightQuantizer()
    reference_quantizer.configure(4, perchannel=True, sym=True)
    reference = reference_optimal_brain_restoration(
        weight=weight,
        xtx=stats.H,
        scaler_row=stats.scaler_row,
        quantizer=reference_quantizer,
        percdamp=0.01,
        prune_n=2,
        prune_m=4,
        obr_alpha=0.5,
        obr_rtn=True,
        blocksize=4,
    )

    live_quantizer, view = _live_view(tuple(weight.shape))
    restored = apply_obr_to_weight(
        dense_weight=weight,
        mask=reference["mask"].to(dtype=torch.bool),
        xtx=stats.H,
        quantizer=view,
        percdamp=0.01,
        obr_alpha=0.5,
        quantization_correction=True,
        blocksize=4,
    )
    quantized = live_quantizer(restored)

    assert torch.allclose(restored, reference["restored"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(quantized, reference["quantized"], atol=1e-5, rtol=1e-5)


def test_apply_obr_to_weight_matches_spinquant_reference_restoration_only() -> None:
    weight = _toy_weight()
    stats = _reference_stats()
    reference_quantizer = ReferenceWeightQuantizer()
    reference_quantizer.configure(4, perchannel=True, sym=True)
    reference = reference_optimal_brain_restoration(
        weight=weight,
        xtx=stats.H,
        scaler_row=stats.scaler_row,
        quantizer=reference_quantizer,
        percdamp=0.01,
        prune_n=2,
        prune_m=4,
        obr_alpha=0.5,
        obr_rtn=True,
        blocksize=4,
    )

    _live_quantizer, view = _live_view(tuple(weight.shape))
    restored = apply_obr_to_weight(
        dense_weight=weight,
        mask=reference["mask"].to(dtype=torch.bool),
        xtx=stats.H,
        quantizer=view,
        percdamp=0.01,
        obr_alpha=0.5,
        quantization_correction=False,
        blocksize=4,
    )

    expected_restored = _pruning_only_restoration(
        weight=weight,
        mask=reference["mask"].to(dtype=torch.bool),
        xtx=stats.H,
        percdamp=0.01,
    )
    assert torch.allclose(restored, expected_restored, atol=1e-5, rtol=1e-5)


def test_pipeline_stats_use_token_count_not_window_count() -> None:
    layer = _TinyLinear(in_features=8, out_features=3)
    second_order = ModuleSecondOrderStats(layer)
    activation = ModuleActivationNormStats(layer)
    reference = ReferenceObrStats(columns=8)
    batch = _toy_activations()

    second_order.add_batch(batch)
    activation.add_batch(batch)
    reference.add_batch(batch)

    assert second_order.nsamples == 6
    assert activation.nsamples == 6
    assert reference.nsamples == 2
    assert not torch.allclose(second_order.xtx, reference.H)
    assert not torch.allclose(activation.activation_norms, reference.scaler_row.sqrt())


def test_live_qlip_block_axis0_subset_queries_match_full_blackbox_quantization() -> None:
    from qlip_algorithms.quantization.post_training_quantization import PostTrainingQuantization

    granularity = {"type": "block", "axis": 0, "block_size": 64}
    model = _TinyBlockLinear()
    setup_result = PostTrainingQuantization.setup_model(
        model=model,
        weights_scheme={"type": "int", "n_bit": 4, "symmetric": True},
        weights_granularity=granularity,
        activations_scheme={"type": "int", "n_bit": 32, "symmetric": True},
        activations_granularity="per-batch",
        quantization_mode="dynamic",
        calibration_iterations=0,
        inplace=True,
        modules_types=(torch.nn.Linear,),
        except_layers=[],
    )
    configured_model, _manager, _param_groups = _unpack_ptq_setup_result(model, setup_result)
    PostTrainingQuantization.configure_model(configured_model)

    weight = torch.randn(64, 128, dtype=torch.float32)
    view = LiveWeightsQuantizerView(
        quantizer=configured_model.linear.weights_quantizer,
        weight_shape=tuple(weight.shape),
    )
    view.fit(weight)

    quantized_live = view.quantize(weight)

    column_indices = torch.tensor([0, 1, 2, 63, 64, 65, 127], dtype=torch.long)
    row_live = view.quantize_row_subset(weight[3, column_indices], row_index=3, column_indices=column_indices)
    row_expected = quantized_live[3].index_select(0, column_indices)
    assert torch.allclose(row_live, row_expected, atol=1e-5, rtol=1e-5)

    column_live = view.quantize_column(weight[:, 17], column_index=17)
    column_expected = quantized_live[:, 17]
    assert torch.allclose(column_live, column_expected, atol=1e-5, rtol=1e-5)


def _run_all() -> None:
    for name in [
        "test_apply_obr_to_weight_matches_spinquant_reference_rtn",
        "test_apply_obr_to_weight_matches_spinquant_reference_restoration_only",
        "test_pipeline_stats_use_token_count_not_window_count",
        "test_live_qlip_block_axis0_subset_queries_match_full_blackbox_quantization",
    ]:
        globals()[name]()
        print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
