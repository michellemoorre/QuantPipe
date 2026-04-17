from __future__ import annotations

import torch

from pipeline.quantization.qlip import _unpack_ptq_setup_result
from pipeline.sparsity.stats import ModuleActivationNormStats, ModuleSecondOrderStats
from pipeline.transforms.obr import LiveWeightsQuantizerView, apply_obr_to_weight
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


class _HistoricalBlockQuantizer:
    def __init__(self, *, bits: int, symmetric: bool, granularity: dict[str, int | str]) -> None:
        self.bits = bits
        self.symmetric = symmetric
        self.granularity = granularity
        self.maxq = torch.tensor(2 ** (bits - 1) - 1 if symmetric else 2**bits - 1)
        self.scale = torch.zeros(1, dtype=torch.float32)
        self.zero = torch.zeros(1, dtype=torch.float32)

    def fit(self, weight: torch.Tensor) -> None:
        xmin, xmax = self._resolve_weight_range(weight)
        xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
        scale = xmax / self.maxq.to(weight.device)
        zero = torch.zeros_like(scale)
        self.scale = scale.expand_as(weight).clone()
        self.zero = zero.expand_as(weight).clone()

    def quantize(self, values: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(values / self.scale), -(self.maxq + 1), self.maxq)
        return self.scale * q

    def quantize_row_subset(
        self,
        row_values: torch.Tensor,
        *,
        row_index: int,
        column_indices: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.scale[row_index].index_select(0, column_indices)
        q = torch.clamp(torch.round(row_values / scale), -(self.maxq + 1), self.maxq)
        return scale * q

    def quantize_column(self, column_values: torch.Tensor, *, column_index: int) -> torch.Tensor:
        scale = self.scale[:, column_index]
        q = torch.clamp(torch.round(column_values / scale), -(self.maxq + 1), self.maxq)
        return scale * q

    def _resolve_weight_range(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.granularity.get("type") != "block":
            raise NotImplementedError("historical quantizer test currently covers only block granularity")
        axis = int(self.granularity.get("axis", 0))
        block_size = int(self.granularity["block_size"])
        moved = weight.movedim(axis, 0)
        grouped = moved.reshape(moved.shape[0] // block_size, block_size, *moved.shape[1:])
        xmin = grouped.amin(dim=(1,), keepdim=True)
        xmax = grouped.amax(dim=(1,), keepdim=True)
        repeats = [1, block_size, *([1] * (grouped.ndim - 2))]
        xmin = xmin.repeat(*repeats).reshape(moved.shape).movedim(0, axis)
        xmax = xmax.repeat(*repeats).reshape(moved.shape).movedim(0, axis)
        return xmin, xmax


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
        weights_cfg={
            "type": "int",
            "n_bit": 4,
            "symmetric": True,
            "granularity": "per-channel",
        },
        weight_shape=weight_shape,
    )
    return quantizer, view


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
        obr_rtn=True,
        blocksize=4,
    )
    quantized = live_quantizer(restored)

    assert torch.allclose(restored, reference["restored"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(quantized, reference["quantized"], atol=1e-5, rtol=1e-5)


def test_apply_obr_to_weight_matches_spinquant_reference_gptq_branch() -> None:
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
        obr_rtn=False,
        blocksize=4,
    )

    _live_quantizer, view = _live_view(tuple(weight.shape))
    quantized = apply_obr_to_weight(
        dense_weight=weight,
        mask=reference["mask"].to(dtype=torch.bool),
        xtx=stats.H,
        quantizer=view,
        percdamp=0.01,
        obr_alpha=0.5,
        obr_rtn=False,
        blocksize=4,
    )

    assert torch.allclose(quantized, reference["quantized"], atol=1e-5, rtol=1e-5)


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


def test_live_qlip_block_axis0_matches_historical_local_quantizer() -> None:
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
        weights_cfg={
            "type": "int",
            "n_bit": 4,
            "symmetric": True,
            "granularity": granularity,
        },
        weight_shape=tuple(weight.shape),
    )
    view.fit(weight)

    historical = _HistoricalBlockQuantizer(bits=4, symmetric=True, granularity=granularity)
    historical.fit(weight)

    quantized_live = view.quantize(weight)
    quantized_historical = historical.quantize(weight)
    assert torch.allclose(quantized_live, quantized_historical, atol=1e-5, rtol=1e-5)

    column_indices = torch.tensor([0, 1, 2, 63, 64, 65, 127], dtype=torch.long)
    row_live = view.quantize_row_subset(weight[3, column_indices], row_index=3, column_indices=column_indices)
    row_historical = historical.quantize_row_subset(
        weight[3, column_indices],
        row_index=3,
        column_indices=column_indices,
    )
    assert torch.allclose(row_live, row_historical, atol=1e-5, rtol=1e-5)

    column_live = view.quantize_column(weight[:, 17], column_index=17)
    column_historical = historical.quantize_column(weight[:, 17], column_index=17)
    assert torch.allclose(column_live, column_historical, atol=1e-5, rtol=1e-5)


def _run_all() -> None:
    for name in [
        "test_apply_obr_to_weight_matches_spinquant_reference_rtn",
        "test_apply_obr_to_weight_matches_spinquant_reference_gptq_branch",
        "test_pipeline_stats_use_token_count_not_window_count",
        "test_live_qlip_block_axis0_matches_historical_local_quantizer",
    ]:
        globals()[name]()
        print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
