from __future__ import annotations

import torch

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


def _diagnose_rtn_quantization_diff() -> None:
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
    print("rtn restored_max_abs_diff", (restored - reference["restored"]).abs().max().item())
    print("rtn quantized_max_abs_diff", (quantized - reference["quantized"]).abs().max().item())
    print("rtn live_scale", live_quantizer.scale)
    print("rtn reference_scale", reference_quantizer.scale)
    print("rtn live_quantized", quantized)
    print("rtn reference_quantized", reference["quantized"])


def _run_all() -> None:
    for name in [
        "test_apply_obr_to_weight_matches_spinquant_reference_rtn",
        "test_apply_obr_to_weight_matches_spinquant_reference_gptq_branch",
        "test_pipeline_stats_use_token_count_not_window_count",
    ]:
        try:
            globals()[name]()
        except AssertionError:
            if name == "test_apply_obr_to_weight_matches_spinquant_reference_rtn":
                _diagnose_rtn_quantization_diff()
            raise
        print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
