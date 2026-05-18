from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from obr_standalone.obr import OBRWrapper
from pipeline.steps.obr import (
    _collect_obr_qep_reference_cache,
    _collate_obr_layer_samples,
    _run_standalone_group,
)


@dataclass(frozen=True)
class _Sample:
    hidden_state: torch.Tensor
    args_tail: tuple[Any, ...]
    kwargs: dict[str, Any]
    position_embeddings_by_type: dict[str, Any]
    attention_mask_by_type: dict[str, Any]
    per_layer_inputs: torch.Tensor | None


def test_obr_collate_batches_hidden_state_but_reuses_identical_metadata():
    pos = torch.randn(5, 3)
    samples = [
        _Sample(
            hidden_state=torch.full((5, 4), float(index)),
            args_tail=(),
            kwargs={},
            position_embeddings_by_type={"full_attention": pos},
            attention_mask_by_type={},
            per_layer_inputs=torch.full((5, 2), float(index + 1)),
        )
        for index in range(2)
    ]

    batch = _collate_obr_layer_samples(samples)

    assert batch.hidden_state.shape == (2, 5, 4)
    assert batch.per_layer_inputs is not None
    assert batch.per_layer_inputs.shape == (2, 5, 2)
    assert batch.position_embeddings_by_type["full_attention"].shape == (5, 3)
    torch.testing.assert_close(batch.position_embeddings_by_type["full_attention"], pos)


def test_obr_collate_batches_leading_singleton_metadata():
    samples = [
        _Sample(
            hidden_state=torch.full((1, 5, 4), float(index)),
            args_tail=(),
            kwargs={},
            position_embeddings_by_type={
                "full_attention": torch.full((1, 5, 3), float(index))
            },
            attention_mask_by_type={},
            per_layer_inputs=None,
        )
        for index in range(2)
    ]

    batch = _collate_obr_layer_samples(samples)

    assert batch.hidden_state.shape == (2, 5, 4)
    assert batch.position_embeddings_by_type["full_attention"].shape == (2, 5, 3)


class _TinyLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Linear(4, 4, bias=False)
        self.b = torch.nn.Linear(4, 3, bias=False)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.b(torch.relu(self.a(hidden_state)))


def test_obr_group_batched_collect_matches_serial_with_qep():
    torch.manual_seed(123)
    layer = _TinyLayer()
    reference_layer = _TinyLayer()
    reference_layer.load_state_dict(layer.state_dict())
    with torch.no_grad():
        reference_layer.a.weight.add_(0.05)

    samples = [
        _Sample(
            hidden_state=torch.randn(5, 4) + index,
            args_tail=(),
            kwargs={},
            position_embeddings_by_type={},
            attention_mask_by_type={},
            per_layer_inputs=None,
        )
        for index in range(3)
    ]

    def run(batch_size: int) -> dict[str, dict[str, torch.Tensor | int]]:
        captured: dict[str, dict[str, torch.Tensor | int]] = {}

        def backend_runner(wrapper: OBRWrapper, _backend: Any, **_kwargs: Any) -> None:
            captured[str(wrapper.name)] = {
                "nsamples": int(wrapper.nsamples),
                "H": wrapper.H.detach().clone(),
                "scaler_row": wrapper.scaler_row.detach().clone(),
                "qep_cross": wrapper.qep_cross.detach().clone(),
            }

        _run_standalone_group(
            layer=layer,
            reference_layer=reference_layer,
            qep_reference_cache=None,
            layer_prefix="model.layers.0",
            layer_index=0,
            relative_names=["a", "b"],
            group_index=0,
            samples=samples,
            decoder_parent=SimpleNamespace(),
            device="cpu",
            standalone_config=SimpleNamespace(backend=SimpleNamespace(name="noop")),
            backend_runner=backend_runner,
            wrapper_cls=OBRWrapper,
            resolve_module=lambda module, name: getattr(module, name),
            configure_weight_quantizer=lambda _config, _name: None,
            module_weight_spec=lambda _config, _name: {},
            obr_kwargs=lambda _config: {},
            forward_layer_sample=lambda module, sample, **_kwargs: module(sample.hidden_state),
            sync_device=lambda _device: None,
            cleanup_memory=lambda: None,
            profile_stdout=False,
            collect_batch_size=batch_size,
            gsq_config=None,
            external_masks=None,
        )
        return captured

    serial = run(batch_size=1)
    batched = run(batch_size=2)

    assert serial.keys() == batched.keys()
    for name in serial:
        assert serial[name]["nsamples"] == batched[name]["nsamples"] == len(samples)
        torch.testing.assert_close(serial[name]["H"], batched[name]["H"])
        torch.testing.assert_close(serial[name]["scaler_row"], batched[name]["scaler_row"])
        torch.testing.assert_close(serial[name]["qep_cross"], batched[name]["qep_cross"])


def test_obr_group_cached_qep_reference_matches_inline_reference():
    torch.manual_seed(124)
    layer = _TinyLayer()
    reference_layer = _TinyLayer()
    reference_layer.load_state_dict(layer.state_dict())
    with torch.no_grad():
        reference_layer.a.weight.add_(0.05)

    samples = [
        _Sample(
            hidden_state=torch.randn(5, 4) + index,
            args_tail=(),
            kwargs={},
            position_embeddings_by_type={},
            attention_mask_by_type={},
            per_layer_inputs=None,
        )
        for index in range(4)
    ]

    def forward_layer_sample(module: torch.nn.Module, sample: _Sample, **_kwargs: Any) -> Any:
        return module(sample.hidden_state)

    cache, cache_meta = _collect_obr_qep_reference_cache(
        reference_layer=reference_layer,
        layer_prefix="model.layers.0",
        layer_index=0,
        selected_groups=[(0, ["a", "b"])],
        samples=samples,
        decoder_parent=SimpleNamespace(),
        device="cpu",
        cache_device="cpu",
        collect_batch_size=2,
        max_bytes=10_000_000,
        resolve_module=lambda module, name: getattr(module, name),
        forward_layer_sample=forward_layer_sample,
        sync_device=lambda _device: None,
    )
    assert cache is not None
    assert cache_meta["enabled"] is True

    def run(qep_reference_cache: dict[str, list[Any]] | None) -> dict[str, dict[str, torch.Tensor | int]]:
        captured: dict[str, dict[str, torch.Tensor | int]] = {}

        def backend_runner(wrapper: OBRWrapper, _backend: Any, **_kwargs: Any) -> None:
            captured[str(wrapper.name)] = {
                "nsamples": int(wrapper.nsamples),
                "H": wrapper.H.detach().clone(),
                "scaler_row": wrapper.scaler_row.detach().clone(),
                "qep_cross": wrapper.qep_cross.detach().clone(),
            }

        _run_standalone_group(
            layer=layer,
            reference_layer=reference_layer,
            qep_reference_cache=qep_reference_cache,
            layer_prefix="model.layers.0",
            layer_index=0,
            relative_names=["a", "b"],
            group_index=0,
            samples=samples,
            decoder_parent=SimpleNamespace(),
            device="cpu",
            standalone_config=SimpleNamespace(backend=SimpleNamespace(name="noop")),
            backend_runner=backend_runner,
            wrapper_cls=OBRWrapper,
            resolve_module=lambda module, name: getattr(module, name),
            configure_weight_quantizer=lambda _config, _name: None,
            module_weight_spec=lambda _config, _name: {},
            obr_kwargs=lambda _config: {},
            forward_layer_sample=forward_layer_sample,
            sync_device=lambda _device: None,
            cleanup_memory=lambda: None,
            profile_stdout=False,
            collect_batch_size=2,
            gsq_config=None,
            external_masks=None,
        )
        return captured

    inline = run(qep_reference_cache=None)
    cached = run(qep_reference_cache=cache)

    assert inline.keys() == cached.keys()
    for name in inline:
        assert inline[name]["nsamples"] == cached[name]["nsamples"] == len(samples)
        torch.testing.assert_close(inline[name]["H"], cached[name]["H"])
        torch.testing.assert_close(inline[name]["scaler_row"], cached[name]["scaler_row"])
        torch.testing.assert_close(inline[name]["qep_cross"], cached[name]["qep_cross"])
