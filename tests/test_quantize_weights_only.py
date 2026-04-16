from __future__ import annotations

import torch

from pipeline.quantization.qlip import _resolve_activation_config
from pipeline.quantization.qlip import _unpack_ptq_setup_result
from pipeline.steps.quantize import _make_manager_param_groups


def test_resolve_activation_config_uses_stub_when_activations_are_omitted() -> None:
    cfg = _resolve_activation_config(
        {
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
        }
    )

    assert cfg["type"] == "int"
    assert cfg["n_bit"] == 32
    assert cfg["symmetric"] is True
    assert cfg["granularity"] == "per-batch"


def test_unpack_ptq_setup_result_keeps_returned_param_groups() -> None:
    manager = type("QuantizationManager", (), {})()
    model = object()
    param_groups = {"scales": [torch.nn.Parameter(torch.ones(1))]}

    unpacked_model, unpacked_manager, unpacked_groups = _unpack_ptq_setup_result(
        object(),
        (model, manager, param_groups),
    )

    assert unpacked_model is model
    assert unpacked_manager is manager
    assert unpacked_groups is param_groups


def test_make_manager_param_groups_accepts_mapping_shape() -> None:
    weight = torch.nn.Parameter(torch.ones(1))
    scale = torch.nn.Parameter(torch.zeros(1))

    class DummyManager:
        def make_param_groups(self, model: object) -> dict[str, list[torch.nn.Parameter]]:
            return {
                "params": [weight],
                "scales": [scale],
                "offsets": [],
            }

    groups = _make_manager_param_groups(DummyManager(), object())

    assert len(groups) == 2
    assert groups[0]["name"] == "params"
    assert groups[0]["params"] == [weight]
    assert groups[1]["name"] == "scales"
    assert groups[1]["params"] == [scale]
