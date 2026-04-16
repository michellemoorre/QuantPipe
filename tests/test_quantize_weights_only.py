from __future__ import annotations

import torch

from pipeline.quantization.qlip import build_rotate_aware_ptq_groups
from pipeline.quantization.qlip import requires_qlip_calibration
from pipeline.quantization.qlip import _resolve_activation_config
from pipeline.quantization.qlip import _resolve_down_proj_activations_granularity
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


class _DummySelfAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8, bias=False)
        self.o_proj = torch.nn.Linear(8, 8, bias=False)


class _DummyMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down_proj = torch.nn.Linear(12, 8, bias=False)


class _DummyLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _DummySelfAttention()
        self.mlp = _DummyMLP()


class _DummyInnerModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_DummyLayer()])


class _DummyLlama(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _DummyInnerModel()
        self.lm_head = torch.nn.Linear(8, 8, bias=False)
        self.config = type(
            "Config",
            (),
            {
                "hidden_size": 8,
                "num_attention_heads": 2,
                "intermediate_size": 12,
            },
        )()


def test_build_rotate_aware_ptq_groups_adds_o_proj_special_case() -> None:
    model = _DummyLlama()
    model._rotate_meta = {"method": "rotate", "baseline_only": False, "apply_r4": True}

    groups = build_rotate_aware_ptq_groups(
        model=model,
        config={
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
            "activations": {"type": "int", "n_bit": 8, "symmetric": True, "granularity": "per-token"},
        },
        except_layers=["lm_head"],
        shared_kwargs={
            "weights_scheme": {"type": "int", "n_bit": 4, "symmetric": True},
            "weights_granularity": "per-channel",
            "activations_scheme": {"type": "int", "n_bit": 8, "symmetric": True},
            "activations_granularity": "per-token",
            "placement": "input",
            "quantization_mode": "dynamic",
            "calibration_iterations": 0,
        },
    )

    assert [group["name"] for group in groups] == ["default", "o_proj", "down_proj"]
    assert len(groups[0]["modules"]) == 1
    assert groups[1]["config"]["quantization_mode"] == "dynamic"
    assert groups[1]["config"]["activations_scheme"]["n_bit"] == 32
    assert groups[1]["runtime_activation_adapter"] == {
        "kind": "spinquant_dynamic",
        "placement": "input",
        "bits": 8,
        "groupsize": 4,
        "symmetric": True,
    }
    assert groups[2]["config"]["activations_granularity"] == "per-token"


def test_down_proj_block_granularity_is_derived_from_hidden_groups() -> None:
    model = _DummyLlama()

    granularity = _resolve_down_proj_activations_granularity(
        model,
        {"type": "block", "block_size": 4},
    )

    assert granularity == {"type": "block", "block_size": 6}


def test_rotated_dynamic_activations_no_longer_require_calibration() -> None:
    model = _DummyLlama()
    model._rotate_meta = {"method": "rotate", "baseline_only": False}

    assert not requires_qlip_calibration(
        model,
        {
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
            "activations": {"type": "int", "n_bit": 8, "symmetric": True, "granularity": "per-token"},
            "quantization_mode": "dynamic",
        },
    )
