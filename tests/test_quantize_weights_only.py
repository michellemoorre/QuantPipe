from __future__ import annotations

import copy
from pathlib import Path

import torch

from pipeline.quantization.module_schedule import build_weight_scheduled_module_groups
from pipeline.quantization.qlip import build_rotate_aware_ptq_groups
from pipeline.quantization.qlip import requires_qlip_calibration
from pipeline.quantization.qlip import resolve_excluded_linear_layer_names
from pipeline.quantization.qlip import _resolve_activation_config
from pipeline.quantization.qlip import _resolve_calibration_iterations
from pipeline.quantization.qlip import _resolve_down_proj_activations_granularity
from pipeline.quantization.qlip import _unpack_ptq_setup_result
from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.quantize import _make_manager_param_groups, quantize_step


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

    assert len(groups) == 1
    assert groups[0]["params"] == [weight]
    assert groups[0]["scales"] == [scale]


def test_resolve_calibration_iterations_uses_actual_loaded_batches() -> None:
    requested, actual = _resolve_calibration_iterations(
        {"n_samples": 512},
        [{"input_ids": torch.ones(1, 4, dtype=torch.long)} for _ in range(222)],
    )

    assert requested == 512
    assert actual == 222


def test_resolve_calibration_iterations_supports_all_available_chunks() -> None:
    requested, actual = _resolve_calibration_iterations(
        {"n_samples": None},
        [{"input_ids": torch.ones(1, 4, dtype=torch.long)} for _ in range(7)],
    )

    assert requested is None
    assert actual == 7


class _DummySelfAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 8, bias=False)
        self.k_proj = torch.nn.Linear(8, 8, bias=False)
        self.v_proj = torch.nn.Linear(8, 8, bias=False)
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
    assert len(groups[0]["modules"]) == 3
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


def test_down_proj_block_granularity_keeps_exact_divisor() -> None:
    model = _DummyLlama()

    granularity = _resolve_down_proj_activations_granularity(
        model,
        {"type": "block", "block_size": 4},
    )

    assert granularity == {"type": "block", "block_size": 4}


def test_weight_schedule_builds_mixed_module_groups_without_mutating_config() -> None:
    model = _DummyLlama()
    config = {
        "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
        "weight_schedule": {
            "default": {"weights": {"n_bit": 4}},
            "groups": [
                {
                    "name": "kv_w6",
                    "weights": {"n_bit": 6},
                    "match": {
                        "layer_range": [0, 0],
                        "layer_prefix": "model.layers",
                        "suffixes": ["self_attn.k_proj", "self_attn.v_proj"],
                    },
                },
                {
                    "name": "down_w5",
                    "weights": {"n_bit": 5},
                    "match": {"modules": ["model.layers.0.mlp.down_proj"]},
                },
            ],
        },
    }
    original_config = copy.deepcopy(config)

    groups, meta = build_weight_scheduled_module_groups(
        model=model,
        config=config,
        except_layers=["lm_head"],
        base_config={
            "weights_scheme": {"type": "int", "n_bit": 4, "symmetric": True},
            "weights_granularity": "per-channel",
            "activations_scheme": {"type": "int", "n_bit": 32, "symmetric": True},
            "activations_granularity": "per-batch",
            "placement": "input",
            "quantization_mode": "static",
            "calibration_iterations": 8,
        },
    )

    assert [group["name"] for group in groups] == ["w4", "w5", "w6"]
    counts = {group["name"]: len(group["modules"]) for group in groups}
    assert counts == {"w4": 2, "w5": 1, "w6": 2}
    assert groups[1]["config"]["weights_scheme"]["n_bit"] == 5
    assert groups[2]["config"]["weights_scheme"]["n_bit"] == 6
    assert meta["counts"] == counts
    assert config == original_config


def test_include_module_patterns_turn_non_matching_linears_into_except_layers() -> None:
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.language_model = torch.nn.Module()
    model.model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    model.model.audio_tower = torch.nn.Module()
    model.model.audio_tower.proj = torch.nn.Linear(4, 4)

    except_layers = resolve_excluded_linear_layer_names(
        model,
        {"include_module_patterns": ["model.language_model.*"]},
    )

    assert except_layers == ["model.audio_tower.proj"]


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


def test_quantize_step_activates_pre_quant_runtime(monkeypatch, tmp_path: Path) -> None:
    model = _DummyLlama()
    call_order: list[str] = []

    class PreQuantRuntime:
        activate_before_quantize = True

        def activate(self, context: RunContext) -> None:
            call_order.append("activate")
            context.runtime_namespace("transforms")["rotate"] = {"hooks_active": True}

    context = RunContext(
        run_name="quantize-test",
        seed=7,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "tokenizer": object(),
            "device": "cpu",
            "runtime": {"optimization": {"runtime": PreQuantRuntime()}},
            "objects": {},
        },
    )
    artifacts = StepArtifacts(step_name="quantize", step_dir=tmp_path / "run" / "steps" / "quantize")
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)

    def fake_run_qlip_quantization(*, model, config, calibration_batches, device):
        call_order.append("setup")
        assert context.runtime_namespace("transforms")["rotate"]["hooks_active"] is True
        quant_manager = type("QuantizationManager", (), {"make_param_groups": lambda self, model: []})()
        return model, quant_manager, [], {
            "backend": "qlip",
            "method": "ptq",
            "quantization_mode": "dynamic",
            "weights_only": False,
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
            "activations": {"type": "int", "n_bit": 8, "symmetric": True, "granularity": "per-token"},
            "except_layers": [],
            "calibration_iterations": 0,
        }

    monkeypatch.setattr("pipeline.steps.quantize.run_qlip_quantization", fake_run_qlip_quantization)
    monkeypatch.setattr("pipeline.steps.quantize.save_qlip_config", lambda model, path: None)

    quantize_step(
        context,
        {
            "backend": "qlip",
            "method": "ptq",
            "quantization_mode": "dynamic",
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
            "activations": {"type": "int", "n_bit": 8, "symmetric": True, "granularity": "per-token"},
            "data": {"dataset": "wikitext2-raw", "split": "train", "n_samples": 4, "seq_len": 128},
        },
        artifacts,
    )

    assert call_order == ["activate", "setup"]


def test_awq_weight_only_quantize_step_loads_calibration(monkeypatch, tmp_path: Path) -> None:
    model = _DummyLlama()
    calls: list[str] = []
    context = RunContext(
        run_name="awq-quantize-test",
        seed=7,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "tokenizer": object(),
            "processor": object(),
            "device": "cpu",
            "objects": {},
        },
    )
    artifacts = StepArtifacts(step_name="quantize", step_dir=tmp_path / "run" / "steps" / "quantize")
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)

    def fake_load_token_batches(*, data_cfg, tokenizer, seed, processor):
        calls.append("load_data")
        assert data_cfg["n_samples"] == 4
        assert tokenizer is context.state["tokenizer"]
        assert processor is context.state["processor"]
        return [{"input_ids": torch.ones(1, 4, dtype=torch.long)}], {"actual_n_samples": 1}

    def fake_run_qlip_quantization(*, model, config, calibration_batches, device):
        calls.append("setup")
        assert len(calibration_batches) == 1
        quant_manager = type("QuantizationManager", (), {"make_param_groups": lambda self, model: []})()
        return model, quant_manager, [], {
            "backend": "qlip",
            "method": "awq",
            "quantization_mode": "static",
            "weights_only": True,
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
            "activations": None,
            "except_layers": [],
            "calibration_iterations": 4,
        }

    monkeypatch.setattr("pipeline.steps.quantize.load_token_batches", fake_load_token_batches)
    monkeypatch.setattr("pipeline.steps.quantize.run_qlip_quantization", fake_run_qlip_quantization)
    monkeypatch.setattr("pipeline.steps.quantize.save_qlip_config", lambda model, path: None)

    quantize_step(
        context,
        {
            "backend": "qlip",
            "method": "awq",
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
            "data": {"dataset": "wikitext2-raw", "split": "train", "n_samples": 4, "seq_len": 128},
        },
        artifacts,
    )

    assert calls == ["load_data", "setup"]
