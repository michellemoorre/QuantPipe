from __future__ import annotations

from pathlib import Path

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.materialize import materialize_step
from pipeline.steps.transform import _setup_trainable_r1
from pipeline.transforms.rotations import fuse_layer_norms
from pipeline.transforms.spinquant_runtime import activate_train_runtime


class TinyRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps) * self.weight).to(dtype)


class TinySpinAttention(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)


class TinySpinMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)


class TinySpinLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.input_layernorm = TinyRMSNorm(hidden_size)
        self.post_attention_layernorm = TinyRMSNorm(hidden_size)
        self.self_attn = TinySpinAttention(hidden_size)
        self.mlp = TinySpinMLP(hidden_size, intermediate_size)


class TinySpinLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 17, hidden_size: int = 4, intermediate_size: int = 8) -> None:
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
            },
        )()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.model.layers = torch.nn.ModuleList([TinySpinLayer(hidden_size, intermediate_size)])
        self.model.norm = TinyRMSNorm(hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "materialize"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="materialize", step_dir=step_dir)


def _context(tmp_path: Path) -> RunContext:
    model = torch.nn.Linear(4, 4, bias=False)
    return RunContext(
        run_name="materialize-test",
        seed=1,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "objects": {},
            "runtime": {
                "quantization": {
                    "backend": "qlip",
                    "manager": object(),
                    "meta": {"backend": "qlip"},
                }
            },
        },
    )


def _spinquant_context(tmp_path: Path) -> RunContext:
    model = TinySpinLM()
    fuse_layer_norms(model)
    for param in model.parameters():
        param.data = param.data.clone()
    return RunContext(
        run_name="materialize-spinquant-test",
        seed=13,
        root_dir=tmp_path / "run",
        state={"model": model, "objects": {}, "runtime": {}},
    )


def test_materialize_step_writes_quantization_artifacts(tmp_path: Path, monkeypatch) -> None:
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)

    def fake_materialize_quantized_model(
        model,
        quantization_runtime,
        output_dir,
        *,
        save_full_state=False,
        save_model_state=False,
    ):
        full_state = output_dir / "full_state.pth" if save_full_state else None
        model_state = output_dir / "model_state_dict.pt" if save_model_state else None
        if full_state is not None:
            full_state.write_bytes(b"full")
        if model_state is not None:
            model_state.write_bytes(b"model")
        return {
            "quantization_manager_removed": True,
            "full_state_path": full_state,
            "model_state_path": model_state,
        }

    monkeypatch.setattr(
        "pipeline.steps.materialize.materialize_quantized_model",
        fake_materialize_quantized_model,
    )

    materialize_step(context, {}, artifacts)

    assert artifacts.metrics["materialized_artifacts"] == 0.0
    assert artifacts.metrics["quantization_manager_removed"] == 1.0
    assert (artifacts.step_dir / "meta.json").exists()
    assert context.runtime_namespace("quantization")["manager"] is None


def test_materialize_step_can_write_optional_heavy_artifacts(tmp_path: Path, monkeypatch) -> None:
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)

    def fake_materialize_quantized_model(
        model,
        quantization_runtime,
        output_dir,
        *,
        save_full_state=False,
        save_model_state=False,
    ):
        full_state = output_dir / "full_state.pth" if save_full_state else None
        model_state = output_dir / "model_state_dict.pt" if save_model_state else None
        if full_state is not None:
            full_state.write_bytes(b"full")
        if model_state is not None:
            model_state.write_bytes(b"model")
        return {
            "quantization_manager_removed": True,
            "full_state_path": full_state,
            "model_state_path": model_state,
        }

    monkeypatch.setattr(
        "pipeline.steps.materialize.materialize_quantized_model",
        fake_materialize_quantized_model,
    )

    materialize_step(
        context,
        {"save_full_state": True, "save_model_state": True},
        artifacts,
    )

    assert artifacts.metrics["materialized_artifacts"] == 2.0
    assert artifacts.metrics["quantization_manager_removed"] == 1.0
    assert (artifacts.step_dir / "meta.json").exists()
    assert context.runtime_namespace("quantization")["manager"] is None


def test_materialize_step_rejects_full_state_after_post_quantize_rewrite(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)
    context.runtime_namespace("quantization")["meta"] = {
        "backend": "qlip",
        "post_quantize_weights_materialized": True,
    }

    try:
        materialize_step(context, {"save_full_state": True}, artifacts)
    except RuntimeError as exc:
        assert "unsupported after a post-quantize weight rewrite" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")


def test_materialize_step_bakes_trainable_spinquant_into_plain_weights(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    context = _spinquant_context(tmp_path)
    model = context.state["model"]
    q_proj = model.model.layers[0].self_attn.q_proj
    down_proj = model.model.layers[0].mlp.down_proj

    _setup_trainable_r1(
        model,
        context,
        {"method": "spinquant", "fuse_norms": True, "apply_r4": True},
        {"r1": {"mode": "hadamard"}, "r2": {"enabled": True, "mode": "hadamard"}},
        artifacts,
    )
    activate_train_runtime(context)

    assert torch.nn.utils.parametrize.is_parametrized(q_proj, "weight")
    assert torch.nn.utils.parametrize.is_parametrized(down_proj, "weight")
    assert hasattr(model, "_sq_R1")
    assert getattr(model, "_spinquant_trainable_r1_hooks", None) is not None
    assert getattr(model, "_spinquant_down_proj_hadamard_hooks", None) is not None

    materialize_step(context, {}, artifacts)

    assert not torch.nn.utils.parametrize.is_parametrized(q_proj, "weight")
    assert not torch.nn.utils.parametrize.is_parametrized(down_proj, "weight")
    assert not hasattr(model, "_sq_R1")
    assert getattr(model, "_spinquant_trainable_r1_hooks", None) is None
    assert getattr(model, "_spinquant_down_proj_hadamard_hooks", None) is None
    assert artifacts.metrics["spinquant_materialized"] == 1.0
    assert artifacts.metrics["spinquant_parametrized_modules_removed"] == 7.0
    assert (artifacts.step_dir / "spinquant" / "rotation.pt").exists()
