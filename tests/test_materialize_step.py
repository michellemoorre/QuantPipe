from __future__ import annotations

from pathlib import Path

import torch
from torch.nn.utils import parametrize

from pipeline.context import RunContext, StepArtifacts
from pipeline.quantization.materialize import materialize_quantized_model
from pipeline.steps.sparsify import sparsify_step
from pipeline.steps.materialize import materialize_step
from pipeline.steps.transform import _setup_trainable_r1
from pipeline.transforms.rotations import fuse_layer_norms
from pipeline.transforms.spinquant_runtime import activate_optimization_runtime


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


class TinyHybridTextCoreLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 7, hidden_size: int = 4) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.model.language_model.keep = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.model.audio_tower = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.model.vision_tower = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.model.embed_audio = torch.nn.Embedding(3, hidden_size)
        self.model.embed_vision = torch.nn.Embedding(5, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.model.language_model.embed_tokens


class HalfWeightParametrization(torch.nn.Module):
    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight * 0.5


class ColumnAffineParametrization(torch.nn.Module):
    def __init__(self, scale: torch.Tensor, delta: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("scale", scale.reshape(1, -1).clone())
        self.register_buffer("delta", delta.clone())

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight * self.scale.to(device=weight.device, dtype=weight.dtype) + self.delta.to(
            device=weight.device,
            dtype=weight.dtype,
        )


class DivideInputAdapter(torch.nn.Module):
    enabled = True
    multiply = False

    def __init__(self, scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("equalization_scale", scale.clone())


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
                    "materialized": False,
                }
            },
        },
    )


def _rotate_context(tmp_path: Path) -> RunContext:
    model = TinySpinLM()
    fuse_layer_norms(model)
    for param in model.parameters():
        param.data = param.data.clone()
    return RunContext(
        run_name="materialize-rotate-test",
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


def test_materialize_step_can_save_materialized_model_state_without_qlip(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    model = torch.nn.Linear(4, 4, bias=False)
    context = RunContext(
        run_name="materialize-gptq-test",
        seed=1,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "objects": {},
            "runtime": {
                "quantization": {
                    "backend": "torch",
                    "method": "gptq",
                    "materialized": True,
                }
            },
        },
    )

    materialize_step(context, {"save_model_state": True}, artifacts)

    model_state_path = artifacts.step_dir / "model_state_dict.pt"
    assert model_state_path.exists()
    saved_state = torch.load(model_state_path, map_location="cpu", weights_only=True)
    assert set(saved_state) == {"weight"}
    assert artifacts.metrics["materialized_artifacts"] == 1.0


def test_materialize_hybrid_checkpoint_defaults_to_text_core_payload(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    model = TinyHybridTextCoreLM()
    packed_path = tmp_path / "packed_quant.pt"
    torch.save(
        {
            "modules": {
                "model.language_model.embed_tokens": {
                    "format": "torsionquant_groupwise_weight_v1",
                    "shape": tuple(model.model.language_model.embed_tokens.weight.shape),
                    "n_bit": 4,
                    "block_size": 4,
                    "symmetric": False,
                    "scale_quantization": False,
                    "codes": torch.zeros(7, 1, 4, dtype=torch.uint8),
                    "group_scales": torch.ones(7, 1, dtype=torch.float32),
                    "group_mins": torch.zeros(7, 1, dtype=torch.float32),
                },
            },
        },
        packed_path,
    )
    context = RunContext(
        run_name="materialize-text-core-test",
        seed=1,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "model_id": "tiny-text-core",
            "objects": {},
            "runtime": {
                "quantization": {
                    "backend": "torch",
                    "method": "gptq",
                    "materialized": True,
                    "packed_quant_checkpoint_path": str(packed_path),
                }
            },
        },
    )

    materialize_step(
        context,
        {"save_packed_checkpoint": True, "packed_checkpoint_format": "pt"},
        artifacts,
    )

    payload = torch.load(
        artifacts.step_dir / "hybrid_checkpoint" / "hybrid_checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    dense_keys = set(payload["dense_state_dict"])
    assert "lm_head.weight" not in dense_keys
    assert "model.language_model.embed_tokens.weight" not in dense_keys
    assert "model.language_model.keep.weight" in dense_keys
    assert not any(key.startswith("model.audio_tower.") for key in dense_keys)
    assert not any(key.startswith("model.vision_tower.") for key in dense_keys)
    assert not any(key.startswith("model.embed_audio.") for key in dense_keys)
    assert not any(key.startswith("model.embed_vision.") for key in dense_keys)
    assert "lm_head.weight" in payload["excluded_dense_state_keys"]
    assert "model.audio_tower.weight" in payload["excluded_dense_state_keys"]
    assert payload["metadata"]["exclude_default_text_core_state"] is True


def test_materialize_step_applies_adapter_state_before_saving(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    model = torch.nn.Linear(2, 2, bias=False)
    side_scale = torch.nn.Parameter(torch.ones(2))
    context = RunContext(
        run_name="materialize-adapter-test",
        seed=1,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "objects": {},
            "runtime": {
                "packed_scale_training": {
                    "param_groups": [
                        {
                            "name": "embed_lm_head_packed_scales",
                            "params": [side_scale],
                            "param_names": ["scale_d"],
                        }
                    ]
                }
            },
        },
    )
    adapter_path = tmp_path / "adapter_state.pt"
    torch.save(
        {
            "weight": torch.full_like(model.weight, 3.0),
            "manager.embed_lm_head_packed_scales.scale_d": torch.full_like(side_scale, 5.0),
        },
        adapter_path,
    )

    materialize_step(
        context,
        {"adapter_state_path": str(adapter_path), "save_model_state": True},
        artifacts,
    )

    assert torch.allclose(model.weight, torch.full_like(model.weight, 3.0))
    assert torch.allclose(side_scale, torch.full_like(side_scale, 5.0))
    saved_state = torch.load(
        artifacts.step_dir / "model_state_dict.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert torch.allclose(saved_state["weight"], torch.full_like(model.weight, 3.0))
    assert artifacts.metrics["adapter_state_applied"] == 1.0


def test_materialize_step_rejects_unknown_adapter_state_key(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    model = torch.nn.Linear(2, 2, bias=False)
    context = RunContext(
        run_name="materialize-adapter-test",
        seed=1,
        root_dir=tmp_path / "run",
        state={"model": model, "objects": {}, "runtime": {}},
    )
    adapter_path = tmp_path / "adapter_state.pt"
    torch.save({"unknown.weight": torch.ones(2, 2)}, adapter_path)

    try:
        materialize_step(context, {"adapter_state_path": str(adapter_path)}, artifacts)
    except RuntimeError as exc:
        assert "unexpected keys" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")


def test_materialize_quantized_model_bakes_weight_parametrizations(tmp_path: Path) -> None:
    model = torch.nn.Linear(4, 4, bias=False)
    original_weight = model.weight.detach().clone()
    parametrize.register_parametrization(model, "weight", HalfWeightParametrization())

    class FakeManager:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def remove(self, leave_parametrized: bool = False) -> None:
            self.calls.append(leave_parametrized)

    manager = FakeManager()
    meta = materialize_quantized_model(
        model,
        {"manager": manager},
        tmp_path / "qlip",
    )

    assert manager.calls == [True]
    assert not parametrize.is_parametrized(model, "weight")
    assert torch.allclose(model.weight, original_weight * 0.5)
    assert meta["quantization_manager_removed"] is True
    assert meta["weight_parametrizations_removed"] == 1


def test_materialize_quantized_model_bakes_awq_input_scale_into_dense_weight(
    tmp_path: Path,
) -> None:
    model = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        model.weight.copy_(
            torch.tensor(
                [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 6.0],
                ]
            )
        )

    input_scale = torch.tensor([2.0, 4.0])
    model.input_adapter = DivideInputAdapter(input_scale)
    hook = model.register_forward_pre_hook(
        lambda _module, inputs: (
            inputs[0] / input_scale.to(device=inputs[0].device, dtype=inputs[0].dtype),
        )
    )
    delta = torch.tensor(
        [
            [0.125, -0.25],
            [0.5, -0.75],
            [1.0, -1.25],
        ]
    )
    parametrize.register_parametrization(
        model,
        "weight",
        ColumnAffineParametrization(input_scale, delta),
    )

    class FakeManager:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def remove(self, leave_parametrized: bool = False) -> None:
            self.calls.append(leave_parametrized)
            hook.remove()

    manager = FakeManager()
    x = torch.tensor([[1.0, 2.0], [-1.0, 3.0]])
    expected = model(x).detach()

    meta = materialize_quantized_model(
        model,
        {"manager": manager, "method": "awq"},
        tmp_path / "qlip",
    )

    assert manager.calls == [False]
    assert not parametrize.is_parametrized(model, "weight")
    assert torch.allclose(model(x), expected)
    assert torch.allclose(
        model.weight,
        (torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) * input_scale + delta)
        / input_scale,
    )
    assert meta["awq_materialized"] is True
    assert meta["awq_runtime"]["materialization"]["modules_materialized"] == 1
    assert meta["awq_runtime"]["summary"]["with_input_scale"] == 1
    assert meta["quantization_manager_removed"] is True


def test_materialize_quantized_model_rejects_awq_scale_shape_mismatch(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 3, bias=False)
    model.input_adapter = DivideInputAdapter(torch.ones(3))

    try:
        materialize_quantized_model(
            model,
            {"manager": None, "method": "awq"},
            tmp_path / "qlip",
        )
    except RuntimeError as exc:
        assert "input scale shape does not match" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")


def test_materialize_step_rejects_full_state_after_post_quantize_rewrite(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)
    context.runtime_namespace("quantization")["post_quantize_weights_materialized"] = True

    try:
        materialize_step(context, {"save_full_state": True}, artifacts)
    except RuntimeError as exc:
        assert "unsupported after a post-quantize weight rewrite" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")


def test_materialize_step_bakes_trainable_rotate_into_plain_weights(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    context = _rotate_context(tmp_path)
    model = context.state["model"]
    q_proj = model.model.layers[0].self_attn.q_proj
    down_proj = model.model.layers[0].mlp.down_proj

    _setup_trainable_r1(
        model,
        context,
        {"method": "rotate", "fuse_norms": True, "apply_r4": True},
        {"r1": {"mode": "hadamard"}, "r2": {"enabled": True, "mode": "hadamard"}},
        artifacts,
        detached_lm_head_pre_fusion=False,
    )
    activate_optimization_runtime(context)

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
    assert artifacts.metrics["rotate_materialized"] == 1.0
    assert artifacts.metrics["rotate_parametrized_modules_removed"] == 7.0
    assert (artifacts.step_dir / "rotate" / "rotation.pt").exists()


def test_materialize_step_bakes_runtime_magnitude_sparsity(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    context = _rotate_context(tmp_path)
    model = context.state["model"]

    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.weight.copy_(
            torch.tensor(
                [
                    [1.0, 4.0, 2.0, 3.0],
                    [8.0, 7.0, 6.0, 5.0],
                    [0.0, 1.0, 0.0, 2.0],
                    [1.0, 1.5, 2.0, 2.5],
                ]
            )
        )

    q_proj_before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    sparsify_step(
        context,
        {
            "method": "magnitude",
            "mode": "runtime",
            "pattern": "2:4",
        },
        artifacts,
    )

    assert torch.allclose(model.model.layers[0].self_attn.q_proj.weight, q_proj_before)
    assert context.runtime_namespace("sparsity")["materialized"] is False
    assert context.runtime_namespace("sparsity")["hooks_active"] is True

    materialize_step(context, {}, artifacts)

    q_proj_blocks = model.model.layers[0].self_attn.q_proj.weight.detach().ne(0).view(4, 1, 4)
    assert torch.equal(q_proj_blocks.sum(dim=-1), torch.full((4, 1), 2))
    assert context.runtime_namespace("sparsity")["materialized"] is True
    assert context.runtime_namespace("sparsity")["hooks_active"] is False
    assert artifacts.metrics["sparsity_materialized"] == 1.0


def test_materialize_step_handles_rotate_plus_runtime_sparsity(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    context = _rotate_context(tmp_path)
    model = context.state["model"]
    q_proj = model.model.layers[0].self_attn.q_proj

    _setup_trainable_r1(
        model,
        context,
        {"method": "rotate", "fuse_norms": True, "apply_r4": True},
        {"r1": {"mode": "hadamard"}, "r2": {"enabled": True, "mode": "hadamard"}},
        artifacts,
        detached_lm_head_pre_fusion=False,
    )
    activate_optimization_runtime(context)
    sparsify_step(
        context,
        {
            "method": "magnitude",
            "mode": "runtime",
            "pattern": "2:4",
        },
        artifacts,
    )

    assert torch.nn.utils.parametrize.is_parametrized(q_proj, "weight")
    assert context.runtime_namespace("sparsity")["hooks_active"] is True

    materialize_step(context, {}, artifacts)

    assert not torch.nn.utils.parametrize.is_parametrized(q_proj, "weight")
    q_proj_blocks = q_proj.weight.detach().ne(0).view(4, 1, 4)
    assert torch.equal(q_proj_blocks.sum(dim=-1), torch.full((4, 1), 2))
    assert context.runtime_namespace("transforms")["rotate"]["materialized"] is True
    assert context.runtime_namespace("sparsity")["materialized"] is True
    assert context.runtime_namespace("sparsity")["hooks_active"] is False


def test_materialize_step_rejects_full_state_when_runtime_sparsity_is_pending(tmp_path: Path) -> None:
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)
    context.runtime_namespace("sparsity").update(
        {
            "method": "magnitude",
            "mode": "runtime",
            "materialized": False,
            "runtime": object(),
            "hooks_active": True,
        }
    )

    try:
        materialize_step(context, {"save_full_state": True}, artifacts)
    except RuntimeError as exc:
        assert "runtime sparsity still needs to be baked" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")
