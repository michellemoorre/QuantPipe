from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.sparsify import sparsify_step
from pipeline.steps.optimize import (
    CayleySGD,
    _build_optimizer,
    _resolve_trainable_parameters,
    optimize_step,
)
from pipeline.steps.transform import _setup_trainable_r1
from pipeline.transforms.rotations import (
    _LeftMultiplyR1TransposeParametrization,
    apply_hadamard_to_linear,
    build_r2_rotations,
    fuse_layer_norms,
    generate_orthogonal_matrix,
    register_trainable_r1,
)
from pipeline.transforms.spinquant_runtime import (
    SpinQuantTrainRuntime,
    TrainableParametersSpec,
    activate_optimization_runtime,
)


class TinyAdapterLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 11, hidden_size: int = 4, adapter_dim: int = 2) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.adapter_projector = torch.nn.Parameter(torch.randn(adapter_dim, hidden_size) * 0.1)
        self.adapter_B = torch.nn.Parameter(torch.zeros(adapter_dim, vocab_size))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ):
        hidden = self.embed(input_ids)
        base_logits = hidden @ self.lm_head.weight.t()
        extra = torch.tanh(hidden @ self.adapter_projector.t()) @ self.adapter_B
        logits = base_logits + extra

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            shift_labels = labels[:, 1:].reshape(-1)
            loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class TinySpinAttention(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = torch.tanh(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        return self.o_proj(mixed)


class TinySpinMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.sigmoid(self.gate_proj(x)) * self.up_proj(x))


class TinySpinLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.input_layernorm = TinyRMSNorm(hidden_size)
        self.post_attention_layernorm = TinyRMSNorm(hidden_size)
        self.self_attn = TinySpinAttention(hidden_size)
        self.mlp = TinySpinMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TinySpinLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 17, hidden_size: int = 4, intermediate_size: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=2,
            num_hidden_layers=1,
        )
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.model.layers = torch.nn.ModuleList([TinySpinLayer(hidden_size, intermediate_size)])
        self.model.norm = TinyRMSNorm(hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        hidden = self.model.norm(hidden)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            shift_labels = labels[:, 1:].reshape(-1)
            loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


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


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "optimize"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="optimize", step_dir=step_dir)


def _sparsify_artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "sparsify"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="sparsify", step_dir=step_dir)


def _context(tmp_path: Path, model: torch.nn.Module) -> RunContext:
    return RunContext(
        run_name="optimize-test",
        seed=13,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "tokenizer": object(),
            "device": "cpu",
            "objects": {},
        },
    )


def _batches() -> tuple[list[dict[str, torch.Tensor]], dict[str, object]]:
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
    }
    return [batch, batch], {"dataset": "toy", "split": "train"}


def _spin_batches() -> tuple[list[dict[str, torch.Tensor]], dict[str, object]]:
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long),
    }
    return [batch, batch], {"dataset": "toy", "split": "train"}


def test_resolve_trainable_parameters_reads_runtime_metadata(tmp_path: Path) -> None:
    model = TinyAdapterLM()
    context = _context(tmp_path, model)
    context.runtime_namespace("optimization")["trainable_parameters"] = TrainableParametersSpec(
        names=["adapter_"],
        stiefel_names=["adapter_projector"],
    )

    named_params, stiefel_names = _resolve_trainable_parameters(model, context, {})

    assert [name for name, _ in named_params] == ["adapter_projector", "adapter_B"]
    assert stiefel_names == {"adapter_projector"}


def test_build_optimizer_creates_cayley_and_euclidean_groups() -> None:
    model = TinyAdapterLM()
    named_params = [
        ("adapter_projector", model.adapter_projector),
        ("adapter_B", model.adapter_B),
    ]
    captured: dict[str, object] = {}

    class FakeCayleyOptimizer:
        def __init__(
            self,
            groups,
            *,
            lr: float,
            momentum: float,
            dampening: float,
            weight_decay: float,
            nesterov: bool,
        ) -> None:
            captured["groups"] = list(groups)
            captured["kwargs"] = {
                "lr": lr,
                "momentum": momentum,
                "dampening": dampening,
                "weight_decay": weight_decay,
                "nesterov": nesterov,
            }
            self.param_groups = list(groups)

    original_cls = _build_optimizer.__globals__["CayleySGD"]
    _build_optimizer.__globals__["CayleySGD"] = FakeCayleyOptimizer
    try:
        optimizer = _build_optimizer(
            named_params,
            {"name": "cayley_sgd", "lr": 1e-2, "momentum": 0.1},
            {"adapter_projector"},
        )
    finally:
        _build_optimizer.__globals__["CayleySGD"] = original_cls

    assert isinstance(optimizer, FakeCayleyOptimizer)
    assert len(optimizer.param_groups) == 2
    assert {group["stiefel"] for group in optimizer.param_groups} == {True, False}
    assert captured["kwargs"] == {
        "lr": 1e-2,
        "momentum": 0.1,
        "dampening": 0.0,
        "weight_decay": 0.0,
        "nesterov": False,
    }


def test_optimize_step_updates_only_selected_adapter_params(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    model = TinyAdapterLM()
    base_weight_before = model.lm_head.weight.detach().clone()
    projector_before = model.adapter_projector.detach().clone()
    b_before = model.adapter_B.detach().clone()

    monkeypatch.setattr("pipeline.steps.optimize.load_token_batches", lambda **_: _spin_batches())

    context = _context(tmp_path, model)
    artifacts = _artifacts(tmp_path)
    optimize_step(
        context,
        {
            "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 4},
            "optimizer": {"name": "adamw", "lr": 5e-2},
            "parameter_patterns": ["adapter_"],
            "stiefel_patterns": ["adapter_projector"],
            "epochs": 2,
            "max_steps": 3,
        },
        artifacts,
    )

    assert torch.allclose(model.lm_head.weight, base_weight_before)
    assert not torch.allclose(model.adapter_projector, projector_before)
    assert not torch.allclose(model.adapter_B, b_before)
    assert artifacts.metrics["trainable_tensors"] == 2
    assert artifacts.metrics["completed_steps"] == 3
    assert (artifacts.step_dir / "adapter_state.pt").exists()
    assert (artifacts.step_dir / "optimize_meta.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()


def test_optimize_step_accepts_manager_param_groups(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    model = TinyAdapterLM()
    original_b = model.adapter_B.detach().clone()

    monkeypatch.setattr("pipeline.steps.optimize.load_token_batches", lambda **_: _spin_batches())

    context = _context(tmp_path, model)
    context.runtime_namespace("quantization").update(
        {
            "backend": "qlip",
            "param_groups": [{"params": [model.adapter_B], "lr": 5e-2}],
        }
    )
    artifacts = _artifacts(tmp_path)
    optimize_step(
        context,
        {
            "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 4},
            "optimizer": {"name": "adamw", "lr": 1e-3},
            "manager_param_groups": ["quantization"],
            "epochs": 1,
            "max_steps": 2,
        },
        artifacts,
    )

    assert not torch.allclose(model.adapter_B, original_b)
    assert artifacts.metrics["manager_param_groups"] == 1.0


def test_build_optimizer_strips_manager_checkpoint_metadata() -> None:
    model = TinyAdapterLM()

    optimizer = _build_optimizer(
        [],
        {"name": "adamw", "lr": 1e-3},
        set(),
        extra_param_groups=[
            {
                "name": "manager_group",
                "params": [model.adapter_B],
                "param_names": ["scale_d"],
                "names": ["legacy_name"],
            }
        ],
    )

    assert optimizer is not None
    assert "name" in optimizer.param_groups[0]
    assert "param_names" not in optimizer.param_groups[0]
    assert "names" not in optimizer.param_groups[0]


def test_optimize_step_activates_generic_runtime(tmp_path: Path, monkeypatch) -> None:
    class DummyRuntime:
        def __init__(self) -> None:
            self.calls = 0
            self.requires_quantized_training = False

        def activate(self, context: RunContext) -> None:
            self.calls += 1

    monkeypatch.setattr("pipeline.steps.optimize.load_token_batches", lambda **_: _spin_batches())

    model = TinyAdapterLM()
    context = _context(tmp_path, model)
    context.runtime_namespace("optimization")["runtime"] = DummyRuntime()
    artifacts = _artifacts(tmp_path)
    optimize_step(
        context,
        {
            "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 4},
            "optimizer": {"name": "adamw", "lr": 5e-2},
            "parameter_patterns": ["adapter_"],
            "stiefel_patterns": ["adapter_projector"],
            "epochs": 1,
            "max_steps": 1,
        },
        artifacts,
    )

    assert context.state["runtime"]["optimization"]["runtime"].calls == 1


def test_setup_trainable_r1_registers_rotation_without_baking_base_weights(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = TinySpinLM()
    fuse_layer_norms(model)
    for param in model.parameters():
        param.data = param.data.clone()
    q_proj_before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    down_proj_before = model.model.layers[0].mlp.down_proj.weight.detach().clone()

    context = _context(tmp_path, model)
    artifacts = _artifacts(tmp_path)
    _setup_trainable_r1(
        model,
        context,
        {"method": "rotate", "fuse_norms": True, "apply_r4": False},
        {"r1": {"mode": "hadamard"}},
        artifacts,
        detached_lm_head_pre_fusion=False,
    )

    assert torch.allclose(model.model.layers[0].self_attn.q_proj.weight, q_proj_before)
    assert torch.allclose(model.model.layers[0].mlp.down_proj.weight, down_proj_before)
    assert hasattr(model, "_sq_R1")
    spec = context.state["runtime"]["optimization"]["trainable_parameters"]
    assert isinstance(spec, TrainableParametersSpec)
    assert spec.names == ["_sq_R1", "_sq_R2_0"]
    assert spec.stiefel_names == ["_sq_R1", "_sq_R2_0"]
    runtime = context.state["runtime"]["optimization"]["runtime"]
    assert isinstance(runtime, SpinQuantTrainRuntime)
    assert runtime.activated is False
    assert runtime.r2_names == ["_sq_R2_0"]
    assert hasattr(model, "_sq_R2_0")
    assert context.state["runtime"]["transforms"]["rotate"]["path"] is None


def test_r4_is_baked_before_down_proj_parametrization() -> None:
    torch.manual_seed(0)
    holder = torch.nn.Module()
    R1 = generate_orthogonal_matrix(4, "hadamard", device="cpu").to(torch.float32)
    holder.register_parameter("_sq_R1", torch.nn.Parameter(R1.clone()))

    base = torch.nn.Linear(8, 4, bias=False)
    expected_base = torch.nn.Linear(8, 4, bias=False)
    expected_base.load_state_dict(base.state_dict())
    apply_hadamard_to_linear(expected_base, had_dim=-1, output=False)
    expected_weight = torch.matmul(
        holder._sq_R1.detach().to(torch.float64).T,
        expected_base.weight.detach().to(torch.float64),
    )

    linear = torch.nn.Linear(8, 4, bias=False)
    linear.load_state_dict(base.state_dict())
    apply_hadamard_to_linear(linear, had_dim=-1, output=False)
    torch.nn.utils.parametrize.register_parametrization(
        linear,
        "weight",
        _LeftMultiplyR1TransposeParametrization(holder),
        unsafe=True,
    )

    actual_weight = linear.weight.detach().to(torch.float64)
    assert torch.allclose(actual_weight, expected_weight, atol=1e-8, rtol=1e-8)


def test_trainable_r2_parametrization_uses_live_model_parameter() -> None:
    torch.manual_seed(0)
    model = TinySpinLM(hidden_size=4, intermediate_size=8)
    fuse_layer_norms(model)
    for param in model.parameters():
        param.requires_grad_(False)
        param.data = param.data.clone()

    R1 = generate_orthogonal_matrix(model.config.hidden_size, "hadamard", device="cpu")
    R2 = build_r2_rotations(model, mode="hadamard")
    model.register_parameter("_sq_R1", torch.nn.Parameter(R1.to(dtype=torch.float32).clone()))
    model.register_parameter("_sq_R2_0", torch.nn.Parameter(R2[0].to(dtype=torch.float32).clone()))
    register_trainable_r1(
        model,
        model._sq_R1.detach(),
        r2_rotations=R2,
        r2_names=["_sq_R2_0"],
        apply_r2=True,
        apply_r4=False,
    )

    assert model._sq_R1.requires_grad
    assert model._sq_R2_0.requires_grad
    before = model.model.layers[0].self_attn.v_proj.weight.detach().clone()
    with torch.no_grad():
        model._sq_R2_0.mul_(-1.0)
    after = model.model.layers[0].self_attn.v_proj.weight.detach().clone()

    assert not torch.allclose(before, after)


def test_optimize_step_runs_with_runtime_magnitude_sparsity(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    model = TinySpinLM()
    fuse_layer_norms(model)
    for param in model.parameters():
        param.data = param.data.clone()

    context = _context(tmp_path, model)
    transform_artifacts = _artifacts(tmp_path)
    _setup_trainable_r1(
        model,
        context,
        {"method": "rotate", "fuse_norms": True, "apply_r4": True},
        {"r1": {"mode": "hadamard"}, "r2": {"enabled": True, "mode": "hadamard"}},
        transform_artifacts,
        detached_lm_head_pre_fusion=False,
    )
    r1_before = model._sq_R1.detach().clone()
    sparsify_step(
        context,
        {
            "method": "magnitude",
            "mode": "runtime",
            "pattern": "2:4",
        },
        _sparsify_artifacts(tmp_path),
    )
    monkeypatch.setattr("pipeline.steps.optimize.load_token_batches", lambda **_: _spin_batches())

    optimize_step(
        context,
        {
            "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 4},
            "optimizer": {"name": "adamw", "lr": 5e-2},
            "epochs": 1,
            "max_steps": 1,
        },
        _artifacts(tmp_path),
    )

    assert not torch.allclose(model._sq_R1, r1_before)
    assert context.runtime_namespace("sparsity")["mode"] == "runtime"
    assert context.runtime_namespace("sparsity")["hooks_active"] is True
    assert context.runtime_namespace("sparsity")["materialized"] is False


def test_optimize_step_runs_with_runtime_sparsity_and_quantization_groups(
    tmp_path: Path,
    monkeypatch,
) -> None:
    torch.manual_seed(0)
    model = TinySpinLM()
    fuse_layer_norms(model)
    for param in model.parameters():
        param.data = param.data.clone()

    context = _context(tmp_path, model)
    transform_artifacts = _artifacts(tmp_path)
    _setup_trainable_r1(
        model,
        context,
        {"method": "rotate", "fuse_norms": True, "apply_r4": True},
        {"r1": {"mode": "hadamard"}, "r2": {"enabled": True, "mode": "hadamard"}},
        transform_artifacts,
        detached_lm_head_pre_fusion=False,
    )
    activate_optimization_runtime(context)
    model.lm_head.weight.requires_grad_(True)
    context.runtime_namespace("quantization").update(
        {
            "backend": "qlip",
            "param_groups": [{"params": [model.lm_head.weight], "lr": 1e-3}],
        }
    )
    sparsify_step(
        context,
        {
            "method": "magnitude",
            "mode": "runtime",
            "pattern": "2:4",
        },
        _sparsify_artifacts(tmp_path),
    )
    monkeypatch.setattr("pipeline.steps.optimize.load_token_batches", lambda **_: _spin_batches())
    artifacts = _artifacts(tmp_path)

    optimize_step(
        context,
        {
            "data": {"dataset": "toy", "split": "train", "n_samples": 2, "seq_len": 4},
            "optimizer": {"name": "adamw", "lr": 5e-2},
            "epochs": 1,
            "max_steps": 1,
            "manager_param_groups": ["quantization"],
        },
        artifacts,
    )

    assert artifacts.metrics["manager_param_groups"] == 1.0
    assert context.runtime_namespace("sparsity")["hooks_active"] is True
