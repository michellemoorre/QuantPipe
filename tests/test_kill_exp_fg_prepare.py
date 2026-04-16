from __future__ import annotations

from pathlib import Path

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.optimize import _resolve_trainable_parameters
from pipeline.steps.transform import transform_step
from pipeline.transforms.spinquant_runtime import TrainableParametersSpec


class ToyBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 3)
        self.fc2 = torch.nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def _make_context(tmp_path: Path, model: torch.nn.Module) -> tuple[RunContext, StepArtifacts]:
    context = RunContext(
        run_name="kill-exp-fg-test",
        seed=7,
        root_dir=tmp_path / "run",
        state={"model": model, "objects": {}},
    )
    artifacts = StepArtifacts(
        step_name="transform_kill_exp_fg",
        step_dir=tmp_path / "run" / "steps" / "transform_kill_exp_fg",
    )
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)
    return context, artifacts


def test_transform_step_preserves_baseline_with_zero_initialized_b(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = ToyBlock().eval()
    baseline = ToyBlock().eval()
    baseline.load_state_dict(model.state_dict())
    x = torch.randn(2, 4)

    context, artifacts = _make_context(tmp_path, model)
    transform_step(
        context,
        {
            "method": "kill_exp_fg",
            "projector_dim": 2,
            "nonlinearity": "gelu",
        },
        artifacts,
    )

    actual = model(x)
    expected = baseline(x)

    assert torch.allclose(actual, expected, atol=1e-6)
    assert artifacts.metrics["adapted_modules"] == 2
    assert (artifacts.step_dir / "adapter_meta.json").exists()
    assert (artifacts.step_dir / "meta.json").exists()


def test_transform_step_adapts_linear_modules_and_records_metadata(tmp_path: Path) -> None:
    model = ToyBlock().eval()
    context, artifacts = _make_context(tmp_path, model)

    transform_step(
        context,
        {
            "method": "kill_exp_fg",
            "projector_dim": 3,
            "nonlinearity": "tanh",
            "trainable_projector": False,
            "exclude_modules": ["fc2"],
        },
        artifacts,
    )

    assert model.fc1.in_features == 7
    assert model.fc1._kill_exp_fg_base_in_features == 4
    assert model.fc1.kill_exp_fg_projector.shape == (4, 3)
    assert model.fc1.kill_exp_fg_projector.requires_grad is False
    assert model.fc1.parametrizations.weight.original.requires_grad is False
    assert model.fc1.kill_exp_fg_weight_adapter.B.shape == (3, 3)
    assert model.fc1.kill_exp_fg_weight_adapter.B.requires_grad is True
    assert model.fc2.in_features == 3

    state = context.state["objects"]["kill_exp_fg"]
    runtime_state = context.state["runtime"]["transforms"]["kill_exp_fg"]
    assert state["adapted_modules"] == ["fc1"]
    assert runtime_state["adapted_modules"] == ["fc1"]
    assert state["nonlinearity"] == "tanh"
    assert len(context.state["objects"]["kill_exp_fg_hooks"]) == 1
    assert len(context.state["runtime"]["transforms"]["kill_exp_fg_hooks"]) == 1
    trainable_spec = context.state["runtime"]["optimization"]["trainable_parameters"]
    assert isinstance(trainable_spec, TrainableParametersSpec)
    assert trainable_spec.names == ["fc1.kill_exp_fg_weight_adapter.B"]
    assert trainable_spec.stiefel_names == []
    assert context.state["runtime"]["optimization"]["trainable_parameters"].names == [
        "fc1.kill_exp_fg_weight_adapter.B"
    ]


def test_forward_pre_hooks_after_adapter_observe_expanded_inputs() -> None:
    linear = torch.nn.Linear(4, 2, bias=False).eval()
    step_dir = Path("/tmp/kill-exp-fg-single-linear/steps/transform_kill_exp_fg")
    step_dir.mkdir(parents=True, exist_ok=True)
    transform_step(
        RunContext(
            run_name="single-linear",
            seed=11,
            root_dir=Path("/tmp/kill-exp-fg-single-linear"),
            state={"model": linear, "objects": {}},
        ),
        {
            "method": "kill_exp_fg",
            "projector_dim": 3,
            "nonlinearity": "relu",
        },
        StepArtifacts(
            step_name="transform_kill_exp_fg",
            step_dir=step_dir,
        ),
    )

    observed: list[int] = []

    def _capture(module, inputs):
        observed.append(inputs[0].shape[-1])
        return None

    linear.register_forward_pre_hook(_capture)
    linear(torch.randn(5, 4))

    assert observed == [7]


def test_adapted_linear_matches_manual_expanded_formula() -> None:
    linear = torch.nn.Linear(3, 2, bias=True).eval()
    original_weight = linear.weight.detach().clone()
    original_bias = linear.bias.detach().clone()
    context = RunContext(
        run_name="single-linear-formula",
        seed=5,
        root_dir=Path("/tmp/kill-exp-fg-formula"),
        state={"model": linear, "objects": {}},
    )
    artifacts = StepArtifacts(
        step_name="transform_kill_exp_fg",
        step_dir=Path("/tmp/kill-exp-fg-formula/steps/transform_kill_exp_fg"),
    )
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)

    transform_step(
        context,
        {
            "method": "kill_exp_fg",
            "projector_dim": 2,
            "nonlinearity": "identity",
        },
        artifacts,
    )

    with torch.no_grad():
        linear.kill_exp_fg_weight_adapter.B.copy_(torch.tensor([[1.0, -2.0], [0.5, 0.25]]))

    x = torch.tensor([[0.2, -0.4, 0.1]])
    projector = linear.kill_exp_fg_projector.detach()
    hx = x @ projector
    expected = x @ original_weight.T + hx @ linear.kill_exp_fg_weight_adapter.B.detach().T + original_bias
    actual = linear(x)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_transform_step_registers_trainable_projector_and_adapter_params(tmp_path: Path) -> None:
    model = ToyBlock().eval()
    context, artifacts = _make_context(tmp_path, model)

    transform_step(
        context,
        {
            "method": "kill_exp_fg",
            "projector_dim": 2,
            "nonlinearity": "x_abs",
            "trainable_projector": True,
            "exclude_modules": ["fc2"],
        },
        artifacts,
    )

    spec = context.state["runtime"]["optimization"]["trainable_parameters"]
    assert isinstance(spec, TrainableParametersSpec)
    assert spec.names == [
        "fc1.kill_exp_fg_weight_adapter.B",
        "fc1.kill_exp_fg_projector",
    ]
    assert spec.stiefel_names == []

    named_params, stiefel_names = _resolve_trainable_parameters(model, context, {})
    assert {name for name, _ in named_params} == {
        "fc1.kill_exp_fg_weight_adapter.B",
        "fc1.kill_exp_fg_projector",
    }
    assert stiefel_names == set()


def test_transform_step_supports_asinh_nonlinearity(tmp_path: Path) -> None:
    model = ToyBlock().eval()
    context, artifacts = _make_context(tmp_path, model)

    transform_step(
        context,
        {
            "method": "kill_exp_fg",
            "projector_dim": 2,
            "nonlinearity": "asinh",
            "trainable_projector": False,
            "exclude_modules": ["fc2"],
        },
        artifacts,
    )

    x = torch.tensor([[0.2, -0.4, 0.1, 0.3]])
    projected = x @ model.fc1.kill_exp_fg_projector.detach()
    expected_extra = torch.asinh(projected)
    observed = model.fc1.kill_exp_fg_nonlinearity(projected)

    assert torch.allclose(observed, expected_extra, atol=1e-6)


def test_transform_step_excludes_lm_head_by_default(tmp_path: Path) -> None:
    class ToyHeadModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = torch.nn.Linear(4, 4)
            self.lm_head = torch.nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.body(x))

    model = ToyHeadModel().eval()
    context, artifacts = _make_context(tmp_path, model)

    transform_step(
        context,
        {
            "method": "kill_exp_fg",
            "projector_dim": 2,
            "nonlinearity": "identity",
        },
        artifacts,
    )

    assert model.body.in_features == 6
    assert model.lm_head.in_features == 4
    spec = context.state["runtime"]["optimization"]["trainable_parameters"]
    assert spec.names == [
        "body.kill_exp_fg_weight_adapter.B",
        "body.kill_exp_fg_projector",
    ]
