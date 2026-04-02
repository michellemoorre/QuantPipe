from __future__ import annotations

from pathlib import Path

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.prepare import prepare_step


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
        step_name="prepare_kill_exp_fg",
        step_dir=tmp_path / "run" / "steps" / "prepare_kill_exp_fg",
    )
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)
    return context, artifacts


def test_prepare_step_preserves_baseline_with_zero_initialized_b(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = ToyBlock().eval()
    baseline = ToyBlock().eval()
    baseline.load_state_dict(model.state_dict())
    x = torch.randn(2, 4)

    context, artifacts = _make_context(tmp_path, model)
    prepare_step(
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


def test_prepare_step_adapts_linear_modules_and_records_metadata(tmp_path: Path) -> None:
    model = ToyBlock().eval()
    context, artifacts = _make_context(tmp_path, model)

    prepare_step(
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
    assert state["adapted_modules"] == ["fc1"]
    assert state["nonlinearity"] == "tanh"
    assert len(context.state["objects"]["kill_exp_fg_hooks"]) == 1


def test_forward_pre_hooks_after_adapter_observe_expanded_inputs() -> None:
    linear = torch.nn.Linear(4, 2, bias=False).eval()
    step_dir = Path("/tmp/kill-exp-fg-single-linear/steps/prepare_kill_exp_fg")
    step_dir.mkdir(parents=True, exist_ok=True)
    prepare_step(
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
            step_name="prepare_kill_exp_fg",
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
        step_name="prepare_kill_exp_fg",
        step_dir=Path("/tmp/kill-exp-fg-formula/steps/prepare_kill_exp_fg"),
    )
    artifacts.step_dir.mkdir(parents=True, exist_ok=True)

    prepare_step(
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
