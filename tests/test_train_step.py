from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.train import (
    CayleySGD,
    _build_optimizer,
    _resolve_trainable_parameters,
    train_step,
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


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "train"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="train", step_dir=step_dir)


def _context(tmp_path: Path, model: torch.nn.Module) -> RunContext:
    return RunContext(
        run_name="train-test",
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


def test_resolve_trainable_parameters_reads_state_metadata(tmp_path: Path) -> None:
    model = TinyAdapterLM()
    context = _context(tmp_path, model)
    context.state["objects"]["trainable_parameters"] = {
        "names": ["adapter_"],
        "stiefel_names": ["adapter_projector"],
    }

    named_params, stiefel_names = _resolve_trainable_parameters(model, context, {})

    assert [name for name, _ in named_params] == ["adapter_projector", "adapter_B"]
    assert stiefel_names == {"adapter_projector"}


def test_build_optimizer_creates_cayley_and_euclidean_groups() -> None:
    model = TinyAdapterLM()
    named_params = [
        ("adapter_projector", model.adapter_projector),
        ("adapter_B", model.adapter_B),
    ]

    optimizer = _build_optimizer(
        named_params,
        {"name": "cayley_sgd", "lr": 1e-2, "momentum": 0.1},
        {"adapter_projector"},
    )

    assert isinstance(optimizer, CayleySGD)
    assert len(optimizer.param_groups) == 2
    assert {group["stiefel"] for group in optimizer.param_groups} == {True, False}


def test_train_step_updates_only_selected_adapter_params(tmp_path: Path, monkeypatch) -> None:
    torch.manual_seed(0)
    model = TinyAdapterLM()
    base_weight_before = model.lm_head.weight.detach().clone()
    projector_before = model.adapter_projector.detach().clone()
    b_before = model.adapter_B.detach().clone()

    monkeypatch.setattr("pipeline.steps.train.load_token_batches", lambda **_: _batches())

    context = _context(tmp_path, model)
    artifacts = _artifacts(tmp_path)
    train_step(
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
    assert artifacts.metrics["optimizer"] == "adamw"
    assert artifacts.metrics["completed_steps"] == 3
    assert (artifacts.step_dir / "adapter_state.pt").exists()
    assert (artifacts.step_dir / "train_meta.json").exists()
