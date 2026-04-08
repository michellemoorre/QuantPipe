from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.eval import eval_step


class TinyEvalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 11, hidden_size: int = 4) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        hidden = self.embed(input_ids)
        logits = self.lm_head(hidden)
        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        shift_labels = labels[:, 1:].reshape(-1)
        loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)


class TinyNaNEvalLM(TinyEvalLM):
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        outputs = super().forward(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return SimpleNamespace(loss=torch.tensor(float("nan")), logits=outputs.logits)


class TinyMultimodalEvalLM(TinyEvalLM):
    def __init__(self, vocab_size: int = 11, hidden_size: int = 4) -> None:
        super().__init__(vocab_size=vocab_size, hidden_size=hidden_size)
        self.seen_use_cache = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool | None = None,
    ) -> SimpleNamespace:
        self.seen_use_cache = use_cache
        hidden = self.embed(input_ids)
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits)


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "eval"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="eval", step_dir=step_dir)


def _context(tmp_path: Path, model: torch.nn.Module) -> RunContext:
    return RunContext(
        run_name="eval-test",
        seed=7,
        root_dir=tmp_path / "run",
        state={
            "model": model,
            "tokenizer": object(),
            "device": "cpu",
            "model_profile": "causal_lm",
            "objects": {},
        },
    )


def _batches() -> tuple[list[dict[str, torch.Tensor]], dict[str, object]]:
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
    }
    return [batch, batch], {"dataset": "toy", "split": "test"}


def test_eval_step_reports_perplexity_for_finite_loss(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.steps.eval.load_token_batches", lambda **_: _batches())

    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, TinyEvalLM())
    eval_step(
        context,
        {
            "data": {"dataset": "toy", "split": "test", "n_samples": 2, "seq_len": 4},
            "metrics": {"perplexity": {}},
        },
        artifacts,
    )

    assert artifacts.metrics["perplexity"] > 0.0
    assert (artifacts.step_dir / "meta.json").exists()


def test_eval_step_raises_on_non_finite_loss(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.steps.eval.load_token_batches", lambda **_: _batches())

    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, TinyNaNEvalLM())
    with pytest.raises(RuntimeError, match="Non-finite eval loss"):
        eval_step(
            context,
            {
                "data": {"dataset": "toy", "split": "test", "n_samples": 2, "seq_len": 4},
                "metrics": {"perplexity": {}},
            },
            artifacts,
        )


def test_eval_step_multimodal_protocol_uses_manual_cross_entropy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.steps.eval.load_token_batches", lambda **_: _batches())

    model = TinyMultimodalEvalLM()
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, model)
    context.state["model_profile"] = "multimodal_text"
    context.state["tokenizer"] = SimpleNamespace(pad_token_id=None)

    eval_step(
        context,
        {
            "data": {"dataset": "toy", "split": "test", "n_samples": 2, "seq_len": 4},
            "metrics": {"perplexity": {}},
        },
        artifacts,
    )

    assert artifacts.metrics["perplexity"] > 0.0
    assert model.seen_use_cache is False
