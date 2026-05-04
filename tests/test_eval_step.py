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
        use_cache: bool | None = None,
    ) -> SimpleNamespace:
        hidden = self.embed(input_ids)
        logits = self.lm_head(hidden)
        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        shift_labels = labels[:, 1:].reshape(-1)
        valid = shift_labels.ne(-100)
        loss = torch.nn.functional.cross_entropy(shift_logits[valid], shift_labels[valid])
        return SimpleNamespace(loss=loss, logits=logits, seen_use_cache=use_cache)


class TinyNaNEvalLM(TinyEvalLM):
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
    ) -> SimpleNamespace:
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=use_cache,
        )
        return SimpleNamespace(loss=torch.tensor(float("nan")), logits=outputs.logits)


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
            "objects": {},
        },
    )


def _joined_encoding() -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    encoded = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
        "attention_mask": torch.ones(1, 6, dtype=torch.long),
    }
    snapshot = {"dataset": "toy", "split": "test", "total_token_count": 6}
    return encoded, snapshot


def test_eval_step_reports_perplexity_for_blockwise_protocol(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.steps.eval.load_joined_text_encoding", lambda **_: _joined_encoding())

    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, TinyEvalLM())
    eval_step(
        context,
        {
            "data": {"dataset": "toy", "split": "test", "seq_len": 3},
            "metrics": {"perplexity": {}},
            "protocol": "blockwise",
        },
        artifacts,
    )

    assert artifacts.metrics["perplexity"] > 0.0
    assert (artifacts.step_dir / "meta.json").exists()


def test_eval_step_reports_perplexity_for_sliding_window_protocol(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.steps.eval.load_joined_text_encoding", lambda **_: _joined_encoding())

    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, TinyEvalLM())
    eval_step(
        context,
        {
            "data": {"dataset": "toy", "split": "test", "max_length": 4, "stride": 2},
            "metrics": {"perplexity": {}},
            "protocol": "sliding_window",
        },
        artifacts,
    )

    assert artifacts.metrics["perplexity"] > 0.0


def test_eval_step_raises_on_non_finite_loss(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.steps.eval.load_joined_text_encoding", lambda **_: _joined_encoding())

    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, TinyNaNEvalLM())
    with pytest.raises(RuntimeError, match="Non-finite eval loss"):
        eval_step(
            context,
            {
                "data": {"dataset": "toy", "split": "test", "seq_len": 3},
                "metrics": {"perplexity": {}},
                "protocol": "blockwise",
            },
            artifacts,
        )


def test_eval_step_requires_explicit_perplexity_protocol(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.steps.eval.load_joined_text_encoding", lambda **_: _joined_encoding())

    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, TinyEvalLM())
    with pytest.raises(ValueError, match="eval.protocol is required"):
        eval_step(
            context,
            {
                "data": {"dataset": "toy", "split": "test", "seq_len": 3},
                "metrics": {"perplexity": {}},
            },
            artifacts,
        )


def test_eval_step_writes_per_task_lm_eval_artifacts(tmp_path: Path, monkeypatch) -> None:
    def fake_lm_eval(*args, **kwargs):
        return {
            "tasks": {
                "hellaswag": {"acc_norm,none": 0.75},
                "mmlu": {"acc,none": 0.66},
            },
            "groups": {},
            "group_subtasks": {"mmlu": ["mmlu_abstract_algebra", "mmlu_anatomy"]},
            "samples": {
                "hellaswag": [
                    {
                        "doc_id": 0,
                        "arguments": [["ctx", " continuation"]],
                        "resps": [[-1.23, False]],
                        "filtered_resps": [False],
                    }
                ]
            },
            "lm_eval_version": "test",
            "raw_results": {
                "results": {
                    "hellaswag": {"acc_norm,none": 0.75},
                    "mmlu": {"acc,none": 0.66},
                }
            },
        }

    monkeypatch.setattr(
        "pipeline.evaluation.lm_eval_harness.run_lm_eval_harness",
        fake_lm_eval,
    )

    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path, TinyEvalLM())
    eval_step(
        context,
        {
            "method": "lm_eval",
            "tasks": ["hellaswag", "mmlu"],
            "num_fewshot": 0,
        },
        artifacts,
    )

    assert artifacts.metrics["hellaswag"]["acc_norm,none"] == 0.75
    assert artifacts.metrics["mmlu"]["acc,none"] == 0.66
    assert (artifacts.step_dir / "lm_eval_results.json").exists()
    assert (artifacts.step_dir / "tasks" / "hellaswag.json").exists()
    assert (artifacts.step_dir / "tasks" / "mmlu.json").exists()
    assert (artifacts.step_dir / "samples" / "hellaswag.json").exists()
