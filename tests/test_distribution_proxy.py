from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.evaluation.distribution_proxy import (
    _compute_teacher_proxy_entry,
    _evaluate_prompt,
    _evaluate_prompt_from_teacher_entry,
    _flatten_proxy_metrics,
    _load_teacher_cache,
    _longest_common_prefix,
    _save_teacher_cache,
    compute_position_metrics,
    compute_position_metrics_from_teacher_entry,
    load_distribution_prompt_records,
    resolve_distribution_proxy_config,
    run_distribution_proxy_eval,
)
from pipeline.steps.eval import eval_step


class TinyProxyLM(torch.nn.Module):
    def forward(self, input_ids, attention_mask=None, use_cache=None):
        del attention_mask, use_cache
        vocab = 5
        logits = torch.nn.functional.one_hot(input_ids % vocab, num_classes=vocab).to(torch.float32)
        return SimpleNamespace(logits=logits)


class CountingTinyProxyLM(TinyProxyLM):
    def __init__(self) -> None:
        super().__init__()
        self.forward_calls = 0

    def forward(self, *args, **kwargs):
        self.forward_calls += 1
        return super().forward(*args, **kwargs)


class RenderingTokenizer:
    eos_token_id = 2
    unk_token_id = 0

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        assert tokenize is True
        assert add_generation_prompt is True
        assert messages[-1]["role"] == "user"
        return {"input_ids": [11, 12, 13]}

    def encode(self, token, add_special_tokens=False):
        del token, add_special_tokens
        return []


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "eval"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="eval", step_dir=step_dir)


def _context(tmp_path: Path) -> RunContext:
    return RunContext(
        run_name="dist-proxy-test",
        seed=7,
        root_dir=tmp_path / "run",
        state={
            "model": TinyProxyLM(),
            "tokenizer": RenderingTokenizer(),
            "device": "cpu",
            "objects": {},
        },
    )


def test_topk_tail_kl_and_ear_match_full_vocab_when_topk_covers_vocab() -> None:
    teacher_logits = torch.tensor([[3.0, 1.0, -1.0], [0.5, 0.0, -0.5]])
    candidate_logits = torch.tensor([[2.5, 1.2, -0.7], [0.1, 0.3, -0.4]])
    targets = torch.tensor([0, 1])

    metrics = compute_position_metrics(
        teacher_logits=teacher_logits,
        candidate_logits=candidate_logits,
        targets=targets,
        top_k=3,
    )

    teacher_probs = teacher_logits.softmax(dim=-1)
    candidate_probs = candidate_logits.softmax(dim=-1)
    exact_kl = (
        teacher_probs
        * (teacher_logits.log_softmax(dim=-1) - candidate_logits.log_softmax(dim=-1))
    ).sum(dim=-1)
    exact_ear = torch.minimum(teacher_probs, candidate_probs).sum(dim=-1)

    assert metrics["kl"] == pytest.approx(exact_kl.tolist())
    assert metrics["ear"] == pytest.approx(exact_ear.tolist())


def test_top1_rank_and_lcp_metrics_are_computed() -> None:
    teacher_logits = torch.tensor([[4.0, 3.0, 0.0], [0.0, 2.0, 1.0]])
    candidate_logits = torch.tensor([[3.0, 4.0, 0.0], [0.0, 1.0, 2.0]])
    targets = torch.tensor([0, 1])

    metrics = compute_position_metrics(
        teacher_logits=teacher_logits,
        candidate_logits=candidate_logits,
        targets=targets,
        top_k=2,
    )

    assert metrics["top1_agree"] == [0.0, 0.0]
    assert metrics["q_rank_of_bf16_top1"] == [2.0, 2.0]
    assert _longest_common_prefix([1, 2, 3], [1, 2, 4]) == 2


def test_top1_agreement_uses_stable_argmax_for_ties() -> None:
    logits = torch.tensor([[1.0, 1.0, 0.0]])
    targets = torch.tensor([0])

    metrics = compute_position_metrics(
        teacher_logits=logits,
        candidate_logits=logits.clone(),
        targets=targets,
        top_k=2,
    )

    assert metrics["top1_agree"] == [1.0]


def test_evaluate_prompt_can_skip_lcp_candidate_greedy_path() -> None:
    teacher = CountingTinyProxyLM()
    candidate = CountingTinyProxyLM()

    result = _evaluate_prompt(
        record={"id": "p0", "slice": "synthetic", "input_ids": [1, 2]},
        teacher_model=teacher,
        candidate_model=candidate,
        teacher_device="cpu",
        candidate_device="cpu",
        top_k=3,
        path_length=2,
        stop_token_ids=set(),
        compute_lcp=False,
    )

    assert "lcp" not in result["summary"]
    assert result["lcp"] is None
    assert candidate.forward_calls == 1
    assert teacher.forward_calls == 3


def test_cached_teacher_entry_matches_direct_prompt_eval() -> None:
    teacher = TinyProxyLM()
    candidate = TinyProxyLM()
    record = {"id": "p0", "slice": "synthetic", "input_ids": [1, 2]}

    direct = _evaluate_prompt(
        record=record,
        teacher_model=teacher,
        candidate_model=candidate,
        teacher_device="cpu",
        candidate_device="cpu",
        top_k=3,
        path_length=2,
        stop_token_ids=set(),
        compute_lcp=True,
    )
    entry = _compute_teacher_proxy_entry(
        record=record,
        teacher_model=teacher,
        teacher_device="cpu",
        top_k=3,
        path_length=2,
        stop_token_ids=set(),
    )
    cached = _evaluate_prompt_from_teacher_entry(
        record=record,
        teacher_entry=entry,
        candidate_model=candidate,
        candidate_device="cpu",
        top_k=3,
        stop_token_ids=set(),
        compute_lcp=True,
    )

    assert cached["summary"].keys() == direct["summary"].keys()
    for key, value in direct["summary"].items():
        if isinstance(value, float):
            assert cached["summary"][key] == pytest.approx(value)
        else:
            assert cached["summary"][key] == value
    assert cached["weights"] == direct["weights"]
    assert cached["lcp"] == direct["lcp"]
    for key, values in direct["position_stats"].items():
        assert cached["position_stats"][key] == pytest.approx(values)


def test_cached_teacher_position_metrics_match_full_logits() -> None:
    teacher_logits = torch.tensor([[4.0, 3.0, 0.0], [0.0, 2.0, 1.0]])
    candidate_logits = torch.tensor([[3.0, 4.0, 0.0], [0.0, 1.0, 2.0]])
    targets = torch.tensor([0, 1])
    teacher_logz = torch.logsumexp(teacher_logits, dim=-1, keepdim=True)
    top_values, top_indices = torch.topk(teacher_logits, k=2, dim=-1)
    top_logp = top_values - teacher_logz
    teacher_top = torch.topk(teacher_logits, k=2, dim=-1)
    teacher_top1 = teacher_logits.argmax(dim=-1)
    entry = {
        "bf16_tokens": [0, 1],
        "vocab_size": 3,
        "top_indices": top_indices,
        "top_logp": top_logp,
        "p_tail": torch.clamp(1.0 - top_logp.exp().sum(dim=-1), min=1e-30),
        "teacher_top1": teacher_top1,
        "teacher_top1_logp": (
            teacher_logits.gather(-1, teacher_top1[:, None]) - teacher_logz
        ).squeeze(-1),
        "target_logp": (teacher_logits.gather(-1, targets[:, None]) - teacher_logz).squeeze(-1),
        "margin": teacher_top.values[:, 0] - teacher_top.values[:, 1],
    }

    full = compute_position_metrics(
        teacher_logits=teacher_logits,
        candidate_logits=candidate_logits,
        targets=targets,
        top_k=2,
    )
    cached = compute_position_metrics_from_teacher_entry(
        teacher_entry=entry,
        candidate_logits=candidate_logits,
        targets=targets,
    )

    for key, values in full.items():
        assert cached[key] == pytest.approx(values)


def test_teacher_cache_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "teacher-cache.pt"
    entry = {
        "bf16_tokens": [1, 2],
        "vocab_size": 5,
        "top_indices": torch.tensor([[1, 2]]),
        "top_logp": torch.tensor([[-0.1, -1.0]]),
        "p_tail": torch.tensor([0.1]),
        "teacher_top1": torch.tensor([1]),
        "teacher_top1_logp": torch.tensor([-0.1]),
        "target_logp": torch.tensor([-0.2]),
        "margin": torch.tensor([0.9]),
    }

    _save_teacher_cache(
        path=path,
        cache_key="abc",
        entries=[entry],
        meta={"n_prompts": 1},
    )
    loaded = _load_teacher_cache(path=path, cache_key="abc")

    assert loaded is not None
    assert loaded["key"] == "abc"
    assert loaded["meta"]["n_prompts"] == 1
    torch.testing.assert_close(loaded["entries"][0]["top_logp"], entry["top_logp"])
    assert _load_teacher_cache(path=path, cache_key="other") is None


def test_distribution_proxy_teacher_cache_hit_skips_teacher_load(tmp_path: Path, monkeypatch) -> None:
    prompt_file = tmp_path / "prompts.jsonl"
    prompt_file.write_text(
        json.dumps({"id": "p0", "slice": "synthetic", "input_ids": [1, 2]}) + "\n",
        encoding="utf-8",
    )
    load_calls = {"count": 0}

    def fake_load_hf_model(**_kwargs):
        load_calls["count"] += 1
        return SimpleNamespace(), TinyProxyLM(), "fake-token"

    monkeypatch.setattr("pipeline.steps.load._load_hf_model", fake_load_hf_model)
    config = {
        "teacher": {"hf_id": "fake-teacher", "dtype": "float32"},
        "data": {"prompt_file": str(prompt_file)},
        "generation": {"path_length": 2, "stop_token_ids": [], "stop_tokens": []},
        "metrics": {"top_k": 3, "compute_lcp": False},
        "teacher_cache": {"dir": str(tmp_path / "teacher-cache")},
    }

    first = run_distribution_proxy_eval(
        candidate_model=TinyProxyLM(),
        tokenizer=RenderingTokenizer(),
        processor=None,
        config=config,
        device="cpu",
        seed=7,
    )
    assert first["teacher"]["cache_hit"] is False
    assert load_calls["count"] == 1

    def fail_load_hf_model(**_kwargs):
        raise AssertionError("teacher should not be loaded on cache hit")

    monkeypatch.setattr("pipeline.steps.load._load_hf_model", fail_load_hf_model)
    second = run_distribution_proxy_eval(
        candidate_model=TinyProxyLM(),
        tokenizer=RenderingTokenizer(),
        processor=None,
        config=config,
        device="cpu",
        seed=7,
    )

    assert second["teacher"]["cache_hit"] is True
    assert second["results"]["config"]["teacher_cache"]["hit"] is True
    assert second["metrics"] == pytest.approx(first["metrics"])


def test_prompt_records_load_stored_or_rendered_input_ids(tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompts.jsonl"
    prompt_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "stored", "slice": "synthetic", "input_ids": [1, 2, 3]}),
                json.dumps({"id": "rendered", "slice": "general", "prompt": "hello"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records, snapshot = load_distribution_prompt_records(
        data_cfg={"prompt_file": str(prompt_file)},
        tokenizer=RenderingTokenizer(),
        processor=None,
        seed=7,
    )

    assert [record["input_ids"] for record in records] == [[1, 2, 3], [11, 12, 13]]
    assert snapshot["slice_counts"] == {"synthetic": 1, "general": 1}


def test_distribution_proxy_profile_expands_defaults_and_honors_overrides() -> None:
    resolved = resolve_distribution_proxy_config(
        {
            "method": "distribution_proxy",
            "profile": "standard",
            "teacher": {"hf_id": "teacher"},
            "data": {"prompt_dir": "/tmp/prompts"},
            "metrics": {"top_k": 96},
        }
    )

    assert resolved["data"]["prompt_file"] == "/tmp/prompts/standard.jsonl"
    assert resolved["data"]["meta_file"] == "/tmp/prompts/standard.meta.json"
    assert resolved["generation"]["path_length"] == 64
    assert resolved["metrics"]["top_k"] == 96
    assert resolved["metrics"]["compute_lcp"] is True


def test_distribution_proxy_flattened_metrics_are_headline_only() -> None:
    flattened = _flatten_proxy_metrics(
        overall={
            "kl_mean": 0.1,
            "kl_p95": 0.2,
            "ear_mean": 0.9,
            "top1_agree": 0.8,
            "confident_flip_rate": 0.01,
            "bf16_path_nll_gap": 0.03,
            "n_prompts": 10,
            "q_rank_of_bf16_top1_mean": 1.2,
        },
        by_slice={
            "mcq": {
                "kl_mean": 0.2,
                "n_prompts": 4,
                "q_rank_of_bf16_top1_mean": 2.0,
            }
        },
    )

    assert flattened == {
        "dist_proxy_kl_mean": 0.1,
        "dist_proxy_kl_p95": 0.2,
        "dist_proxy_ear_mean": 0.9,
        "dist_proxy_top1_agree": 0.8,
        "dist_proxy_confident_flip_rate": 0.01,
        "dist_proxy_bf16_path_nll_gap": 0.03,
        "dist_proxy_mcq_kl_mean": 0.2,
    }


def test_distribution_proxy_eval_step_writes_artifacts(tmp_path: Path, monkeypatch) -> None:
    def fake_distribution_proxy(*args, **kwargs):
        del args
        assert kwargs["config"]["data"]["prompt_file"].endswith("/ultrafast.jsonl")
        assert kwargs["config"]["metrics"]["compute_lcp"] is False
        return {
            "teacher": {"hf_id": "teacher"},
            "data_snapshot": {"prompt_file": "prompts.jsonl"},
            "results": {
                "overall": {"slice": "all", "n_prompts": 1, "kl_mean": 0.01},
                "by_slice": {"synthetic": {"slice": "synthetic", "n_prompts": 1, "kl_mean": 0.01}},
            },
            "per_prompt": [{"id": "p0", "slice": "synthetic", "kl_mean": 0.01}],
            "metrics": {"dist_proxy_kl_mean": 0.01},
        }

    monkeypatch.setattr("pipeline.steps.eval.run_distribution_proxy_eval", fake_distribution_proxy)
    artifacts = _artifacts(tmp_path)
    context = _context(tmp_path)

    eval_step(
        context,
        {
            "method": "distribution_proxy",
            "profile": "ultrafast",
            "teacher": {"hf_id": "teacher"},
        },
        artifacts,
    )

    assert artifacts.metrics["dist_proxy_kl_mean"] == 0.01
    assert (artifacts.step_dir / "dist_proxy_results.json").exists()
    assert (artifacts.step_dir / "dist_proxy_by_slice.json").exists()
    assert (artifacts.step_dir / "per_prompt_summary.jsonl").read_text(encoding="utf-8")
