from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.load import _resolve_hf_tokens, load_step


class FakeTokenizer:
    pass


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(8, 4)
        self.lm_head = torch.nn.Linear(4, 8, bias=False)
        self.lm_head.weight = torch.nn.Parameter(self.embed.weight)
        self.config = types.SimpleNamespace(tie_word_embeddings=True)
        self.moved_to = None

    def get_input_embeddings(self):
        return self.embed

    def eval(self):
        return self

    def to(self, device):
        self.moved_to = device
        return self


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "load_model"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="load_model", step_dir=step_dir)


def test_load_step_writes_meta_without_mutating_tied_lm_head(tmp_path: Path, monkeypatch) -> None:
    fake_tokenizer = FakeTokenizer()
    fake_model = FakeModel()

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: "cached-token"

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None: fake_tokenizer
    )
    transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda hf_id, torch_dtype=None, token=None: fake_model
    )

    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    context = RunContext(run_name="load-test", seed=3, root_dir=tmp_path / "run")
    artifacts = _artifacts(tmp_path)
    load_step(
        context,
        {
            "kind": "hf_causal_lm",
            "hf_id": "fake/model",
            "dtype": "float16",
            "device": "cpu",
        },
        artifacts,
    )

    assert context.state["model"] is fake_model
    assert context.state["tokenizer"] is fake_tokenizer
    assert context.state["device"] == "cpu"
    assert context.state["model_id"] == "fake/model"
    assert fake_model.config.tie_word_embeddings is True
    assert fake_model.lm_head.weight.data_ptr() == fake_model.embed.weight.data_ptr()
    assert fake_model.moved_to == "cpu"
    assert "processor" not in context.state
    assert "model_profile" not in context.state
    assert (artifacts.step_dir / "meta.json").exists()


def test_resolve_hf_tokens_includes_ordered_fallbacks() -> None:
    tokens = _resolve_hf_tokens(
        {},
        env={
            "HF_TOKEN": "primary",
            "HF_TOKEN_FALLBACK_1": "fallback-1",
            "HF_TOKEN_FALLBACK_2": "fallback-2",
            "HUGGINGFACE_TOKEN": "legacy-a",
            "HUGGING_FACE_HUB_TOKEN": "legacy-b",
        },
        cached_token="cached",
    )

    assert tokens == ["primary", "fallback-1", "fallback-2", "legacy-a", "legacy-b", "cached"]


def test_load_step_retries_with_hf_token_fallback(tmp_path: Path, monkeypatch) -> None:
    fake_tokenizer = FakeTokenizer()
    fake_model = FakeModel()
    seen_tokens: list[str | None] = []

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: None

    def tokenizer_from_pretrained(hf_id, token=None):
        seen_tokens.append(token)
        if token == "primary":
            raise RuntimeError("403 GatedRepoError: fallback token needed")
        return fake_tokenizer

    def model_from_pretrained(hf_id, torch_dtype=None, token=None):
        if token != "fallback":
            raise AssertionError(f"unexpected model token {token!r}")
        return fake_model

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=tokenizer_from_pretrained)
    transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_from_pretrained)

    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setenv("HF_TOKEN", "primary")
    monkeypatch.setenv("HF_TOKEN_FALLBACK_1", "fallback")

    context = RunContext(run_name="load-test", seed=3, root_dir=tmp_path / "run")
    artifacts = _artifacts(tmp_path)
    load_step(
        context,
        {
            "kind": "hf_causal_lm",
            "hf_id": "fake/model",
            "dtype": "float16",
            "device": "cpu",
        },
        artifacts,
    )

    assert seen_tokens == ["primary", "fallback"]
    assert context.state["model"] is fake_model


def test_load_step_supports_explicit_transformers_model_class(tmp_path: Path, monkeypatch) -> None:
    fake_tokenizer = FakeTokenizer()
    fake_model = FakeModel()

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: None

    class FakeConditionalGeneration:
        @staticmethod
        def from_pretrained(hf_id, torch_dtype=None, token=None):
            return fake_model

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None: fake_tokenizer
    )
    transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda hf_id, torch_dtype=None, token=None: None
    )
    transformers.FakeConditionalGeneration = FakeConditionalGeneration

    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    context = RunContext(run_name="load-test", seed=3, root_dir=tmp_path / "run")
    artifacts = _artifacts(tmp_path)
    load_step(
        context,
        {
            "kind": "hf_causal_lm",
            "hf_id": "fake/model",
            "dtype": "float16",
            "device": "cpu",
            "model_class": "FakeConditionalGeneration",
        },
        artifacts,
    )

    assert context.state["model"] is fake_model


def test_load_step_applies_plain_checkpoint_state_dict(tmp_path: Path, monkeypatch) -> None:
    fake_tokenizer = FakeTokenizer()
    fake_model = FakeModel()

    checkpoint_path = tmp_path / "checkpoint.pt"
    expected_weight = torch.arange(fake_model.embed.weight.numel(), dtype=torch.float32).reshape_as(
        fake_model.embed.weight
    )
    torch.save(
        {
            "embed.weight": expected_weight,
            "lm_head.weight": expected_weight,
        },
        checkpoint_path,
    )

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: None

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None: fake_tokenizer
    )
    transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda hf_id, torch_dtype=None, token=None: fake_model
    )

    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    context = RunContext(run_name="load-test", seed=3, root_dir=tmp_path / "run")
    artifacts = _artifacts(tmp_path)
    load_step(
        context,
        {
            "kind": "hf_causal_lm",
            "hf_id": "fake/model",
            "dtype": "float16",
            "device": "cpu",
            "checkpoint": {
                "path": str(checkpoint_path),
            },
        },
        artifacts,
    )

    assert torch.equal(fake_model.embed.weight, expected_weight)
    assert torch.equal(fake_model.lm_head.weight, expected_weight)
    assert context.state["model_checkpoint"]["applied"] is True
    assert context.state["model_checkpoint"]["source_key"] is None
    assert context.state["model_checkpoint"]["stripped_prefix"] is None


def test_load_step_applies_nested_checkpoint_with_prefix_normalization(
    tmp_path: Path,
    monkeypatch,
) -> None:
    fake_tokenizer = FakeTokenizer()
    fake_model = FakeModel()

    checkpoint_path = tmp_path / "checkpoint_nested.pt"
    expected_weight = torch.full_like(fake_model.embed.weight, 3.0)
    torch.save(
        {
            "model": {
                "model.embed.weight": expected_weight,
                "model.lm_head.weight": expected_weight,
            }
        },
        checkpoint_path,
    )

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: None

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None: fake_tokenizer
    )
    transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda hf_id, torch_dtype=None, token=None: fake_model
    )

    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    context = RunContext(run_name="load-test", seed=3, root_dir=tmp_path / "run")
    artifacts = _artifacts(tmp_path)
    load_step(
        context,
        {
            "kind": "hf_causal_lm",
            "hf_id": "fake/model",
            "dtype": "float16",
            "device": "cpu",
            "checkpoint": {
                "path": str(checkpoint_path),
                "key": "model",
            },
        },
        artifacts,
    )

    assert torch.equal(fake_model.embed.weight, expected_weight)
    assert torch.equal(fake_model.lm_head.weight, expected_weight)
    assert context.state["model_checkpoint"]["applied"] is True
    assert context.state["model_checkpoint"]["source_key"] == "model"
    assert context.state["model_checkpoint"]["stripped_prefix"] == "model."


def test_load_step_rejects_legacy_profile_and_tokenizer_keys(tmp_path: Path) -> None:
    context = RunContext(run_name="load-test", seed=3, root_dir=tmp_path / "run")
    artifacts = _artifacts(tmp_path)

    with pytest.raises(ValueError, match="Unsupported load config keys"):
        load_step(
            context,
            {
                "kind": "hf_causal_lm",
                "hf_id": "fake/model",
                "dtype": "float16",
                "device": "cpu",
                "profile": "multimodal_text",
            },
            artifacts,
        )
