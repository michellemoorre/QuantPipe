from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.load import _resolve_hf_tokens, load_step


class FakeTokenizer:
    def __init__(self) -> None:
        self.add_bos_token = True
        self.add_eos_token = True
        self.pad_token = None
        self.eos_token = "<eos>"


class FakeProcessor:
    def __init__(self, tokenizer: FakeTokenizer) -> None:
        self.tokenizer = tokenizer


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


def test_load_step_writes_meta_and_clones_tied_lm_head(tmp_path: Path, monkeypatch) -> None:
    fake_tokenizer = FakeTokenizer()
    fake_model = FakeModel()

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: "cached-token"

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, use_fast=True: fake_tokenizer
    )
    transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, **kwargs: FakeProcessor(fake_tokenizer)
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
            "tokenizer": {
                "add_bos_token": False,
                "add_eos_token": False,
                "pad_token": "eos",
            },
        },
        artifacts,
    )

    assert context.state["model"] is fake_model
    assert context.state["tokenizer"] is fake_tokenizer
    assert context.state["device"] == "cpu"
    assert context.state["model_id"] == "fake/model"
    assert fake_model.config.tie_word_embeddings is False
    assert fake_model.lm_head.weight.data_ptr() != fake_model.embed.weight.data_ptr()
    assert fake_model.moved_to == "cpu"
    assert fake_tokenizer.add_bos_token is False
    assert fake_tokenizer.add_eos_token is False
    assert fake_tokenizer.pad_token == fake_tokenizer.eos_token
    assert (artifacts.step_dir / "meta.json").exists()


def test_load_step_preserves_tokenizer_defaults_without_explicit_config(
    tmp_path: Path,
    monkeypatch,
) -> None:
    fake_tokenizer = FakeTokenizer()
    fake_model = FakeModel()

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: "cached-token"

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, use_fast=True: fake_tokenizer
    )
    transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, **kwargs: FakeProcessor(fake_tokenizer)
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

    assert fake_tokenizer.add_bos_token is True
    assert fake_tokenizer.add_eos_token is True
    assert fake_tokenizer.pad_token is None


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

    def tokenizer_from_pretrained(hf_id, token=None, use_fast=True):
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
    transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, **kwargs: FakeProcessor(fake_tokenizer)
    )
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
            "tokenizer": {
                "add_bos_token": False,
            },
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
        from_pretrained=lambda hf_id, token=None, use_fast=True: fake_tokenizer
    )
    transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, **kwargs: FakeProcessor(fake_tokenizer)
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
            "tokenizer": {
                "add_bos_token": False,
            },
        },
        artifacts,
    )

    assert context.state["model"] is fake_model


def test_load_step_uses_processor_tokenizer_for_multimodal_profile(tmp_path: Path, monkeypatch) -> None:
    processor_tokenizer = FakeTokenizer()
    fallback_tokenizer = FakeTokenizer()
    fake_model = FakeModel()

    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.get_token = lambda: None

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, use_fast=True: fallback_tokenizer
    )
    transformers.AutoProcessor = types.SimpleNamespace(
        from_pretrained=lambda hf_id, token=None, **kwargs: FakeProcessor(processor_tokenizer)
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
            "profile": "multimodal_text",
            "hf_id": "fake/model",
            "dtype": "float16",
            "device": "cpu",
        },
        artifacts,
    )

    assert context.state["processor"].tokenizer is processor_tokenizer
    assert context.state["tokenizer"] is processor_tokenizer
    assert context.state["model_profile"] == "multimodal_text"
