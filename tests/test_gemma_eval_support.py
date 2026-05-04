from __future__ import annotations

import sys
import types

import pytest
import torch

from pipeline.datasets import load_token_batches
from pipeline.evaluation.lm_eval_harness import _add_hflm_kwarg_if_requested
from pipeline.selectors import (
    filter_named_modules,
    iter_named_linear_modules,
    resolve_excluded_module_names,
    validate_protected_module_selection,
)


class RecordingTokenizer:
    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    def __call__(self, text: str, return_tensors: str | None = None, **_kwargs):
        self.seen_texts.append(text)
        values = [1, 2, 3, 4]
        tensor = torch.tensor([values], dtype=torch.long)
        return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}


class FakeProcessor:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        assert tokenize is False
        assert add_generation_prompt is False
        assert kwargs["enable_thinking"] is False
        content = messages[-1]["content"][0]["text"]
        return f"<chat>{content}</chat>"


def test_chat_template_formatting_uses_processor(monkeypatch) -> None:
    class FakeDataset:
        def __init__(self) -> None:
            self.text = ["alpha"]

        def __getitem__(self, key):
            if key == "text":
                return self.text
            return {"text": self.text[key]}

    datasets = types.ModuleType("datasets")
    datasets.load_dataset = lambda name, subset, split: FakeDataset()
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    tokenizer = RecordingTokenizer()
    batches, snapshot = load_token_batches(
        data_cfg={
            "dataset": "toy",
            "split": "test",
            "n_samples": 1,
            "seq_len": 4,
            "sample_mode": "random_rows",
            "format": "chat_template",
            "chat_template": {
                "content_format": "multimodal_text",
                "enable_thinking": False,
            },
        },
        tokenizer=tokenizer,
        processor=FakeProcessor(),
        seed=0,
    )

    assert batches[0]["input_ids"].shape == (1, 4)
    assert tokenizer.seen_texts == ["<chat>alpha</chat>"]
    assert snapshot["text_format"] == "chat_template"


def test_protected_module_guard_rejects_selected_ple_module() -> None:
    model = torch.nn.Module()
    model.per_layer_projection = torch.nn.Linear(4, 4)
    model.safe = torch.nn.Linear(4, 4)

    selected = list(iter_named_linear_modules(model))
    with pytest.raises(ValueError, match="protected modules"):
        validate_protected_module_selection(
            model,
            selected,
            {"protected_module_patterns": ["*per_layer*"]},
            action="quantize",
        )


def test_wildcard_exclusion_removes_protected_module() -> None:
    model = torch.nn.Module()
    model.per_layer_projection = torch.nn.Linear(4, 4)
    model.safe = torch.nn.Linear(4, 4)
    config = {
        "exclude_module_patterns": ["*per_layer*"],
        "protected_module_patterns": ["*per_layer*"],
        "require_protected_module_match": True,
    }

    exclude = resolve_excluded_module_names(config, exclude_lm_head_default=False)
    selected = filter_named_modules(iter_named_linear_modules(model), exclude=exclude)
    selection_guard = validate_protected_module_selection(
        model,
        selected,
        config,
        action="quantize",
    )

    assert [name for name, _module in selected] == ["safe"]
    assert selection_guard["protected_module_matches"][0]["name"] == "per_layer_projection"


def test_lm_eval_chat_template_kwarg_requires_harness_support() -> None:
    class FakeHFLM:
        def __init__(self, pretrained, tokenizer) -> None:
            del pretrained, tokenizer

    with pytest.raises(RuntimeError, match="apply_chat_template"):
        _add_hflm_kwarg_if_requested(
            FakeHFLM,
            {},
            "apply_chat_template",
            True,
        )


def test_lm_eval_chat_template_kwarg_is_forwarded_when_supported() -> None:
    class FakeHFLM:
        def __init__(self, pretrained, tokenizer, apply_chat_template=False) -> None:
            del pretrained, tokenizer, apply_chat_template

    kwargs = {}
    _add_hflm_kwarg_if_requested(
        FakeHFLM,
        kwargs,
        "apply_chat_template",
        True,
    )

    assert kwargs == {"apply_chat_template": True}


def test_lm_eval_enable_thinking_kwarg_is_forwarded_when_supported() -> None:
    class FakeHFLM:
        def __init__(self, pretrained, tokenizer, enable_thinking=None) -> None:
            del pretrained, tokenizer, enable_thinking

    kwargs = {}
    _add_hflm_kwarg_if_requested(
        FakeHFLM,
        kwargs,
        "enable_thinking",
        False,
    )

    assert kwargs == {"enable_thinking": False}
