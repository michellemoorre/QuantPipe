from __future__ import annotations

import sys
import types

import torch

from pipeline.datasets import load_token_batches, resolve_text_encoder


class FakeProcessor:
    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        truncation: bool | None = None,
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor | list[int]]:
        token_count = max_length or 8
        values = list(range(1, token_count + 1))
        if return_tensors == "pt":
            tensor = torch.tensor([values], dtype=torch.long)
            return {
                "input_ids": tensor,
                "attention_mask": torch.ones_like(tensor),
                "token_type_ids": torch.zeros_like(tensor),
            }
        return {
            "input_ids": values,
            "attention_mask": [1] * len(values),
            "token_type_ids": [0] * len(values),
        }


def test_resolve_text_encoder_prefers_processor_for_multimodal_profile() -> None:
    tokenizer = object()
    processor = object()

    assert resolve_text_encoder(
        tokenizer=tokenizer,
        processor=processor,
        model_profile="multimodal_text",
    ) is processor
    assert resolve_text_encoder(
        tokenizer=tokenizer,
        processor=processor,
        model_profile="causal_lm",
    ) is tokenizer


def test_load_token_batches_preserves_extra_sequence_keys(monkeypatch) -> None:
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = lambda name, subset, split: {"text": ["alpha", "beta", "gamma"]}
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    batches, snapshot = load_token_batches(
        data_cfg={
            "dataset": "toy",
            "split": "test",
            "n_samples": 1,
            "seq_len": 4,
            "sample_mode": "joined_chunks",
        },
        tokenizer=None,
        text_encoder=FakeProcessor(),
        seed=0,
    )

    assert snapshot["actual_n_samples"] == 1
    assert sorted(batches[0].keys()) == ["attention_mask", "input_ids", "token_type_ids"]
    assert batches[0]["token_type_ids"].shape == (1, 4)
