from __future__ import annotations

import sys
import types

import torch

from pipeline.datasets import load_joined_text_encoding, load_token_batches
from pipeline.datasets import resolve_dataset_name


class FakeTokenizer:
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
        tokenizer=FakeTokenizer(),
        seed=0,
    )

    assert snapshot["actual_n_samples"] == 1
    assert sorted(batches[0].keys()) == ["attention_mask", "input_ids", "token_type_ids"]
    assert batches[0]["token_type_ids"].shape == (1, 4)


def test_load_joined_text_encoding_returns_joined_snapshot(monkeypatch) -> None:
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = lambda name, subset, split: {"text": ["alpha", "beta", "gamma"]}
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    encoded, snapshot = load_joined_text_encoding(
        data_cfg={"dataset": "toy", "split": "test"},
        tokenizer=FakeTokenizer(),
    )

    assert sorted(encoded.keys()) == ["attention_mask", "input_ids", "token_type_ids"]
    assert snapshot["dataset"] == "toy"
    assert snapshot["split"] == "test"
    assert snapshot["source_row_count"] == 3
    assert snapshot["total_token_count"] == 8


def test_load_token_batches_passes_text_data_files(monkeypatch) -> None:
    seen = {}

    def fake_load_dataset(name, subset, split, **kwargs):
        seen.update({"name": name, "subset": subset, "split": split, **kwargs})
        return {"text": ["alpha", "beta", "gamma"]}

    datasets = types.ModuleType("datasets")
    datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    batches, snapshot = load_token_batches(
        data_cfg={
            "dataset": "text",
            "split": "train",
            "data_files": ["https://example.invalid/calibration.txt"],
            "n_samples": 1,
            "seq_len": 4,
            "sample_mode": "joined_chunks",
        },
        tokenizer=FakeTokenizer(),
        seed=0,
    )

    assert len(batches) == 1
    assert seen == {
        "name": "text",
        "subset": None,
        "split": "train",
        "data_files": ["https://example.invalid/calibration.txt"],
    }
    assert snapshot["data_files"] == ["https://example.invalid/calibration.txt"]


def test_load_token_batches_row_views_preserves_view_metadata(monkeypatch) -> None:
    seen = {}

    def fake_load_dataset(name, subset, split, **kwargs):
        seen.update({"name": name, "subset": subset, "split": split, **kwargs})
        return [
            {
                "view_id": "A1_000000",
                "view_type": "packed",
                "atomic_ids": ["a1", "a2"],
                "source_counts": {"bartowski_v5": 2},
                "token_len": 4,
                "text": "alpha beta",
            },
            {
                "view_id": "A1_000001",
                "view_type": "packed",
                "atomic_ids": ["a3"],
                "source_counts": {"bartowski_v5": 1},
                "token_len": 4,
                "text": "gamma delta",
            },
        ]

    datasets = types.ModuleType("datasets")
    datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    batches, snapshot = load_token_batches(
        data_cfg={
            "dataset": "json",
            "split": "train",
            "data_files": ["views.jsonl"],
            "n_samples": 1,
            "seq_len": 4,
            "sample_mode": "row_views",
        },
        tokenizer=FakeTokenizer(),
        seed=0,
    )

    assert len(batches) == 1
    assert batches[0]["input_ids"].shape == (1, 4)
    assert seen == {
        "name": "json",
        "subset": None,
        "split": "train",
        "data_files": ["views.jsonl"],
    }
    assert snapshot["tokenization_mode"] == "row_views"
    assert snapshot["source_row_count"] == 2
    assert snapshot["selected_row_count"] == 1
    assert snapshot["views"][0]["view_id"] == "A1_000000"
    assert snapshot["views"][0]["atomic_ids"] == ["a1", "a2"]


def test_resolve_mlx_lm_calibration_v5_alias() -> None:
    assert resolve_dataset_name("mlx_lm_calibration_v5") == (
        "mlx-community/mlx_lm_calibration_v5",
        None,
    )
