from __future__ import annotations

import torch

from pipeline.datasets import _load_tokenized_row_blocks, BatchSpec


class ToyDataset:
    def __init__(self, rows):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)


class ToyTokenizer:
    def __call__(self, text: str, return_tensors: str | None = None):
        tokens = [ord(ch) - 96 for ch in text if ch.strip()]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([tokens], dtype=torch.long),
                "attention_mask": torch.ones(1, len(tokens), dtype=torch.long),
            }
        return {
            "input_ids": tokens,
            "attention_mask": [1] * len(tokens),
        }


def test_tokenized_row_blocks_matches_custom_json_dataset_semantics() -> None:
    dataset = ToyDataset([{"text": "ab"}, {"text": "cd"}, {"text": "efg"}])
    tokenizer = ToyTokenizer()
    spec = BatchSpec(
        dataset="toy",
        split="train",
        n_samples=2,
        seq_len=3,
        sample_mode="tokenized_row_blocks",
        join_texts_with="\n\n",
    )

    batches, snapshot = _load_tokenized_row_blocks(dataset, tokenizer, spec)

    assert [batch["input_ids"].tolist() for batch in batches] == [
        [[1, 2, 3]],
        [[4, 5, 6]],
    ]
    assert [batch["labels"].tolist() for batch in batches] == [
        [[1, 2, 3]],
        [[4, 5, 6]],
    ]
    assert snapshot["blocks"] == [
        {"block_index": 0, "token_start": 0, "token_end": 3},
        {"block_index": 1, "token_start": 3, "token_end": 6},
    ]
    assert snapshot["available_blocks"] == 2
    assert snapshot["tokenization_mode"] == "per_row_then_concatenate"
