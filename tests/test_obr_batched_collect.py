from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from pipeline.steps.obr import _collate_obr_layer_samples


@dataclass(frozen=True)
class _Sample:
    hidden_state: torch.Tensor
    args_tail: tuple[Any, ...]
    kwargs: dict[str, Any]
    position_embeddings_by_type: dict[str, Any]
    attention_mask_by_type: dict[str, Any]
    per_layer_inputs: torch.Tensor | None


def test_obr_collate_batches_hidden_state_but_reuses_identical_metadata():
    pos = torch.randn(5, 3)
    samples = [
        _Sample(
            hidden_state=torch.full((5, 4), float(index)),
            args_tail=(),
            kwargs={},
            position_embeddings_by_type={"full_attention": pos},
            attention_mask_by_type={},
            per_layer_inputs=torch.full((5, 2), float(index + 1)),
        )
        for index in range(2)
    ]

    batch = _collate_obr_layer_samples(samples)

    assert batch.hidden_state.shape == (2, 5, 4)
    assert batch.per_layer_inputs is not None
    assert batch.per_layer_inputs.shape == (2, 5, 2)
    assert batch.position_embeddings_by_type["full_attention"].shape == (5, 3)
    torch.testing.assert_close(batch.position_embeddings_by_type["full_attention"], pos)


def test_obr_collate_batches_leading_singleton_metadata():
    samples = [
        _Sample(
            hidden_state=torch.full((1, 5, 4), float(index)),
            args_tail=(),
            kwargs={},
            position_embeddings_by_type={
                "full_attention": torch.full((1, 5, 3), float(index))
            },
            attention_mask_by_type={},
            per_layer_inputs=None,
        )
        for index in range(2)
    ]

    batch = _collate_obr_layer_samples(samples)

    assert batch.hidden_state.shape == (2, 5, 4)
    assert batch.position_embeddings_by_type["full_attention"].shape == (2, 5, 3)
