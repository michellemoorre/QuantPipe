from __future__ import annotations

import torch

from experiments.spectral_calibration.select_rows import (
    _greedy_select,
    _normalize_layer_keys,
)


def test_normalize_layer_keys_accepts_legacy_tuple_strings() -> None:
    assert _normalize_layer_keys(["(19, 'mlp_in')", "33:mlp_in", "layers.8.mlp_in"]) == [
        "layers.19.mlp_in",
        "layers.33.mlp_in",
        "layers.8.mlp_in",
    ]


def test_greedy_select_uses_canonical_layer_keys() -> None:
    score_rows = [
        {
            "row_id": "row_low",
            "scores": {"layers.19.mlp_in": torch.eye(2) * 0.1},
        },
        {
            "row_id": "row_high",
            "scores": {"layers.19.mlp_in": torch.eye(2) * 0.9},
        },
    ]

    selected = _greedy_select(
        score_rows=score_rows,
        target_layers=_normalize_layer_keys(["(19, 'mlp_in')"]),
        count=1,
        eps=1.0e-4,
    )

    assert selected == ["row_high"]
