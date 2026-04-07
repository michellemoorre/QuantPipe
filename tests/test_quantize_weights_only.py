from __future__ import annotations

from pipeline.steps.quantize import _resolve_activation_config


def test_resolve_activation_config_uses_stub_for_weights_only() -> None:
    cfg = _resolve_activation_config(
        {
            "weights_only": True,
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
        }
    )

    assert cfg["type"] == "int"
    assert cfg["n_bit"] == 16
    assert cfg["symmetric"] is True
    assert cfg["granularity"] == "per-token"
