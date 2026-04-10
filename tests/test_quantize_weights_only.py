from __future__ import annotations

from pipeline.quantization.qlip import _resolve_activation_config


def test_resolve_activation_config_uses_stub_when_activations_are_omitted() -> None:
    cfg = _resolve_activation_config(
        {
            "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
        }
    )

    assert cfg["type"] == "int"
    assert cfg["n_bit"] == 32
    assert cfg["symmetric"] is True
    assert cfg["granularity"] == "per-batch"
