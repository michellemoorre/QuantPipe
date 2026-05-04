from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "convert_gemma4_gguf_to_hf_checkpoint.py"


def _load_converter_module():
    spec = importlib.util.spec_from_file_location("convert_gemma4_gguf_to_hf_checkpoint", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gemma4_gguf_global_name_mapping() -> None:
    converter = _load_converter_module()

    assert (
        converter.gguf_to_hf_name("token_embd.weight")
        == "model.language_model.embed_tokens.weight"
    )
    assert (
        converter.gguf_to_hf_name("per_layer_model_proj.weight")
        == "model.language_model.per_layer_model_projection.weight"
    )
    assert converter.gguf_to_hf_name("rope_freqs.weight") is None


def test_gemma4_gguf_layer_name_mapping() -> None:
    converter = _load_converter_module()

    assert (
        converter.gguf_to_hf_name("blk.0.attn_q.weight")
        == "model.language_model.layers.0.self_attn.q_proj.weight"
    )
    assert (
        converter.gguf_to_hf_name("blk.41.post_norm.weight")
        == "model.language_model.layers.41.post_per_layer_input_norm.weight"
    )


def test_gemma4_gguf_unknown_name_rejected() -> None:
    converter = _load_converter_module()

    with pytest.raises(KeyError):
        converter.gguf_to_hf_name("blk.0.unknown.weight")


def test_gemma4_gguf_shared_kv_tensors_are_detected() -> None:
    converter = _load_converter_module()

    assert converter.is_hf_shared_kv_tensor("blk.24.attn_k.weight")
    assert converter.is_hf_shared_kv_tensor("blk.41.attn_v.weight")
    assert not converter.is_hf_shared_kv_tensor("blk.24.attn_q.weight")
