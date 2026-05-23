from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.quantization.gptq import quantize_weight_gptq
from pipeline.quantization.packed_checkpoint import (
    HYBRID_CHECKPOINT_FORMAT,
    compact_packed_weight_payload,
    dequantize_packed_weight,
    load_hybrid_checkpoint,
    save_hybrid_checkpoint,
)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.0, atol=1.0e-6)


def validate_manual_compact_roundtrip() -> None:
    codes = torch.tensor(
        [[[-4, -3, -2, -1, 0, 1, 2, 3], [3, 2, 1, 0, -1, -2, -3, -4]]],
        dtype=torch.int8,
    )
    scale_q = torch.tensor([[[64], [16]]], dtype=torch.int8)
    scale_d = torch.tensor([[0.125, 0.25]], dtype=torch.bfloat16)
    payload = {
        "format": "torsionquant_llama_k_weight_v1",
        "shape": (1, 16),
        "padded_in_features": 16,
        "n_bit": 3,
        "block_size": 8,
        "symmetric": True,
        "scale_quantization": True,
        "superblock_size": 8,
        "weight_mode": "llama",
        "codes": codes,
        "group_scales": (scale_q.float() * scale_d.float().unsqueeze(-1)).reshape(1, 2),
        "scale_q": scale_q,
        "scale_d": scale_d,
    }
    compact = compact_packed_weight_payload(payload)
    if "codes" in compact or "group_scales" in compact:
        raise AssertionError("compact payload kept redundant dense code/scale tensors")
    recovered = dequantize_packed_weight(compact, dtype=torch.float32, device="cpu")
    expected = (
        codes.float()
        * (scale_q.float() * scale_d.float().unsqueeze(-1)).reshape(1, 2).unsqueeze(-1)
    ).reshape(1, 16)
    _assert_close(recovered, expected)


def validate_gptq_payload_roundtrip() -> None:
    torch.manual_seed(0)
    weight = torch.randn(4, 16, dtype=torch.float32)
    hessian = torch.eye(16, dtype=torch.float32)
    quantized, _meta, payload = quantize_weight_gptq(
        weight,
        hessian=hessian,
        samples=1,
        module_config={
            "weights_scheme": {"type": "int", "n_bit": 3, "symmetric": True},
            "weights_granularity": {"type": "block", "axis": 0, "block_size": 4},
        },
        blocksize=4,
        percdamp=0.01,
        mse=True,
        k_cfg={
            "gptq_scale_quantization": True,
            "scale_quantization": True,
            "superblock_size": 8,
        },
        capture_payload=True,
    )
    if payload is None:
        raise AssertionError("GPTQ did not produce a packed payload")
    compact = compact_packed_weight_payload(payload)
    if "codes" in compact or "group_scales" in compact:
        raise AssertionError("GPTQ compact payload kept redundant dense code/scale tensors")
    recovered = dequantize_packed_weight(compact, dtype=torch.float32, device="cpu")
    _assert_close(recovered, quantized)


def validate_asymmetric_side_q_roundtrip() -> None:
    codes = torch.tensor(
        [[[0, 1, 2, 3], [4, 5, 6, 7], [1, 3, 5, 7], [0, 2, 4, 6]]],
        dtype=torch.uint8,
    )
    scale_q = torch.tensor([[[4, 8], [12, 15]]], dtype=torch.uint8)
    min_q = torch.tensor([[[1, 2], [3, 4]]], dtype=torch.uint8)
    scale_d = torch.tensor([[0.125, 0.25]], dtype=torch.bfloat16)
    min_d = torch.tensor([[0.5, 0.75]], dtype=torch.bfloat16)
    scales = (scale_q.float() * scale_d.float().unsqueeze(-1)).reshape(1, 4)
    mins = (min_q.float() * min_d.float().unsqueeze(-1)).reshape(1, 4)
    payload = {
        "format": "torsionquant_groupwise_weight_v1",
        "shape": (1, 16),
        "n_bit": 3,
        "block_size": 4,
        "symmetric": False,
        "scale_quantization": True,
        "superblock_size": 8,
        "side_q_bits": 4,
        "codes": codes,
        "group_scales": scales,
        "group_mins": mins,
        "scale_q": scale_q,
        "scale_d": scale_d,
        "min_q": min_q,
        "min_d": min_d,
    }
    compact = compact_packed_weight_payload(payload)
    for redundant_key in ("codes", "group_scales", "group_mins", "scale_q", "min_q"):
        if redundant_key in compact:
            raise AssertionError(f"compact asymmetric payload kept redundant {redundant_key}")
    recovered = dequantize_packed_weight(compact, dtype=torch.float32, device="cpu")
    expected = (codes.float() * scales.unsqueeze(-1) - mins.unsqueeze(-1)).reshape(1, 16)
    _assert_close(recovered, expected)


def validate_hybrid_gguf_roundtrip() -> None:
    payload = {
        "format": HYBRID_CHECKPOINT_FORMAT,
        "model_id": "unit-test",
        "dense_state_dict": {
            "tiny.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
            "tiny.scalar": torch.tensor(1.25, dtype=torch.bfloat16),
        },
        "quantized_modules": {},
        "ple_payloads": {},
        "metadata": {"purpose": "packed-checkpoint-validation"},
        "excluded_dense_state_keys": [],
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "checkpoint.gguf"
        save_hybrid_checkpoint(path, payload)
        recovered = load_hybrid_checkpoint(path)
    if recovered["format"] != HYBRID_CHECKPOINT_FORMAT:
        raise AssertionError("GGUF hybrid checkpoint did not preserve format marker")
    _assert_close(
        recovered["dense_state_dict"]["tiny.weight"],
        payload["dense_state_dict"]["tiny.weight"],
    )
    _assert_close(
        recovered["dense_state_dict"]["tiny.scalar"],
        payload["dense_state_dict"]["tiny.scalar"],
    )


def main() -> None:
    validate_manual_compact_roundtrip()
    validate_gptq_payload_roundtrip()
    validate_asymmetric_side_q_roundtrip()
    validate_hybrid_gguf_roundtrip()
    print("packed checkpoint validation passed")


if __name__ == "__main__":
    main()
