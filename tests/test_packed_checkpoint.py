import torch

from pipeline.quantization.packed_checkpoint import (
    compact_packed_weight_payload,
    dequantize_packed_weight,
)


def test_compact_symmetric_w3_payload_round_trips() -> None:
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

    assert "codes" not in compact
    assert "group_scales" not in compact
    recovered = dequantize_packed_weight(compact, dtype=torch.float32, device="cpu")
    expected = (
        codes.float()
        * (scale_q.float() * scale_d.float().unsqueeze(-1)).reshape(1, 2).unsqueeze(-1)
    ).reshape(1, 16)
    torch.testing.assert_close(recovered, expected)


def test_compact_affine_w4_payload_round_trips() -> None:
    codes = torch.tensor(
        [[[0, 1, 2, 3], [15, 14, 13, 12]]],
        dtype=torch.uint8,
    )
    scale_q = torch.tensor([[[16, 32]]], dtype=torch.uint8)
    min_q = torch.tensor([[[4, 8]]], dtype=torch.uint8)
    scale_d = torch.tensor([[0.25]], dtype=torch.bfloat16)
    min_d = torch.tensor([[0.5]], dtype=torch.bfloat16)
    payload = {
        "format": "torsionquant_groupwise_weight_v1",
        "shape": (1, 8),
        "n_bit": 4,
        "block_size": 4,
        "symmetric": False,
        "scale_quantization": True,
        "superblock_size": 8,
        "codes": codes,
        "group_scales": (scale_q.float() * scale_d.float().unsqueeze(-1)).reshape(1, 2),
        "group_mins": (min_q.float() * min_d.float().unsqueeze(-1)).reshape(1, 2),
        "scale_q": scale_q,
        "scale_d": scale_d,
        "min_q": min_q,
        "min_d": min_d,
    }

    compact = compact_packed_weight_payload(payload)

    assert "codes" not in compact
    assert "group_scales" not in compact
    assert "group_mins" not in compact
    recovered = dequantize_packed_weight(compact, dtype=torch.float32, device="cpu")
    scales = (scale_q.float() * scale_d.float().unsqueeze(-1)).reshape(1, 2)
    mins = (min_q.float() * min_d.float().unsqueeze(-1)).reshape(1, 2)
    expected = (codes.float() * scales.unsqueeze(-1) - mins.unsqueeze(-1)).reshape(1, 8)
    torch.testing.assert_close(recovered, expected)
