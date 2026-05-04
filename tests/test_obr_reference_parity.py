from __future__ import annotations

import torch

from pipeline.transforms.obr import (
    ObrModuleStats,
    apply_obr_to_weight,
    build_weight_quantizer,
    partition_retained_columns,
)
from tests.obr_toy import ToyCausalLM, calibration_batches


def test_obr_stats_count_sequences_not_tokens() -> None:
    layer = torch.nn.Linear(8, 3, bias=False)
    stats = ObrModuleStats.from_layer(layer)
    batch = torch.randn(2, 4, 8, dtype=torch.float32)

    stats.add_batch(batch)

    assert stats.nsamples == 2
    assert stats.xtx.shape == (8, 8)
    assert stats.scaler_row.shape == (8,)


def test_partition_retained_columns_uses_retained_set_size() -> None:
    retained = torch.tensor([1, 7, 8, 15], dtype=torch.long)

    left_half, right_half = partition_retained_columns(retained, obr_alpha=0.5)
    left_quarter, right_quarter = partition_retained_columns(retained, obr_alpha=0.25)

    assert torch.equal(left_half, torch.tensor([0, 1]))
    assert torch.equal(right_half, torch.tensor([2, 3]))
    assert torch.equal(left_quarter, torch.tensor([0]))
    assert torch.equal(right_quarter, torch.tensor([1, 2, 3]))


def test_apply_obr_to_weight_returns_sparse_quantized_tensor() -> None:
    weight = torch.tensor(
        [
            [1.20, -0.85, 0.35, 0.95, -0.60, 0.42, 1.05, -1.15],
            [-0.55, 0.70, 1.10, -1.30, 0.48, -0.92, 0.65, 0.88],
        ],
        dtype=torch.float32,
    )
    xtx = torch.eye(8, dtype=torch.float32)
    scaler_row = torch.tensor([1.0, 2.0, 1.4, 0.9, 1.3, 0.7, 1.1, 0.8], dtype=torch.float32)
    quantizer = build_weight_quantizer(
        {
            "type": "int",
            "n_bit": 4,
            "symmetric": True,
            "granularity": "per-channel",
        },
        weight_clip=False,
    )

    result = apply_obr_to_weight(
        dense_weight=weight,
        xtx=xtx,
        scaler_row=scaler_row,
        pruning_type="semi-structured",
        scheme_meta={"n": 1, "m": 2, "pattern": "1:2"},
        quantizer=quantizer,
        percdamp=0.01,
        obr_alpha=0.5,
    )

    assert result.mask.shape == weight.shape
    assert result.restored.shape == weight.shape
    assert result.quantized.shape == weight.shape
    assert torch.all(result.quantized[~result.mask] == 0)
    assert int(result.mask.count_nonzero().item()) == weight.numel() // 2


def test_layer1_stats_change_after_layer0_mutation() -> None:
    torch.manual_seed(0)
    model = ToyCausalLM().eval()
    batches = calibration_batches()

    with torch.no_grad():
        hidden = model.model.embed_tokens(batches[0]["input_ids"])
        dense_hidden = model.model.layers[0](
            hidden,
            attention_mask=batches[0]["attention_mask"],
            position_ids=batches[0]["position_ids"],
        )[0]

        model.model.layers[0].self_attn.q_proj.weight.zero_()
        mutated_hidden = model.model.layers[0](
            hidden,
            attention_mask=batches[0]["attention_mask"],
            position_ids=batches[0]["position_ids"],
        )[0]

    dense_stats = ObrModuleStats.from_layer(model.model.layers[1].self_attn.q_proj)
    mutated_stats = ObrModuleStats.from_layer(model.model.layers[1].self_attn.q_proj)
    dense_stats.add_batch(dense_hidden)
    mutated_stats.add_batch(mutated_hidden)

    assert not torch.allclose(dense_hidden, mutated_hidden)
    assert not torch.allclose(dense_stats.xtx, mutated_stats.xtx)


def _run_all() -> None:
    for name in [
        "test_obr_stats_count_sequences_not_tokens",
        "test_partition_retained_columns_uses_retained_set_size",
        "test_apply_obr_to_weight_returns_sparse_quantized_tensor",
        "test_layer1_stats_change_after_layer0_mutation",
    ]:
        globals()[name]()
        print(f"ok {name}")


if __name__ == "__main__":
    _run_all()
