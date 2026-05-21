#!/usr/bin/env python3
from __future__ import annotations

import tempfile
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.ple_sparse_coding.codec import (
    SparseCodedPLEEmbedding,
    flatten_active_indices,
    indices_from_sparse_ple_payload,
    pack_indices_14bit,
    restore_active_indices,
    save_sparse_ple_payload,
    sparse_ple_from_payload,
    unpack_indices_14bit,
)


def _assert_equal(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    if not torch.equal(actual.cpu(), expected.cpu()):
        diff = (actual.cpu() != expected.cpu()).nonzero()
        first = diff[0].tolist() if diff.numel() else None
        raise AssertionError(f"{name} mismatch at {first}")


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    if not torch.allclose(actual.cpu(), expected.cpu(), rtol=0.0, atol=0.0):
        diff = (actual.cpu() - expected.cpu()).abs()
        max_diff = float(diff.max().item()) if diff.numel() else 0.0
        raise AssertionError(f"{name} mismatch, max_diff={max_diff}")


def _check_raw_pack_roundtrip() -> None:
    gen = torch.Generator(device="cpu").manual_seed(0)
    for count in [0, 1, 2, 3, 4, 5, 17, 1024, 10003]:
        values = torch.randint(0, 16384, (count,), generator=gen, dtype=torch.int64)
        packed = pack_indices_14bit(values)
        restored = unpack_indices_14bit(packed, count=count)
        _assert_equal(restored, values, f"raw14 count={count}")


def _check_active_schedule_roundtrip() -> None:
    gen = torch.Generator(device="cpu").manual_seed(1)
    indices = torch.randint(0, 16384, (4, 2, 13, 6), generator=gen, dtype=torch.int64)
    schedule = [2, 6, 4, 1]
    flat = flatten_active_indices(indices, schedule)
    packed = pack_indices_14bit(flat)
    restored_flat = unpack_indices_14bit(packed, count=flat.numel())
    restored = restore_active_indices(
        restored_flat,
        indices_shape=indices.shape,
        num_sparse_by_support_block=schedule,
    )
    for block_idx, active_sparse in enumerate(schedule):
        _assert_equal(
            restored[block_idx, :, :, :active_sparse],
            indices[block_idx, :, :, :active_sparse],
            f"scheduled block={block_idx}",
        )
        if active_sparse < indices.shape[-1]:
            zeros = torch.zeros_like(restored[block_idx, :, :, active_sparse:])
            _assert_equal(restored[block_idx, :, :, active_sparse:], zeros, f"scheduled pad block={block_idx}")


def _check_payload_roundtrip() -> None:
    gen = torch.Generator(device="cpu").manual_seed(2)
    indices = torch.randint(0, 16, (2, 1, 7, 4), generator=gen, dtype=torch.int64)
    module = SparseCodedPLEEmbedding(
        indices=indices,
        num_layers=3,
        num_groups=1,
        ple_dim=8,
        subdim=8,
        num_atoms=16,
        num_sparse=4,
        vocab_size=7,
        embed_scale=8**0.5,
        compute_dtype=torch.float32,
        support_block_layers=2,
        num_sparse_by_support_block=[3, 4],
        index_storage_bits=14,
        dict_fp=torch.randn(3, 1, 16, 8, generator=gen),
        coef_fp=torch.randn(3, 1, 7, 4, generator=gen),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "sparse_ple.pt"
        save_sparse_ple_payload(path, module)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if "indices" in payload:
            raise AssertionError("packed idx14 payload should not store raw indices")
        if payload.get("indices_encoding") != "packed_uint14_active":
            raise AssertionError(f"unexpected encoding: {payload.get('indices_encoding')!r}")
        restored_indices = indices_from_sparse_ple_payload(payload)
        expected_indices = restore_active_indices(
            flatten_active_indices(indices, [3, 4]),
            indices_shape=indices.shape,
            num_sparse_by_support_block=[3, 4],
        )
        _assert_equal(restored_indices, expected_indices, "payload indices")
        restored_module = sparse_ple_from_payload(payload, compute_dtype=torch.float32)
        _assert_equal(restored_module.indices, restored_indices.to(restored_module.indices.dtype), "module indices")


def _check_scheduled_quant_payload_roundtrip() -> None:
    gen = torch.Generator(device="cpu").manual_seed(3)
    indices = torch.randint(0, 16, (2, 1, 7, 4), generator=gen, dtype=torch.int64)
    coef_fp = torch.randn(3, 1, 7, 4, generator=gen)
    coef_fp[0:2, :, :, 2:] = 0.0
    module = SparseCodedPLEEmbedding(
        indices=indices,
        num_layers=3,
        num_groups=1,
        ple_dim=8,
        subdim=8,
        num_atoms=16,
        num_sparse=4,
        vocab_size=7,
        embed_scale=8**0.5,
        compute_dtype=torch.float32,
        support_block_layers=2,
        num_sparse_by_support_block=[2, 4],
        index_storage_bits=14,
        dict_fp=torch.randn(3, 1, 16, 8, generator=gen),
        coef_fp=coef_fp,
    ).to_int4(
        dict_group_size=4,
        coef_group_size=4,
        quantization_mode="symmetric",
    )
    full_coef_q4_count = module.coef_q4.numel()
    full_coef_scale_count = module.coef_scales.numel()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "sparse_ple.pt"
        save_sparse_ple_payload(path, module)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("coef_encoding") != "scheduled_active":
            raise AssertionError(f"unexpected coef encoding: {payload.get('coef_encoding')!r}")
        if payload["coef_q4"].numel() >= full_coef_q4_count:
            raise AssertionError("scheduled quant payload did not reduce coef_q4 values")
        if payload["coef_scales"].numel() >= full_coef_scale_count:
            raise AssertionError("scheduled quant payload did not reduce coef_scales values")

        restored_module = sparse_ple_from_payload(payload, compute_dtype=torch.float32)
        for block_idx, active_sparse in enumerate([2, 4]):
            start = block_idx * 2
            stop = min(start + 2, 3)
            active_q4 = (active_sparse + 1) // 2
            active_scales = (active_sparse + 3) // 4
            _assert_equal(
                restored_module.coef_q4[start:stop, :, :, :active_q4],
                module.coef_q4[start:stop, :, :, :active_q4],
                f"coef_q4 active block={block_idx}",
            )
            _assert_equal(
                restored_module.coef_scales[start:stop, :, :, :active_scales],
                module.coef_scales[start:stop, :, :, :active_scales],
                f"coef_scales active block={block_idx}",
            )
        input_ids = torch.arange(7, dtype=torch.long).view(1, 7)
        _assert_close(restored_module(input_ids), module(input_ids), "scheduled quant forward")


def main() -> None:
    _check_raw_pack_roundtrip()
    _check_active_schedule_roundtrip()
    _check_payload_roundtrip()
    _check_scheduled_quant_payload_roundtrip()
    print("PLE idx14 packing validation passed")


if __name__ == "__main__":
    main()
