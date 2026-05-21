#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.ple_sparse_coding.codec import (
    load_sparse_ple_payload,
    save_sparse_ple_payload,
)


def _dtype_from_name(name: str) -> torch.dtype:
    normalized = name.strip().lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype {name!r}")


def _mib(num_bytes: int) -> float:
    return float(num_bytes) / 1024.0 / 1024.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-save a sparse PLE payload with the current compact schema.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compute-dtype", default="bfloat16")
    parser.add_argument("--check-token-count", type=int, default=128)
    args = parser.parse_args()

    old_size = args.input.stat().st_size
    dtype = _dtype_from_name(args.compute_dtype)
    module = load_sparse_ple_payload(args.input, compute_dtype=dtype)
    storage = module.storage_bytes()
    save_sparse_ple_payload(args.output, module)
    new_size = args.output.stat().st_size

    if args.check_token_count > 0:
        restored = load_sparse_ple_payload(args.output, compute_dtype=dtype)
        count = min(int(args.check_token_count), int(module.vocab_size))
        input_ids = torch.arange(count, dtype=torch.long).view(1, count)
        with torch.no_grad():
            expected = module(input_ids).float()
            actual = restored(input_ids).float()
        if not torch.allclose(actual, expected, rtol=0.0, atol=0.0):
            max_diff = float((actual - expected).abs().max().item())
            raise AssertionError(f"repacked payload forward mismatch, max_diff={max_diff}")

    print(f"input: {args.input}")
    print(f"output: {args.output}")
    print(f"old_bytes: {old_size}")
    print(f"old_mib: {_mib(old_size):.6f}")
    print(f"new_bytes: {new_size}")
    print(f"new_mib: {_mib(new_size):.6f}")
    print(f"saved_bytes: {old_size - new_size}")
    print(f"saved_mib: {_mib(old_size - new_size):.6f}")
    print(f"accounting_bytes: {int(storage['total'])}")
    print(f"accounting_mib: {_mib(int(storage['total'])):.6f}")
    print(f"payload_over_accounting_mib: {_mib(new_size - int(storage['total'])):.6f}")


if __name__ == "__main__":
    main()
