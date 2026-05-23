#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.quantization.packed_checkpoint import (
    HYBRID_CHECKPOINT_FORMAT,
    compact_packed_quant_checkpoint_payload,
    load_hybrid_checkpoint,
    save_hybrid_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack a TorsionQuant hybrid checkpoint into a release-oriented payload."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--drop-dense-key",
        action="append",
        default=[],
        help="Dense state key to remove from the release payload. Can be repeated.",
    )
    parser.add_argument(
        "--drop-dense-prefix",
        action="append",
        default=[],
        help="Dense state prefix to remove from the release payload. Can be repeated.",
    )
    parser.add_argument("--summary-json", type=Path)
    args = parser.parse_args()

    payload = load_hybrid_checkpoint(args.source)
    if payload.get("format") != HYBRID_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint format in {args.source}: {payload.get('format')!r}")

    before = _payload_tensor_bytes(payload)
    payload = compact_packed_quant_checkpoint_payload(payload)
    dropped = _drop_dense_state(
        payload,
        keys=set(str(key) for key in args.drop_dense_key),
        prefixes=tuple(str(prefix) for prefix in args.drop_dense_prefix),
    )
    payload.setdefault("metadata", {})
    payload["metadata"]["release_pack"] = {
        "source": str(args.source),
        "dropped_dense_key_count": len(dropped),
        "dropped_dense_keys": dropped,
        "drop_dense_prefixes": [str(prefix) for prefix in args.drop_dense_prefix],
        "drop_dense_keys": [str(key) for key in args.drop_dense_key],
    }

    save_hybrid_checkpoint(args.output, payload)
    after = _payload_tensor_bytes(payload)
    summary = {
        "source": str(args.source),
        "output": str(args.output),
        "source_bytes": int(args.source.stat().st_size),
        "output_bytes": int(args.output.stat().st_size),
        "payload_tensor_bytes_before": int(before),
        "payload_tensor_bytes_after": int(after),
        "dense_state_tensors": len(payload.get("dense_state_dict") or {}),
        "quantized_modules": len(payload.get("quantized_modules") or {}),
        "ple_payloads": len(payload.get("ple_payloads") or {}),
        "dropped_dense_key_count": len(dropped),
        "dropped_dense_keys": dropped,
        "breakdown": _payload_breakdown(payload),
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


def _drop_dense_state(
    payload: dict[str, Any],
    *,
    keys: set[str],
    prefixes: tuple[str, ...],
) -> list[str]:
    dense_state = payload.get("dense_state_dict")
    if not isinstance(dense_state, dict):
        raise ValueError("Hybrid checkpoint dense_state_dict must be a mapping.")
    dropped: list[str] = []
    for key in list(dense_state.keys()):
        key_str = str(key)
        if key_str in keys or any(key_str.startswith(prefix) for prefix in prefixes):
            dense_state.pop(key)
            dropped.append(key_str)
    excluded = set(str(key) for key in payload.get("excluded_dense_state_keys") or [])
    excluded.update(dropped)
    payload["excluded_dense_state_keys"] = sorted(excluded)
    return sorted(dropped)


def _payload_tensor_bytes(payload: Any) -> int:
    total = 0
    if isinstance(payload, torch.Tensor):
        return int(payload.numel() * payload.element_size())
    if isinstance(payload, dict):
        for value in payload.values():
            total += _payload_tensor_bytes(value)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            total += _payload_tensor_bytes(value)
    return total


def _payload_breakdown(payload: dict[str, Any]) -> dict[str, int]:
    return {
        "dense_state_bytes": _payload_tensor_bytes(payload.get("dense_state_dict") or {}),
        "quantized_module_bytes": _payload_tensor_bytes(payload.get("quantized_modules") or {}),
        "ple_payload_bytes": _payload_tensor_bytes(payload.get("ple_payloads") or {}),
    }


if __name__ == "__main__":
    main()
