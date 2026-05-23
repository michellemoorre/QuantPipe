from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch


def payload_tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, Mapping):
        return sum(payload_tensor_bytes(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return sum(payload_tensor_bytes(item) for item in value)
    return 0


def clone_payload(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone().contiguous()
    if isinstance(value, dict):
        return {str(key): clone_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_payload(item) for item in value)
    return value


def checkpoint_breakdown(payload: dict[str, Any]) -> dict[str, int]:
    return {
        "dense_state_bytes": payload_tensor_bytes(payload.get("dense_state_dict") or {}),
        "quantized_module_bytes": payload_tensor_bytes(payload.get("quantized_modules") or {}),
        "ple_payload_bytes": payload_tensor_bytes(payload.get("ple_payloads") or {}),
        "metadata_bytes": payload_tensor_bytes(payload.get("metadata") or {}),
    }


def quantized_module_costs(payload: dict[str, Any]) -> dict[str, int]:
    modules = payload.get("quantized_modules") or {}
    if not isinstance(modules, dict):
        raise ValueError("Hybrid checkpoint quantized_modules must be a mapping.")
    return {
        str(name): payload_tensor_bytes(module_payload)
        for name, module_payload in modules.items()
    }


def quantized_module_shape(payload: dict[str, Any], module_name: str) -> list[int]:
    modules = payload.get("quantized_modules") or {}
    module_payload = modules[module_name]
    shape = module_payload.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError(f"Quantized module {module_name!r} has invalid shape: {shape!r}")
    return [int(shape[0]), int(shape[1])]


def module_numel(shape: list[int]) -> int:
    if len(shape) != 2:
        raise ValueError(f"Expected 2D module shape, got {shape!r}")
    return int(shape[0]) * int(shape[1])
