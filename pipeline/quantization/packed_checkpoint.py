from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


HYBRID_CHECKPOINT_FORMAT = "torsionquant_hybrid_checkpoint_v1"
_PACKED_WEIGHT_FORMATS = {"torsionquant_llama_k_weight_v1", "torsionquant_groupwise_weight_v1"}


def dequantize_packed_weight(
    payload: dict[str, Any],
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    fmt = str(payload.get("format") or "")
    if fmt not in _PACKED_WEIGHT_FORMATS:
        raise ValueError(f"Unsupported packed weight payload format: {fmt!r}")
    rows, columns = [int(value) for value in payload["shape"]]
    block_size = int(payload["block_size"])
    codes = _decode_codes(payload).to(device=device)
    if codes.ndim != 3:
        raise ValueError(f"Packed codes must be [rows, groups, block], got {tuple(codes.shape)}")
    group_scales = _decode_group_scales(payload).to(device=device, dtype=torch.float32)
    if bool(payload.get("symmetric", True)):
        dequant = codes.to(torch.float32) * group_scales.unsqueeze(-1)
    else:
        group_mins = _decode_group_mins(payload).to(device=device, dtype=torch.float32)
        dequant = codes.to(torch.float32) * group_scales.unsqueeze(-1) - group_mins.unsqueeze(-1)
    return dequant.reshape(rows, -1)[:, :columns].to(dtype=dtype).contiguous()


def compact_packed_quant_checkpoint_payload(payload: dict[str, Any]) -> dict[str, Any]:
    compact = dict(payload)
    modules = compact.get("modules")
    if isinstance(modules, dict):
        compact["modules"] = {
            str(name): compact_packed_weight_payload(module_payload)
            for name, module_payload in modules.items()
        }
    return compact


def compact_packed_weight_payload(payload: dict[str, Any]) -> dict[str, Any]:
    fmt = str(payload.get("format") or "")
    if fmt not in _PACKED_WEIGHT_FORMATS:
        raise ValueError(f"Unsupported packed weight payload format: {fmt!r}")
    compact: dict[str, Any] = {
        key: value.detach().cpu().contiguous() if isinstance(value, torch.Tensor) else value
        for key, value in payload.items()
    }
    codes = compact.pop("codes", None)
    if isinstance(codes, torch.Tensor):
        packed_codes, code_shape, storage_dtype = _pack_codes(
            codes,
            n_bit=int(compact["n_bit"]),
            symmetric=bool(compact.get("symmetric", True)),
        )
        compact["packed_codes"] = packed_codes
        compact["code_shape"] = code_shape
        compact["code_storage_dtype"] = storage_dtype
    if bool(compact.get("scale_quantization", False)) and "scale_q" in compact and "scale_d" in compact:
        compact.pop("group_scales", None)
        if not bool(compact.get("symmetric", True)):
            _compact_side_quant_tensor(compact, "scale_q")
        if not bool(compact.get("symmetric", True)) and "min_q" in compact and "min_d" in compact:
            compact.pop("group_mins", None)
            _compact_side_quant_tensor(compact, "min_q")
    elif isinstance(compact.get("group_scales"), torch.Tensor):
        compact["group_scales"] = compact["group_scales"].to(torch.bfloat16).contiguous()
        if isinstance(compact.get("group_mins"), torch.Tensor):
            compact["group_mins"] = compact["group_mins"].to(torch.bfloat16).contiguous()
    return compact


def _compact_side_quant_tensor(payload: dict[str, Any], key: str) -> None:
    q = payload.get(key)
    if not isinstance(q, torch.Tensor):
        return
    side_q_bits = payload.get("side_q_bits")
    if side_q_bits is None:
        return
    side_q_bits = int(side_q_bits)
    if side_q_bits >= 8:
        payload[key] = q.to(torch.uint8).contiguous()
        return
    if side_q_bits not in {2, 3, 4}:
        # Keep uncommon side precisions byte-aligned until the runtime needs them.
        payload[key] = q.to(torch.uint8).contiguous()
        return
    packed, shape, storage_dtype = _pack_codes(
        q.to(torch.uint8),
        n_bit=side_q_bits,
        symmetric=False,
    )
    payload.pop(key, None)
    payload[f"{key}_packed"] = packed
    payload[f"{key}_shape"] = shape
    payload[f"{key}_storage_dtype"] = storage_dtype


def make_hybrid_checkpoint_payload(
    *,
    model: Any,
    model_id: str | None,
    quantized_modules: dict[str, Any],
    ple_payloads: dict[str, Any],
    exclude_state_keys: set[str],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dense_state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key not in exclude_state_keys
    }
    compact_quantized_modules = {
        str(name): compact_packed_weight_payload(payload)
        for name, payload in quantized_modules.items()
    }
    return {
        "format": HYBRID_CHECKPOINT_FORMAT,
        "model_id": model_id,
        "dense_state_dict": dense_state,
        "quantized_modules": compact_quantized_modules,
        "ple_payloads": ple_payloads,
        "metadata": dict(metadata or {}),
        "excluded_dense_state_keys": sorted(exclude_state_keys),
    }


def save_hybrid_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".gguf":
        _save_hybrid_checkpoint_gguf(path, payload)
        return
    torch.save(payload, path)


def load_hybrid_checkpoint(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".gguf":
        return _load_hybrid_checkpoint_gguf(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != HYBRID_CHECKPOINT_FORMAT:
        raise ValueError(f"Not a {HYBRID_CHECKPOINT_FORMAT} checkpoint: {path}")
    return payload


def packed_module_state_key(module_name: str) -> str:
    return f"{module_name}.weight"


def _save_hybrid_checkpoint_gguf(path: Path, payload: dict[str, Any]) -> None:
    try:
        import gguf
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Saving TorsionQuant GGUF checkpoints requires gguf and numpy.") from exc

    metadata, tensors = _split_tensors_for_gguf(payload)
    writer = gguf.GGUFWriter(path, "torsionquant")
    metadata_blob = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    writer.add_tensor("torsionquant.manifest.json", np.frombuffer(metadata_blob, dtype=np.int8))
    for tensor_name, tensor in tensors.items():
        writer.add_tensor(tensor_name, _tensor_to_int8_numpy(tensor))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _load_hybrid_checkpoint_gguf(path: Path) -> dict[str, Any]:
    try:
        import gguf
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Loading TorsionQuant GGUF checkpoints requires gguf and numpy.") from exc

    reader = gguf.GGUFReader(path)
    tensors = {tensor.name: np.asarray(tensor.data).copy() for tensor in reader.tensors}
    manifest_array = tensors.pop("torsionquant.manifest.json", None)
    if manifest_array is None:
        raise ValueError(f"GGUF checkpoint is missing torsionquant.manifest.json: {path}")
    metadata = json.loads(manifest_array.astype(np.uint8, copy=False).tobytes().decode("utf-8"))
    payload = _restore_tensors_from_gguf(metadata, tensors)
    if not isinstance(payload, dict) or payload.get("format") != HYBRID_CHECKPOINT_FORMAT:
        raise ValueError(f"Not a {HYBRID_CHECKPOINT_FORMAT} GGUF checkpoint: {path}")
    return payload


def _split_tensors_for_gguf(payload: Any) -> tuple[Any, dict[str, torch.Tensor]]:
    tensors: dict[str, torch.Tensor] = {}

    def visit(obj: Any, path: tuple[str, ...]) -> Any:
        if isinstance(obj, torch.Tensor):
            tensor_name = "torsionquant.tensor." + ".".join(path)
            tensor = obj.detach().cpu().contiguous()
            tensors[tensor_name] = tensor
            return {
                "__torsionquant_tensor__": tensor_name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
            }
        if isinstance(obj, dict):
            return {
                str(key): visit(value, (*path, _sanitize_gguf_name_part(str(key))))
                for key, value in obj.items()
            }
        if isinstance(obj, (list, tuple)):
            return [
                visit(value, (*path, f"{index:06d}"))
                for index, value in enumerate(obj)
            ]
        return obj

    return visit(payload, ("root",)), tensors


def _restore_tensors_from_gguf(metadata: Any, tensors: dict[str, Any]) -> Any:
    def visit(obj: Any) -> Any:
        if isinstance(obj, dict) and "__torsionquant_tensor__" in obj:
            tensor_name = str(obj["__torsionquant_tensor__"])
            if tensor_name not in tensors:
                raise ValueError(f"GGUF checkpoint is missing tensor blob {tensor_name!r}.")
            return _uint8_numpy_to_tensor(
                tensors[tensor_name],
                dtype_name=str(obj["dtype"]),
                shape=[int(value) for value in obj["shape"]],
            )
        if isinstance(obj, dict):
            return {key: visit(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [visit(value) for value in obj]
        return obj

    return visit(metadata)


def _sanitize_gguf_name_part(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value)


def _tensor_to_int8_numpy(tensor: torch.Tensor) -> Any:
    cpu_tensor = tensor.detach().cpu().contiguous()
    if cpu_tensor.dim() == 0:
        cpu_tensor = cpu_tensor.reshape(1)
    byte_array = cpu_tensor.view(torch.uint8).reshape(-1).numpy().copy()
    return byte_array.view("int8")


def _uint8_numpy_to_tensor(array: Any, *, dtype_name: str, shape: list[int]) -> torch.Tensor:
    dtype = _torch_dtype_from_name(dtype_name)
    numel = 1
    for dim in shape:
        numel *= int(dim)
    tensor = torch.empty(numel, dtype=dtype)
    bytes_tensor = torch.from_numpy(array.astype("uint8", copy=False).copy()).reshape(-1)
    tensor_bytes = tensor.view(torch.uint8).reshape(-1)
    expected_bytes = tensor_bytes.numel()
    if int(bytes_tensor.numel()) != int(expected_bytes):
        raise ValueError(
            f"GGUF tensor byte count mismatch for dtype={dtype_name}, shape={shape}: "
            f"{int(bytes_tensor.numel())} vs {int(expected_bytes)}."
        )
    tensor_bytes.copy_(bytes_tensor)
    return tensor.reshape(shape).contiguous()


def _torch_dtype_from_name(dtype_name: str) -> torch.dtype:
    table = {
        "torch.float64": torch.float64,
        "torch.float32": torch.float32,
        "torch.float16": torch.float16,
        "torch.bfloat16": torch.bfloat16,
        "torch.int64": torch.int64,
        "torch.int32": torch.int32,
        "torch.int16": torch.int16,
        "torch.int8": torch.int8,
        "torch.uint8": torch.uint8,
        "torch.bool": torch.bool,
    }
    if dtype_name not in table:
        raise ValueError(f"Unsupported tensor dtype in GGUF checkpoint: {dtype_name}")
    return table[dtype_name]


def _decode_codes(payload: dict[str, Any]) -> torch.Tensor:
    codes = payload.get("codes")
    if isinstance(codes, torch.Tensor):
        return codes
    packed = payload.get("packed_codes")
    if not isinstance(packed, torch.Tensor):
        raise ValueError("Packed weight payload has neither codes nor packed_codes.")
    shape = tuple(int(value) for value in payload["code_shape"])
    storage_dtype = str(payload.get("code_storage_dtype") or ("int8" if payload.get("symmetric", True) else "uint8"))
    return _unpack_codes(
        packed,
        shape=shape,
        n_bit=int(payload["n_bit"]),
        symmetric=bool(payload.get("symmetric", True)),
        storage_dtype=storage_dtype,
    )


def _decode_group_scales(payload: dict[str, Any]) -> torch.Tensor:
    scales = payload.get("group_scales")
    if isinstance(scales, torch.Tensor):
        return scales
    scale_q = _decode_side_quant_tensor(payload, "scale_q")
    scale_d = payload.get("scale_d")
    if not isinstance(scale_q, torch.Tensor) or not isinstance(scale_d, torch.Tensor):
        raise ValueError("Packed weight payload has neither group_scales nor scale_q/scale_d.")
    groups_per_super = _groups_per_superblock(payload)
    rows = int(payload["shape"][0])
    groups = _payload_group_count(payload)
    return (
        scale_q.float().reshape(rows, groups // groups_per_super, groups_per_super)
        * scale_d.float().reshape(rows, groups // groups_per_super, 1)
    ).reshape(rows, groups)


def _decode_group_mins(payload: dict[str, Any]) -> torch.Tensor:
    mins = payload.get("group_mins")
    if isinstance(mins, torch.Tensor):
        return mins
    min_q = _decode_side_quant_tensor(payload, "min_q")
    min_d = payload.get("min_d")
    if not isinstance(min_q, torch.Tensor) or not isinstance(min_d, torch.Tensor):
        raise ValueError("Asymmetric packed weight payload has neither group_mins nor min_q/min_d.")
    groups_per_super = _groups_per_superblock(payload)
    rows = int(payload["shape"][0])
    groups = _payload_group_count(payload)
    return (
        min_q.float().reshape(rows, groups // groups_per_super, groups_per_super)
        * min_d.float().reshape(rows, groups // groups_per_super, 1)
    ).reshape(rows, groups)


def _decode_side_quant_tensor(payload: dict[str, Any], key: str) -> torch.Tensor | None:
    value = payload.get(key)
    if isinstance(value, torch.Tensor):
        return value
    packed = payload.get(f"{key}_packed")
    if not isinstance(packed, torch.Tensor):
        return None
    shape = tuple(int(value) for value in payload[f"{key}_shape"])
    storage_dtype = str(payload.get(f"{key}_storage_dtype") or "uint8")
    return _unpack_codes(
        packed,
        shape=shape,
        n_bit=int(payload["side_q_bits"]),
        symmetric=False,
        storage_dtype=storage_dtype,
    )


def _groups_per_superblock(payload: dict[str, Any]) -> int:
    block_size = int(payload["block_size"])
    superblock_size = int(payload.get("superblock_size") or block_size)
    if superblock_size % block_size != 0:
        raise ValueError(f"superblock_size must be divisible by block_size: {superblock_size}/{block_size}")
    return max(1, superblock_size // block_size)


def _payload_group_count(payload: dict[str, Any]) -> int:
    code_shape = payload.get("code_shape")
    if code_shape is not None:
        return int(tuple(code_shape)[1])
    codes = payload.get("codes")
    if isinstance(codes, torch.Tensor):
        return int(codes.shape[1])
    rows, columns = [int(value) for value in payload["shape"]]
    del rows
    return (columns + int(payload["block_size"]) - 1) // int(payload["block_size"])


def _pack_codes(
    codes: torch.Tensor,
    *,
    n_bit: int,
    symmetric: bool,
) -> tuple[torch.Tensor, tuple[int, ...], str]:
    if n_bit not in {2, 3, 4, 8}:
        raise ValueError(f"Packed checkpoint supports 2/3/4/8-bit codes, got {n_bit}.")
    shape = tuple(int(value) for value in codes.shape)
    storage_dtype = "int8" if symmetric else "uint8"
    if symmetric:
        offset = 1 << (n_bit - 1)
        values = (codes.to(torch.int16) + offset).clamp(0, (1 << n_bit) - 1).to(torch.uint8)
    else:
        values = codes.to(torch.uint8).clamp(0, (1 << n_bit) - 1)
    flat = values.reshape(-1).cpu().contiguous()
    if n_bit == 8:
        return flat, shape, storage_dtype
    if n_bit == 4:
        pad = (-flat.numel()) % 2
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)])
        grouped = flat.reshape(-1, 2)
        packed = grouped[:, 0] | (grouped[:, 1] << 4)
        return packed.contiguous(), shape, storage_dtype
    if n_bit == 2:
        pad = (-flat.numel()) % 4
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)])
        grouped = flat.reshape(-1, 4)
        packed = grouped[:, 0] | (grouped[:, 1] << 2) | (grouped[:, 2] << 4) | (grouped[:, 3] << 6)
        return packed.contiguous(), shape, storage_dtype

    pad = (-flat.numel()) % 8
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)])
    grouped = flat.reshape(-1, 8)
    packed = torch.empty(grouped.shape[0] * 3, dtype=torch.uint8)
    packed[0::3] = grouped[:, 0] | (grouped[:, 1] << 3) | ((grouped[:, 2] & 0x03) << 6)
    packed[1::3] = (grouped[:, 2] >> 2) | (grouped[:, 3] << 1) | (grouped[:, 4] << 4) | ((grouped[:, 5] & 0x01) << 7)
    packed[2::3] = (grouped[:, 5] >> 1) | (grouped[:, 6] << 2) | (grouped[:, 7] << 5)
    return packed.contiguous(), shape, storage_dtype


def _unpack_codes(
    packed: torch.Tensor,
    *,
    shape: tuple[int, ...],
    n_bit: int,
    symmetric: bool,
    storage_dtype: str,
) -> torch.Tensor:
    count = 1
    for dim in shape:
        count *= int(dim)
    flat = packed.cpu().to(torch.uint8).reshape(-1)
    if n_bit == 8:
        values = flat[:count]
    elif n_bit == 4:
        grouped = torch.empty(flat.numel() * 2, dtype=torch.uint8)
        grouped[0::2] = flat & 0x0F
        grouped[1::2] = flat >> 4
        values = grouped[:count]
    elif n_bit == 2:
        grouped = torch.empty(flat.numel() * 4, dtype=torch.uint8)
        grouped[0::4] = flat & 0x03
        grouped[1::4] = (flat >> 2) & 0x03
        grouped[2::4] = (flat >> 4) & 0x03
        grouped[3::4] = flat >> 6
        values = grouped[:count]
    elif n_bit == 3:
        if flat.numel() % 3 != 0:
            raise ValueError("3-bit packed code payload must contain a multiple of 3 bytes.")
        b0 = flat[0::3]
        b1 = flat[1::3]
        b2 = flat[2::3]
        grouped = torch.empty(b0.numel() * 8, dtype=torch.uint8)
        grouped[0::8] = b0 & 0x07
        grouped[1::8] = (b0 >> 3) & 0x07
        grouped[2::8] = ((b0 >> 6) | ((b1 & 0x01) << 2)) & 0x07
        grouped[3::8] = (b1 >> 1) & 0x07
        grouped[4::8] = (b1 >> 4) & 0x07
        grouped[5::8] = ((b1 >> 7) | ((b2 & 0x03) << 1)) & 0x07
        grouped[6::8] = (b2 >> 2) & 0x07
        grouped[7::8] = b2 >> 5
        values = grouped[:count]
    else:
        raise ValueError(f"Packed checkpoint supports 2/3/4/8-bit codes, got {n_bit}.")

    if symmetric or storage_dtype == "int8":
        offset = 1 << (n_bit - 1)
        return (values.to(torch.int16) - offset).to(torch.int8).reshape(shape)
    return values.to(torch.uint8).reshape(shape)
