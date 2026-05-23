from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _section_from_tensor_name(name: str) -> str:
    prefix = "torsionquant.tensor.root."
    if name == "torsionquant.manifest.json":
        return "manifest"
    if not name.startswith(prefix):
        return "other"
    rest = name[len(prefix) :]
    if rest.startswith("dense_state_dict."):
        return "dense_state_dict"
    if rest.startswith("quantized_modules."):
        return "quantized_modules"
    if rest.startswith("ple_payloads."):
        return "ple_payloads"
    if rest.startswith("metadata."):
        return "metadata"
    return "other"


def _top_level_from_tensor_name(name: str) -> str:
    prefix = "torsionquant.tensor.root."
    if not name.startswith(prefix):
        return name
    rest = name[len(prefix) :]
    parts = rest.split(".")
    if len(parts) >= 3 and parts[0] == "dense_state_dict":
        return ".".join(parts[:3])
    if len(parts) >= 4 and parts[0] == "quantized_modules":
        return ".".join(parts[:4])
    if len(parts) >= 4 and parts[0] == "ple_payloads":
        return ".".join(parts[:4])
    return ".".join(parts[: min(len(parts), 4)])


def _walk_manifest(obj: Any, prefix: tuple[str, ...] = ()) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(obj, dict) and "__torsionquant_tensor__" in obj:
        out.append((".".join(prefix), obj))
        return out
    if isinstance(obj, dict):
        for key, value in obj.items():
            out.extend(_walk_manifest(value, (*prefix, str(key))))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            out.extend(_walk_manifest(value, (*prefix, str(index))))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()

    import gguf
    import numpy as np

    path = args.path
    reader = gguf.GGUFReader(path)
    tensor_bytes: dict[str, int] = {}
    manifest_blob: bytes | None = None
    for tensor in reader.tensors:
        data = np.asarray(tensor.data)
        tensor_bytes[tensor.name] = int(data.nbytes)
        if tensor.name == "torsionquant.manifest.json":
            manifest_blob = data.astype(np.uint8, copy=False).tobytes()

    if manifest_blob is None:
        raise SystemExit(f"{path} is missing torsionquant.manifest.json")
    manifest = json.loads(manifest_blob.decode("utf-8"))

    section_bytes: Counter[str] = Counter()
    section_tensors: Counter[str] = Counter()
    top_level_bytes: Counter[str] = Counter()
    for name, nbytes in tensor_bytes.items():
        section = _section_from_tensor_name(name)
        section_bytes[section] += nbytes
        section_tensors[section] += 1
        top_level_bytes[_top_level_from_tensor_name(name)] += nbytes

    print(f"path: {path}")
    print(f"file_mib: {path.stat().st_size / 1024 / 1024:.2f}")
    print("sections:")
    for section, nbytes in section_bytes.most_common():
        print(f"  {section}: tensors={section_tensors[section]} mib={nbytes / 1024 / 1024:.2f}")

    dense = manifest.get("dense_state_dict") or {}
    quantized = manifest.get("quantized_modules") or {}
    ple = manifest.get("ple_payloads") or {}
    excluded = manifest.get("excluded_dense_state_keys") or []
    print(
        "manifest_counts: "
        f"dense={len(dense)} quantized_modules={len(quantized)} "
        f"ple_payloads={len(ple)} excluded_dense={len(excluded)}"
    )

    dense_manifest_bytes = 0
    dense_items = []
    for key, meta in dense.items():
        if isinstance(meta, dict) and "__torsionquant_tensor__" in meta:
            nbytes = tensor_bytes.get(str(meta["__torsionquant_tensor__"]), 0)
            dense_manifest_bytes += nbytes
            dense_items.append((key, nbytes, meta.get("dtype"), meta.get("shape")))
    print(f"dense_manifest_mib: {dense_manifest_bytes / 1024 / 1024:.2f}")
    if dense_items:
        print("top_dense:")
        for key, nbytes, dtype, shape in sorted(dense_items, key=lambda item: item[1], reverse=True)[: args.top]:
            print(f"  {key}: mib={nbytes / 1024 / 1024:.2f} dtype={dtype} shape={shape}")

    print("top_tensor_prefixes:")
    for key, nbytes in top_level_bytes.most_common(args.top):
        print(f"  {key}: mib={nbytes / 1024 / 1024:.2f}")


if __name__ == "__main__":
    main()
