from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def sanitize_layer_name(module_name: str) -> str:
    return module_name.replace(".", "_").replace("/", "_")


def iter_activation_modules(model: Any, requested_layers: list[str]):
    named = list(model.named_modules())
    if requested_layers:
        by_name = {name: module for name, module in named}
        for module_name in requested_layers:
            if module_name not in by_name:
                raise ValueError(f"Requested activation layer not found: {module_name}")
            yield sanitize_layer_name(module_name), module_name, by_name[module_name]
        return

    default_matches = [
        (sanitize_layer_name(name), name, module)
        for name, module in named
        if name and ".mlp" in name and name.endswith("mlp")
    ]
    if default_matches:
        yield from default_matches
        return

    for name, module in named:
        if name:
            yield sanitize_layer_name(name), name, module


def build_capture_hook(alias: str, capture_store: dict[str, list[Any]]):
    def _hook(_module: Any, _inputs: Any, output: Any) -> None:
        import torch

        tensor = output[0] if isinstance(output, tuple) else output
        if isinstance(tensor, torch.Tensor):
            capture_store[alias].append(tensor.detach().cpu().to(torch.float16))

    return _hook


def pad_and_stack_activation_chunks(chunks: list[Any]) -> Any:
    import torch
    import torch.nn.functional as F

    if len(chunks) == 1:
        return chunks[0]
    max_seq_len = max(int(c.shape[1]) for c in chunks)
    padded = [
        F.pad(c, (0, 0, 0, max_seq_len - int(c.shape[1]))) if c.shape[1] < max_seq_len else c
        for c in chunks
    ]
    return torch.cat(padded, dim=0)


def write_activations(
    capture_store: dict[str, list[Any]],
    layer_meta: dict[str, dict[str, Any]],
    activations_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    output_dir: Path,
    run_name: str,
    step_name: str,
    model_id: str,
) -> Path:
    from safetensors.torch import save_file

    output_dir.mkdir(parents=True, exist_ok=True)
    meta_layers: dict[str, Any] = {}
    for alias, chunks in capture_store.items():
        if not chunks:
            continue
        tensor = pad_and_stack_activation_chunks(chunks)
        save_file({"activations": tensor}, str(output_dir / f"{alias}.safetensors"))
        meta_layers[alias] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "module": layer_meta[alias]["module"],
        }

    meta = {
        "schema_version": 1,
        "run_name": run_name,
        "step_name": step_name,
        "model": model_id,
        "data": data_cfg,
        "axes": ["sample", "token", "hidden"],
        "layers": meta_layers,
        "requested_layers": activations_cfg.get("layers") or [],
    }
    with (output_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    return output_dir


def compare_activations(current_dir: Path, reference_dir: Path) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    if not reference_dir.exists():
        raise FileNotFoundError(f"Activation reference directory not found: {reference_dir}")

    current_meta = json.loads((current_dir / "meta.json").read_text(encoding="utf-8"))
    reference_meta = json.loads((reference_dir / "meta.json").read_text(encoding="utf-8"))

    results: dict[str, Any] = {}
    for layer_name in current_meta["layers"]:
        if layer_name not in reference_meta["layers"]:
            continue
        current_tensor = load_file(str(current_dir / f"{layer_name}.safetensors"))["activations"]
        reference_tensor = load_file(str(reference_dir / f"{layer_name}.safetensors"))["activations"]
        diff = (current_tensor.to(torch.float32) - reference_tensor.to(torch.float32)).abs()
        results[layer_name] = {
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
        }
    return results
