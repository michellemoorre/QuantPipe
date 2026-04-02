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


def compare_activations(
    current_dir: Path,
    reference_dir: Path,
    *,
    current_align_basis_r1: Any | None = None,
) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    if not reference_dir.exists():
        raise FileNotFoundError(f"Activation reference directory not found: {reference_dir}")

    current_meta = json.loads((current_dir / "meta.json").read_text(encoding="utf-8"))
    reference_meta = json.loads((reference_dir / "meta.json").read_text(encoding="utf-8"))

    current_layers = current_meta["layers"]
    reference_layers = reference_meta["layers"]
    current_names = set(current_layers)
    reference_names = set(reference_layers)

    compared_names = sorted(current_names & reference_names)
    results: dict[str, Any] = {
        "layers": {},
        "compared_layer_count": len(compared_names),
        "missing_in_reference": sorted(current_names - reference_names),
        "missing_in_current": sorted(reference_names - current_names),
    }
    for layer_name in compared_names:
        current_tensor = load_file(str(current_dir / f"{layer_name}.safetensors"))["activations"]
        reference_tensor = load_file(str(reference_dir / f"{layer_name}.safetensors"))["activations"]
        if tuple(current_tensor.shape) != tuple(reference_tensor.shape):
            raise ValueError(
                f"Activation shape mismatch for {layer_name}: "
                f"current={tuple(current_tensor.shape)} vs reference={tuple(reference_tensor.shape)}"
            )
        current_tensor = current_tensor.to(torch.float32)
        reference_tensor = reference_tensor.to(torch.float32)
        if current_align_basis_r1 is not None:
            current_tensor = torch.matmul(current_tensor, current_align_basis_r1.T.to(current_tensor))
        diff = (current_tensor - reference_tensor).abs()
        results["layers"][layer_name] = {
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
        }
    return results


def validate_activation_match(
    match_results: dict[str, Any],
    *,
    max_abs_diff: float | None = None,
    mean_abs_diff: float | None = None,
    require_all_layers: bool = True,
) -> None:
    if match_results["compared_layer_count"] == 0:
        raise AssertionError("Activation match compared zero layers.")

    missing_problems: list[str] = []
    if require_all_layers and match_results["missing_in_reference"]:
        missing_problems.append(
            "missing in reference: " + ", ".join(match_results["missing_in_reference"])
        )
    if require_all_layers and match_results["missing_in_current"]:
        missing_problems.append(
            "missing in current: " + ", ".join(match_results["missing_in_current"])
        )
    if missing_problems:
        raise AssertionError("Activation layer mismatch: " + " | ".join(missing_problems))

    failures: list[str] = []
    for layer_name, layer_metrics in match_results["layers"].items():
        if max_abs_diff is not None and layer_metrics["max_abs_diff"] > max_abs_diff:
            failures.append(
                f"{layer_name}: max_abs_diff={layer_metrics['max_abs_diff']:.4e} > {max_abs_diff:.4e}"
            )
        if mean_abs_diff is not None and layer_metrics["mean_abs_diff"] > mean_abs_diff:
            failures.append(
                f"{layer_name}: mean_abs_diff={layer_metrics['mean_abs_diff']:.4e} > {mean_abs_diff:.4e}"
            )

    if failures:
        raise AssertionError("Activation match thresholds exceeded: " + " | ".join(failures[:8]))
