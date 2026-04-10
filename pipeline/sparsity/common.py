from __future__ import annotations

from typing import Any

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.selectors import (
    filter_named_modules,
    iter_named_linear_modules,
    resolve_excluded_module_names,
)


def resolve_sparse_module_selection(
    model: Any,
    config: dict[str, Any],
    *,
    method: str,
) -> tuple[set[str], list[tuple[str, Any]]]:
    exclude = resolve_excluded_module_names(config)
    named_modules = filter_named_modules(iter_named_linear_modules(model), exclude=exclude)
    if not named_modules:
        raise ValueError(f"{method} sparsify did not find any eligible torch.nn.Linear modules.")
    return exclude, named_modules


def resolve_pruning_scheme(
    config: dict[str, Any],
    *,
    method: str,
) -> tuple[str, dict[str, Any]]:
    pruning_type = str(config.get("pruning_type", "semi-structured")).lower()
    pattern = config.get("pattern")
    if pattern is not None:
        n_text, m_text = str(pattern).split(":", maxsplit=1)
        n = int(n_text)
        m = int(m_text)
        return "semi-structured", {"n": n, "m": m, "pattern": f"{n}:{m}"}

    if pruning_type == "semi-structured":
        n = int(config["n"])
        m = int(config["m"])
        if n <= 0 or m <= 0 or n > m:
            raise ValueError(f"semi-structured {method} sparsify requires 0 < n <= m.")
        return pruning_type, {"n": n, "m": m, "pattern": f"{n}:{m}"}

    if pruning_type == "unstructured":
        sparsity = float(config["sparsity"])
        if not 0.0 <= sparsity < 1.0:
            raise ValueError(f"unstructured {method} sparsify requires 0 <= sparsity < 1.")
        return pruning_type, {"sparsity": sparsity}

    raise ValueError(f"Unsupported {method} pruning_type: {pruning_type}")


def finalize_sparsify_outputs(
    *,
    context: RunContext,
    artifacts: StepArtifacts,
    method: str,
    pruning_type: str,
    scheme_meta: dict[str, Any],
    exclude: set[str],
    mask_state: dict[str, torch.Tensor],
    mask_meta: dict[str, dict[str, Any]],
    total_kept: int,
    total_params: int,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    mask_path = artifacts.step_dir / "mask.pt"
    packed = {
        name: {
            "bits": pack_mask_bits(t),
            "shape": list(t.shape),
        }
        for name, t in mask_state.items()
    }
    torch.save(packed, mask_path)

    meta = {
        "method": method,
        "step_kind": "sparsify",
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "excluded_modules": sorted(exclude),
        "modules": mask_meta,
        "mask_path": str(mask_path),
        "materialized": True,
    }
    if extra_meta:
        meta.update(extra_meta)

    context.write_json(artifacts.step_dir / "mask_meta.json", meta)
    context.write_json(artifacts.step_dir / "meta.json", meta)
    context.replace_runtime_namespace(
        "sparsity",
        {
            "method": method,
            "pruning_type": pruning_type,
            "scheme": scheme_meta,
            "materialized": True,
            "mask_path": mask_path,
            "modules": list(mask_meta),
            **(extra_meta or {}),
        },
        legacy_object_key="sparsity",
    )

    artifacts.metrics["method"] = method
    artifacts.metrics["pruning_type"] = pruning_type
    artifacts.metrics["modules"] = len(mask_meta)
    artifacts.metrics["density"] = total_kept / total_params if total_params else 0.0
    artifacts.metrics["sparsity"] = 1.0 - artifacts.metrics["density"]
    if pruning_type == "semi-structured":
        artifacts.metrics["n"] = scheme_meta["n"]
        artifacts.metrics["m"] = scheme_meta["m"]


def pack_mask_bits(mask: torch.Tensor) -> torch.Tensor:
    flat = mask.bool().flatten().to(device="cpu", dtype=torch.uint8)
    if hasattr(torch, "packbits"):
        return torch.packbits(flat)

    remainder = flat.numel() % 8
    if remainder:
        padding = torch.zeros(8 - remainder, dtype=torch.uint8)
        flat = torch.cat([flat, padding], dim=0)

    flat = flat.view(-1, 8)
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8)
    return (flat * weights).sum(dim=1).to(torch.uint8)
