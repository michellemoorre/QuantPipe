from __future__ import annotations

from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.selectors import iter_named_linear_modules, resolve_excluded_module_names


def sparsify_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    method = str(config.get("method", "")).lower()
    if method == "magnitude":
        _magnitude_sparsify_step(context, config, artifacts)
        return
    raise ValueError(f"Unsupported sparsify.method: {method}")


def _magnitude_sparsify_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("sparsify step requires model in runtime state.")

    exclude = resolve_excluded_module_names(config)
    named_modules = [
        (name, module)
        for name, module in iter_named_linear_modules(model)
        if name not in exclude
    ]
    if not named_modules:
        raise ValueError("magnitude sparsify did not find any eligible torch.nn.Linear modules.")

    pruning_type, scheme_meta = _resolve_magnitude_scheme(config)
    mask_state: dict[str, torch.Tensor] = {}
    mask_meta: dict[str, dict[str, Any]] = {}
    total_params = 0
    total_kept = 0

    log.info(
        f"method: magnitude  |  pruning_type: {pruning_type}  |  "
        f"modules: {len(named_modules)}"
    )

    for name, module in named_modules:
        weight = module.weight.detach()
        if pruning_type == "unstructured":
            mask = _magnitude_unstructured_mask(weight, sparsity=scheme_meta["sparsity"])
        else:
            mask = _magnitude_semi_structured_mask(weight, n=scheme_meta["n"], m=scheme_meta["m"])
        module.weight.data = (weight * mask).to(dtype=module.weight.dtype, device=module.weight.device)
        mask_state[name] = mask.detach().cpu()

        kept = int(mask.count_nonzero().item())
        total = int(mask.numel())
        total_kept += kept
        total_params += total
        mask_meta[name] = {
            "shape": list(mask.shape),
            "kept": kept,
            "pruned": total - kept,
            "density": kept / total if total else 0.0,
        }

    mask_path = artifacts.step_dir / "mask.pt"
    torch.save(mask_state, mask_path)
    meta = {
        "method": "magnitude",
        "step_kind": "sparsify",
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "excluded_modules": sorted(exclude),
        "modules": mask_meta,
        "mask_path": str(mask_path),
        "materialized": True,
    }
    context.write_json(artifacts.step_dir / "mask_meta.json", meta)
    context.write_json(artifacts.step_dir / "meta.json", meta)
    context.replace_runtime_namespace(
        "sparsity",
        {
        "method": "magnitude",
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "materialized": True,
        "mask_path": mask_path,
        "modules": list(mask_meta),
        },
        legacy_object_key="sparsity",
    )

    artifacts.metrics["method"] = "magnitude"
    artifacts.metrics["pruning_type"] = pruning_type
    artifacts.metrics["modules"] = len(mask_meta)
    artifacts.metrics["density"] = total_kept / total_params if total_params else 0.0
    artifacts.metrics["sparsity"] = 1.0 - artifacts.metrics["density"]
    if pruning_type == "semi-structured":
        artifacts.metrics["n"] = scheme_meta["n"]
        artifacts.metrics["m"] = scheme_meta["m"]


def _resolve_magnitude_scheme(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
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
            raise ValueError("semi-structured magnitude sparsify requires 0 < n <= m.")
        return pruning_type, {"n": n, "m": m, "pattern": f"{n}:{m}"}

    if pruning_type == "unstructured":
        sparsity = float(config["sparsity"])
        if not 0.0 <= sparsity < 1.0:
            raise ValueError("unstructured magnitude sparsify requires 0 <= sparsity < 1.")
        return pruning_type, {"sparsity": sparsity}

    raise ValueError(f"Unsupported magnitude pruning_type: {pruning_type}")


def _magnitude_unstructured_mask(weight: torch.Tensor, *, sparsity: float) -> torch.Tensor:
    flat_abs = weight.abs().flatten()
    n_prune = int(flat_abs.numel() * sparsity)
    if n_prune <= 0:
        return torch.ones_like(weight)
    threshold = flat_abs.kthvalue(n_prune).values
    return (weight.abs() > threshold).to(dtype=weight.dtype)


def _magnitude_semi_structured_mask(weight: torch.Tensor, *, n: int, m: int) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError(
            f"semi-structured magnitude sparsify currently supports 2D weights, got {weight.ndim}D."
        )
    rows, cols = weight.shape
    if cols % m != 0:
        raise ValueError(
            f"Weight columns ({cols}) must be divisible by m ({m}) for semi-structured sparsity."
        )

    blocks = weight.detach().abs().view(rows, cols // m, m)
    topk = torch.topk(blocks, k=n, dim=-1, largest=True, sorted=False).indices
    mask_blocks = torch.zeros_like(blocks, dtype=weight.dtype)
    mask_blocks.scatter_(-1, topk, 1)
    return mask_blocks.view_as(weight)
