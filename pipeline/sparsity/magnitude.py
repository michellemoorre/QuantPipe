from __future__ import annotations

from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts

from .common import (
    ensure_qlip_pruning_compat,
    finalize_sparsify_outputs,
    resolve_pruning_scheme,
    resolve_sparse_module_selection,
)


def run_magnitude_sparsify(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("sparsify step requires model in runtime state.")

    exclude, named_modules = resolve_sparse_module_selection(model, config, method="magnitude")
    pruning_type, scheme_meta = resolve_pruning_scheme(config, method="magnitude")
    mask_state: dict[str, torch.Tensor] = {}
    mask_meta: dict[str, dict[str, Any]] = {}
    total_params = 0
    total_kept = 0

    log.info(
        f"method: magnitude  |  pruning_type: {pruning_type}  |  "
        f"modules: {len(named_modules)}"
    )

    magnitude_backend = load_magnitude_backend()
    for name, module in named_modules:
        weight = module.weight.detach()
        if pruning_type == "unstructured":
            mask = magnitude_unstructured_mask(
                weight,
                sparsity=scheme_meta["sparsity"],
                backend=magnitude_backend,
            )
        else:
            mask = magnitude_semi_structured_mask(
                weight,
                n=scheme_meta["n"],
                m=scheme_meta["m"],
                backend=magnitude_backend,
            )
        module.weight.data = (weight * mask).to(dtype=module.weight.dtype, device=module.weight.device)
        mask_state[name] = mask.detach().cpu()

        kept = int(mask.count_nonzero().item())
        total = int(mask.numel())
        total_kept += kept
        total_params += total
        mask_meta[name] = {
            "shape": list(mask.shape),
            "dtype": str(mask.dtype),
            "kept": kept,
            "pruned": total - kept,
            "density": kept / total if total else 0.0,
        }

    finalize_sparsify_outputs(
        context=context,
        artifacts=artifacts,
        method="magnitude",
        pruning_type=pruning_type,
        scheme_meta=scheme_meta,
        exclude=exclude,
        mask_state=mask_state,
        mask_meta=mask_meta,
        total_kept=total_kept,
        total_params=total_params,
    )


def magnitude_unstructured_mask(
    weight: torch.Tensor,
    *,
    sparsity: float,
    backend: dict[str, Any] | None = None,
) -> torch.Tensor:
    backend = backend or load_magnitude_backend()
    scheme = backend["scheme_cls"](type="unstructured", sparsity=sparsity)
    return backend["unstructured"](weight, scheme)


def magnitude_semi_structured_mask(
    weight: torch.Tensor,
    *,
    n: int,
    m: int,
    backend: dict[str, Any] | None = None,
) -> torch.Tensor:
    backend = backend or load_magnitude_backend()
    scheme = backend["scheme_cls"](
        type="semi-structured",
        sparsity=1.0 - n / m,
        n=n,
        m=m,
    )
    return backend["semi_structured"](weight, scheme)


def load_magnitude_backend() -> dict[str, Any]:
    try:
        ensure_qlip_pruning_compat()
        from qlip.pruning.pconfigs import PruningScheme
        from qlip_algorithms.pruning import magnitude_unstructured, magnitude_semi_structured
    except ImportError as exc:
        raise RuntimeError(
            "Magnitude sparsify via QLIP requires qlip.core>=0.2.2 and qlip.algorithms pruning."
        ) from exc
    return {
        "scheme_cls": PruningScheme,
        "unstructured": magnitude_unstructured,
        "semi_structured": magnitude_semi_structured,
    }
