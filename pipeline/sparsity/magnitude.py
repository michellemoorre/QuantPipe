from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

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
    mode = str(config.get("mode", "immediate")).lower()
    if mode not in {"immediate", "runtime"}:
        raise ValueError("magnitude sparsify mode must be either 'immediate' or 'runtime'.")
    if mode == "runtime":
        run_magnitude_runtime_sparsify(context, config, artifacts)
        return

    model = context.state.get("model")
    if model is None:
        raise RuntimeError("sparsify step requires model in runtime state.")

    exclude, named_modules, selection_guard = resolve_sparse_module_selection(
        model,
        config,
        method="magnitude",
    )
    pruning_type, scheme_meta = resolve_pruning_scheme(config, method="magnitude")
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
        mode="immediate",
        pruning_type=pruning_type,
        scheme_meta=scheme_meta,
        exclude=exclude,
        mask_meta=mask_meta,
        total_kept=total_kept,
        total_params=total_params,
        materialized=True,
        extra_meta=(
            {"selection_guard": selection_guard}
            if selection_guard["protected_module_patterns"]
            else None
        ),
    )


def run_magnitude_runtime_sparsify(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("sparsify step requires model in runtime state.")

    exclude, named_modules, selection_guard = resolve_sparse_module_selection(
        model,
        config,
        method="magnitude",
    )
    pruning_type, scheme_meta = resolve_pruning_scheme(config, method="magnitude")
    if pruning_type != "semi-structured":
        raise ValueError("magnitude mode=runtime currently supports only semi-structured n:m sparsity.")

    runtime_manager = MagnitudeRuntimeMaskManager(
        named_modules=named_modules,
        n=int(scheme_meta["n"]),
        m=int(scheme_meta["m"]),
    )
    runtime_manager.setup_modules()

    meta = {
        "method": "magnitude",
        "step_kind": "sparsify",
        "mode": "runtime",
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "excluded_modules": sorted(exclude),
        "modules": [name for name, _ in named_modules],
        "materialized": False,
    }
    if selection_guard["protected_module_patterns"]:
        meta["selection_guard"] = selection_guard
    context.write_json(artifacts.step_dir / "meta.json", meta)
    context.replace_runtime_namespace(
        "sparsity",
        {
            "method": "magnitude",
            "mode": "runtime",
            "pruning_type": pruning_type,
            "scheme": scheme_meta,
            "materialized": False,
            "modules": [name for name, _ in named_modules],
            "runtime": runtime_manager,
            "param_groups": [],
            "hooks_active": True,
            "artifacts_dir": artifacts.step_dir,
        },
    )
    artifacts.metrics["modules"] = float(len(named_modules))
    artifacts.metrics["n"] = float(scheme_meta["n"])
    artifacts.metrics["m"] = float(scheme_meta["m"])
    artifacts.metrics["mode_runtime"] = 1.0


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


def native_magnitude_semi_structured_mask(
    weight: torch.Tensor,
    *,
    n: int,
    m: int,
) -> torch.Tensor:
    if weight.shape[-1] % m != 0:
        raise ValueError(
            f"Weight last dimension ({weight.shape[-1]}) must be divisible by m ({m}) for {n}:{m} sparsity."
        )

    original_shape = weight.shape
    flat = weight.reshape(-1, m)
    abs_vals = flat.abs()
    _, topk_indices = abs_vals.topk(n, dim=1)
    mask_flat = torch.zeros_like(flat)
    mask_flat.scatter_(1, topk_indices, 1.0)
    return mask_flat.reshape(original_shape)


class MagnitudeRuntimeMaskManager:
    def __init__(
        self,
        *,
        named_modules: list[tuple[str, torch.nn.Linear]],
        n: int,
        m: int,
    ) -> None:
        self.named_modules = list(named_modules)
        self.n = n
        self.m = m
        self._handles: list[Any] = []
        self.active = False

    def setup_modules(self) -> None:
        if self.active:
            return
        for _name, module in self.named_modules:
            self._handles.append(module.register_forward_hook(self._build_hook()))
        self.active = True

    def remove(self) -> bool:
        removed = False
        for handle in self._handles:
            handle.remove()
            removed = True
        self._handles.clear()
        self.active = False
        return removed

    def materialize(self) -> dict[str, Any]:
        mask_meta: dict[str, dict[str, Any]] = {}
        total_kept = 0
        total_params = 0

        for name, module in self.named_modules:
            weight = module.weight.detach()
            mask = native_magnitude_semi_structured_mask(weight, n=self.n, m=self.m)
            module.weight.data = (weight * mask).to(dtype=module.weight.dtype, device=module.weight.device)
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

        removed = self.remove()
        density = total_kept / total_params if total_params else 0.0
        return {
            "materialized": True,
            "mode": "runtime",
            "mask_meta": mask_meta,
            "modules": [name for name, _ in self.named_modules],
            "hooks_removed": removed,
            "density": density,
            "sparsity": 1.0 - density,
        }

    def _build_hook(self):
        n = self.n
        m = self.m

        def _hook(module: torch.nn.Linear, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor):
            if not inputs:
                return _output
            x = inputs[0]
            if not torch.is_tensor(x):
                return _output
            masked_weight = module.weight * native_magnitude_semi_structured_mask(
                module.weight,
                n=n,
                m=m,
            ).to(dtype=module.weight.dtype, device=module.weight.device)
            return F.linear(x, masked_weight, module.bias)

        return _hook


def materialize_runtime_magnitude(
    sparsity_runtime: dict[str, Any],
) -> dict[str, Any]:
    runtime_manager = sparsity_runtime.get("runtime")
    if runtime_manager is None:
        raise RuntimeError("runtime magnitude sparsity expected an active runtime manager.")
    materialized_meta = runtime_manager.materialize()
    return {
        "meta": materialized_meta,
        "runtime_update": {
            **sparsity_runtime,
            "materialized": True,
            "runtime": None,
            "hooks_active": False,
            "mask_meta": materialized_meta["mask_meta"],
            "density": materialized_meta["density"],
            "sparsity": materialized_meta["sparsity"],
        },
    }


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
