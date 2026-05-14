from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.selectors import (
    filter_named_modules,
    iter_named_linear_modules,
    resolve_excluded_module_names,
    resolve_included_module_names,
    validate_protected_module_selection,
)

_QLIP_PRUNING_REQUIRED_MODULES = (
    "qlip",
    "qlip.base",
    "qlip.base.algorithm",
    "qlip.base.calibration",
    "qlip.base.config",
    "qlip.base.observers",
    "qlip.pruning",
    "qlip.pruning.base_algorithm",
    "qlip.pruning.manager",
)


def ensure_qlip_pruning_compat() -> None:
    """Validate that the real QLIP pruning surface is importable.

    TheStage runs should use the genuine `qlip.core` and `qlip.algorithms`
    packages. We intentionally no longer inject fake `qlip.base.*` modules,
    because that can mask upstream API drift and make debugging harder.
    """

    failures: list[tuple[str, Exception]] = []
    for module_name in _QLIP_PRUNING_REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001
            failures.append((module_name, exc))

    if failures:
        details = "\n".join(
            f"  - {module_name}: {type(exc).__name__}: {exc}"
            for module_name, exc in failures
        )
        first_exc = failures[0][1]
        raise RuntimeError(
            "QLIP pruning backends require the real qlip.core/qlip.algorithms runtime. "
            "Failed to import the following modules:\n"
            f"{details}\n"
            "When running on TheStage, load /workspace/misc/.local/.env before invoking Python."
        ) from first_exc

    from qlip.pruning.manager import PruningManager

    if not hasattr(PruningManager, "calibration_strategy"):
        raise RuntimeError(
            "Installed qlip.core is missing PruningManager.calibration_strategy; "
            "the pruning integration is incompatible with this runtime."
        )


def resolve_sparse_module_selection(
    model: Any,
    config: dict[str, Any],
    *,
    method: str,
) -> tuple[set[str], list[tuple[str, Any]], dict[str, Any]]:
    exclude = resolve_excluded_module_names(config)
    include = resolve_included_module_names(config)
    named_modules = filter_named_modules(
        iter_named_linear_modules(model),
        exclude=exclude,
        include=include,
    )
    if not named_modules:
        raise ValueError(f"{method} sparsify did not find any eligible torch.nn.Linear modules.")
    selection_guard = validate_protected_module_selection(
        model,
        named_modules,
        config,
        action=f"{method} sparsify",
    )
    return exclude, named_modules, selection_guard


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
    mode: str,
    pruning_type: str,
    scheme_meta: dict[str, Any],
    exclude: set[str],
    mask_meta: dict[str, dict[str, Any]],
    total_kept: int,
    total_params: int,
    materialized: bool,
    extra_meta: dict[str, Any] | None = None,
    runtime_extra: dict[str, Any] | None = None,
) -> None:
    meta = {
        "method": method,
        "step_kind": "sparsify",
        "mode": mode,
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "excluded_modules": sorted(exclude),
        "modules": mask_meta,
        "materialized": materialized,
    }
    if extra_meta:
        meta.update(extra_meta)

    runtime_payload = {
        "method": method,
        "mode": mode,
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "materialized": materialized,
        "modules": list(mask_meta),
        **(extra_meta or {}),
    }
    if runtime_extra:
        runtime_payload.update(runtime_extra)

    context.write_json(artifacts.step_dir / "meta.json", meta)
    context.replace_runtime_namespace(
        "sparsity",
        runtime_payload,
    )

    artifacts.metrics["modules"] = float(len(mask_meta))
    artifacts.metrics["density"] = total_kept / total_params if total_params else 0.0
    artifacts.metrics["sparsity"] = 1.0 - artifacts.metrics["density"]
    if pruning_type == "semi-structured":
        artifacts.metrics["n"] = float(scheme_meta["n"])
        artifacts.metrics["m"] = float(scheme_meta["m"])


def resolve_requested_sparse_artifacts(config: dict[str, Any]) -> set[str]:
    requested = config.get("emit_artifacts") or []
    resolved = {str(name) for name in requested}
    supported = {"mask", "dense_weight", "xtx"}
    unsupported = sorted(resolved - supported)
    if unsupported:
        raise ValueError(f"Unsupported sparse artifact kinds: {unsupported}")
    return resolved


def collect_pruning_manager_masks(
    model: Any,
    pruning_manager: Any,
    *,
    collect_masks: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, torch.Tensor], int, int]:
    module_name_by_id = {id(module): name for name, module in iter_named_linear_modules(model)}
    mask_meta: dict[str, dict[str, Any]] = {}
    mask_tensors: dict[str, torch.Tensor] = {}
    total_kept = 0
    total_params = 0

    for (module, parameter_name), pruner in pruning_manager.get_pruners().items():
        if parameter_name != "weight":
            continue
        module_name = module_name_by_id.get(id(module))
        if module_name is None:
            raise RuntimeError("Pruning manager returned a pruned module that is not reachable from model.")
        mask = pruner.mask.detach().to(dtype=torch.float32).cpu()
        kept = int(mask.count_nonzero().item())
        total = int(mask.numel())
        total_kept += kept
        total_params += total
        if collect_masks:
            mask_tensors[module_name] = mask.to(dtype=torch.bool)
        mask_meta[module_name] = {
            "shape": list(mask.shape),
            "dtype": str(mask.dtype),
            "kept": kept,
            "pruned": total - kept,
            "density": kept / total if total else 0.0,
        }

    if not mask_meta:
        raise RuntimeError("Pruning calibration finished without producing any pruning masks.")

    return mask_meta, mask_tensors, total_kept, total_params


def write_sparse_artifact_bundle(
    *,
    artifacts: StepArtifacts,
    producer_method: str,
    requested_kinds: set[str],
    module_order: list[str],
    dense_weights: dict[str, torch.Tensor] | None = None,
    mask_tensors: dict[str, torch.Tensor] | None = None,
    xtx_matrices: dict[str, torch.Tensor] | None = None,
) -> Path | None:
    if not requested_kinds:
        return None

    dense_weights = {} if dense_weights is None else dense_weights
    mask_tensors = {} if mask_tensors is None else mask_tensors
    xtx_matrices = {} if xtx_matrices is None else xtx_matrices

    missing_by_kind = {
        "dense_weight": [name for name in module_order if name not in dense_weights],
        "mask": [name for name in module_order if name not in mask_tensors],
        "xtx": [name for name in module_order if name not in xtx_matrices],
    }
    missing = {
        kind: names
        for kind, names in missing_by_kind.items()
        if kind in requested_kinds and names
    }
    if missing:
        raise RuntimeError(f"Missing sparse artifact tensors for requested kinds: {missing}")

    bundle_dir = artifacts.step_dir / "sparse_artifacts"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    modules_dir = bundle_dir / "modules"
    modules_dir.mkdir(parents=True, exist_ok=True)

    manifest_modules: list[dict[str, Any]] = []
    for index, module_name in enumerate(module_order):
        module_dir = modules_dir / f"{index:04d}"
        module_dir.mkdir(parents=True, exist_ok=True)
        artifact_entries: dict[str, dict[str, Any]] = {}

        if "dense_weight" in requested_kinds:
            artifact_entries["dense_weight"] = _write_dense_sparse_artifact(
                tensor=dense_weights[module_name],
                module_dir=module_dir,
                bundle_dir=bundle_dir,
                filename="dense_weight.pt",
            )

        if "mask" in requested_kinds:
            artifact_entries["mask"] = _write_dense_sparse_artifact(
                tensor=mask_tensors[module_name],
                module_dir=module_dir,
                bundle_dir=bundle_dir,
                filename="mask.pt",
            )

        if "xtx" in requested_kinds:
            artifact_entries["xtx"] = _write_upper_triangle_sparse_artifact(
                tensor=xtx_matrices[module_name],
                module_dir=module_dir,
                bundle_dir=bundle_dir,
                filename="xtx.pt",
            )

        manifest_modules.append(
            {
                "index": index,
                "name": module_name,
                "artifacts": artifact_entries,
            }
        )

    manifest_path = bundle_dir / "manifest.json"
    payload = {
        "manifest_version": 2,
        "producer_step": artifacts.step_name,
        "producer_method": producer_method,
        "artifact_kinds": sorted(requested_kinds),
        "modules": manifest_modules,
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        import json

        json.dump(payload, handle, indent=2, sort_keys=True)
    return manifest_path


def _write_dense_sparse_artifact(
    *,
    tensor: torch.Tensor,
    module_dir: Path,
    bundle_dir: Path,
    filename: str,
) -> dict[str, Any]:
    path = module_dir / filename
    stored = tensor.detach().cpu().clone()
    torch.save(stored, path)
    return {
        "path": str(path.relative_to(bundle_dir)),
        "storage": "dense",
        "dtype": str(stored.dtype),
        "shape": list(stored.shape),
    }


def _write_upper_triangle_sparse_artifact(
    *,
    tensor: torch.Tensor,
    module_dir: Path,
    bundle_dir: Path,
    filename: str,
) -> dict[str, Any]:
    stored = tensor.detach().cpu().clone()
    if stored.ndim != 2 or stored.shape[0] != stored.shape[1]:
        raise RuntimeError(
            "Sparse artifact xtx must be a square matrix to be stored as an upper triangle."
        )

    rows, cols = torch.triu_indices(
        stored.shape[0],
        stored.shape[1],
        device=stored.device,
    )
    packed = stored[rows, cols].clone()
    path = module_dir / filename
    torch.save(packed, path)
    return {
        "path": str(path.relative_to(bundle_dir)),
        "storage": "upper_triangle",
        "dtype": str(stored.dtype),
        "shape": list(stored.shape),
    }
