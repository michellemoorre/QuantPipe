from __future__ import annotations

from pathlib import Path
import sys
import types
from typing import Any

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.selectors import (
    filter_named_modules,
    iter_named_linear_modules,
    resolve_excluded_module_names,
)


class _QlipBaseAutoLoader:
    """Meta-path finder/loader that auto-stubs any qlip.base.* submodule missing from qlip-core.

    qlip-algorithms >= 0.2.0 imports several modules under qlip.base (e.g.
    qlip.base.algorithm, qlip.base.calibration) that qlip-core 0.2.2 does not
    expose. These are used only as thin base-class / type-annotation targets, so
    empty stub modules with placeholder classes keep the algorithms importable
    without affecting runtime behaviour.
    """

    _PREFIX = "qlip.base"

    def find_module(self, fullname: str, path: Any = None) -> Any:  # noqa: ANN401
        # Claim any qlip.base.* that is not already in sys.modules.
        # Do NOT call __import__ here — that would recurse back into this finder.
        if fullname not in sys.modules and (
            fullname == self._PREFIX or fullname.startswith(self._PREFIX + ".")
        ):
            return self
        return None

    def load_module(self, fullname: str) -> Any:  # noqa: ANN401
        if fullname in sys.modules:
            return sys.modules[fullname]
        mod = types.ModuleType(fullname)
        mod.__package__ = fullname.rsplit(".", 1)[0]
        mod.__loader__ = self  # type: ignore[assignment]
        mod.__spec__ = None  # type: ignore[assignment]

        # Any attribute access on the stub returns a new empty class.
        def _getattr(name: str) -> Any:  # noqa: ANN401
            cls = type(name, (), {})
            setattr(mod, name, cls)
            return cls

        mod.__getattr__ = _getattr  # type: ignore[attr-defined]
        sys.modules[fullname] = mod
        return mod


def _ensure_stub_module(module_name: str, class_names: list[str]) -> types.ModuleType:
    if module_name in sys.modules:
        return sys.modules[module_name]
    mod = types.ModuleType(module_name)
    mod.__package__ = module_name.rsplit(".", 1)[0] if "." in module_name else module_name
    for class_name in class_names:
        setattr(mod, class_name, type(class_name, (), {}))
    sys.modules[module_name] = mod
    return mod


def ensure_qlip_pruning_compat() -> None:
    """Backfill lightweight pruning APIs expected by qlip_algorithms@develop."""
    try:
        import qlip
    except ImportError:
        return

    base_module = _ensure_stub_module("qlip.base", [])
    setattr(qlip, "base", base_module)
    algorithm_module = _ensure_stub_module("qlip.base.algorithm", ["BaseAlgorithm"])
    calibration_module = _ensure_stub_module(
        "qlip.base.calibration",
        ["CalibrationStrategy", "ParallelCalibration", "SequentialCalibration"],
    )
    observers_module = _ensure_stub_module("qlip.base.observers", ["BaseObserver"])
    setattr(base_module, "algorithm", algorithm_module)
    setattr(base_module, "calibration", calibration_module)
    setattr(base_module, "observers", observers_module)

    # Install the auto-loader once for all qlip.base.* submodules.
    if not any(isinstance(f, _QlipBaseAutoLoader) for f in sys.meta_path):
        sys.meta_path.append(_QlipBaseAutoLoader())

    try:
        import qlip.pruning as qlip_pruning
    except ImportError:
        return

    pruning_base_module = _ensure_stub_module("qlip.pruning.base_algorithm", ["PruningAlgorithm"])
    setattr(qlip_pruning, "base_algorithm", pruning_base_module)

    try:
        from qlip.pruning.manager import PruningManager
    except ImportError:
        return

    if not hasattr(PruningManager, "calibration_strategy"):
        PruningManager.calibration_strategy = property(  # type: ignore[attr-defined]
            lambda self: getattr(self, "_calibration_state", None)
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
    mask_meta: dict[str, dict[str, Any]],
    total_kept: int,
    total_params: int,
    extra_meta: dict[str, Any] | None = None,
    runtime_extra: dict[str, Any] | None = None,
) -> None:
    meta = {
        "method": method,
        "step_kind": "sparsify",
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "excluded_modules": sorted(exclude),
        "modules": mask_meta,
        "materialized": False,
    }
    if extra_meta:
        meta.update(extra_meta)

    runtime_payload = {
        "method": method,
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "materialized": False,
        "modules": list(mask_meta),
        **(extra_meta or {}),
    }
    if runtime_extra:
        runtime_payload.update(runtime_extra)

    context.write_json(artifacts.step_dir / "meta.json", meta)
    context.replace_runtime_namespace(
        "sparsity",
        runtime_payload,
        legacy_object_key="sparsity",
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
        paths: dict[str, str] = {}

        if "dense_weight" in requested_kinds:
            dense_weight_path = module_dir / "dense_weight.pt"
            torch.save(dense_weights[module_name], dense_weight_path)
            paths["dense_weight"] = str(dense_weight_path.relative_to(bundle_dir))

        if "mask" in requested_kinds:
            mask_path = module_dir / "mask.pt"
            torch.save(mask_tensors[module_name], mask_path)
            paths["mask"] = str(mask_path.relative_to(bundle_dir))

        if "xtx" in requested_kinds:
            xtx_path = module_dir / "xtx.pt"
            torch.save(xtx_matrices[module_name], xtx_path)
            paths["xtx"] = str(xtx_path.relative_to(bundle_dir))

        manifest_modules.append(
            {
                "index": index,
                "name": module_name,
                "paths": paths,
            }
        )

    manifest_path = bundle_dir / "manifest.json"
    payload = {
        "producer_step": artifacts.step_name,
        "producer_method": producer_method,
        "artifact_kinds": sorted(requested_kinds),
        "modules": manifest_modules,
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        import json

        json.dump(payload, handle, indent=2, sort_keys=True)
    return manifest_path
