from __future__ import annotations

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

    context.write_json(artifacts.step_dir / "meta.json", meta)
    context.replace_runtime_namespace(
        "sparsity",
        {
            "method": method,
            "pruning_type": pruning_type,
            "scheme": scheme_meta,
            "materialized": False,
            "modules": list(mask_meta),
            **(extra_meta or {}),
        },
        legacy_object_key="sparsity",
    )

    artifacts.metrics["modules"] = float(len(mask_meta))
    artifacts.metrics["density"] = total_kept / total_params if total_params else 0.0
    artifacts.metrics["sparsity"] = 1.0 - artifacts.metrics["density"]
    if pruning_type == "semi-structured":
        artifacts.metrics["n"] = float(scheme_meta["n"])
        artifacts.metrics["m"] = float(scheme_meta["m"])
