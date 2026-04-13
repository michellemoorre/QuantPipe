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
    mask_state: dict[str, torch.Tensor],
    mask_meta: dict[str, dict[str, Any]],
    total_kept: int,
    total_params: int,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    mask_path = artifacts.step_dir / "mask.pt"
    mask_format = resolve_mask_artifact_format(pruning_type)
    packed = build_mask_artifact_payload(
        mask_state=mask_state,
        pruning_type=pruning_type,
        scheme_meta=scheme_meta,
    )
    torch.save(packed, mask_path)

    meta = {
        "method": method,
        "step_kind": "sparsify",
        "pruning_type": pruning_type,
        "scheme": scheme_meta,
        "excluded_modules": sorted(exclude),
        "modules": mask_meta,
        "mask_path": str(mask_path),
        "mask_format": mask_format,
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
            "mask_path": str(mask_path),
            "mask_format": mask_format,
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


def resolve_mask_artifact_format(pruning_type: str) -> str:
    if pruning_type == "semi-structured":
        return "mlx_sparse_meta_v1"
    return "dense_bitpack_v1"


def build_mask_artifact_payload(
    *,
    mask_state: dict[str, torch.Tensor],
    pruning_type: str,
    scheme_meta: dict[str, Any],
) -> dict[str, Any]:
    if pruning_type == "semi-structured":
        kept = int(scheme_meta["n"])
        group = int(scheme_meta["m"])
        return {
            "format": "mlx_sparse_meta_v1",
            "modules": {
                name: build_mlx_sparse_mask_entry(mask, kept=kept, group=group)
                for name, mask in mask_state.items()
            },
        }

    return {
        "format": "dense_bitpack_v1",
        "modules": {
            name: {
                "bits": pack_mask_bits(mask),
                "shape": list(mask.shape),
            }
            for name, mask in mask_state.items()
        },
    }


def build_mlx_sparse_mask_entry(
    mask: torch.Tensor,
    *,
    kept: int,
    group: int,
) -> dict[str, Any]:
    meta = pack_mlx_sparse_meta(mask, kept=kept, group=group)
    return {
        "meta": meta,
        "shape": list(mask.shape),
        "pattern": f"{kept}:{group}",
        "mlx_sparse_pattern": mlx_sparse_pattern(kept=kept, group=group),
        "kept": kept,
        "group": group,
        "layout": "row_major",
        "meta_dtype": str(meta.dtype).replace("torch.", ""),
    }


def mlx_sparse_pattern(*, kept: int, group: int) -> str:
    return f"{group - kept}:{group}"


def pack_mlx_sparse_meta(
    mask: torch.Tensor,
    *,
    kept: int,
    group: int,
) -> torch.Tensor:
    mask_bool = mask.bool().to(device="cpu")
    if mask_bool.ndim != 2:
        raise ValueError(f"MLX sparse mask packing expects a rank-2 mask, got shape {tuple(mask_bool.shape)}")

    rows, cols = mask_bool.shape
    if cols % group != 0:
        raise ValueError(f"Mask width {cols} must be divisible by group {group}.")
    if kept <= 0 or kept > group:
        raise ValueError(f"Invalid kept/group for MLX sparse packing: kept={kept}, group={group}")
    if 4 % kept != 0:
        raise ValueError(f"MLX sparse vec4-aligned packing requires 4 % kept == 0, got kept={kept}.")

    num_groups = cols // group
    batch = 4 // kept
    if num_groups % batch != 0:
        raise ValueError(f"Number of groups {num_groups} must be divisible by batch {batch}.")

    grouped = mask_bool.view(rows, num_groups, group)
    counts = grouped.sum(dim=-1)
    expected = torch.full_like(counts, kept)
    if not torch.equal(counts, expected):
        found_min = int(counts.min().item())
        found_max = int(counts.max().item())
        raise ValueError(
            f"Mask must have exactly {kept} kept values per group of {group}. "
            f"Found min={found_min}, max={found_max}."
        )

    bit_weights = (1 << torch.arange(group, dtype=torch.int64)).view(1, 1, group)
    meta_per_group = (grouped.to(torch.int64) * bit_weights).sum(dim=-1)
    groups_batched = meta_per_group.view(rows, num_groups // batch, batch)

    total_mask_bits = batch * group
    meta_dtype = torch.uint8 if total_mask_bits <= 8 else torch.uint16
    packed = torch.zeros(groups_batched.shape[:2], dtype=torch.int64)
    for batch_index in range(batch):
        packed |= groups_batched[:, :, batch_index] << (batch_index * group)

    return packed.to(meta_dtype)
