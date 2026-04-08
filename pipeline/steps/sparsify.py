from __future__ import annotations

from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.selectors import (
    filter_named_modules,
    iter_named_linear_modules,
    resolve_excluded_module_names,
)


def sparsify_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    method = str(config.get("method", "")).lower()
    if method == "magnitude":
        _magnitude_sparsify_step(context, config, artifacts)
        return
    if method == "sparsegpt":
        _sparsegpt_sparsify_step(context, config, artifacts)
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
    named_modules = _resolve_named_linear_modules(model, exclude=exclude, method="magnitude")
    if not named_modules:
        raise ValueError("magnitude sparsify did not find any eligible torch.nn.Linear modules.")

    pruning_type, scheme_meta = _resolve_pruning_scheme(config, method="magnitude")
    mask_state: dict[str, torch.Tensor] = {}
    mask_meta: dict[str, dict[str, Any]] = {}
    total_params = 0
    total_kept = 0

    log.info(
        f"method: magnitude  |  pruning_type: {pruning_type}  |  "
        f"modules: {len(named_modules)}"
    )

    magnitude_backend = _load_magnitude_backend()
    for name, module in named_modules:
        weight = module.weight.detach()
        if pruning_type == "unstructured":
            mask = _magnitude_unstructured_mask(
                weight,
                sparsity=scheme_meta["sparsity"],
                backend=magnitude_backend,
            )
        else:
            mask = _magnitude_semi_structured_mask(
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

    _finalize_sparsify_outputs(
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


def _sparsegpt_sparsify_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("sparsify sparsegpt requires model, tokenizer, and device in runtime state.")

    exclude = resolve_excluded_module_names(config)
    named_modules = _resolve_named_linear_modules(model, exclude=exclude, method="sparsegpt")
    if not named_modules:
        raise ValueError("sparsegpt sparsify did not find any eligible torch.nn.Linear modules.")

    pruning_type, scheme_meta = _resolve_pruning_scheme(config, method="sparsegpt")
    data_cfg = dict(config.get("data") or {})
    if not data_cfg:
        raise ValueError("sparsegpt sparsify requires a data config for calibration.")

    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    calibration_iterations = int(config.get("calibration_iterations", len(calibration_batches)))
    if calibration_iterations != len(calibration_batches):
        raise ValueError(
            "sparsegpt calibration_iterations must match the number of loaded calibration batches."
        )

    block_size = int(config.get("block_size", 128))
    damp_percent = float(config.get("damp_percent", 0.01))
    sparsegpt_backend = _load_sparsegpt_backend()

    log.info(
        f"method: sparsegpt  |  pruning_type: {pruning_type}  |  "
        f"modules: {len(named_modules)}  |  calib: {calibration_iterations}"
    )

    was_training = bool(model.training)
    model.eval()
    pruning_manager = sparsegpt_backend.setup_modules(
        [module for _, module in named_modules],
        pruning_type=pruning_type,
        sparsity=float(scheme_meta.get("sparsity", 0.0)),
        n=int(scheme_meta.get("n", 2)),
        m=int(scheme_meta.get("m", 4)),
        calibration_iterations=calibration_iterations,
        block_size=block_size,
        damp_percent=damp_percent,
    )

    with torch.no_grad():
        for batch in log.progress(calibration_batches, "sparsegpt calibration", total=len(calibration_batches)):
            model(**{key: value.to(device) for key, value in batch.items()})

    mask_state, mask_meta, total_kept, total_params = _collect_sparsegpt_masks(model, pruning_manager)
    pruning_manager.remove()

    if was_training:
        model.train()

    extra_meta = {
        "calibration_iterations": calibration_iterations,
        "block_size": block_size,
        "damp_percent": damp_percent,
        "data_snapshot_path": str(artifacts.step_dir / "data_snapshot.json"),
    }
    _finalize_sparsify_outputs(
        context=context,
        artifacts=artifacts,
        method="sparsegpt",
        pruning_type=pruning_type,
        scheme_meta=scheme_meta,
        exclude=exclude,
        mask_state=mask_state,
        mask_meta=mask_meta,
        total_kept=total_kept,
        total_params=total_params,
        extra_meta=extra_meta,
    )


def _resolve_pruning_scheme(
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
            raise ValueError("semi-structured magnitude sparsify requires 0 < n <= m.")
        return pruning_type, {"n": n, "m": m, "pattern": f"{n}:{m}"}

    if pruning_type == "unstructured":
        sparsity = float(config["sparsity"])
        if not 0.0 <= sparsity < 1.0:
            raise ValueError(f"unstructured {method} sparsify requires 0 <= sparsity < 1.")
        return pruning_type, {"sparsity": sparsity}

    raise ValueError(f"Unsupported {method} pruning_type: {pruning_type}")


def _magnitude_unstructured_mask(
    weight: torch.Tensor,
    *,
    sparsity: float,
    backend: dict[str, Any] | None = None,
) -> torch.Tensor:
    backend = backend or _load_magnitude_backend()
    scheme = backend["scheme_cls"](type="unstructured", sparsity=sparsity)
    return backend["unstructured"](weight, scheme)


def _magnitude_semi_structured_mask(
    weight: torch.Tensor,
    *,
    n: int,
    m: int,
    backend: dict[str, Any] | None = None,
) -> torch.Tensor:
    backend = backend or _load_magnitude_backend()
    scheme = backend["scheme_cls"](
        type="semi-structured",
        sparsity=1.0 - n / m,
        n=n,
        m=m,
    )
    return backend["semi_structured"](weight, scheme)


def _resolve_named_linear_modules(
    model: Any,
    *,
    exclude: set[str],
    method: str,
) -> list[tuple[str, Any]]:
    named_modules = filter_named_modules(iter_named_linear_modules(model), exclude=exclude)
    if not named_modules:
        raise ValueError(f"{method} sparsify did not find any eligible torch.nn.Linear modules.")
    return named_modules


def _load_sparsegpt_backend() -> Any:
    try:
        from qlip_algorithms.pruning import SparseGPT
    except ImportError as exc:
        raise RuntimeError(
            "SparseGPT requires qlip.core>=0.2.2 and qlip.algorithms with pruning support."
        ) from exc
    return SparseGPT


def _load_magnitude_backend() -> dict[str, Any]:
    try:
        from qlip.pruning.pconfigs import PruningScheme
        from qlip_algorithms.pruning import magnitude_unstructured, semi_structured_mask
    except ImportError as exc:
        raise RuntimeError(
            "Magnitude sparsify via QLIP requires qlip.core>=0.2.2 and qlip.algorithms pruning."
        ) from exc
    return {
        "scheme_cls": PruningScheme,
        "unstructured": magnitude_unstructured,
        "semi_structured": semi_structured_mask,
    }


def _collect_sparsegpt_masks(
    model: Any,
    pruning_manager: Any,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]], int, int]:
    module_name_by_id = {id(module): name for name, module in iter_named_linear_modules(model)}
    mask_state: dict[str, torch.Tensor] = {}
    mask_meta: dict[str, dict[str, Any]] = {}
    total_kept = 0
    total_params = 0

    for (module, parameter_name), pruner in pruning_manager.get_pruners().items():
        if parameter_name != "weight":
            continue
        module_name = module_name_by_id.get(id(module))
        if module_name is None:
            raise RuntimeError("SparseGPT returned a pruned module that is not reachable from model.")
        mask = pruner.mask.detach().to(dtype=torch.float32).cpu()
        kept = int(mask.count_nonzero().item())
        total = int(mask.numel())
        total_kept += kept
        total_params += total
        mask_state[module_name] = mask
        mask_meta[module_name] = {
            "shape": list(mask.shape),
            "dtype": str(mask.dtype),
            "kept": kept,
            "pruned": total - kept,
            "density": kept / total if total else 0.0,
        }

    if not mask_state:
        raise RuntimeError("SparseGPT calibration finished without producing any pruning masks.")

    return mask_state, mask_meta, total_kept, total_params


def _finalize_sparsify_outputs(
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
    torch.save(mask_state, mask_path)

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
