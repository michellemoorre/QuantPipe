from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches

from .common import (
    collect_pruning_manager_masks,
    ensure_qlip_pruning_compat,
    finalize_sparsify_outputs,
    resolve_pruning_scheme,
    resolve_requested_sparse_artifacts,
    resolve_sparse_module_selection,
    write_sparse_artifact_bundle,
)
from .stats import ActivationXTXCollector


def run_wanda_sparsify(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("sparsify wanda requires model, tokenizer, and device in runtime state.")

    exclude, named_modules, selection_guard = resolve_sparse_module_selection(
        model,
        config,
        method="wanda",
    )
    pruning_type, scheme_meta = resolve_pruning_scheme(config, method="wanda")
    data_cfg = dict(config.get("data") or {})
    if not data_cfg:
        raise ValueError("wanda sparsify requires a data config for calibration.")

    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    calibration_iterations = int(config.get("calibration_iterations", len(calibration_batches)))
    calibration_mode = str(config.get("calibration", "parallel")).lower()
    if calibration_mode not in {"parallel", "sequential"}:
        raise ValueError("wanda calibration must be either 'parallel' or 'sequential'.")
    required_batches = calibration_iterations
    if required_batches != len(calibration_batches):
        raise ValueError(
            "wanda calibration data size does not match the requested calibration mode: "
            f"mode={calibration_mode}, calibration_iterations={calibration_iterations}, "
            f"modules={len(named_modules)}, required_batches={required_batches}, "
            f"loaded_batches={len(calibration_batches)}."
        )

    requested_artifacts = resolve_requested_sparse_artifacts(config)
    wanda_backend = load_wanda_backend()
    dense_weights = {
        name: module.weight.detach().cpu().clone()
        for name, module in named_modules
    } if "dense_weight" in requested_artifacts else {}
    xtx_collector = ActivationXTXCollector(named_modules) if "xtx" in requested_artifacts else None

    log.info(
        f"method: wanda  |  pruning_type: {pruning_type}  |  "
        f"modules: {len(named_modules)}  |  calib: {calibration_iterations}  |  "
        f"mode: {calibration_mode}"
    )

    was_training = bool(model.training)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    setup_kwargs: dict[str, Any] = {
        "pruning_type": pruning_type,
        "calibration_iterations": calibration_iterations,
    }
    if pruning_type == "unstructured":
        setup_kwargs["sparsity"] = float(scheme_meta["sparsity"])
    else:
        setup_kwargs["n"] = int(scheme_meta["n"])
        setup_kwargs["m"] = int(scheme_meta["m"])
    if calibration_mode == "sequential":
        setup_kwargs["calibration"] = calibration_mode

    pruning_setup = wanda_backend.setup_modules(
        [module for _, module in named_modules],
        **setup_kwargs,
    )
    pruning_manager = unpack_wanda_setup_result(pruning_setup)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if xtx_collector is not None:
        xtx_collector.register()
    try:
        with torch.no_grad():
            if calibration_mode == "sequential":
                calibration_strategy = getattr(pruning_manager, "calibration_strategy", None)
                if calibration_strategy is None or not hasattr(calibration_strategy, "is_complete"):
                    raise RuntimeError(
                        "Installed qlip.core does not expose calibration_strategy.is_complete "
                        "required for sequential wanda calibration."
                    )
                total_passes = calibration_iterations * len(named_modules)
                batch_index = 0
                for _ in log.progress(range(total_passes), "wanda calibration", total=total_passes):
                    batch = calibration_batches[batch_index]
                    batch_index = (batch_index + 1) % len(calibration_batches)
                    model(**{key: value.to(device) for key, value in batch.items()})
                    if bool(calibration_strategy.is_complete):
                        break
                if not bool(calibration_strategy.is_complete):
                    raise RuntimeError(
                        "Sequential wanda calibration did not complete after reusing "
                        f"{calibration_iterations} calibration batches across {len(named_modules)} modules."
                    )
            else:
                for batch in log.progress(calibration_batches, "wanda calibration", total=len(calibration_batches)):
                    model(**{key: value.to(device) for key, value in batch.items()})
    finally:
        if xtx_collector is not None:
            xtx_collector.remove()

    mask_meta, mask_tensors, total_kept, total_params = collect_pruning_manager_masks(
        model,
        pruning_manager,
        collect_masks="mask" in requested_artifacts,
    )
    xtx_matrices = {} if xtx_collector is None else xtx_collector.snapshot()
    _materialize_wanda_weights(pruning_manager)
    pruning_manager.remove()

    if was_training:
        model.train()

    manifest_path = write_sparse_artifact_bundle(
        artifacts=artifacts,
        producer_method="wanda",
        requested_kinds=requested_artifacts,
        module_order=[name for name, _module in named_modules],
        dense_weights=dense_weights,
        mask_tensors=mask_tensors,
        xtx_matrices=xtx_matrices,
    )

    finalize_sparsify_outputs(
        context=context,
        artifacts=artifacts,
        method="wanda",
        mode="immediate",
        pruning_type=pruning_type,
        scheme_meta=scheme_meta,
        exclude=exclude,
        mask_meta=mask_meta,
        total_kept=total_kept,
        total_params=total_params,
        materialized=True,
        extra_meta={
            "calibration_iterations": calibration_iterations,
            "calibration": calibration_mode,
            "data_snapshot_path": str(artifacts.step_dir / "data_snapshot.json"),
            "sparse_artifacts_path": (str(manifest_path) if manifest_path is not None else None),
            "emitted_artifacts": sorted(requested_artifacts),
            **(
                {"selection_guard": selection_guard}
                if selection_guard["protected_module_patterns"]
                else {}
            ),
        },
        runtime_extra={
            "sparse_artifacts_path": (str(manifest_path) if manifest_path is not None else None),
            "emitted_artifacts": sorted(requested_artifacts),
        },
    )


def load_wanda_backend() -> Any:
    try:
        ensure_qlip_pruning_compat()
        try:
            from qlip_algorithms.pruning import Wanda
        except ImportError:
            import qlip_algorithms

            pruning_file = Path(qlip_algorithms.__file__).resolve().parent / "pruning" / "wanda.py"
            if not pruning_file.exists():
                raise RuntimeError(f"Unable to load Wanda from {pruning_file}.")
            module = importlib.import_module("qlip_algorithms.pruning.wanda")
            Wanda = module.Wanda
    except (ImportError, AttributeError, FileNotFoundError) as exc:
        raise RuntimeError(
            "Wanda requires qlip.core>=0.2.2 and qlip.algorithms with wanda pruning support."
        ) from exc
    return Wanda


def unpack_wanda_setup_result(setup_result: Any) -> Any:
    if isinstance(setup_result, tuple):
        if not setup_result:
            raise RuntimeError("Wanda.setup_modules returned an empty tuple.")
        return setup_result[0]
    return setup_result


def _materialize_wanda_weights(pruning_manager: Any) -> None:
    for (module, parameter_name), pruner in pruning_manager.get_pruners().items():
        if parameter_name != "weight":
            continue
        parameter = getattr(module, parameter_name, None)
        if parameter is None:
            continue
        original_parameter = None
        parametrizations = getattr(module, "parametrizations", None)
        if parametrizations is not None and hasattr(parametrizations, parameter_name):
            parametrization_list = getattr(parametrizations, parameter_name)
            original_parameter = getattr(parametrization_list, "original", None)
        target_parameter = original_parameter if original_parameter is not None else parameter
        mask = pruner.mask.detach().to(dtype=target_parameter.dtype, device=target_parameter.device)
        target_parameter.data = (
            target_parameter.detach() * mask
        ).to(dtype=target_parameter.dtype, device=target_parameter.device)
