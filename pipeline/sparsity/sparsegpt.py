from __future__ import annotations

import importlib.util
from typing import Any
from pathlib import Path

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches

from .common import (
    collect_pruning_manager_masks,
    resolve_requested_sparse_artifacts,
    ensure_qlip_pruning_compat,
    finalize_sparsify_outputs,
    resolve_pruning_scheme,
    resolve_sparse_module_selection,
    write_sparse_artifact_bundle,
)
from .stats import ActivationXTXCollector, ModuleSecondOrderStats


def run_sparsegpt_sparsify(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("sparsify sparsegpt requires model, tokenizer, and device in runtime state.")

    exclude, named_modules, selection_guard = resolve_sparse_module_selection(
        model,
        config,
        method="sparsegpt",
    )
    pruning_type, scheme_meta = resolve_pruning_scheme(config, method="sparsegpt")
    data_cfg = dict(config.get("data") or {})
    if not data_cfg:
        raise ValueError("sparsegpt sparsify requires a data config for calibration.")

    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    calibration_iterations = int(config.get("calibration_iterations", len(calibration_batches)))

    block_size = int(config.get("block_size", 128))
    damp_percent = float(config.get("damp_percent", 0.01))
    calibration_mode = str(config.get("calibration", "parallel")).lower()
    if calibration_mode not in {"parallel", "sequential"}:
        raise ValueError(
            "sparsegpt calibration must be either 'parallel' or 'sequential'."
        )
    required_batches = (
        calibration_iterations * len(named_modules)
        if calibration_mode == "sequential"
        else calibration_iterations
    )
    if required_batches != len(calibration_batches):
        raise ValueError(
            "sparsegpt calibration data size does not match the requested calibration mode: "
            f"mode={calibration_mode}, calibration_iterations={calibration_iterations}, "
            f"modules={len(named_modules)}, required_batches={required_batches}, "
            f"loaded_batches={len(calibration_batches)}."
        )
    requested_artifacts = resolve_requested_sparse_artifacts(config)
    sparsegpt_backend = load_sparsegpt_backend()
    dense_weights = {
        name: module.weight.detach().cpu().clone()
        for name, module in named_modules
    } if "dense_weight" in requested_artifacts else {}
    stats_collector = ActivationXTXCollector(named_modules) if "xtx" in requested_artifacts else None

    log.info(
        f"method: sparsegpt  |  pruning_type: {pruning_type}  |  "
        f"modules: {len(named_modules)}  |  calib: {calibration_iterations}  |  "
        f"mode: {calibration_mode}"
    )

    was_training = bool(model.training)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    setup_kwargs: dict[str, Any] = {
        "pruning_type": pruning_type,
        "n": int(scheme_meta.get("n", 2)),
        "m": int(scheme_meta.get("m", 4)),
        "calibration_iterations": calibration_iterations,
        "block_size": block_size,
        "damp_percent": damp_percent,
    }
    if pruning_type == "unstructured":
        setup_kwargs["sparsity"] = float(scheme_meta["sparsity"])
    if calibration_mode == "sequential":
        setup_kwargs["calibration"] = calibration_mode

    pruning_setup = sparsegpt_backend.setup_modules(
        [module for _, module in named_modules],
        **setup_kwargs,
    )
    pruning_manager = unpack_sparsegpt_setup_result(pruning_setup)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if stats_collector is not None:
        stats_collector.register()
    try:
        with torch.no_grad():
            for batch in log.progress(calibration_batches, "sparsegpt calibration", total=len(calibration_batches)):
                model(**{key: value.to(device) for key, value in batch.items()})
    finally:
        if stats_collector is not None:
            stats_collector.remove()

    mask_meta, mask_tensors, total_kept, total_params = collect_pruning_manager_masks(
        model,
        pruning_manager,
        collect_masks="mask" in requested_artifacts,
    )
    xtx_matrices = {} if stats_collector is None else stats_collector.snapshot()
    pruning_manager.remove()

    if was_training:
        model.train()

    manifest_path = write_sparse_artifact_bundle(
        artifacts=artifacts,
        producer_method="sparsegpt",
        requested_kinds=requested_artifacts,
        module_order=[name for name, _module in named_modules],
        dense_weights=dense_weights,
        mask_tensors=mask_tensors,
        xtx_matrices=xtx_matrices,
    )

    finalize_sparsify_outputs(
        context=context,
        artifacts=artifacts,
        method="sparsegpt",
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
            "block_size": block_size,
            "damp_percent": damp_percent,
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


def load_sparsegpt_backend() -> Any:
    try:
        ensure_qlip_pruning_compat()
        try:
            from qlip_algorithms.pruning import SparseGPT
        except ImportError:
            import qlip_algorithms

            pruning_file = Path(qlip_algorithms.__file__).resolve().parent / "pruning" / "sparsegpt.py"
            spec = importlib.util.spec_from_file_location("_torsionquant_sparsegpt", pruning_file)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Unable to load SparseGPT from {pruning_file}.")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            SparseGPT = module.SparseGPT
    except ImportError as exc:
        raise RuntimeError(
            "SparseGPT requires qlip.core>=0.2.2 and qlip.algorithms with pruning support."
        ) from exc
    return SparseGPT


def unpack_sparsegpt_setup_result(setup_result: Any) -> Any:
    if isinstance(setup_result, tuple):
        if not setup_result:
            raise RuntimeError("SparseGPT.setup_modules returned an empty tuple.")
        return setup_result[0]
    return setup_result
