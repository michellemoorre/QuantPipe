from __future__ import annotations

import importlib.util
from typing import Any
from pathlib import Path

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.selectors import iter_named_linear_modules

from .common import (
    ensure_qlip_pruning_compat,
    finalize_sparsify_outputs,
    resolve_pruning_scheme,
    resolve_sparse_module_selection,
)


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

    exclude, named_modules = resolve_sparse_module_selection(model, config, method="sparsegpt")
    pruning_type, scheme_meta = resolve_pruning_scheme(config, method="sparsegpt")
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
    calibration_mode = str(config.get("calibration", "sequential"))
    sparsegpt_backend = load_sparsegpt_backend()

    log.info(
        f"method: sparsegpt  |  pruning_type: {pruning_type}  |  "
        f"modules: {len(named_modules)}  |  calib: {calibration_iterations}  |  "
        f"mode: {calibration_mode}"
    )

    was_training = bool(model.training)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pruning_setup = sparsegpt_backend.setup_modules(
        [module for _, module in named_modules],
        pruning_type=pruning_type,
        sparsity=float(scheme_meta.get("sparsity", 0.0)),
        n=int(scheme_meta.get("n", 2)),
        m=int(scheme_meta.get("m", 4)),
        calibration_iterations=calibration_iterations,
        block_size=block_size,
        damp_percent=damp_percent,
        calibration=calibration_mode,
    )
    pruning_manager = unpack_sparsegpt_setup_result(pruning_setup)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with torch.no_grad():
        for batch in log.progress(calibration_batches, "sparsegpt calibration", total=len(calibration_batches)):
            model(**{key: value.to(device) for key, value in batch.items()})

    mask_state, mask_meta, total_kept, total_params = collect_sparsegpt_masks(model, pruning_manager)
    pruning_manager.remove()

    if was_training:
        model.train()

    finalize_sparsify_outputs(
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
        extra_meta={
            "calibration_iterations": calibration_iterations,
            "block_size": block_size,
            "damp_percent": damp_percent,
            "calibration": calibration_mode,
            "data_snapshot_path": str(artifacts.step_dir / "data_snapshot.json"),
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


def collect_sparsegpt_masks(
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
