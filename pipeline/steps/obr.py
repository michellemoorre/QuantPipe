from __future__ import annotations

import copy
import sys
import time
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.quantization.module_schedule import build_weight_scheduled_module_groups
from pipeline.selectors import (
    is_excluded_module_name,
    is_included_module_name,
    resolve_excluded_module_names,
    resolve_included_module_names,
    validate_protected_module_selection,
)


_LEGACY_OBR_KEYS = {
    "artifacts_from",
    "artifacts_manifest",
    "quantization_correction",
    "weights",
    "activations",
    "pattern",
    "blocksize",
    "percdamp",
    "obr_alpha",
}

_STANDALONE_SRC = Path(__file__).resolve().parents[2] / "obr_standalone" / "src"


def obr_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("OBR step requires model, tokenizer, and device in runtime state.")

    _validate_obr_step_config(config)
    _validate_runtime_state(context)
    _install_obr_standalone_path()

    from obr_standalone.backends import load_backend_runner
    from obr_standalone.config import (
        BackendConfig,
        CalibrationConfig,
        CompressionConfig,
        EvaluationConfig,
        ModelConfig,
        RotationConfig,
        RuntimeConfig,
        StandaloneConfig,
    )
    from obr_standalone.layer_runner import (
        LayerRunnerOptions,
        SEQUENTIAL_GROUPS,
        cleanup_memory,
        configure_weight_quantizer,
        module_weight_spec,
        obr_kwargs,
        resolve_module,
        sync_device,
    )
    from obr_standalone.obr import OBRWrapper
    from pipeline.quantization.gptq import (
        _capture_decoder_inputs,
        _extract_layer_hidden_state,
        _forward_layer_sample,
        _forward_layer_sample_with_kwargs,
        _propagate_layer_samples,
        _resolve_decoder_layers,
        _resolve_decoder_parent,
        _restore_model_use_cache,
        _set_model_use_cache,
    )

    data_cfg = _resolve_data_config(config)
    standalone_config = _build_standalone_config(
        config,
        model_config_cls=ModelConfig,
        rotation_config_cls=RotationConfig,
        calibration_config_cls=CalibrationConfig,
        compression_config_cls=CompressionConfig,
        backend_config_cls=BackendConfig,
        evaluation_config_cls=EvaluationConfig,
        runtime_config_cls=RuntimeConfig,
        standalone_config_cls=StandaloneConfig,
        model_id=str(context.state.get("model_id") or "pipeline_model"),
        seed=context.seed,
        data_cfg=data_cfg,
    )
    execution = _resolve_execution_options(config, layer_runner_options_cls=LayerRunnerOptions)

    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    if not calibration_batches:
        raise ValueError("OBR standalone step could not build any calibration batches.")
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    standalone_config = replace(
        standalone_config,
        calibration=replace(
            standalone_config.calibration,
            nsamples=len(calibration_batches),
            seqlen=int(data_cfg.get("seq_len") or data_cfg.get("max_length") or 0),
        ),
    )

    layers_prefix, layers = _resolve_decoder_layers(model)
    if not layers:
        raise ValueError("OBR standalone step could not find any decoder layers.")
    layer_limit = _resolve_layer_limit(
        len(layers),
        getattr(standalone_config.compression, "max_obr_layers", None),
    )
    decoder_parent = _resolve_decoder_parent(model, layers_prefix)
    include = resolve_included_module_names(config)
    exclude = resolve_excluded_module_names(config)
    backend_runner = load_backend_runner(standalone_config.backend.name)
    use_qep = float(standalone_config.compression.qep_alpha) != 0.0
    selected_groups_by_layer: list[list[tuple[int, list[str]]]] = []
    selected_modules_for_guard = []
    for layer_index, layer in enumerate(layers[:layer_limit]):
        layer_prefix = f"{layers_prefix}.{layer_index}"
        selected_groups = _selected_layer_groups(
            layer=layer,
            layer_prefix=layer_prefix,
            include=include,
            exclude=exclude,
            selected_group_indices=execution["selected_groups"],
            selected_modules=execution["selected_modules"],
            sequential_groups=SEQUENTIAL_GROUPS,
            resolve_module=resolve_module,
        )
        selected_groups_by_layer.append(selected_groups)
        for _group_index, relative_names in selected_groups:
            for relative_name in relative_names:
                full_name = f"{layer_prefix}.{relative_name}"
                selected_modules_for_guard.append(
                    (full_name, resolve_module(layer, relative_name))
                )
    if "require_selected_module_count" in config:
        expected_count = int(config["require_selected_module_count"])
        selected_count = len(selected_modules_for_guard)
        if selected_count != expected_count:
            selected_preview = [name for name, _module in selected_modules_for_guard[:20]]
            raise ValueError(
                "step: obr selected module count mismatch: "
                f"expected {expected_count}, got {selected_count}. "
                f"First selected modules: {selected_preview}"
            )
    selection_guard = validate_protected_module_selection(
        model,
        selected_modules_for_guard,
        config,
        action="obr",
    )
    standalone_config, schedule_meta = _apply_obr_weight_schedule(
        standalone_config,
        config=config,
        selected_modules=selected_modules_for_guard,
    )
    mode = str(config.get("mode") or "default").lower()
    embedding_prepass_meta = _run_embedding_prepass_if_requested(
        model=model,
        config=config,
        standalone_config=standalone_config,
        schedule_meta=schedule_meta,
        mode=mode,
    )
    ffn_gauge_cfg = _resolve_ffn_gauge_config(config, mode=mode)
    gsq_cfg = _resolve_gsq_config(config, mode=mode)
    mask_learning_cfg = _resolve_mask_learning_config(config)
    mask_learning_state = None
    if mask_learning_cfg is not None:
        mask_learning_state = _prepare_mask_learning_state(
            model=model,
            tokenizer=tokenizer,
            processor=context.state.get("processor"),
            config=mask_learning_cfg,
            seed=context.seed,
            artifacts=artifacts,
        )

    previous_use_cache = _set_model_use_cache(model, False)
    try:
        layer_samples = _capture_decoder_inputs(
            model=model,
            decoder_parent=decoder_parent,
            first_layer=layers[0],
            calibration_batches=calibration_batches,
            device=str(device),
            cache_device=str(execution["cache_device"]),
        )
    finally:
        _restore_model_use_cache(model, previous_use_cache)

    module_meta: dict[str, dict[str, Any]] = {}
    layer_results: list[dict[str, Any]] = []
    ffn_gauge_results: list[dict[str, Any]] = []
    total_params = 0
    total_zeros = 0
    total_collect_s = 0.0
    total_solve_s = 0.0
    started = time.perf_counter()

    log.info(
        "method: obr_standalone/"
        f"{standalone_config.backend.name}  |  "
        f"W{standalone_config.compression.w_bits} "
        f"g{standalone_config.compression.w_groupsize}  |  "
        f"{standalone_config.compression.prune_n}:{standalone_config.compression.prune_m}"
    )
    if schedule_meta is not None:
        log.info(
            "obr weight schedule: "
            f"default W{schedule_meta['default']['weights']['n_bit']}  |  "
            f"groups={schedule_meta['counts']}"
        )

    for layer_index, layer in enumerate(
        log.progress(layers[:layer_limit], "obr standalone layers", total=layer_limit)
    ):
        layer_prefix = f"{layers_prefix}.{layer_index}"
        selected_groups = selected_groups_by_layer[layer_index]
        if not selected_groups:
            layer_samples = _propagate_obr_layer_samples(
                layer=layer,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                samples=layer_samples,
                device=str(device),
                cache_device=str(execution["cache_device"]),
                progress_label=f"obr standalone propagate L{layer_index}",
                batch_size=int(execution["propagate_batch_size"]),
                forward_layer_sample_with_kwargs=_forward_layer_sample_with_kwargs,
                extract_layer_hidden_state=_extract_layer_hidden_state,
                fallback_propagate_layer_samples=_propagate_layer_samples,
            )
            continue

        gauge_meta = None
        if ffn_gauge_cfg is not None:
            gauge_meta = _apply_ffn_gauge_pd(
                layer=layer,
                layer_index=layer_index,
                layer_prefix=layer_prefix,
                samples=layer_samples,
                decoder_parent=decoder_parent,
                device=str(device),
                standalone_config=standalone_config,
                wrapper_cls=OBRWrapper,
                resolve_module=resolve_module,
                forward_layer_sample=_forward_layer_sample,
                extract_layer_hidden_state=_extract_layer_hidden_state,
                sync_device=sync_device,
                cleanup_memory=cleanup_memory,
                config=ffn_gauge_cfg,
            )
            ffn_gauge_results.append(gauge_meta)

        learned_masks = None
        mask_learning_meta = None
        if mask_learning_state is not None:
            mask_relative_names = [
                relative_name
                for _group_index, relative_names in selected_groups
                for relative_name in relative_names
            ]
            learned_masks, mask_learning_meta = _learn_obr_layer_masks(
                model=model,
                tokenizer=tokenizer,
                layer_index=layer_index,
                layer_prefix=layer_prefix,
                relative_names=mask_relative_names,
                config=mask_learning_cfg,
                state=mask_learning_state,
                device=str(device),
            )

        reference_layer = copy.deepcopy(layer).to(device) if use_qep else None
        if reference_layer is not None:
            reference_layer.eval()
            for param in reference_layer.parameters():
                param.requires_grad_(False)

        layer_result = {
            "layer_index": layer_index,
            "groups": [],
        }
        if gauge_meta is not None:
            layer_result["ffn_gauge_pd"] = gauge_meta
        if mask_learning_meta is not None:
            layer_result["mask_learning"] = mask_learning_meta
        qep_reference_cache = None
        qep_reference_cache_meta = None
        if reference_layer is not None and bool(execution["qep_reference_cache"]["enabled"]):
            qep_reference_cache, qep_reference_cache_meta = _collect_obr_qep_reference_cache(
                reference_layer=reference_layer,
                layer_prefix=layer_prefix,
                layer_index=layer_index,
                selected_groups=selected_groups,
                samples=layer_samples,
                decoder_parent=decoder_parent,
                device=str(device),
                cache_device=str(execution["cache_device"]),
                collect_batch_size=int(execution["collect_batch_size"]),
                max_bytes=execution["qep_reference_cache"]["max_bytes"],
                resolve_module=resolve_module,
                forward_layer_sample=_forward_layer_sample,
                sync_device=sync_device,
            )
            layer_result["qep_reference_cache"] = qep_reference_cache_meta
            total_collect_s += float(qep_reference_cache_meta.get("collect_s") or 0.0)
        try:
            for group_index, relative_names in selected_groups:
                group_result = _run_standalone_group(
                    layer=layer,
                    reference_layer=reference_layer,
                    qep_reference_cache=qep_reference_cache,
                    layer_prefix=layer_prefix,
                    layer_index=layer_index,
                    relative_names=relative_names,
                    group_index=group_index,
                    samples=layer_samples,
                    decoder_parent=decoder_parent,
                    device=str(device),
                    standalone_config=standalone_config,
                    backend_runner=backend_runner,
                    wrapper_cls=OBRWrapper,
                    resolve_module=resolve_module,
                    configure_weight_quantizer=configure_weight_quantizer,
                    module_weight_spec=module_weight_spec,
                    obr_kwargs=obr_kwargs,
                    forward_layer_sample=_forward_layer_sample,
                    sync_device=sync_device,
                    cleanup_memory=cleanup_memory,
                    profile_stdout=bool(execution["profile_stdout"]),
                    collect_batch_size=int(execution["collect_batch_size"]),
                    gsq_config=gsq_cfg,
                    external_masks=learned_masks,
                )
                layer_result["groups"].append(group_result["meta"])
                total_collect_s += float(group_result["collect_s"])
                total_solve_s += float(group_result["solve_s"])
        finally:
            del reference_layer

        for _group_index, relative_names in selected_groups:
            for relative_name in relative_names:
                full_name = f"{layer_prefix}.{relative_name}"
                module = resolve_module(layer, relative_name)
                weight = module.weight.detach()
                zeros = int((weight == 0).sum().item())
                params = int(weight.numel())
                total_zeros += zeros
                total_params += params
                module_meta[full_name] = {
                    "shape": [int(dim) for dim in weight.shape],
                    "zeros": zeros,
                    "params": params,
                    "sparsity": zeros / params if params else 0.0,
                    "group": _group_index,
                    "backend": standalone_config.backend.name,
                    "weights": module_weight_spec(standalone_config, full_name),
                }
                module_meta[full_name].update(_numeric_nm_stats(weight, prune_n=4, prune_m=8))

        layer_results.append(layer_result)
        layer_samples = _propagate_obr_layer_samples(
            layer=layer,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
            samples=layer_samples,
            device=str(device),
            cache_device=str(execution["cache_device"]),
            progress_label=f"obr standalone propagate L{layer_index}",
            batch_size=int(execution["propagate_batch_size"]),
            forward_layer_sample_with_kwargs=_forward_layer_sample_with_kwargs,
            extract_layer_hidden_state=_extract_layer_hidden_state,
            fallback_propagate_layer_samples=_propagate_layer_samples,
        )
        cleanup_memory()

    if not module_meta:
        raise RuntimeError("OBR standalone step did not process any supported modules.")

    quantization_meta = {
        "backend": "obr_standalone",
        "method": standalone_config.backend.name,
        "weights_only": True,
        "manager": None,
        "materialized": True,
        "weights": {
            "type": "int",
            "n_bit": int(standalone_config.compression.w_bits),
            "symmetric": bool(standalone_config.compression.w_symmetric),
            "granularity": {
                "type": "block",
                "axis": 0,
                "block_size": int(standalone_config.compression.w_groupsize),
            },
            "module_weight_specs": dict(standalone_config.compression.module_weight_specs or {}),
        },
        "activations": None,
        "artifacts_dir": artifacts.step_dir,
        "state_path": None,
    }
    if bool(getattr(standalone_config.compression, "pruning_only", False)):
        quantization_meta["pruning_only"] = True
        quantization_meta["weights"] = {
            "type": "float",
            "n_bit": 16,
            "module_weight_specs": {},
        }
    if schedule_meta is not None:
        quantization_meta["weight_schedule"] = schedule_meta
    if embedding_prepass_meta is not None:
        quantization_meta["embedding_prepass"] = embedding_prepass_meta
    if ffn_gauge_results:
        quantization_meta["ffn_gauge_pd"] = {
            "enabled": True,
            "layers": len(ffn_gauge_results),
        }
    if gsq_cfg is not None:
        quantization_meta["gsq_polish"] = {
            "enabled": True,
            "objective": str(gsq_cfg.get("objective")),
            "shift_radius": int(gsq_cfg.get("shift_radius", 1)),
            "steps": int(gsq_cfg.get("steps", 0)),
            "scale_steps": int(gsq_cfg.get("scale_steps", 0)),
        }
    if mask_learning_state is not None:
        quantization_meta["mask_learning"] = {
            "enabled": True,
            "method": "maskshift_blockwise_4x8",
            "d_transform": False,
            "data": mask_learning_state["data_snapshot"],
        }
    context.replace_runtime_namespace("quantization", quantization_meta)
    context.replace_runtime_namespace(
        "sparsity",
        {
            "method": "obr_standalone",
            "mode": "immediate",
            "materialized": True,
            "prune_n": int(standalone_config.compression.prune_n),
            "prune_m": int(standalone_config.compression.prune_m),
            "modules": list(module_meta),
        },
    )

    meta = {
        "step_kind": "obr",
        "driver": "obr_standalone_bridge",
        "standalone_src": str(_STANDALONE_SRC),
        "backend": _dataclass_payload(standalone_config.backend),
        "compression": _dataclass_payload(standalone_config.compression),
        "calibration": _dataclass_payload(standalone_config.calibration),
        "data": dict(data_cfg),
        "layers_prefix": layers_prefix,
        "layers_total": len(layers),
        "layers_limit": layer_limit,
        "layers_processed": len(layer_results),
        "modules": module_meta,
        "layer_results": layer_results,
        "timing": {
            "collect_s": total_collect_s,
            "solve_s": total_solve_s,
            "total_s": time.perf_counter() - started,
        },
        "selection_guard": selection_guard,
        "materialized": True,
    }
    if schedule_meta is not None:
        meta["weight_schedule"] = schedule_meta
    if embedding_prepass_meta is not None:
        meta["embedding_prepass"] = embedding_prepass_meta
    if ffn_gauge_results:
        meta["ffn_gauge_pd"] = {
            "enabled": True,
            "layers": ffn_gauge_results,
        }
    if gsq_cfg is not None:
        meta["gsq_polish"] = {
            "enabled": True,
            "config": dict(gsq_cfg),
        }
    if mask_learning_state is not None:
        meta["mask_learning"] = {
            "enabled": True,
            "config": _public_mask_learning_config(mask_learning_cfg),
            "data_snapshot": mask_learning_state["data_snapshot"],
            "metrics_path": str(mask_learning_state["metrics_path"]),
        }
    context.write_json(artifacts.step_dir / "meta.json", meta)

    sparsity = total_zeros / total_params if total_params else 0.0
    artifacts.metrics["modules"] = float(len(module_meta))
    artifacts.metrics["sparsity"] = sparsity
    artifacts.metrics["density"] = 1.0 - sparsity
    artifacts.metrics["weight_bits"] = float(standalone_config.compression.w_bits)
    artifacts.metrics["pruning_only"] = float(
        bool(getattr(standalone_config.compression, "pruning_only", False))
    )
    artifacts.metrics["calibration_iterations"] = float(len(calibration_batches))
    artifacts.metrics["obr_alpha"] = float(standalone_config.compression.obr_alpha)
    artifacts.metrics["qep_alpha"] = float(standalone_config.compression.qep_alpha)
    artifacts.metrics["collect_s"] = total_collect_s
    artifacts.metrics["solve_s"] = total_solve_s


def _install_obr_standalone_path() -> None:
    src = str(_STANDALONE_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)


def _validate_obr_step_config(config: dict[str, Any]) -> None:
    legacy = sorted(key for key in _LEGACY_OBR_KEYS if key in config)
    if legacy:
        raise ValueError(
            "step: obr now delegates to obr_standalone and no longer supports "
            f"the old in-pipeline OBR config keys: {legacy}. "
            "Use data: {...}, compression: {...}, backend: {...}, and execution: {...}."
        )
    if "data" not in config:
        raise ValueError("step: obr requires pipeline data: {...} for calibration batches.")
    unsupported = sorted(
        key
        for key in ("extra_weight_module_patterns",)
        if key in config
    )
    if unsupported:
        raise ValueError(
            "step: obr is layer-local and does not support non-layer GPTQ-style keys: "
            f"{unsupported}"
        )


def _validate_runtime_state(context: RunContext) -> None:
    quantization = context.runtime_namespace("quantization")
    if isinstance(quantization, dict) and quantization.get("backend"):
        raise RuntimeError(
            "OBR standalone step expects a dense model. Remove earlier quantize steps from this recipe."
        )
    sparsity = context.runtime_namespace("sparsity")
    if isinstance(sparsity, dict) and sparsity.get("method"):
        raise RuntimeError(
            "OBR standalone step is self-contained and must not run after a separate sparsify step."
        )


def _run_embedding_prepass_if_requested(
    *,
    model: Any,
    config: dict[str, Any],
    standalone_config: Any,
    schedule_meta: dict[str, Any] | None,
    mode: str,
) -> dict[str, Any] | None:
    raw = config.get("embedding_prepass")
    default_enabled = mode in {"schedule_aware_gauge_pd", "gauge_pd"}
    if raw is None:
        if not default_enabled:
            return None
        raw = {}
    if raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("step: obr embedding_prepass must be a mapping, true, false, or omitted.")
    if not bool(raw.get("enabled", True)):
        return None

    imatrix_cfg = raw.get("imatrix") or {}
    if bool(imatrix_cfg.get("enabled", False)):
        raise ValueError("step: obr embedding_prepass supports only llama-k no-imatrix mode.")

    import torch

    from pipeline.gemma4_modules import EMBED_PATTERNS
    from pipeline.quantization.llama_k import quantize_weight_llama_k

    include = {
        str(pattern)
        for pattern in (raw.get("include_module_patterns") or raw.get("modules") or EMBED_PATTERNS)
    }
    exclude = {str(pattern) for pattern in (raw.get("exclude_module_patterns") or [])}
    selected = []
    for name, module in model.named_modules():
        if not name:
            continue
        if not is_included_module_name(name, include):
            continue
        if is_excluded_module_name(name, exclude):
            continue
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.nn.Parameter):
            weight = weight.data
        if isinstance(weight, torch.Tensor) and weight.ndim == 2:
            selected.append((name, module))

    if not selected:
        if bool(raw.get("require_match", True)):
            raise ValueError(
                "step: obr embedding_prepass matched no 2D weight modules for "
                f"patterns: {sorted(include)}"
            )
        return {
            "enabled": True,
            "method": "llama_k",
            "quantized_modules": 0,
            "modules": [],
        }

    compression = standalone_config.compression
    weights_cfg = copy.deepcopy(raw.get("weights") or {})
    weights_cfg.setdefault("type", "int")
    weights_cfg.setdefault("n_bit", int(compression.w_bits))
    weights_cfg.setdefault("symmetric", bool(compression.w_symmetric))
    weights_cfg.setdefault(
        "granularity",
        {
            "type": "block",
            "axis": 0,
            "block_size": int(compression.w_groupsize),
        },
    )
    base_config = {
        "weights_scheme": {
            "type": weights_cfg["type"],
            "n_bit": int(weights_cfg["n_bit"]),
            "symmetric": bool(weights_cfg["symmetric"]),
        },
        "weights_granularity": weights_cfg["granularity"],
    }
    use_obr_weight_schedule = bool(raw.get("use_obr_weight_schedule", True))
    schedule_cfg = raw.get("weight_schedule")
    if schedule_cfg is None and use_obr_weight_schedule:
        schedule_cfg = config.get("weight_schedule")
    module_groups = []
    embedding_schedule_meta = None
    if isinstance(schedule_cfg, dict):
        schedule_config = {
            "weight_schedule": _relax_schedule_matches_for_obr_subset(schedule_cfg),
            "weights": weights_cfg,
        }
        module_groups, embedding_schedule_meta = build_weight_scheduled_module_groups(
            model=None,
            config=schedule_config,
            except_layers=[],
            base_config=base_config,
            named_modules=selected,
        )
    if not module_groups:
        module_groups = [
            {
                "name": "w" + str(int(weights_cfg["n_bit"])),
                "modules": [module for _name, module in selected],
                "config": dict(base_config),
                "schedule": {
                    "weights": {
                        "type": weights_cfg["type"],
                        "n_bit": int(weights_cfg["n_bit"]),
                        "symmetric": bool(weights_cfg["symmetric"]),
                        "granularity": weights_cfg["granularity"],
                    },
                    "module_names": [name for name, _module in selected],
                },
            }
        ]

    k_cfg = dict(raw.get("k_quant") or config.get("k_quant") or {})
    n_steps = int(k_cfg.get("n_steps", 16))
    scale_quantization = bool(k_cfg.get("scale_quantization", True))
    superblock_size = int(k_cfg.get("superblock_size", 256) or 256) if scale_quantization else None
    row_chunk_size = int(k_cfg.get("row_chunk_size", 128))
    weight_mode = str(k_cfg.get("weight_mode", "llama"))

    name_by_module = {id(module): name for name, module in selected}
    records = []
    total_params = 0
    for group in module_groups:
        group_config = group["config"]
        weights_scheme = dict(group_config["weights_scheme"])
        granularity = group_config["weights_granularity"]
        n_bit = int(weights_scheme["n_bit"])
        symmetric = bool(weights_scheme.get("symmetric", False))
        block_size = _weight_granularity_block_size(granularity, fallback=int(compression.w_groupsize))
        module_names = list((group.get("schedule") or {}).get("module_names") or [])
        for index, module in enumerate(group["modules"]):
            name = module_names[index] if index < len(module_names) else name_by_module.get(id(module), "")
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.nn.Parameter):
                weight_tensor = weight.data
            else:
                weight_tensor = weight
            if not isinstance(weight_tensor, torch.Tensor) or weight_tensor.ndim != 2:
                continue
            quantized = quantize_weight_llama_k(
                weight_tensor.detach(),
                n_bit=n_bit,
                block_size=block_size,
                symmetric=symmetric,
                importance=None,
                n_steps=n_steps,
                scale_quantization=scale_quantization,
                superblock_size=superblock_size,
                row_chunk_size=row_chunk_size,
                weight_mode=weight_mode,
            )
            with torch.no_grad():
                weight_tensor.copy_(quantized.to(device=weight_tensor.device, dtype=weight_tensor.dtype))
            total_params += int(weight_tensor.numel())
            records.append(
                {
                    "name": name,
                    "shape": [int(dim) for dim in weight_tensor.shape],
                    "n_bit": n_bit,
                    "symmetric": symmetric,
                    "block_size": block_size,
                }
            )

    meta: dict[str, Any] = {
        "enabled": True,
        "method": "llama_k",
        "imatrix": {"enabled": False},
        "k_quant": {
            "weight_mode": weight_mode,
            "n_steps": n_steps,
            "scale_quantization": scale_quantization,
            "superblock_size": superblock_size,
            "row_chunk_size": row_chunk_size,
        },
        "quantized_modules": len(records),
        "quantized_parameters": total_params,
        "modules": records,
    }
    if embedding_schedule_meta is not None:
        meta["weight_schedule"] = embedding_schedule_meta
    elif schedule_meta is not None:
        meta["source_weight_schedule"] = "obr_schedule_available"
    return meta


def _weight_granularity_block_size(granularity: Any, *, fallback: int) -> int:
    if isinstance(granularity, dict):
        return int(granularity.get("block_size", granularity.get("group_size", fallback)))
    return int(fallback)


def _resolve_ffn_gauge_config(config: dict[str, Any], *, mode: str) -> dict[str, Any] | None:
    raw = config.get("ffn_gauge_pd", config.get("ffn_gauge"))
    default_enabled = mode in {"schedule_aware_gauge_pd", "gauge_pd"}
    if raw is None:
        if not default_enabled:
            return None
        raw = {}
    if raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("step: obr ffn_gauge_pd must be a mapping, true, false, or omitted.")
    if not bool(raw.get("enabled", True)):
        return None
    resolved = dict(raw)
    permutation = dict(resolved.get("permutation") or {})
    permutation.setdefault("name", "direct_schur_greedy")
    permutation.setdefault("kind", "schur_group_beam_search")
    permutation.setdefault("init", "identity")
    permutation.setdefault("block_size", 8)
    permutation.setdefault("trials", 5000)
    permutation.setdefault("seed", 225)
    permutation.setdefault("beam_size", 1)
    permutation.setdefault("score_mode", "schur_block_gram")
    d_transform = dict(
        resolved.get("d_transform")
        or {
            "kind": "learned_quant_proxy",
            "down_proxy": "block64",
            "block_size": 64,
            "steps": 45,
            "lr": 0.015,
            "clip": 1.5,
            "group_size": 64,
            "up_weight": 0.1,
            "reg": 0.05,
            "init": {
                "kind": "column_norm",
                "beta": 0.75,
                "clip": 1.5,
                "normalize": "g64",
                "group_size": 64,
            },
        }
    )
    permutation.setdefault("d_transform", d_transform)
    resolved["permutation"] = permutation
    resolved["compare_samples"] = int(resolved.get("compare_samples", 1))
    return resolved


def _resolve_gsq_config(config: dict[str, Any], *, mode: str) -> dict[str, Any] | None:
    raw = config.get("gsq_polish")
    default_enabled = mode in {"schedule_aware_gauge_pd_gsq", "gauge_pd_gsq"}
    if raw is None:
        if not default_enabled:
            return None
        raw = {}
    if raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("step: obr gsq_polish must be a mapping, true, false, or omitted.")
    if not bool(raw.get("enabled", True)):
        return None
    resolved = dict(raw)
    resolved.setdefault("objective", "layer_output_mse")
    if str(resolved["objective"]) != "layer_output_mse":
        raise ValueError("step: obr gsq_polish currently supports only objective=layer_output_mse.")
    resolved.setdefault("shift_radius", 1)
    resolved.setdefault("steps", 24)
    resolved.setdefault("scale_steps", 8)
    resolved.setdefault("tau_start", 1.0)
    resolved.setdefault("tau_end", 0.3)
    resolved.setdefault("lr_logits", 0.03)
    resolved.setdefault("lr_scale", 0.005)
    resolved.setdefault("train_samples", 8)
    resolved.setdefault("heldout_samples", 4)
    resolved.setdefault("active_nonzero", True)
    resolved.setdefault("accept_if_heldout_improves", True)
    resolved.setdefault("init_logit_gap", 4.0)
    resolved.setdefault("max_grad_norm", 1.0)
    resolved.setdefault("seed", 1234)
    return resolved


def _resolve_mask_learning_config(config: dict[str, Any]) -> dict[str, Any] | None:
    raw = config.get("mask_learning", config.get("maskshift"))
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("step: obr mask_learning must be a mapping, true, false, or omitted.")
    if not bool(raw.get("enabled", True)):
        return None
    if "data" not in raw:
        raise ValueError("step: obr mask_learning requires its own data: {...} section.")
    if bool(raw.get("require_distinct_data", True)) and raw.get("data") == config.get("data"):
        raise ValueError(
            "step: obr mask_learning.data must differ from obr.data unless "
            "mask_learning.require_distinct_data=false."
        )

    resolved = copy.deepcopy(raw)
    resolved.pop("enabled", None)
    resolved.pop("require_distinct_data", None)
    # Keep this first integrated path focused on mask search only.
    resolved["d_transform"] = {"enabled": False}

    resolved.setdefault("mask", {})
    resolved["mask"].setdefault("group_size", 8)
    resolved["mask"].setdefault("keep", 4)
    resolved["mask"].setdefault("logit_dtype", "float32")

    resolved.setdefault("candidate", {})
    resolved["candidate"].setdefault("candidates_per_group", 8)
    resolved["candidate"].setdefault("no_op_margin", 0.35)
    resolved["candidate"].setdefault("pair_gain_beta", 0.0)

    resolved.setdefault("wanda", {})
    resolved["wanda"].setdefault("max_sequences", 256)
    resolved["wanda"].setdefault("micro_batch_size", 4)

    resolved.setdefault("training", {})
    training = resolved["training"]
    training.setdefault("objective", "final_logits_kl")
    training.setdefault("use_best_checkpoint", True)
    training.setdefault("train_steps_per_layer", 180)
    training.setdefault("micro_batch_size", 4)
    training.setdefault("grad_accum_steps", 1)
    training.setdefault("lr", 0.0025)
    training.setdefault("betas", [0.9, 0.999])
    training.setdefault("eps", 1.0e-8)
    training.setdefault("weight_decay", 0.0)
    training.setdefault("grad_clip_norm", 1.0)
    training.setdefault("tau_start", 1.0)
    training.setdefault("tau_end", 0.1)
    training.setdefault("tau_schedule", "linear")
    training.setdefault("gumbel_noise_start", 0.08)
    training.setdefault("gumbel_noise_end", 0.0)
    training.setdefault("gumbel_schedule", "linear")
    training.setdefault("teacher_temperature", 2.0)
    training.setdefault("logit_clamp_abs", 10.0)
    training.setdefault("eval_every", 10)
    training.setdefault("amp_dtype", "bfloat16")

    resolved.setdefault("eval", {})
    resolved["eval"].setdefault("micro_batch_size", 4)
    resolved["eval"].setdefault("max_sequences", 64)
    resolved["eval"].setdefault("final_max_sequences", 256)
    resolved["eval"].setdefault("include_soft_local_eval", False)
    return resolved


def _prepare_mask_learning_state(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any,
    config: dict[str, Any],
    seed: int,
    artifacts: StepArtifacts,
) -> dict[str, Any]:
    from experiments.maskllm_lite_4x8.data import load_data_mixture
    from experiments.maskllm_lite_4x8.run_maskllm_lite import write_json

    del model
    train_batches, val_batches, snapshot = load_data_mixture(
        config["data"],
        tokenizer=tokenizer,
        processor=processor,
        seed=int(config.get("seed", seed + 1709)),
    )
    metrics_path = artifacts.step_dir / "mask_learning_metrics.jsonl"
    write_json(artifacts.step_dir / "mask_learning_data_snapshot.json", snapshot)
    return {
        "train_batches": train_batches,
        "val_batches": val_batches,
        "data_snapshot": snapshot,
        "metrics_path": metrics_path,
    }


def _learn_obr_layer_masks(
    *,
    model: Any,
    tokenizer: Any,
    layer_index: int,
    layer_prefix: str,
    relative_names: list[str],
    config: dict[str, Any],
    state: dict[str, Any],
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import gc
    import torch

    from experiments.maskllm_lite_4x8.masking import replace_module
    from experiments.maskllm_lite_4x8.run_maskshift_blockwise import (
        restore_candidate_logits,
        train_one_layer,
        wrap_candidate_layer,
    )
    from experiments.maskllm_lite_4x8.run_maskllm_lite import collect_activation_rms

    started = time.perf_counter()
    torch_device = torch.device(device)
    full_names = [f"{layer_prefix}.{name}" for name in relative_names]
    if not full_names:
        return {}, {
            "enabled": True,
            "layer_index": int(layer_index),
            "modules": {},
            "seconds": 0.0,
        }

    log.info(
        "mask_learning: layer "
        f"{layer_index} modules={len(full_names)} train={len(state['train_batches'])} "
        f"val={len(state['val_batches'])}"
    )
    rms_start = time.perf_counter()
    rms = collect_activation_rms(
        model,
        full_names,
        state["train_batches"],
        tokenizer=tokenizer,
        device=torch_device,
        max_sequences=int(config.get("wanda", {}).get("max_sequences", 256)),
        micro_batch_size=int(config.get("wanda", {}).get("micro_batch_size", 4)),
    )
    rms_s = time.perf_counter() - rms_start

    current = []
    previous_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    if previous_use_cache is not None:
        model.config.use_cache = False
    try:
        current = wrap_candidate_layer(model, full_names, rms, config)
        best = train_one_layer(
            model,
            tokenizer=tokenizer,
            train_batches=state["train_batches"],
            val_batches=state["val_batches"],
            completed=[],
            current=current,
            cfg=config,
            device=torch_device,
            seed=int(config.get("seed", 0)) + 100003 * (layer_index + 1),
            layer_index=layer_index,
            metrics_path=state["metrics_path"],
        )
        restore_candidate_logits(current, best["logits"])
        learned_masks = {
            relative_name: wrapper.hard_mask_flat().detach().cpu()
            for relative_name, wrapper in zip(relative_names, current)
        }
        modules_meta = {
            relative_name: _external_mask_meta(mask)
            for relative_name, mask in learned_masks.items()
        }
        best_public = {
            key: value
            for key, value in best.items()
            if key not in {"logits", "d_log"} and not torch.is_tensor(value)
        }
    finally:
        if previous_use_cache is not None:
            model.config.use_cache = previous_use_cache
        for wrapper in current:
            replace_module(model, wrapper.name, wrapper.linear)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {
        "enabled": True,
        "method": "maskshift_blockwise_4x8",
        "d_transform": False,
        "layer_index": int(layer_index),
        "modules": modules_meta,
        "best": best_public,
        "rms_s": rms_s,
        "seconds": time.perf_counter() - started,
    }
    return learned_masks, meta


def _external_mask_meta(mask: Any) -> dict[str, Any]:
    import torch

    if not isinstance(mask, torch.Tensor):
        return {"present": bool(mask is not None)}
    mask_b = mask.detach().bool()
    params = int(mask_b.numel())
    active = int(mask_b.sum().item())
    meta = {
        "present": True,
        "shape": [int(dim) for dim in mask_b.shape],
        "active": active,
        "params": params,
        "density": active / params if params else 0.0,
    }
    if mask_b.ndim == 2 and mask_b.shape[1] % 8 == 0:
        grouped = mask_b.reshape(mask_b.shape[0], mask_b.shape[1] // 8, 8)
        counts = grouped.sum(dim=-1)
        meta["nm8_min_active"] = int(counts.min().item())
        meta["nm8_max_active"] = int(counts.max().item())
        meta["nm8_valid_4"] = bool(torch.all(counts == 4).item())
    return meta


def _public_mask_learning_config(config: dict[str, Any] | None) -> dict[str, Any] | None:
    if config is None:
        return None
    payload = copy.deepcopy(config)
    payload["d_transform"] = {"enabled": False}
    return payload


def _apply_ffn_gauge_pd(
    *,
    layer: Any,
    layer_index: int,
    layer_prefix: str,
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    standalone_config: Any,
    wrapper_cls: Any,
    resolve_module: Any,
    forward_layer_sample: Any,
    extract_layer_hidden_state: Any,
    sync_device: Any,
    cleanup_memory: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    import torch

    from pipeline.steps.ffn_perm_bench import (
        _apply_ffn_hidden_scale,
        _apply_ffn_permutation,
        _build_d_transform_scale,
        _build_permutation,
        _build_permutation_context,
        _compare_layers,
    )

    permutation_cfg = dict(config["permutation"])
    permutation_cfg["name"] = str(permutation_cfg.get("name") or f"ffn_gauge_pd_l{layer_index}")
    compare_samples = int(config.get("compare_samples", 0))
    reference_layer = None
    if compare_samples > 0:
        reference_layer = copy.deepcopy(layer).to(device)
        reference_layer.eval()
        for param in reference_layer.parameters():
            param.requires_grad_(False)

    started = time.perf_counter()
    try:
        permutation_context = _build_permutation_context(
            layer=layer,
            layer_index=layer_index,
            samples=samples,
            decoder_parent=decoder_parent,
            device=device,
            permutations=[permutation_cfg],
            standalone_config=standalone_config,
            wrapper_cls=wrapper_cls,
            resolve_module=resolve_module,
            forward_layer_sample=forward_layer_sample,
            sync_device=sync_device,
            torch_module=torch,
        )
        perm = _build_permutation(
            layer,
            permutation_cfg,
            resolve_module=resolve_module,
            torch_module=torch,
            context=permutation_context,
        )
        _apply_ffn_permutation(
            layer,
            perm,
            resolve_module=resolve_module,
            torch_module=torch,
        )
        d_scale, d_stats = _build_d_transform_scale(
            permutation_cfg,
            perm=perm,
            context=permutation_context,
            torch_module=torch,
        )
        if d_scale is not None:
            _apply_ffn_hidden_scale(
                layer,
                d_scale,
                resolve_module=resolve_module,
                torch_module=torch,
            )
        sync_device(torch.device(device))
        invariance = None
        if reference_layer is not None:
            invariance = _compare_layers(
                reference_layer,
                layer,
                samples,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
                max_samples=compare_samples,
                batch_label=f"obr ffn gauge invariance L{layer_index}",
                forward_layer_sample=forward_layer_sample,
                extract_layer_hidden_state=extract_layer_hidden_state,
                sync_device=sync_device,
                torch_module=torch,
            )
        stats = dict(permutation_context.get("swap_stats_by_name", {}).get(permutation_cfg["name"], {}))
        return {
            "enabled": True,
            "layer_index": int(layer_index),
            "layer_prefix": layer_prefix,
            "permutation": {
                "name": permutation_cfg["name"],
                "kind": str(permutation_cfg.get("kind")),
                "trials": int(permutation_cfg.get("trials", 0)),
                "beam_size": int(permutation_cfg.get("beam_size", 0)),
                "score_mode": str(permutation_cfg.get("score_mode", "")),
                "perm_first16": [int(x) for x in perm.detach().cpu()[:16].tolist()],
            },
            "permutation_stats": stats,
            "d_transform": d_stats,
            "invariance": invariance,
            "seconds": time.perf_counter() - started,
        }
    finally:
        del reference_layer
        cleanup_memory()


def _resolve_data_config(config: dict[str, Any]) -> dict[str, Any]:
    data_cfg = config.get("data")
    if not isinstance(data_cfg, dict):
        raise ValueError("step: obr data must be a mapping.")
    return dict(data_cfg)


def _build_standalone_config(
    config: dict[str, Any],
    *,
    model_config_cls: Any,
    rotation_config_cls: Any,
    calibration_config_cls: Any,
    compression_config_cls: Any,
    backend_config_cls: Any,
    evaluation_config_cls: Any,
    runtime_config_cls: Any,
    standalone_config_cls: Any,
    model_id: str,
    seed: int,
    data_cfg: dict[str, Any],
) -> Any:
    model_cfg = _replace_section(
        model_config_cls(),
        {
            "family": "pipeline",
            "input_model": model_id,
            **dict(config.get("model") or {}),
        },
        section="model",
    )
    rotation_cfg = _replace_section(
        rotation_config_cls(),
        dict(config.get("rotation") or {}),
        section="rotation",
    )
    if bool(getattr(rotation_cfg, "enabled", False)):
        raise ValueError(
            "step: obr does not run standalone rotation training. "
            "Use the pipeline transform step before OBR if a rotation is needed."
        )

    calibration_overrides = dict(config.get("calibration") or {})
    calibration_overrides.setdefault("dataset", str(data_cfg.get("dataset") or "pipeline"))
    calibration_overrides.setdefault("nsamples", int(data_cfg.get("n_samples") or 0))
    calibration_overrides.setdefault(
        "seqlen",
        int(data_cfg.get("seq_len") or data_cfg.get("max_length") or 0),
    )
    calibration_overrides.setdefault("seed", int(seed))
    standalone_cfg = standalone_config_cls(
        model=model_cfg,
        rotation=rotation_cfg,
        calibration=_replace_section(
            calibration_config_cls(),
            calibration_overrides,
            section="calibration",
        ),
        compression=_replace_section(
            compression_config_cls(),
            dict(config.get("compression") or {}),
            section="compression",
        ),
        backend=_replace_section(
            backend_config_cls(),
            dict(config.get("backend") or {}),
            section="backend",
        ),
        evaluation=_replace_section(
            evaluation_config_cls(),
            {"ppl_eval": False, **dict(config.get("evaluation") or {})},
            section="evaluation",
        ),
        runtime=_replace_section(
            runtime_config_cls(),
            dict(config.get("runtime") or {}),
            section="runtime",
        ),
    )
    return standalone_cfg


def _apply_obr_weight_schedule(
    standalone_config: Any,
    *,
    config: dict[str, Any],
    selected_modules: list[tuple[str, Any]],
) -> tuple[Any, dict[str, Any] | None]:
    schedule_cfg = config.get("weight_schedule")
    if not schedule_cfg:
        return standalone_config, None
    if not isinstance(schedule_cfg, dict):
        raise ValueError("step: obr weight_schedule must be a mapping.")
    schedule_cfg = _relax_schedule_matches_for_obr_subset(schedule_cfg)

    compression = standalone_config.compression
    base_group_config = {
        "weights_scheme": {
            "type": "int",
            "n_bit": int(compression.w_bits),
            "symmetric": bool(compression.w_symmetric),
        },
        "weights_granularity": {
            "type": "block",
            "axis": 0,
            "block_size": int(compression.w_groupsize),
        },
    }
    schedule_config = {
        "weight_schedule": schedule_cfg,
        "weights": {
            "type": "int",
            "n_bit": int(compression.w_bits),
            "symmetric": bool(compression.w_symmetric),
            "granularity": base_group_config["weights_granularity"],
        },
    }
    module_groups, schedule_meta = build_weight_scheduled_module_groups(
        model=None,
        config=schedule_config,
        except_layers=[],
        base_config=base_group_config,
        named_modules=selected_modules,
    )
    if schedule_meta is None:
        return standalone_config, None

    module_weight_specs = dict(compression.module_weight_specs or {})
    for group in module_groups:
        weights = dict((group.get("schedule") or {}).get("weights") or {})
        spec = _obr_weight_spec_from_schedule_weights(
            weights,
            fallback_bits=int(compression.w_bits),
            fallback_symmetric=bool(compression.w_symmetric),
            fallback_group_size=int(compression.w_groupsize),
        )
        for module_name in (group.get("schedule") or {}).get("module_names") or []:
            module_weight_specs[str(module_name)] = dict(spec)

    default_weights = ((schedule_cfg.get("default") or {}).get("weights") or {})
    default_spec = _obr_weight_spec_from_schedule_weights(
        default_weights if isinstance(default_weights, dict) else {},
        fallback_bits=int(compression.w_bits),
        fallback_symmetric=bool(compression.w_symmetric),
        fallback_group_size=int(compression.w_groupsize),
    )
    updated_compression = replace(
        compression,
        w_bits=default_spec["n_bit"],
        w_symmetric=default_spec["symmetric"],
        w_groupsize=default_spec["group_size"],
        module_weight_specs=module_weight_specs,
    )
    return replace(standalone_config, compression=updated_compression), schedule_meta


def _obr_weight_spec_from_schedule_weights(
    weights: dict[str, Any],
    *,
    fallback_bits: int,
    fallback_symmetric: bool,
    fallback_group_size: int,
) -> dict[str, Any]:
    granularity = weights.get("granularity") if isinstance(weights.get("granularity"), dict) else {}
    return {
        "n_bit": int(weights.get("n_bit", fallback_bits)),
        "symmetric": bool(weights.get("symmetric", fallback_symmetric)),
        "group_size": int(
            granularity.get(
                "block_size",
                weights.get("group_size", fallback_group_size),
            )
        ),
    }


def _relax_schedule_matches_for_obr_subset(schedule_cfg: dict[str, Any]) -> dict[str, Any]:
    schedule = copy.deepcopy(schedule_cfg)
    for group in schedule.get("groups") or []:
        if not isinstance(group, dict):
            continue
        match = dict(group.get("match") or {})
        match["allow_empty"] = True
        match["allow_missing"] = True
        group["match"] = match
    return schedule


def _replace_section(base: Any, overrides: dict[str, Any], *, section: str) -> Any:
    if not is_dataclass(base):
        raise TypeError(f"{type(base).__name__} is not a dataclass instance.")
    known = {field.name for field in fields(base)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(f"Unknown step: obr {section} keys: {unknown}")
    return replace(base, **overrides)


def _resolve_execution_options(config: dict[str, Any], *, layer_runner_options_cls: Any) -> dict[str, Any]:
    raw = dict(config.get("execution") or {})
    known = {
        "groups",
        "only_modules",
        "compare_samples",
        "forward_batch_size",
        "collect_batch_size",
        "propagate_batch_size",
        "qep_reference_cache",
        "profile_stdout",
        "cache_device",
    }
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown step: obr execution keys: {unknown}")
    collect_batch_size = int(raw.get("collect_batch_size") or 1)
    propagate_batch_size = int(raw.get("propagate_batch_size") or collect_batch_size)
    if collect_batch_size < 1:
        raise ValueError(f"step: obr execution.collect_batch_size must be >= 1, got {collect_batch_size}")
    if propagate_batch_size < 1:
        raise ValueError(
            f"step: obr execution.propagate_batch_size must be >= 1, got {propagate_batch_size}"
        )
    groups = _resolve_group_indices(raw.get("groups"))
    modules = _resolve_module_names(raw.get("only_modules"))
    options = layer_runner_options_cls(
        selected_groups=groups,
        selected_modules=modules,
        compare_samples=int(raw.get("compare_samples") or 0),
        forward_batch_size=int(raw.get("forward_batch_size") or 1),
        profile_stdout=bool(raw.get("profile_stdout", False)),
    )
    return {
        "selected_groups": options.selected_groups,
        "selected_modules": options.selected_modules,
        "compare_samples": options.compare_samples,
        "forward_batch_size": options.forward_batch_size,
        "collect_batch_size": collect_batch_size,
        "propagate_batch_size": propagate_batch_size,
        "qep_reference_cache": _resolve_qep_reference_cache_config(
            raw.get("qep_reference_cache")
        ),
        "profile_stdout": options.profile_stdout,
        "cache_device": str(raw.get("cache_device") or "cpu"),
    }


def _resolve_qep_reference_cache_config(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {"enabled": False}
    if isinstance(raw, bool):
        raw = {"enabled": raw}
    if not isinstance(raw, dict):
        raise ValueError("step: obr execution.qep_reference_cache must be a mapping or bool.")
    known = {"enabled", "max_bytes"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown step: obr execution.qep_reference_cache keys: {unknown}")
    max_bytes = raw.get("max_bytes", 24_000_000_000)
    return {
        "enabled": bool(raw.get("enabled", True)),
        "max_bytes": None if max_bytes is None else int(max_bytes),
    }


def _resolve_group_indices(raw: Any) -> set[int]:
    if raw is None or raw == "":
        return {0, 1, 2, 3}
    if isinstance(raw, str):
        values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    else:
        values = [int(item) for item in raw]
    groups = set(values)
    unknown = sorted(group for group in groups if group < 0 or group > 3)
    if unknown:
        raise ValueError(f"Unknown OBR standalone group indices: {unknown}")
    return groups


def _resolve_module_names(raw: Any) -> set[str] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        modules = {item.strip() for item in raw.split(",") if item.strip()}
    else:
        modules = {str(item) for item in raw}
    known = {
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.q_proj",
        "self_attn.o_proj",
        "mlp.up_proj",
        "mlp.gate_proj",
        "mlp.down_proj",
    }
    unknown = sorted(modules - known)
    if unknown:
        raise ValueError(f"Unknown OBR standalone module names: {unknown}")
    return modules


def _resolve_layer_limit(total_layers: int, max_obr_layers: Any) -> int:
    if max_obr_layers is None:
        return int(total_layers)
    limit = int(max_obr_layers)
    if limit < 1:
        raise ValueError("step: obr compression.max_obr_layers must be positive when set.")
    return min(int(total_layers), limit)


def _selected_layer_groups(
    *,
    layer: Any,
    layer_prefix: str,
    include: set[str],
    exclude: set[str],
    selected_group_indices: set[int],
    selected_modules: set[str] | None,
    sequential_groups: list[list[str]],
    resolve_module: Any,
) -> list[tuple[int, list[str]]]:
    groups: list[tuple[int, list[str]]] = []
    for group_index, relative_names in enumerate(sequential_groups):
        if group_index not in selected_group_indices:
            continue
        names = []
        for relative_name in relative_names:
            if selected_modules is not None and relative_name not in selected_modules:
                continue
            full_name = f"{layer_prefix}.{relative_name}"
            if not is_included_module_name(full_name, include):
                continue
            if is_excluded_module_name(full_name, exclude):
                continue
            try:
                resolve_module(layer, relative_name)
            except AttributeError:
                continue
            names.append(relative_name)
        if names:
            groups.append((group_index, names))
    return groups


def _run_gsq_polish_group(
    *,
    layer: Any,
    reference_layer: Any,
    layer_prefix: str,
    layer_index: int,
    group_index: int,
    relative_names: list[str],
    wrappers: dict[str, Any],
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    resolve_module: Any,
    forward_layer_sample: Any,
    sync_device: Any,
    cleanup_memory: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch.nn.utils import parametrize

    train_count = max(1, int(config.get("train_samples", 8)))
    heldout_count = max(1, int(config.get("heldout_samples", 4)))
    train_samples = list(samples[:train_count])
    heldout_samples = list(samples[train_count : train_count + heldout_count])
    if not heldout_samples:
        heldout_samples = list(samples[: min(len(samples), heldout_count)])
    if not train_samples or not heldout_samples:
        raise ValueError("step: obr gsq_polish requires at least one calibration sample.")

    reference_layer.eval()
    layer.eval()
    ref_train = _gsq_reference_outputs(
        reference_layer,
        train_samples,
        decoder_parent=decoder_parent,
        layer_index=layer_index,
        device=device,
        forward_layer_sample=forward_layer_sample,
    )
    ref_heldout = _gsq_reference_outputs(
        reference_layer,
        heldout_samples,
        decoder_parent=decoder_parent,
        layer_index=layer_index,
        device=device,
        forward_layer_sample=forward_layer_sample,
    )

    parametrized: list[tuple[str, Any, Any]] = []
    baseline_weights: dict[str, torch.Tensor] = {}
    original_weights: dict[str, torch.Tensor] = {}
    module_stats: dict[str, dict[str, Any]] = {}
    shift_radius = int(config.get("shift_radius", 1))
    active_nonzero = bool(config.get("active_nonzero", True))
    init_logit_gap = float(config.get("init_logit_gap", 4.0))

    torch.manual_seed(int(config.get("seed", 1234)) + 1009 * int(layer_index) + int(group_index))
    started = time.perf_counter()
    try:
        for relative_name in relative_names:
            wrapper = wrappers[relative_name]
            full_name = f"{layer_prefix}.{relative_name}"
            spec = dict(getattr(wrapper, "weight_spec", {}) or {})
            if not bool(spec.get("symmetric", False)):
                raise ValueError(
                    "GSQ sparse code-shift polish requires symmetric scalar weights; "
                    f"{full_name} has spec {spec}."
                )
            module = resolve_module(layer, relative_name)
            weight = module.weight.detach()
            original_weights[full_name] = weight.detach().clone()
            mask = getattr(wrapper, "_obr_structural_mask", None)
            if not isinstance(mask, torch.Tensor):
                mask = weight != 0
            quant_scale = getattr(wrapper, "_obr_quant_scale", None)
            quant_code = getattr(wrapper, "_obr_quant_code", None)
            gsq_param = _make_sparse_gsq_parametrization(
                weight=weight,
                mask=mask.to(device=weight.device, dtype=torch.bool),
                quant_scale=quant_scale,
                quant_code=quant_code,
                bits=int(spec.get("n_bit", 4)),
                group_size=int(spec.get("group_size", 64)),
                shift_radius=shift_radius,
                active_nonzero=active_nonzero,
                init_logit_gap=init_logit_gap,
            )
            baseline_weights[full_name] = gsq_param.hard_weight().detach().clone()
            parametrize.register_parametrization(module, "weight", gsq_param, unsafe=True)
            module.parametrizations.weight.original.requires_grad_(False)
            parametrized.append((full_name, module, gsq_param))

        _set_gsq_sampling(parametrized, False)
        baseline_loss = _gsq_layer_mse(
            layer,
            heldout_samples,
            ref_heldout,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
            device=device,
            forward_layer_sample=forward_layer_sample,
            grad=False,
        )

        steps = max(0, int(config.get("steps", 24)))
        scale_steps = max(0, int(config.get("scale_steps", 8)))
        tau_start = float(config.get("tau_start", 1.0))
        tau_end = float(config.get("tau_end", 0.3))
        max_grad_norm = float(config.get("max_grad_norm", 1.0))
        train_trace = []
        if steps > 0:
            params = []
            for _name, _module, gsq_param in parametrized:
                params.extend([gsq_param.shift_logits, gsq_param.log_scales])
            optimizer = torch.optim.Adam(
                [
                    {"params": [p.shift_logits for _n, _m, p in parametrized], "lr": float(config.get("lr_logits", 0.03))},
                    {"params": [p.log_scales for _n, _m, p in parametrized], "lr": float(config.get("lr_scale", 0.005))},
                ]
            )
            _set_gsq_sampling(parametrized, True)
            for step in range(steps):
                tau = _linear_anneal(tau_start, tau_end, step, max(steps - 1, 1))
                _set_gsq_tau(parametrized, tau)
                optimizer.zero_grad(set_to_none=True)
                loss = _gsq_layer_mse(
                    layer,
                    train_samples,
                    ref_train,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                    forward_layer_sample=forward_layer_sample,
                    grad=True,
                )
                loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                optimizer.step()
                if step in {0, steps - 1}:
                    train_trace.append({"step": int(step), "loss": float(loss.detach().item()), "tau": float(tau)})

        if scale_steps > 0:
            for _name, _module, gsq_param in parametrized:
                gsq_param.shift_logits.requires_grad_(False)
            optimizer = torch.optim.Adam(
                [p.log_scales for _n, _m, p in parametrized],
                lr=float(config.get("lr_scale", 0.005)),
            )
            _set_gsq_sampling(parametrized, False)
            _set_gsq_tau(parametrized, tau_end)
            for step in range(scale_steps):
                optimizer.zero_grad(set_to_none=True)
                loss = _gsq_layer_mse(
                    layer,
                    train_samples,
                    ref_train,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                    forward_layer_sample=forward_layer_sample,
                    grad=True,
                )
                loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p.log_scales for _n, _m, p in parametrized],
                        max_grad_norm,
                    )
                optimizer.step()
            train_trace.append({"step": int(steps + scale_steps - 1), "loss": float(loss.detach().item()), "tau": float(tau_end)})

        _set_gsq_sampling(parametrized, False)
        final_loss = _gsq_layer_mse(
            layer,
            heldout_samples,
            ref_heldout,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
            device=device,
            forward_layer_sample=forward_layer_sample,
            grad=False,
        )
        accept_tolerance = float(config.get("accept_tolerance", 0.0))
        accept = (
            not bool(config.get("accept_if_heldout_improves", True))
            or final_loss <= baseline_loss * (1.0 + accept_tolerance)
        )

        hard_weights = {
            full_name: gsq_param.hard_weight().detach().clone()
            for full_name, _module, gsq_param in parametrized
        }
        for full_name, module, gsq_param in parametrized:
            target = hard_weights[full_name] if accept else baseline_weights[full_name]
            stats = gsq_param.stats(hard_weights[full_name])
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)
            with torch.no_grad():
                module.weight.copy_(target.to(device=module.weight.device, dtype=module.weight.dtype))
            stats.update(_numeric_nm_stats(module.weight.detach(), prune_n=4, prune_m=8))
            stats["accepted"] = bool(accept)
            module_stats[full_name] = stats
        sync_device(torch.device(device))
        return {
            "enabled": True,
            "layer_index": int(layer_index),
            "group_index": int(group_index),
            "modules": module_stats,
            "train_samples": int(len(train_samples)),
            "heldout_samples": int(len(heldout_samples)),
            "heldout_loss_baseline": float(baseline_loss),
            "heldout_loss_final": float(final_loss),
            "accepted": bool(accept),
            "train_trace": train_trace,
            "seconds": time.perf_counter() - started,
        }
    except Exception:
        for full_name, module, _gsq_param in parametrized:
            if hasattr(module, "parametrizations") and hasattr(module.parametrizations, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=False)
            with torch.no_grad():
                module.weight.copy_(original_weights[full_name].to(device=module.weight.device, dtype=module.weight.dtype))
        raise
    finally:
        cleanup_memory()


def _make_sparse_gsq_parametrization(
    *,
    weight: Any,
    mask: Any,
    quant_scale: Any,
    quant_code: Any,
    bits: int,
    group_size: int,
    shift_radius: int,
    active_nonzero: bool,
    init_logit_gap: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(f"GSQ group_size={group_size} does not divide weight columns={cols}.")
    maxq = (2 ** (bits - 1)) - 1
    qmin = -(maxq + 1)
    qmax = maxq
    groups = cols // group_size
    dtype = torch.float32
    device = weight.device
    weight_f = weight.detach().to(device=device, dtype=dtype)
    mask_b = mask.detach().to(device=device, dtype=torch.bool)
    active_flat = torch.nonzero(mask_b.reshape(-1), as_tuple=False).reshape(-1)
    if active_flat.numel() == 0:
        raise ValueError("GSQ received an empty structural mask.")

    if isinstance(quant_scale, torch.Tensor) and tuple(quant_scale.shape) == tuple(weight.shape):
        full_scale = quant_scale.detach().to(device=device, dtype=dtype).abs().clamp_min(1e-8)
        group_scales = full_scale.reshape(rows, groups, group_size)[:, :, :1].clone()
    else:
        grouped_abs = (weight_f.abs() * mask_b.to(dtype)).reshape(rows, groups, group_size)
        group_scales = (grouped_abs.amax(dim=-1, keepdim=True) / max(float(maxq), 1.0)).clamp_min(1e-8)
    full_scale = group_scales.repeat_interleave(group_size, dim=2).reshape(rows, cols)

    if isinstance(quant_code, torch.Tensor) and tuple(quant_code.shape) == tuple(weight.shape):
        q0 = quant_code.detach().to(device=device, dtype=dtype).round()
    else:
        q0 = torch.round(weight_f / full_scale)
    q0 = q0.clamp(qmin, qmax)
    q0_active = q0.reshape(-1)[active_flat].clone()
    sign_active = torch.where(weight_f.reshape(-1)[active_flat] < 0, -1.0, 1.0)
    if active_nonzero:
        q0_active = torch.where(q0_active == 0, sign_active, q0_active)

    class SparseGSQParametrization(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rows = int(rows)
            self.cols = int(cols)
            self.groups = int(groups)
            self.group_size = int(group_size)
            self.qmin = float(qmin)
            self.qmax = float(qmax)
            self.active_nonzero = bool(active_nonzero)
            shifts = torch.arange(-shift_radius, shift_radius + 1, device=device, dtype=dtype)
            self.register_buffer("shift_values", shifts)
            self.register_buffer("active_flat", active_flat)
            self.register_buffer("q0_active", q0_active)
            self.register_buffer("sign_active", sign_active)
            self.register_buffer("mask", mask_b)
            self.register_buffer("initial_group_scales", group_scales)
            self.log_scales = torch.nn.Parameter(group_scales.log().clone())
            logits = torch.zeros((active_flat.numel(), shifts.numel()), device=device, dtype=dtype)
            zero_idx = int(shift_radius)
            logits[:, zero_idx] = float(init_logit_gap)
            self.shift_logits = torch.nn.Parameter(logits)
            self.tau = 1.0
            self.sample_gumbel = False

        def _active_codes(self):
            if self.sample_gumbel:
                probs = F.gumbel_softmax(self.shift_logits, tau=float(self.tau), hard=True, dim=-1)
                shift = (probs * self.shift_values).sum(dim=-1)
            else:
                shift = self.shift_values[self.shift_logits.argmax(dim=-1)]
            codes = (self.q0_active + shift).clamp(self.qmin, self.qmax)
            if self.active_nonzero:
                codes = torch.where(codes == 0, self.sign_active, codes)
                codes = codes.clamp(self.qmin, self.qmax)
            return codes

        def _code_matrix(self):
            codes = torch.zeros((self.rows * self.cols,), device=self.active_flat.device, dtype=self.log_scales.dtype)
            codes.scatter_(0, self.active_flat, self._active_codes().to(codes.dtype))
            return codes.reshape(self.rows, self.cols)

        def forward(self, original):
            scales = self.log_scales.exp().repeat_interleave(self.group_size, dim=2).reshape(self.rows, self.cols)
            out = scales * self._code_matrix()
            return out.to(dtype=original.dtype)

        @torch.no_grad()
        def hard_weight(self):
            self.sample_gumbel = False
            scales = self.log_scales.exp().repeat_interleave(self.group_size, dim=2).reshape(self.rows, self.cols)
            return scales * self._code_matrix()

        @torch.no_grad()
        def stats(self, hard_weight):
            hard_codes = self._active_codes()
            code_changed = (hard_codes != self.q0_active).float().mean().item()
            scale_rel = (
                (self.log_scales.exp() - self.initial_group_scales).abs()
                / self.initial_group_scales.clamp_min(1e-8)
            ).mean().item()
            active_values = hard_weight.reshape(-1)[self.active_flat]
            return {
                "active_entries": int(self.active_flat.numel()),
                "active_zero_count": int((active_values == 0).sum().item()),
                "code_changed_frac": float(code_changed),
                "scale_rel_change": float(scale_rel),
            }

    return SparseGSQParametrization()


def _set_gsq_tau(parametrized: list[tuple[str, Any, Any]], tau: float) -> None:
    for _name, _module, gsq_param in parametrized:
        gsq_param.tau = float(tau)


def _set_gsq_sampling(parametrized: list[tuple[str, Any, Any]], enabled: bool) -> None:
    for _name, _module, gsq_param in parametrized:
        gsq_param.sample_gumbel = bool(enabled)


def _linear_anneal(start: float, end: float, step: int, denom: int) -> float:
    ratio = float(step) / float(max(denom, 1))
    return float(start) + (float(end) - float(start)) * ratio


def _gsq_reference_outputs(
    layer: Any,
    samples: list[Any],
    *,
    decoder_parent: Any,
    layer_index: int,
    device: str,
    forward_layer_sample: Any,
) -> list[Any]:
    import torch

    outputs = []
    with torch.no_grad():
        for sample in samples:
            output = forward_layer_sample(
                layer,
                sample,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
            )
            outputs.append(_layer_output_tensor(output).detach().cpu())
    return outputs


def _gsq_layer_mse(
    layer: Any,
    samples: list[Any],
    refs: list[Any],
    *,
    decoder_parent: Any,
    layer_index: int,
    device: str,
    forward_layer_sample: Any,
    grad: bool,
) -> Any:
    import torch
    import torch.nn.functional as F

    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        total = None
        for sample, ref in zip(samples, refs):
            output = forward_layer_sample(
                layer,
                sample,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
            )
            out = _layer_output_tensor(output).float()
            target = ref.to(device=out.device, dtype=torch.float32)
            loss = F.mse_loss(out, target)
            total = loss if total is None else total + loss
        if total is None:
            total = torch.zeros((), device=device)
        total = total / float(max(len(samples), 1))
    return total if grad else float(total.detach().item())


def _layer_output_tensor(output: Any) -> Any:
    if isinstance(output, tuple):
        if not output:
            raise ValueError("Layer output tuple is empty.")
        output = output[0]
    return output


def _numeric_nm_stats(weight: Any, *, prune_n: int, prune_m: int) -> dict[str, Any]:
    rows, cols = weight.shape
    zeros = int((weight == 0).sum().item())
    params = int(weight.numel())
    stats: dict[str, Any] = {
        "numeric_zeros": zeros,
        "numeric_params": params,
        "numeric_sparsity": zeros / params if params else 0.0,
    }
    if cols % prune_m == 0:
        zero_counts = (weight.detach() == 0).reshape(rows, cols // prune_m, prune_m).sum(dim=-1)
        stats["nm_valid"] = bool((zero_counts == prune_n).all().item())
        stats["nm_min_zeros"] = int(zero_counts.min().item())
        stats["nm_max_zeros"] = int(zero_counts.max().item())
    return stats


def _chunked(items: list[Any], batch_size: int) -> list[list[Any]]:
    batch_size = max(1, int(batch_size))
    return [items[start : start + batch_size] for start in range(0, len(items), batch_size)]


def _chunked_compatible_obr_samples(samples: list[Any], batch_size: int) -> list[list[Any]]:
    return [[samples[index] for index in batch] for batch in _chunked_compatible_obr_sample_indices(samples, batch_size)]


def _chunked_compatible_obr_sample_indices(samples: list[Any], batch_size: int) -> list[list[int]]:
    batch_size = max(1, int(batch_size))
    batches: list[list[int]] = []
    current: list[int] = []
    current_signature: Any = None
    for index, sample in enumerate(samples):
        signature = _obr_sample_batch_signature(sample)
        if current and (len(current) >= batch_size or signature != current_signature):
            batches.append(current)
            current = []
            current_signature = None
        if not current:
            current_signature = signature
        current.append(index)
    if current:
        batches.append(current)
    return batches


def _obr_sample_batch_signature(sample: Any) -> Any:
    return (
        _obr_value_batch_signature(sample.hidden_state),
        _obr_value_batch_signature(sample.args_tail),
        _obr_value_batch_signature(sample.kwargs),
        _obr_value_batch_signature(sample.position_embeddings_by_type),
        _obr_value_batch_signature(sample.attention_mask_by_type),
        _obr_value_batch_signature(sample.per_layer_inputs),
    )


def _obr_value_batch_signature(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(int(dim) for dim in value.shape), str(value.dtype))
    if value is None:
        return ("none",)
    if isinstance(value, tuple):
        return ("tuple", tuple(_obr_value_batch_signature(item) for item in value))
    if isinstance(value, list):
        return ("list", tuple(_obr_value_batch_signature(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                (key, _obr_value_batch_signature(value[key]))
                for key in sorted(value)
            ),
        )
    return ("value", type(value).__name__, value)


def _collate_obr_layer_samples(samples: list[Any]) -> Any:
    if not samples:
        raise ValueError("Cannot collate an empty OBR sample batch.")
    if len(samples) == 1:
        return samples[0]

    first = samples[0]
    sample_cls = first.__class__
    args_len = len(first.args_tail)
    if any(len(sample.args_tail) != args_len for sample in samples):
        raise ValueError("Cannot batch OBR samples with different positional arg counts.")
    kwargs_keys = set(first.kwargs)
    pos_keys = set(first.position_embeddings_by_type)
    mask_keys = set(first.attention_mask_by_type)
    for sample in samples[1:]:
        if set(sample.kwargs) != kwargs_keys:
            raise ValueError("Cannot batch OBR samples with different kwarg keys.")
        if set(sample.position_embeddings_by_type) != pos_keys:
            raise ValueError("Cannot batch OBR samples with different position embedding keys.")
        if set(sample.attention_mask_by_type) != mask_keys:
            raise ValueError("Cannot batch OBR samples with different attention mask keys.")

    return sample_cls(
        hidden_state=_collate_obr_values(
            [sample.hidden_state for sample in samples],
            stack_nonleading_tensors=True,
        ),
        args_tail=tuple(
            _collate_obr_values(
                [sample.args_tail[index] for sample in samples],
                stack_nonleading_tensors=True,
            )
            for index in range(args_len)
        ),
        kwargs={
            key: _collate_obr_values(
                [sample.kwargs[key] for sample in samples],
                stack_nonleading_tensors=True,
            )
            for key in first.kwargs
        },
        position_embeddings_by_type={
            key: _collate_obr_values([sample.position_embeddings_by_type[key] for sample in samples])
            for key in first.position_embeddings_by_type
        },
        attention_mask_by_type={
            key: _collate_obr_values([sample.attention_mask_by_type[key] for sample in samples])
            for key in first.attention_mask_by_type
        },
        per_layer_inputs=_collate_obr_values(
            [sample.per_layer_inputs for sample in samples],
            stack_nonleading_tensors=True,
        ),
    )


def _collate_obr_values(values: list[Any], *, stack_nonleading_tensors: bool = False) -> Any:
    import torch

    first = values[0]
    if first is None:
        if any(value is not None for value in values):
            raise ValueError("Cannot batch mixed None/non-None OBR values.")
        return None
    if isinstance(first, torch.Tensor):
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise ValueError("Cannot batch mixed tensor/non-tensor OBR values.")
        if first.ndim == 0:
            if not all(torch.equal(value, first) for value in values[1:]):
                raise ValueError("Cannot batch different scalar OBR tensors.")
            return first
        if all(value.shape == first.shape and int(value.shape[0]) == 1 for value in values):
            return torch.cat(values, dim=0)
        if all(value.shape == first.shape and torch.equal(value, first) for value in values[1:]):
            return first
        if (
            stack_nonleading_tensors
            and all(value.shape == first.shape for value in values)
            and first.ndim >= 2
        ):
            return torch.stack(values, dim=0)
        raise ValueError("Cannot batch non-leading-batch OBR tensors unless they are identical.")
    if isinstance(first, tuple):
        if not all(isinstance(value, tuple) and len(value) == len(first) for value in values):
            raise ValueError("Cannot batch OBR tuples with different lengths.")
        return tuple(
            _collate_obr_values(
                [value[index] for value in values],
                stack_nonleading_tensors=stack_nonleading_tensors,
            )
            for index in range(len(first))
        )
    if isinstance(first, list):
        if not all(isinstance(value, list) and len(value) == len(first) for value in values):
            raise ValueError("Cannot batch OBR lists with different lengths.")
        return [
            _collate_obr_values(
                [value[index] for value in values],
                stack_nonleading_tensors=stack_nonleading_tensors,
            )
            for index in range(len(first))
        ]
    if isinstance(first, dict):
        keys = set(first)
        if not all(isinstance(value, dict) and set(value) == keys for value in values):
            raise ValueError("Cannot batch OBR dicts with different keys.")
        return {
            key: _collate_obr_values(
                [value[key] for value in values],
                stack_nonleading_tensors=stack_nonleading_tensors,
            )
            for key in first
        }
    if not all(value == first for value in values[1:]):
        raise ValueError(f"Cannot batch differing non-tensor OBR values of type {type(first)!r}.")
    return first


def _propagate_obr_layer_samples(
    *,
    layer: Any,
    decoder_parent: Any,
    layer_index: int,
    samples: list[Any],
    device: str,
    cache_device: str,
    progress_label: str,
    batch_size: int,
    forward_layer_sample_with_kwargs: Any,
    extract_layer_hidden_state: Any,
    fallback_propagate_layer_samples: Any,
) -> list[Any]:
    import torch

    batch_size = max(1, int(batch_size))
    if batch_size == 1:
        return fallback_propagate_layer_samples(
            layer=layer,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
            samples=samples,
            device=device,
            cache_device=cache_device,
            progress_label=progress_label,
        )

    next_samples: list[Any] = []
    batches = _chunked_compatible_obr_samples(samples, batch_size)
    with torch.no_grad():
        for chunk in log.progress(batches, progress_label, total=len(batches)):
            batched_sample = _collate_obr_layer_samples(chunk)
            output, updated_kwargs = forward_layer_sample_with_kwargs(
                layer,
                batched_sample,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
            )
            hidden_state = extract_layer_hidden_state(output).detach()
            if hidden_state.shape[0] != len(chunk):
                raise RuntimeError(
                    "Batched OBR propagation returned unexpected batch size: "
                    f"got {hidden_state.shape[0]}, expected {len(chunk)}."
                )
            for index, sample in enumerate(chunk):
                next_samples.append(
                    sample.__class__(
                        hidden_state=_cache_obr_value_for_sample(
                            hidden_state,
                            index=index,
                            batch_size=len(chunk),
                            cache_device=cache_device,
                        ),
                        args_tail=sample.args_tail,
                        kwargs=_cache_obr_updated_kwargs_for_sample(
                            original=sample.kwargs,
                            updated=updated_kwargs,
                            index=index,
                            batch_size=len(chunk),
                            cache_device=cache_device,
                        ),
                        position_embeddings_by_type=sample.position_embeddings_by_type,
                        attention_mask_by_type=sample.attention_mask_by_type,
                        per_layer_inputs=sample.per_layer_inputs,
                    )
                )
    return next_samples


def _cache_obr_updated_kwargs_for_sample(
    *,
    original: dict[str, Any],
    updated: dict[str, Any],
    index: int,
    batch_size: int,
    cache_device: str,
) -> dict[str, Any]:
    cached: dict[str, Any] = {}
    derived_keys = {"attention_mask", "position_embeddings", "per_layer_input"}
    for key, value in updated.items():
        if key in derived_keys:
            continue
        if key in original or key == "shared_kv_states":
            cached[key] = _cache_obr_value_for_sample(
                value,
                index=index,
                batch_size=batch_size,
                cache_device=cache_device,
            )
    for key, value in original.items():
        if key not in cached:
            cached[key] = value
    return cached


def _cache_obr_value_for_sample(value: Any, *, index: int, batch_size: int, cache_device: str) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        if value.ndim > 0 and int(value.shape[0]) == int(batch_size):
            value = value[index : index + 1]
        target_device = value.device if cache_device == "module" else torch.device(cache_device)
        return value.detach().to(device=target_device).clone()
    if isinstance(value, tuple):
        return tuple(
            _cache_obr_value_for_sample(
                item,
                index=index,
                batch_size=batch_size,
                cache_device=cache_device,
            )
            for item in value
        )
    if isinstance(value, list):
        return [
            _cache_obr_value_for_sample(
                item,
                index=index,
                batch_size=batch_size,
                cache_device=cache_device,
            )
            for item in value
        ]
    if isinstance(value, dict):
        return {
            key: _cache_obr_value_for_sample(
                item,
                index=index,
                batch_size=batch_size,
                cache_device=cache_device,
            )
            for key, item in value.items()
        }
    return value


def _obr_value_nbytes(value: Any) -> int:
    import torch

    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, tuple):
        return sum(_obr_value_nbytes(item) for item in value)
    if isinstance(value, list):
        return sum(_obr_value_nbytes(item) for item in value)
    if isinstance(value, dict):
        return sum(_obr_value_nbytes(item) for item in value.values())
    return 0


def _collect_obr_qep_reference_cache(
    *,
    reference_layer: Any,
    layer_prefix: str,
    layer_index: int,
    selected_groups: list[tuple[int, list[str]]],
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    cache_device: str,
    collect_batch_size: int,
    max_bytes: int | None,
    resolve_module: Any,
    forward_layer_sample: Any,
    sync_device: Any,
) -> tuple[dict[str, list[Any]] | None, dict[str, Any]]:
    import torch

    relative_names = sorted(
        {
            relative_name
            for _group_index, group_relative_names in selected_groups
            for relative_name in group_relative_names
        }
    )
    if not relative_names:
        return None, {
            "enabled": False,
            "reason": "no_selected_modules",
            "collect_s": 0.0,
            "bytes": 0,
        }

    cache: dict[str, list[Any]] = {name: [None] * len(samples) for name in relative_names}
    captured: dict[str, Any] = {}
    handles = []
    total_bytes = 0
    batches = _chunked_compatible_obr_sample_indices(samples, collect_batch_size)
    collect_start = time.perf_counter()

    def _capture_target(_module: Any, inputs: tuple[Any, ...], _output: Any, *, name: str) -> None:
        if inputs:
            captured[name] = inputs[0].detach()

    try:
        for relative_name in relative_names:
            reference_module = resolve_module(reference_layer, relative_name)
            handles.append(
                reference_module.register_forward_hook(
                    lambda module, inputs, output, name=relative_name: _capture_target(
                        module,
                        inputs,
                        output,
                        name=name,
                    )
                )
            )
        with torch.no_grad():
            for sample_indices in log.progress(
                batches,
                f"obr qep reference cache L{layer_index}",
                total=len(batches),
            ):
                sample_batch = [samples[index] for index in sample_indices]
                sample = _collate_obr_layer_samples(sample_batch)
                captured.clear()
                forward_layer_sample(
                    reference_layer,
                    sample,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                )
                missing = [name for name in relative_names if name not in captured]
                if missing:
                    raise RuntimeError(
                        "OBR QEP reference cache did not capture target inputs for "
                        f"{missing} in {layer_prefix}."
                    )
                for relative_name in relative_names:
                    value = captured[relative_name]
                    for local_index, sample_index in enumerate(sample_indices):
                        cached = _cache_obr_value_for_sample(
                            value,
                            index=local_index,
                            batch_size=len(sample_indices),
                            cache_device=cache_device,
                        )
                        total_bytes += _obr_value_nbytes(cached)
                        if max_bytes is not None and total_bytes > int(max_bytes):
                            collect_s = time.perf_counter() - collect_start
                            return None, {
                                "enabled": False,
                                "reason": "max_bytes_exceeded",
                                "collect_s": collect_s,
                                "bytes": total_bytes,
                                "max_bytes": int(max_bytes),
                                "modules": [f"{layer_prefix}.{name}" for name in relative_names],
                                "collect_batches": len(batches),
                            }
                        cache[relative_name][sample_index] = cached
        sync_device(torch.device(device))
    finally:
        for handle in handles:
            handle.remove()

    collect_s = time.perf_counter() - collect_start
    return cache, {
        "enabled": True,
        "collect_s": collect_s,
        "bytes": total_bytes,
        "max_bytes": None if max_bytes is None else int(max_bytes),
        "modules": [f"{layer_prefix}.{name}" for name in relative_names],
        "collect_batches": len(batches),
        "collect_effective_batch_size": float(len(samples)) / float(len(batches)) if batches else 0.0,
    }


def _collate_obr_cached_targets(
    cache: dict[str, list[Any]],
    relative_names: list[str],
    sample_indices: list[int],
) -> dict[str, Any]:
    targets: dict[str, Any] = {}
    for relative_name in relative_names:
        if relative_name not in cache:
            raise RuntimeError(f"OBR QEP reference cache is missing module {relative_name!r}.")
        values = [cache[relative_name][index] for index in sample_indices]
        if any(value is None for value in values):
            raise RuntimeError(
                f"OBR QEP reference cache has incomplete samples for module {relative_name!r}."
            )
        targets[relative_name] = _collate_obr_values(values, stack_nonleading_tensors=True)
    return targets


def _run_standalone_group(
    *,
    layer: Any,
    reference_layer: Any | None,
    qep_reference_cache: dict[str, list[Any]] | None,
    layer_prefix: str,
    layer_index: int,
    relative_names: list[str],
    group_index: int,
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    standalone_config: Any,
    backend_runner: Any,
    wrapper_cls: Any,
    resolve_module: Any,
    configure_weight_quantizer: Any,
    module_weight_spec: Any,
    obr_kwargs: Any,
    forward_layer_sample: Any,
    sync_device: Any,
    cleanup_memory: Any,
    profile_stdout: bool,
    collect_batch_size: int,
    gsq_config: dict[str, Any] | None,
    external_masks: dict[str, Any] | None,
) -> dict[str, Any]:
    import torch

    wrappers: dict[str, Any] = {}
    target_inputs: dict[str, Any] = {}
    handles = []
    reference_handles = []
    use_qep = reference_layer is not None or qep_reference_cache is not None
    use_cached_qep_reference = qep_reference_cache is not None
    active_sample_count = {"value": 1}

    def _capture_target(_module: Any, inputs: tuple[Any, ...], _output: Any, *, name: str) -> None:
        if inputs:
            target_inputs[name] = inputs[0].detach()

    def _add_batch(_module: Any, inputs: tuple[Any, ...], output: Any, *, name: str) -> None:
        if not inputs:
            return
        wrappers[name].add_batch(
            inputs[0].detach(),
            output.detach() if hasattr(output, "detach") else output,
            target_inp=target_inputs.get(name) if use_qep else None,
            sample_count=int(active_sample_count["value"]),
        )

    for relative_name in relative_names:
        module = resolve_module(layer, relative_name)
        wrapper = wrapper_cls(module)
        full_name = f"{layer_prefix}.{relative_name}"
        wrapper.quantizer = configure_weight_quantizer(standalone_config, full_name)
        wrapper.name = full_name
        wrapper.weight_spec = module_weight_spec(standalone_config, full_name)
        wrappers[relative_name] = wrapper
        handles.append(
            module.register_forward_hook(
                lambda module, inputs, output, name=relative_name: _add_batch(
                    module,
                    inputs,
                    output,
                    name=name,
                )
            )
        )
        if reference_layer is not None and not use_cached_qep_reference:
            reference_module = resolve_module(reference_layer, relative_name)
            reference_handles.append(
                reference_module.register_forward_hook(
                    lambda module, inputs, output, name=relative_name: _capture_target(
                        module,
                        inputs,
                        output,
                        name=name,
                    )
                )
            )

    collect_batch_size = max(1, int(collect_batch_size))
    sample_batch_indices = _chunked_compatible_obr_sample_indices(samples, collect_batch_size)
    collect_batches = len(sample_batch_indices)
    collect_start = time.perf_counter()
    try:
        with torch.no_grad():
            for sample_indices in log.progress(
                sample_batch_indices,
                f"obr collect L{layer_index} G{group_index}",
                total=len(sample_batch_indices),
            ):
                sample_batch = [samples[index] for index in sample_indices]
                active_sample_count["value"] = len(sample_batch)
                sample = _collate_obr_layer_samples(sample_batch)
                target_inputs.clear()
                if use_cached_qep_reference:
                    target_inputs.update(
                        _collate_obr_cached_targets(
                            qep_reference_cache,
                            relative_names,
                            sample_indices,
                        )
                    )
                elif reference_layer is not None:
                    forward_layer_sample(
                        reference_layer,
                        sample,
                        decoder_parent=decoder_parent,
                        layer_index=layer_index,
                        device=device,
                    )
                forward_layer_sample(
                    layer,
                    sample,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                )
                if use_qep:
                    missing_targets = [name for name in relative_names if name not in target_inputs]
                    if missing_targets:
                        raise RuntimeError(
                            "OBR QEP collect is missing target inputs for "
                            f"{missing_targets} in {layer_prefix}."
                        )
        sync_device(torch.device(device))
    finally:
        for handle in handles:
            handle.remove()
        for handle in reference_handles:
            handle.remove()
    collect_s = time.perf_counter() - collect_start

    module_results = []
    solve_start = time.perf_counter()
    kwargs = obr_kwargs(standalone_config)
    for relative_name, wrapper in wrappers.items():
        module_start = time.perf_counter()
        module_kwargs = dict(kwargs)
        external_mask = None
        if external_masks is not None:
            external_mask = external_masks.get(relative_name)
            if external_mask is not None:
                module_kwargs["external_mask"] = external_mask
        backend_runner(wrapper, standalone_config.backend, **module_kwargs)
        sync_device(torch.device(device))
        method_s = time.perf_counter() - module_start
        module_result = {
            "module": f"{layer_prefix}.{relative_name}",
            "method_s": method_s,
            "backend": standalone_config.backend.name,
            "weights": dict(getattr(wrapper, "weight_spec", {}) or {}),
            "backend_stats": dict(
                getattr(wrapper, "experimental_sparse_quantopt_stats", {}) or {}
            ),
            "nsamples": int(wrapper.nsamples),
        }
        if external_mask is not None:
            module_result["external_mask"] = _external_mask_meta(external_mask)
        module_results.append(module_result)
    gsq_meta = None
    if gsq_config is not None:
        if reference_layer is None:
            raise ValueError("step: obr gsq_polish requires qep/reference_layer to be enabled.")
        gsq_meta = _run_gsq_polish_group(
            layer=layer,
            reference_layer=reference_layer,
            layer_prefix=layer_prefix,
            layer_index=layer_index,
            group_index=group_index,
            relative_names=relative_names,
            wrappers=wrappers,
            samples=samples,
            decoder_parent=decoder_parent,
            device=device,
            resolve_module=resolve_module,
            forward_layer_sample=forward_layer_sample,
            sync_device=sync_device,
            cleanup_memory=cleanup_memory,
            config=gsq_config,
        )
        for module_result in module_results:
            module_name = str(module_result["module"])
            module_result["gsq_polish"] = dict(gsq_meta.get("modules", {}).get(module_name, {}))
    for wrapper in wrappers.values():
        wrapper.free()
    solve_s = time.perf_counter() - solve_start
    cleanup_memory()

    if profile_stdout:
        print(
            "OBR_STANDALONE_ONE_BLOCK "
            f"label={standalone_config.backend.name} "
            f"group={group_index} modules={','.join(relative_names)} "
            f"collect_s={collect_s:.6f} solve_s={solve_s:.6f} "
            f"collect_batch_size={collect_batch_size} "
            f"collect_batches={collect_batches}",
            flush=True,
        )

    return {
        "collect_s": collect_s,
        "solve_s": solve_s,
        "meta": {
            "group_index": group_index,
            "modules": [f"{layer_prefix}.{name}" for name in relative_names],
            "collect_s": collect_s,
            "solve_s": solve_s,
            "collect_batch_size": collect_batch_size,
            "collect_batches": collect_batches,
            "qep_reference_cache_hit": bool(use_cached_qep_reference),
            "collect_effective_batch_size": (
                float(len(samples)) / float(collect_batches) if collect_batches else 0.0
            ),
            "collect_samples_per_s": float(len(samples) / collect_s) if collect_s > 0 else None,
            "module_results": module_results,
            "gsq_polish": gsq_meta,
        },
    }


def _dataclass_payload(value: Any) -> dict[str, Any]:
    if not is_dataclass(value):
        return dict(value)
    return {field.name: getattr(value, field.name) for field in fields(value)}
