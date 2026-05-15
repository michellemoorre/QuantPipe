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
        _forward_layer_sample,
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
            layer_samples = _propagate_layer_samples(
                layer=layer,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                samples=layer_samples,
                device=str(device),
                cache_device=str(execution["cache_device"]),
                progress_label=f"obr standalone propagate L{layer_index}",
            )
            continue

        reference_layer = copy.deepcopy(layer).to(device) if use_qep else None
        if reference_layer is not None:
            reference_layer.eval()
            for param in reference_layer.parameters():
                param.requires_grad_(False)

        layer_result = {
            "layer_index": layer_index,
            "groups": [],
        }
        try:
            for group_index, relative_names in selected_groups:
                group_result = _run_standalone_group(
                    layer=layer,
                    reference_layer=reference_layer,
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

        layer_results.append(layer_result)
        layer_samples = _propagate_layer_samples(
            layer=layer,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
            samples=layer_samples,
            device=str(device),
            cache_device=str(execution["cache_device"]),
            progress_label=f"obr standalone propagate L{layer_index}",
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
    if schedule_meta is not None:
        quantization_meta["weight_schedule"] = schedule_meta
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
    context.write_json(artifacts.step_dir / "meta.json", meta)

    sparsity = total_zeros / total_params if total_params else 0.0
    artifacts.metrics["modules"] = float(len(module_meta))
    artifacts.metrics["sparsity"] = sparsity
    artifacts.metrics["density"] = 1.0 - sparsity
    artifacts.metrics["weight_bits"] = float(standalone_config.compression.w_bits)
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
        "profile_stdout",
        "cache_device",
    }
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown step: obr execution keys: {unknown}")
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
        "profile_stdout": options.profile_stdout,
        "cache_device": str(raw.get("cache_device") or "cpu"),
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


def _run_standalone_group(
    *,
    layer: Any,
    reference_layer: Any | None,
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
) -> dict[str, Any]:
    import torch

    wrappers: dict[str, Any] = {}
    target_inputs: dict[str, Any] = {}
    handles = []
    reference_handles = []
    use_qep = reference_layer is not None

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
        if reference_layer is not None:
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

    collect_start = time.perf_counter()
    try:
        with torch.no_grad():
            for sample in log.progress(
                samples,
                f"obr collect L{layer_index} G{group_index}",
                total=len(samples),
            ):
                target_inputs.clear()
                if reference_layer is not None:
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
        backend_runner(wrapper, standalone_config.backend, **kwargs)
        sync_device(torch.device(device))
        method_s = time.perf_counter() - module_start
        module_results.append(
            {
                "module": f"{layer_prefix}.{relative_name}",
                "method_s": method_s,
                "backend": standalone_config.backend.name,
                "weights": dict(getattr(wrapper, "weight_spec", {}) or {}),
                "backend_stats": dict(
                    getattr(wrapper, "experimental_sparse_quantopt_stats", {}) or {}
                ),
                "nsamples": int(wrapper.nsamples),
            }
        )
        wrapper.free()
    solve_s = time.perf_counter() - solve_start
    cleanup_memory()

    if profile_stdout:
        print(
            "OBR_STANDALONE_ONE_BLOCK "
            f"label={standalone_config.backend.name} "
            f"group={group_index} modules={','.join(relative_names)} "
            f"collect_s={collect_s:.6f} solve_s={solve_s:.6f}",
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
            "module_results": module_results,
        },
    }


def _dataclass_payload(value: Any) -> dict[str, Any]:
    if not is_dataclass(value):
        return dict(value)
    return {field.name: getattr(value, field.name) for field in fields(value)}
