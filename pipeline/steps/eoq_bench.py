from __future__ import annotations

import csv
import json
import time
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.selectors import (
    resolve_excluded_module_names,
    resolve_included_module_names,
    validate_protected_module_selection,
)
from pipeline.steps.obr import (
    _apply_obr_weight_schedule,
    _build_standalone_config,
    _dataclass_payload,
    _install_obr_standalone_path,
    _resolve_data_config,
    _resolve_execution_options,
    _resolve_layer_limit,
    _selected_layer_groups,
    _validate_runtime_state,
)


def eoq_bench_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("EOQ bench step requires model, tokenizer, and device in runtime state.")

    _validate_eoq_bench_config(config)
    _validate_runtime_state(context)
    _install_obr_standalone_path()

    import torch

    from obr_standalone.backends.eoq_joint1_core import run_eoq_joint1_tensors
    from obr_standalone.backends.eoq_quality_core import run_eoq_quality_tensors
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
    if standalone_config.backend.name != "eoq_joint1":
        raise ValueError("step: eoq_bench currently supports backend.name=eoq_joint1 only.")
    if float(standalone_config.compression.qep_alpha) != 0.0:
        raise ValueError("step: eoq_bench is H-loss-only and requires compression.qep_alpha=0.0.")
    execution = _resolve_execution_options(config, layer_runner_options_cls=LayerRunnerOptions)
    input_dump = _resolve_input_dump_config(config.get("input_dump"))
    local_output_proxy = _resolve_local_output_proxy_config(config.get("local_output_proxy"))
    variants = _resolve_variants(config.get("variants"), backend_config_cls=BackendConfig)

    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    if not calibration_batches:
        raise ValueError("EOQ bench step could not build any calibration batches.")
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
        raise ValueError("EOQ bench step could not find any decoder layers.")
    layer_limit = _resolve_layer_limit(
        len(layers),
        getattr(standalone_config.compression, "max_obr_layers", None),
    )
    decoder_parent = _resolve_decoder_parent(model, layers_prefix)
    include = resolve_included_module_names(config)
    exclude = resolve_excluded_module_names(config)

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
                selected_modules_for_guard.append(
                    (f"{layer_prefix}.{relative_name}", resolve_module(layer, relative_name))
                )
    if "require_selected_module_count" in config:
        expected_count = int(config["require_selected_module_count"])
        selected_count = len(selected_modules_for_guard)
        if selected_count != expected_count:
            selected_preview = [name for name, _module in selected_modules_for_guard[:20]]
            raise ValueError(
                "step: eoq_bench selected module count mismatch: "
                f"expected {expected_count}, got {selected_count}. "
                f"First selected modules: {selected_preview}"
            )
    selection_guard = validate_protected_module_selection(
        model,
        selected_modules_for_guard,
        config,
        action="eoq_bench",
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

    bundles_dir = artifacts.step_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    bundle_manifest: list[dict[str, Any]] = []
    layer_results: list[dict[str, Any]] = []
    total_collect_s = 0.0
    total_solve_s = 0.0
    started = time.perf_counter()

    log.info(
        "method: eoq_bench/"
        f"{standalone_config.backend.name}  |  "
        f"W{standalone_config.compression.w_bits} "
        f"g{standalone_config.compression.w_groupsize}  |  "
        f"{standalone_config.compression.prune_n}:{standalone_config.compression.prune_m}"
    )

    for layer_index, layer in enumerate(
        log.progress(layers[:layer_limit], "eoq bench layers", total=layer_limit)
    ):
        layer_prefix = f"{layers_prefix}.{layer_index}"
        selected_groups = selected_groups_by_layer[layer_index]
        layer_result = {"layer_index": layer_index, "groups": []}
        if selected_groups:
            for group_index, relative_names in selected_groups:
                group_result = _collect_and_bench_group(
                    layer=layer,
                    layer_prefix=layer_prefix,
                    layer_index=layer_index,
                    relative_names=relative_names,
                    group_index=group_index,
                    samples=layer_samples,
                    decoder_parent=decoder_parent,
                    device=str(device),
                    standalone_config=standalone_config,
                    variants=variants,
                    bundles_dir=bundles_dir,
                    input_dump=input_dump,
                    local_output_proxy=local_output_proxy,
                    wrapper_cls=OBRWrapper,
                    resolve_module=resolve_module,
                    configure_weight_quantizer=configure_weight_quantizer,
                    module_weight_spec=module_weight_spec,
                    obr_kwargs=obr_kwargs,
                    run_eoq_joint1_tensors=run_eoq_joint1_tensors,
                    run_eoq_quality_tensors=run_eoq_quality_tensors,
                    forward_layer_sample=_forward_layer_sample,
                    sync_device=sync_device,
                    cleanup_memory=cleanup_memory,
                    profile_stdout=bool(execution["profile_stdout"]),
                    torch_module=torch,
                )
                layer_result["groups"].append(group_result["meta"])
                rows.extend(group_result["rows"])
                bundle_manifest.extend(group_result["bundles"])
                total_collect_s += float(group_result["collect_s"])
                total_solve_s += float(group_result["solve_s"])
        layer_results.append(layer_result)
        layer_samples = _propagate_layer_samples(
            layer=layer,
            decoder_parent=decoder_parent,
            layer_index=layer_index,
            samples=layer_samples,
            device=str(device),
            cache_device=str(execution["cache_device"]),
            progress_label=f"eoq bench propagate L{layer_index}",
        )
        cleanup_memory()

    if not rows:
        raise RuntimeError("EOQ bench did not process any supported modules.")

    _write_jsonl(artifacts.step_dir / "eoq_hloss_results.jsonl", rows)
    _write_csv(artifacts.step_dir / "eoq_hloss_results.csv", rows)
    context.write_text(artifacts.step_dir / "eoq_hloss_summary.md", _summary_markdown(rows))
    context.write_json(artifacts.step_dir / "layer_bundles_manifest.json", bundle_manifest)

    meta = {
        "step_kind": "eoq_bench",
        "backend": _dataclass_payload(standalone_config.backend),
        "compression": _dataclass_payload(standalone_config.compression),
        "calibration": _dataclass_payload(standalone_config.calibration),
        "data": dict(data_cfg),
        "layers_prefix": layers_prefix,
        "layers_total": len(layers),
        "layers_limit": layer_limit,
        "layers_processed": len(layer_results),
        "variants": variants,
        "bundles": bundle_manifest,
        "layer_results": layer_results,
        "timing": {
            "collect_s": total_collect_s,
            "solve_s": total_solve_s,
            "total_s": time.perf_counter() - started,
        },
        "selection_guard": selection_guard,
        "input_dump": input_dump,
        "local_output_proxy": local_output_proxy,
        "materialized": False,
    }
    if schedule_meta is not None:
        meta["weight_schedule"] = schedule_meta
    context.write_json(artifacts.step_dir / "meta.json", meta)

    best = min(rows, key=lambda item: float(item["loss_final_norm"]))
    artifacts.metrics["modules"] = float(len(bundle_manifest))
    artifacts.metrics["variants"] = float(len(variants))
    artifacts.metrics["rows"] = float(len(rows))
    artifacts.metrics["best_loss_final_norm"] = float(best["loss_final_norm"])
    artifacts.metrics["collect_s"] = total_collect_s
    artifacts.metrics["solve_s"] = total_solve_s


def _validate_eoq_bench_config(config: dict[str, Any]) -> None:
    if "data" not in config:
        raise ValueError("step: eoq_bench requires pipeline data: {...} for calibration batches.")


def _resolve_input_dump_config(raw: Any) -> dict[str, Any]:
    cfg = dict(raw or {})
    return {
        "enabled": bool(cfg.get("enabled", True)),
        "max_tokens_per_module": int(cfg.get("max_tokens_per_module", 4096)),
        "dtype": str(cfg.get("dtype", "float16")),
    }


def _resolve_local_output_proxy_config(raw: Any) -> dict[str, Any]:
    cfg = dict(raw or {})
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "max_tokens_per_module": int(cfg.get("max_tokens_per_module", 4096)),
        "dtype": str(cfg.get("dtype", "float16")),
        "batch_tokens": int(cfg.get("batch_tokens", 256)),
        "temperature": float(cfg.get("temperature", 1.0)),
    }


def _resolve_variants(raw: Any, *, backend_config_cls: Any) -> list[dict[str, Any]]:
    if raw is None:
        raw = [
            {
                "name": "pcg_baseline",
                "backend": {"eoq_steps": 0, "eoq_logit_noise": 0.0},
                "compute_exact_baseline": True,
            },
            {
                "name": "eoq_default",
                "backend": {},
                "compute_exact_baseline": False,
            },
            {
                "name": "eoq_scale_only",
                "backend": {"eoq_lr_mask": 0.0, "eoq_logit_noise": 0.0},
                "compute_exact_baseline": False,
            },
            {
                "name": "eoq_soft_mask",
                "backend": {"eoq_init_logit_gap": 0.5, "eoq_lr_mask": 0.1},
                "compute_exact_baseline": False,
            },
        ]
    if not isinstance(raw, list) or not raw:
        raise ValueError("step: eoq_bench variants must be a non-empty list.")
    known_backend_keys = {field.name for field in fields(backend_config_cls())}
    variants = []
    names = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("step: eoq_bench variants entries must be mappings.")
        name = str(item.get("name") or "")
        if not name:
            raise ValueError("step: eoq_bench variant requires name.")
        if name in names:
            raise ValueError(f"Duplicate step: eoq_bench variant name: {name}")
        names.add(name)
        backend = dict(item.get("backend") or {})
        unknown = sorted(set(backend) - known_backend_keys)
        if unknown:
            raise ValueError(f"Unknown step: eoq_bench variant backend keys for {name}: {unknown}")
        engine = str(item.get("engine") or "eoq_joint1")
        if engine not in {"eoq_joint1", "eoq_quality"}:
            raise ValueError(
                f"Unsupported step: eoq_bench variant engine for {name}: {engine!r}"
            )
        quality = dict(item.get("quality") or {})
        variants.append(
            {
                "name": name,
                "engine": engine,
                "backend": backend,
                "quality": quality,
                "compute_exact_baseline": bool(item.get("compute_exact_baseline", False)),
            }
        )
    return variants


def _collect_and_bench_group(
    *,
    layer: Any,
    layer_prefix: str,
    layer_index: int,
    relative_names: list[str],
    group_index: int,
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    standalone_config: Any,
    variants: list[dict[str, Any]],
    bundles_dir: Path,
    input_dump: dict[str, Any],
    local_output_proxy: dict[str, Any],
    wrapper_cls: Any,
    resolve_module: Any,
    configure_weight_quantizer: Any,
    module_weight_spec: Any,
    obr_kwargs: Any,
    run_eoq_joint1_tensors: Any,
    run_eoq_quality_tensors: Any,
    forward_layer_sample: Any,
    sync_device: Any,
    cleanup_memory: Any,
    profile_stdout: bool,
    torch_module: Any,
) -> dict[str, Any]:
    wrappers: dict[str, Any] = {}
    input_chunks: dict[str, list[Any]] = {name: [] for name in relative_names}
    input_stats: dict[str, dict[str, float]] = {
        name: {"tokens": 0.0, "norm_sum": 0.0, "norm_sq_sum": 0.0, "norm_max": 0.0}
        for name in relative_names
    }
    handles = []

    def _add_batch(_module: Any, inputs: tuple[Any, ...], output: Any, *, name: str) -> None:
        if not inputs:
            return
        inp = inputs[0].detach()
        _update_input_dump(
            inp,
            name=name,
            input_chunks=input_chunks,
            input_stats=input_stats,
            input_dump=input_dump,
            local_output_proxy=local_output_proxy,
            torch_module=torch_module,
        )
        wrappers[name].add_batch(
            inp,
            output.detach() if hasattr(output, "detach") else output,
        )

    for relative_name in relative_names:
        module = resolve_module(layer, relative_name)
        wrapper = wrapper_cls(module)
        full_name = f"{layer_prefix}.{relative_name}"
        wrapper.quantizer = configure_weight_quantizer(standalone_config, full_name)
        wrapper.name = full_name
        wrapper.weight_spec = module_weight_spec(standalone_config, full_name)
        _validate_eoq_weight_spec(wrapper.weight_spec, full_name)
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

    collect_start = time.perf_counter()
    try:
        with torch_module.no_grad():
            for sample in log.progress(
                samples,
                f"eoq bench collect L{layer_index} G{group_index}",
                total=len(samples),
            ):
                forward_layer_sample(
                    layer,
                    sample,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                )
        sync_device(torch_module.device(device))
    finally:
        for handle in handles:
            handle.remove()
    collect_s = time.perf_counter() - collect_start

    rows: list[dict[str, Any]] = []
    bundles: list[dict[str, Any]] = []
    module_results = []
    kwargs = obr_kwargs(standalone_config)
    solve_start = time.perf_counter()
    for relative_name, wrapper in wrappers.items():
        full_name = f"{layer_prefix}.{relative_name}"
        module = resolve_module(layer, relative_name)
        spec = module_weight_spec(standalone_config, full_name)
        bundle_path = bundles_dir / f"{_safe_artifact_name(full_name)}.pt"
        W = module.weight.detach().float().clone()
        H = wrapper.H.detach().float().clone()
        scaler_row = wrapper.scaler_row.detach().float().clone()
        input_activations = _stack_input_chunks(input_chunks[relative_name], torch_module)
        bundle_meta = {
            "module": full_name,
            "layer_index": int(layer_index),
            "group_index": int(group_index),
            "relative_name": relative_name,
            "shape": [int(dim) for dim in W.shape],
            "hessian_shape": [int(dim) for dim in H.shape],
            "nsamples": int(wrapper.nsamples),
            "weights": dict(spec),
            "input_summary": _finalize_input_summary(input_stats[relative_name]),
        }
        torch_module.save(
            {
                "weight": W.detach().cpu(),
                "hessian": H.detach().cpu(),
                "scaler_row": scaler_row.detach().cpu(),
                "input_activations": input_activations,
                "meta": bundle_meta,
            },
            bundle_path,
        )
        bundles.append({**bundle_meta, "path": str(bundle_path)})

        variant_rows = []
        exact_reference = None
        for variant in variants:
            variant_backend = replace(standalone_config.backend, **variant["backend"])
            variant_start = time.perf_counter()
            engine = str(variant.get("engine") or "eoq_joint1")
            runner = (
                run_eoq_quality_tensors
                if engine == "eoq_quality"
                else run_eoq_joint1_tensors
            )
            runner_kwargs = {
                "weight": W,
                "hessian": H,
                "scaler_row": scaler_row,
                "backend_config": variant_backend,
                "group_size": int(spec["group_size"]),
                "bits": int(spec["n_bit"]),
                "percdamp": float(kwargs["percdamp"]),
                "sparsity_ratio": float(kwargs["sparsity_ratio"]),
                "prune_n": int(kwargs["prune_n"]),
                "prune_m": int(kwargs["prune_m"]),
                "prune_score_mode": str(kwargs["prune_score_mode"]),
                "ria_alpha": float(kwargs["ria_alpha"]),
                "compute_exact_baseline": bool(variant["compute_exact_baseline"]),
                "progress_label": f"{full_name}:{variant['name']}",
                "debug_sync": bool(kwargs["debug_sync"]),
            }
            if engine == "eoq_quality":
                quality_config = dict(variant.get("quality") or {})
                runner_kwargs["quality_config"] = quality_config
                if str(quality_config.get("objective") or "h_loss").lower() != "h_loss":
                    runner_kwargs["local_output_inputs"] = input_activations
            result = runner(**runner_kwargs)
            sync_device(torch_module.device(device))
            stats = dict(result.stats)
            stats.update(
                _local_output_proxy_metrics(
                    input_activations,
                    reference_weight=W,
                    candidate_weight=result.weight,
                    config=local_output_proxy,
                    torch_module=torch_module,
                )
            )
            row = _result_row(
                layer_index=layer_index,
                module=full_name,
                relative_name=relative_name,
                variant=variant,
                bundle_path=bundle_path,
                nsamples=int(wrapper.nsamples),
                shape=list(W.shape),
                stats=stats,
                method_s=time.perf_counter() - variant_start,
            )
            if result.stats.get("loss_initial_exact_nonzero_refit") is not None:
                exact_reference = {
                    "variant": str(variant["name"]),
                    "loss": float(result.stats["loss_initial_exact_nonzero_refit"]),
                    "loss_norm": float(result.stats["loss_initial_exact_nonzero_refit_norm"]),
                }
            rows.append(row)
            variant_rows.append(row)
            del result
        if exact_reference is None:
            raise RuntimeError(
                f"EOQ bench variants for {full_name} did not compute an exact reference. "
                "Set compute_exact_baseline: true for one variant."
            )
        for row in variant_rows:
            _attach_exact_reference(row, exact_reference)
        module_results.append(
            {
                "module": full_name,
                "bundle": str(bundle_path),
                "weights": dict(spec),
                "nsamples": int(wrapper.nsamples),
                "input_summary": bundle_meta["input_summary"],
                "variants": variant_rows,
            }
        )
        wrapper.free()
        del W, H, scaler_row, input_activations
    solve_s = time.perf_counter() - solve_start
    cleanup_memory()

    if profile_stdout:
        print(
            "EOQ_BENCH_ONE_GROUP "
            f"group={group_index} modules={','.join(relative_names)} "
            f"collect_s={collect_s:.6f} solve_s={solve_s:.6f}",
            flush=True,
        )

    return {
        "collect_s": collect_s,
        "solve_s": solve_s,
        "rows": rows,
        "bundles": bundles,
        "meta": {
            "group_index": group_index,
            "modules": [f"{layer_prefix}.{name}" for name in relative_names],
            "collect_s": collect_s,
            "solve_s": solve_s,
            "module_results": module_results,
        },
    }


def _validate_eoq_weight_spec(spec: dict[str, Any], module_name: str) -> None:
    if int(spec.get("n_bit", 0)) != 4:
        raise ValueError(f"EOQ bench requires W4 for {module_name}, got {spec}")
    if not bool(spec.get("symmetric", False)):
        raise ValueError(f"EOQ bench requires symmetric quantization for {module_name}, got {spec}")
    group_size = int(spec.get("group_size", 0))
    if group_size <= 0:
        raise ValueError(f"EOQ bench requires positive group_size for {module_name}, got {spec}")


def _update_input_dump(
    inp: Any,
    *,
    name: str,
    input_chunks: dict[str, list[Any]],
    input_stats: dict[str, dict[str, float]],
    input_dump: dict[str, Any],
    local_output_proxy: dict[str, Any],
    torch_module: Any,
) -> None:
    flat = inp
    if flat.ndim == 3:
        flat = flat.reshape(-1, flat.shape[-1])
    elif flat.ndim != 2:
        return
    flat_float = flat.float()
    norms = torch_module.linalg.vector_norm(flat_float, dim=-1)
    stats = input_stats[name]
    stats["tokens"] += float(flat_float.shape[0])
    stats["norm_sum"] += float(norms.sum().item())
    stats["norm_sq_sum"] += float((norms * norms).sum().item())
    stats["norm_max"] = max(float(stats["norm_max"]), float(norms.max().item()))

    dump_enabled = bool(input_dump["enabled"])
    local_enabled = bool(local_output_proxy["enabled"])
    if not dump_enabled and not local_enabled:
        return
    max_tokens = max(
        max(0, int(input_dump["max_tokens_per_module"])) if dump_enabled else 0,
        max(0, int(local_output_proxy["max_tokens_per_module"])) if local_enabled else 0,
    )
    captured = sum(int(chunk.shape[0]) for chunk in input_chunks[name])
    remaining = max_tokens - captured
    if remaining <= 0:
        return
    dtype_name = local_output_proxy["dtype"] if local_enabled else input_dump["dtype"]
    dtype = _input_dump_dtype(dtype_name, torch_module)
    input_chunks[name].append(flat[:remaining].detach().to(device="cpu", dtype=dtype).clone())


def _input_dump_dtype(name: str, torch_module: Any) -> Any:
    value = str(name).lower()
    if value in {"float16", "fp16", "half"}:
        return torch_module.float16
    if value in {"bfloat16", "bf16"}:
        return torch_module.bfloat16
    if value in {"float32", "fp32"}:
        return torch_module.float32
    raise ValueError(f"Unsupported eoq_bench input_dump dtype: {name!r}")


def _stack_input_chunks(chunks: list[Any], torch_module: Any) -> Any:
    if not chunks:
        return None
    return torch_module.cat(chunks, dim=0).contiguous()


def _local_output_proxy_metrics(
    input_activations: Any,
    *,
    reference_weight: Any,
    candidate_weight: Any,
    config: dict[str, Any],
    torch_module: Any,
) -> dict[str, Any]:
    empty = {
        "local_output_proxy_enabled": bool(config.get("enabled", False)),
        "local_output_tokens": 0,
        "local_output_temperature": _scalar_or_none(config.get("temperature", 1.0)),
        "local_output_kl_mean": None,
        "local_output_kl_p95": None,
        "local_output_kl_max": None,
        "local_output_top1_agree": None,
        "local_output_mse_mean": None,
        "local_output_rel_mse": None,
        "local_output_proxy_s": 0.0,
    }
    if not bool(config.get("enabled", False)) or input_activations is None:
        return empty

    started = time.perf_counter()
    device = reference_weight.device
    ref_w = reference_weight.detach().to(device=device, dtype=torch_module.float32)
    cand_w = candidate_weight.detach().to(device=device, dtype=torch_module.float32)
    batch_tokens = max(1, int(config.get("batch_tokens", 256)))
    temperature = max(float(config.get("temperature", 1.0)), 1e-6)
    kl_values = []
    top1_matches = 0
    token_count = 0
    diff_sq_sum = 0.0
    ref_sq_sum = 0.0

    with torch_module.no_grad():
        total = int(input_activations.shape[0])
        for start in range(0, total, batch_tokens):
            end = min(start + batch_tokens, total)
            x = input_activations[start:end].to(device=device, dtype=torch_module.float32)
            ref = x.matmul(ref_w.t())
            cand = x.matmul(cand_w.t())
            ref_probs = torch_module.nn.functional.softmax(ref / temperature, dim=-1)
            cand_log_probs = torch_module.nn.functional.log_softmax(cand / temperature, dim=-1)
            kl = torch_module.nn.functional.kl_div(
                cand_log_probs,
                ref_probs,
                reduction="none",
            ).sum(dim=-1)
            diff = cand - ref
            kl_values.append(kl.detach().cpu())
            top1_matches += int((cand.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
            token_count += int(end - start)
            diff_sq_sum += float(diff.pow(2).sum().item())
            ref_sq_sum += float(ref.pow(2).sum().item())

    if token_count == 0:
        return empty
    kl_all = torch_module.cat(kl_values).float()
    return {
        "local_output_proxy_enabled": True,
        "local_output_tokens": int(token_count),
        "local_output_temperature": float(temperature),
        "local_output_kl_mean": float(kl_all.mean().item()),
        "local_output_kl_p95": float(torch_module.quantile(kl_all, 0.95).item()),
        "local_output_kl_max": float(kl_all.max().item()),
        "local_output_top1_agree": float(top1_matches / max(token_count, 1)),
        "local_output_mse_mean": float(diff_sq_sum / max(token_count, 1)),
        "local_output_rel_mse": float(diff_sq_sum / max(ref_sq_sum, 1e-12)),
        "local_output_proxy_s": time.perf_counter() - started,
    }


def _finalize_input_summary(stats: dict[str, float]) -> dict[str, float]:
    tokens = max(float(stats["tokens"]), 1.0)
    mean = float(stats["norm_sum"]) / tokens
    variance = max(float(stats["norm_sq_sum"]) / tokens - mean * mean, 0.0)
    return {
        "tokens": float(stats["tokens"]),
        "norm_mean": mean,
        "norm_std": variance**0.5,
        "norm_max": float(stats["norm_max"]),
    }


def _result_row(
    *,
    layer_index: int,
    module: str,
    relative_name: str,
    variant: dict[str, Any],
    bundle_path: Path,
    nsamples: int,
    shape: list[int],
    stats: dict[str, Any],
    method_s: float,
) -> dict[str, Any]:
    timing = dict(stats.get("timing") or {})
    mask_trace = list(stats.get("mask_trace") or [])
    last_trace = dict(mask_trace[-1]) if mask_trace else {}
    return {
        "layer_index": int(layer_index),
        "module": module,
        "relative_name": relative_name,
        "variant": str(variant["name"]),
        "engine": str(variant.get("engine") or "eoq_joint1"),
        "bundle": str(bundle_path),
        "rows": int(shape[0]),
        "columns": int(shape[1]),
        "nsamples": int(nsamples),
        "loss_reference_zero": _scalar_or_none(stats.get("loss_reference_zero")),
        "loss_initial_pcg": _scalar_or_none(stats.get("loss_initial_pcg_nonzero_refit")),
        "loss_initial_exact": _scalar_or_none(stats.get("loss_initial_exact_nonzero_refit")),
        "loss_final": _scalar_or_none(stats.get("loss_eoq_pcg_final")),
        "loss_initial_pcg_norm": _scalar_or_none(
            stats.get("loss_initial_pcg_nonzero_refit_norm")
        ),
        "loss_initial_exact_norm": _scalar_or_none(
            stats.get("loss_initial_exact_nonzero_refit_norm")
        ),
        "loss_final_norm": _scalar_or_none(stats.get("loss_eoq_pcg_final_norm")),
        "relative_gain_vs_initial_pcg": _scalar_or_none(
            stats.get("relative_gain_vs_initial_pcg")
        ),
        "exact_gap_initial": _scalar_or_none(stats.get("exact_gap_initial")),
        "fraction_mask_changed": _scalar_or_none(stats.get("fraction_mask_changed")),
        "effective_sparsity": _scalar_or_none(stats.get("effective_sparsity")),
        "active_zero_count": int(stats.get("active_zero_count") or 0),
        "pcg_iters": int(stats.get("pcg_iters") or 0),
        "objective": str(stats.get("objective") or ""),
        "mask_parameterization": str(stats.get("mask_parameterization") or ""),
        "local_output_proxy_enabled": bool(stats.get("local_output_proxy_enabled") or False),
        "local_output_tokens": int(stats.get("local_output_tokens") or 0),
        "local_output_temperature": _scalar_or_none(stats.get("local_output_temperature")),
        "local_output_kl_mean": _scalar_or_none(stats.get("local_output_kl_mean")),
        "local_output_kl_p95": _scalar_or_none(stats.get("local_output_kl_p95")),
        "local_output_kl_max": _scalar_or_none(stats.get("local_output_kl_max")),
        "local_output_top1_agree": _scalar_or_none(stats.get("local_output_top1_agree")),
        "local_output_mse_mean": _scalar_or_none(stats.get("local_output_mse_mean")),
        "local_output_rel_mse": _scalar_or_none(stats.get("local_output_rel_mse")),
        "local_output_proxy_s": _scalar_or_none(stats.get("local_output_proxy_s")),
        "quality_objective": str(stats.get("quality_objective") or ""),
        "quality_objective_loss_final": _scalar_or_none(
            stats.get("quality_objective_loss_final")
        ),
        "quality_local_kl_final": _scalar_or_none(stats.get("quality_local_kl_final")),
        "quality_train_scales": bool(stats.get("quality_train_scales") or False),
        "quality_use_adaround": bool(stats.get("quality_use_adaround") or False),
        "quality_top_c": int(stats.get("quality_top_c") or 0),
        "quality_selected_rank": int(stats.get("quality_selected_rank") or 0),
        "quality_code_change_rate_same_active": _scalar_or_none(
            stats.get("quality_code_change_rate_same_active")
        ),
        "quality_fraction_abs_code_eq_1": _scalar_or_none(
            stats.get("quality_fraction_abs_code_eq_1")
        ),
        "quality_fraction_abs_code_eq_max": _scalar_or_none(
            stats.get("quality_fraction_abs_code_eq_max")
        ),
        "quality_initial_fraction_abs_code_eq_1": _scalar_or_none(
            stats.get("quality_initial_fraction_abs_code_eq_1")
        ),
        "quality_initial_fraction_abs_code_eq_max": _scalar_or_none(
            stats.get("quality_initial_fraction_abs_code_eq_max")
        ),
        "quality_pcg_residual_final": _scalar_or_none(
            stats.get("quality_pcg_residual_final")
        ),
        "subset_temperature": _scalar_or_none(stats.get("subset_temperature")),
        "oracle_distill_tau_start": _scalar_or_none(
            stats.get("oracle_distill_tau_start")
        ),
        "oracle_distill_tau_end": _scalar_or_none(stats.get("oracle_distill_tau_end")),
        "oracle_distill_model_tau": _scalar_or_none(
            stats.get("oracle_distill_model_tau")
        ),
        "oracle_distill_scale_loss_weight": _scalar_or_none(
            stats.get("oracle_distill_scale_loss_weight")
        ),
        "oracle_mirror_eta_scale": _scalar_or_none(stats.get("oracle_mirror_eta_scale")),
        "oracle_target_mode": str(stats.get("oracle_target_mode") or ""),
        "oracle_teacher_mode": str(stats.get("oracle_teacher_mode") or ""),
        "oracle_diagnostics": bool(stats.get("oracle_diagnostics") or False),
        "postquant_diagnostics": bool(stats.get("postquant_diagnostics") or False),
        "postquant_obr_foc_ratio": _scalar_or_none(stats.get("postquant_obr_foc_ratio")),
        "postquant_active_residual_ratio": _scalar_or_none(
            stats.get("postquant_active_residual_ratio")
        ),
        "postquant_mismatch_ratio": _scalar_or_none(stats.get("postquant_mismatch_ratio")),
        "postquant_polish_mode": str(stats.get("postquant_polish_mode") or ""),
        "postquant_polish_steps": int(stats.get("postquant_polish_steps") or 0),
        "postquant_polish_accepted_steps": int(
            stats.get("postquant_polish_accepted_steps") or 0
        ),
        "postquant_polish_gain_sum": _scalar_or_none(
            stats.get("postquant_polish_gain_sum")
        ),
        "postquant_polish_relative_gain": _scalar_or_none(
            stats.get("postquant_polish_relative_gain")
        ),
        "postquant_polish_active_code_changed_frac": _scalar_or_none(
            stats.get("postquant_polish_active_code_changed_frac")
        ),
        "postquant_polish_scale_rel_change": _scalar_or_none(
            stats.get("postquant_polish_scale_rel_change")
        ),
        "discrete_diagnostics": bool(stats.get("discrete_diagnostics") or False),
        "discrete_support_target_mode": str(stats.get("discrete_support_target_mode") or ""),
        "pre_refit_loss_norm": _scalar_or_none(stats.get("pre_refit_loss_norm")),
        "pre_refit_scale_projection_ratio_to_active": _scalar_or_none(
            stats.get("pre_refit_scale_projection_ratio_to_active")
        ),
        "pre_refit_fixed_mask_block_code_gain_norm": _scalar_or_none(
            stats.get("pre_refit_fixed_mask_block_code_gain_norm")
        ),
        "pre_refit_support70_best_gain_norm": _scalar_or_none(
            stats.get("pre_refit_support70_best_gain_norm")
        ),
        "scale_projection_ratio_to_active": _scalar_or_none(
            stats.get("scale_projection_ratio_to_active")
        ),
        "scale_foc_rms": _scalar_or_none(stats.get("scale_foc_rms")),
        "scale_foc_max_abs": _scalar_or_none(stats.get("scale_foc_max_abs")),
        "active_code_improvable_frac": _scalar_or_none(
            stats.get("active_code_improvable_frac")
        ),
        "active_code_best_gain_norm": _scalar_or_none(
            _normalize_sum(stats.get("active_code_best_gain_sum"), stats.get("loss_reference_zero"))
        ),
        "active_code_adjacent_gain_norm": _scalar_or_none(
            _normalize_sum(
                stats.get("active_code_adjacent_gain_sum"),
                stats.get("loss_reference_zero"),
            )
        ),
        "active_code_saturation_frac": _scalar_or_none(
            stats.get("active_code_saturation_frac")
        ),
        "active_code_margin_median": _scalar_or_none(stats.get("active_code_margin_median")),
        "fixed_mask_block_code_improvable_frac": _scalar_or_none(
            stats.get("fixed_mask_block_code_improvable_frac")
        ),
        "fixed_mask_block_code_gain_norm": _scalar_or_none(
            stats.get("fixed_mask_block_code_gain_norm")
        ),
        "support70_improvable_group_frac": _scalar_or_none(
            stats.get("support70_improvable_group_frac")
        ),
        "support70_best_gain_norm": _scalar_or_none(stats.get("support70_best_gain_norm")),
        "discrete_polish_mode": str(stats.get("discrete_polish_mode") or ""),
        "discrete_polish_rounds": int(stats.get("discrete_polish_rounds") or 0),
        "discrete_polish_budget_frac": _scalar_or_none(
            stats.get("discrete_polish_budget_frac")
        ),
        "discrete_polish_accepted_rounds": int(
            stats.get("discrete_polish_accepted_rounds") or 0
        ),
        "discrete_polish_accepted_blocks": int(
            stats.get("discrete_polish_accepted_blocks") or 0
        ),
        "discrete_polish_relative_gain": _scalar_or_none(
            stats.get("discrete_polish_relative_gain")
        ),
        "discrete_polish_mask_changed_frac": _scalar_or_none(
            stats.get("discrete_polish_mask_changed_frac")
        ),
        "discrete_polish_active_code_changed_frac": _scalar_or_none(
            stats.get("discrete_polish_active_code_changed_frac")
        ),
        "oracle_improvable_group_frac": _scalar_or_none(
            stats.get("oracle_improvable_group_frac")
        ),
        "oracle_best_gain_sum": _scalar_or_none(stats.get("oracle_best_gain_sum")),
        "oracle_best_gain_norm": _scalar_or_none(stats.get("oracle_best_gain_norm")),
        "oracle_best_gain_mean": _scalar_or_none(stats.get("oracle_best_gain_mean")),
        "oracle_best_gain_median": _scalar_or_none(stats.get("oracle_best_gain_median")),
        "oracle_best_gain_p95": _scalar_or_none(stats.get("oracle_best_gain_p95")),
        "oracle_best_gain_p99": _scalar_or_none(stats.get("oracle_best_gain_p99")),
        "oracle_swap_only_best_gain_norm": _scalar_or_none(
            stats.get("oracle_swap_only_best_gain_norm")
        ),
        "oracle_same_mask_recode_gain_norm": _scalar_or_none(
            stats.get("oracle_same_mask_recode_gain_norm")
        ),
        "oracle_all_active_recode_best_gain_norm": _scalar_or_none(
            stats.get("oracle_all_active_recode_best_gain_norm")
        ),
        "oracle_top1_subset_is_current_frac": _scalar_or_none(
            stats.get("oracle_top1_subset_is_current_frac")
        ),
        "oracle_current_delta_abs_max": _scalar_or_none(
            stats.get("oracle_current_delta_abs_max")
        ),
        "oracle_invariant_violation_frac": _scalar_or_none(
            stats.get("oracle_invariant_violation_frac")
        ),
        "oracle_model_rank_of_oracle_subset_mean": _scalar_or_none(
            stats.get("oracle_model_rank_of_oracle_subset_mean")
        ),
        "oracle_model_rank_of_oracle_subset_median": _scalar_or_none(
            stats.get("oracle_model_rank_of_oracle_subset_median")
        ),
        "oracle_model_prob_on_oracle_subset_mean": _scalar_or_none(
            stats.get("oracle_model_prob_on_oracle_subset_mean")
        ),
        "oracle_model_top1_matches_oracle_frac": _scalar_or_none(
            stats.get("oracle_model_top1_matches_oracle_frac")
        ),
        "oracle_corr_model_logits_gain": _scalar_or_none(
            stats.get("oracle_corr_model_logits_gain")
        ),
        "oracle_corr_soft_mask_direction_gain": _scalar_or_none(
            stats.get("oracle_corr_soft_mask_direction_gain")
        ),
        "oracle_diagnostics_s": _scalar_or_none(stats.get("oracle_diagnostics_s")),
        "inactive_target_mode": str(stats.get("inactive_target_mode") or ""),
        "inactive_code_saturation_rate": _scalar_or_none(
            stats.get("inactive_code_saturation_rate")
        ),
        "inactive_y_add_rms": _scalar_or_none(stats.get("inactive_y_add_rms")),
        "eoq_steps": int(stats.get("eoq_steps") or 0),
        "finalize_best_trace": bool(stats.get("finalize_best_trace") or False),
        "finalized_from_best_trace": bool(stats.get("finalized_from_best_trace") or False),
        "best_trace_step": _scalar_or_none(stats.get("best_trace_step")),
        "best_trace_hard_loss_norm": _scalar_or_none(stats.get("best_trace_hard_loss_norm")),
        "best_step": int(stats.get("best_step") or 0),
        "row_batch_size": int(stats.get("row_batch_size") or 0),
        "scale_refit_sweeps": int(stats.get("scale_refit_sweeps") or 0),
        "method_s": float(method_s),
        "mask_init_s": _scalar_or_none(timing.get("mask_init_s")),
        "initial_pcg_s": _scalar_or_none(timing.get("initial_pcg_s")),
        "initial_exact_s": _scalar_or_none(timing.get("initial_exact_s")),
        "train_s": _scalar_or_none(timing.get("train_s")),
        "final_pcg_refit_s": _scalar_or_none(timing.get("final_pcg_refit_s")),
        "postquant_polish_s": _scalar_or_none(timing.get("postquant_polish_s")),
        "discrete_polish_s": _scalar_or_none(timing.get("discrete_polish_s")),
        "total_s": _scalar_or_none(timing.get("total_s")),
        "trace_points": int(len(mask_trace)),
        "last_trace_step": _scalar_or_none(last_trace.get("step")),
        "last_trace_tau": _scalar_or_none(last_trace.get("tau")),
        "last_visited_rows_frac": _scalar_or_none(last_trace.get("visited_rows_frac")),
        "last_soft_batch_loss": _scalar_or_none(last_trace.get("soft_batch_loss")),
        "last_oracle_distill_mask_loss": _scalar_or_none(
            last_trace.get("oracle_distill_mask_loss")
        ),
        "last_oracle_distill_scale_loss": _scalar_or_none(
            last_trace.get("oracle_distill_scale_loss")
        ),
        "last_oracle_distill_entropy": _scalar_or_none(
            last_trace.get("oracle_distill_entropy")
        ),
        "last_oracle_distill_improvable_group_frac": _scalar_or_none(
            last_trace.get("oracle_distill_improvable_group_frac")
        ),
        "last_oracle_distill_current_is_oracle_frac": _scalar_or_none(
            last_trace.get("oracle_distill_current_is_oracle_frac")
        ),
        "last_oracle_gain_std_mean": _scalar_or_none(last_trace.get("oracle_gain_std_mean")),
        "last_oracle_teacher_kl_from_model": _scalar_or_none(
            last_trace.get("oracle_teacher_kl_from_model")
        ),
        "last_oracle_teacher_top1_changed_frac": _scalar_or_none(
            last_trace.get("oracle_teacher_top1_changed_frac")
        ),
        "last_oracle_mirror_eta": _scalar_or_none(last_trace.get("oracle_mirror_eta")),
        "last_oracle_mirror_update_rms": _scalar_or_none(
            last_trace.get("oracle_mirror_update_rms")
        ),
        "last_oracle_mirror_top1_matches_oracle_frac": _scalar_or_none(
            last_trace.get("oracle_mirror_top1_matches_oracle_frac")
        ),
        "last_hard_loss_norm": _scalar_or_none(last_trace.get("hard_loss_norm")),
        "last_hard_gain_vs_initial_pcg": _scalar_or_none(
            last_trace.get("hard_gain_vs_initial_pcg")
        ),
        "last_hard_gain_vs_prev_eval": _scalar_or_none(last_trace.get("hard_gain_vs_prev_eval")),
        "last_mask_grad_norm": _scalar_or_none(last_trace.get("mask_grad_norm")),
        "last_scale_grad_norm": _scalar_or_none(last_trace.get("scale_grad_norm")),
        "last_mask_scale_grad_ratio": _scalar_or_none(
            last_trace.get("mask_scale_grad_ratio")
        ),
        "last_inactive_code_saturation_rate": _scalar_or_none(
            last_trace.get("inactive_code_saturation_rate")
        ),
        "last_inactive_y_add_rms": _scalar_or_none(last_trace.get("inactive_y_add_rms")),
        "last_mean_top4_margin": _scalar_or_none(last_trace.get("mean_top4_margin")),
        "last_p05_top4_margin": _scalar_or_none(last_trace.get("p05_top4_margin")),
        "last_p50_top4_margin": _scalar_or_none(last_trace.get("p50_top4_margin")),
        "last_p95_top4_margin": _scalar_or_none(last_trace.get("p95_top4_margin")),
        "last_switchable_group_frac": _scalar_or_none(
            last_trace.get("switchable_group_frac")
        ),
        "last_changed_coord_frac_vs_init": _scalar_or_none(
            last_trace.get("changed_coord_frac_vs_init")
        ),
        "last_changed_group_frac_vs_init": _scalar_or_none(
            last_trace.get("changed_group_frac_vs_init")
        ),
        "last_mask_turnover_group_frac_vs_prev": _scalar_or_none(
            last_trace.get("mask_turnover_group_frac_vs_prev")
        ),
        "last_scale_rel_update_vs_prev": _scalar_or_none(
            last_trace.get("scale_rel_update_vs_prev")
        ),
        "last_scale_rel_change_vs_init": _scalar_or_none(
            last_trace.get("scale_rel_change_vs_init")
        ),
        "last_soft_hard_mask_l1": _scalar_or_none(last_trace.get("soft_hard_mask_l1")),
        "mask_trace": mask_trace,
    }


def _attach_exact_reference(row: dict[str, Any], exact_reference: dict[str, Any]) -> None:
    exact_loss = float(exact_reference["loss"])
    exact_loss_norm = float(exact_reference["loss_norm"])
    final_loss = float(row["loss_final"])
    final_loss_norm = float(row["loss_final_norm"])
    row["exact_reference_variant"] = str(exact_reference["variant"])
    row["loss_exact_reference"] = exact_loss
    row["loss_exact_reference_norm"] = exact_loss_norm
    row["loss_gap_vs_exact"] = final_loss - exact_loss
    row["loss_gap_vs_exact_norm"] = final_loss_norm - exact_loss_norm
    row["relative_gap_vs_exact"] = (final_loss - exact_loss) / max(
        exact_loss,
        1e-12,
    )


def _scalar_or_none(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _normalize_sum(value: Any, reference: Any) -> float | None:
    if value is None or reference is None:
        return None
    return float(value) / max(float(reference), 1e-12)


def _safe_artifact_name(name: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in name)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# EOQ H-loss Bench",
        "",
        "| layer | module | variant | exact norm | final norm | gap vs exact | gain vs pcg | mask changed | active zeros | total s |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: (int(item["layer_index"]), str(item["variant"]))):
        module = str(row["relative_name"])
        lines.append(
            "| "
            f"{row['layer_index']} | "
            f"{module} | "
            f"{row['variant']} | "
            f"{_fmt(row['loss_exact_reference_norm'])} | "
            f"{_fmt(row['loss_final_norm'])} | "
            f"{_fmt_pct(row['relative_gap_vs_exact'])} | "
            f"{_fmt(row['relative_gain_vs_initial_pcg'])} | "
            f"{_fmt(row['fraction_mask_changed'])} | "
            f"{row['active_zero_count']} | "
            f"{_fmt(row['total_s'])} |"
        )
    local_rows = [row for row in rows if bool(row.get("local_output_proxy_enabled"))]
    if local_rows:
        lines.extend(
            [
                "",
                "## Local Output Proxy",
                "",
                "| layer | module | variant | tokens | temp | local KL | local KL p95 | local KL max | local top1 | rel MSE | proxy s |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(
            local_rows,
            key=lambda item: (int(item["layer_index"]), str(item["variant"])),
        ):
            lines.append(
                "| "
                f"{row['layer_index']} | "
                f"{row['relative_name']} | "
                f"{row['variant']} | "
                f"{row['local_output_tokens']} | "
                f"{_fmt(row['local_output_temperature'])} | "
                f"{_fmt(row['local_output_kl_mean'])} | "
                f"{_fmt(row['local_output_kl_p95'])} | "
                f"{_fmt(row['local_output_kl_max'])} | "
                f"{_fmt(row['local_output_top1_agree'])} | "
                f"{_fmt(row['local_output_rel_mse'])} | "
                f"{_fmt(row['local_output_proxy_s'])} |"
            )
    quality_rows = [row for row in rows if str(row.get("engine")) == "eoq_quality"]
    if quality_rows:
        lines.extend(
            [
                "",
                "## Quality Oracle Diagnostics",
                "",
                "| layer | variant | objective | train scales | adaround | top C | selected | objective loss | hard local KL | code change | abs code 1 | abs code max | init abs code 1 | init abs code max | PCG residual |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(
            quality_rows,
            key=lambda item: (int(item["layer_index"]), str(item["variant"])),
        ):
            lines.append(
                "| "
                f"{row['layer_index']} | "
                f"{row['variant']} | "
                f"{row['quality_objective']} | "
                f"{int(bool(row['quality_train_scales']))} | "
                f"{int(bool(row['quality_use_adaround']))} | "
                f"{row['quality_top_c']} | "
                f"{row['quality_selected_rank']} | "
                f"{_fmt(row['quality_objective_loss_final'])} | "
                f"{_fmt(row['quality_local_kl_final'])} | "
                f"{_fmt(row['quality_code_change_rate_same_active'])} | "
                f"{_fmt(row['quality_fraction_abs_code_eq_1'])} | "
                f"{_fmt(row['quality_fraction_abs_code_eq_max'])} | "
                f"{_fmt(row['quality_initial_fraction_abs_code_eq_1'])} | "
                f"{_fmt(row['quality_initial_fraction_abs_code_eq_max'])} | "
                f"{_fmt(row['quality_pcg_residual_final'])} |"
            )
    postquant_rows = [
        row
        for row in rows
        if bool(row.get("postquant_diagnostics"))
        or str(row.get("postquant_polish_mode") or "none") != "none"
    ]
    if postquant_rows:
        lines.extend(
            [
                "",
                "## Postquant Residual And Polish Diagnostics",
                "",
                "| layer | variant | polish | accepted | polish gain | code changed | scale change | OBR FOC ratio | active residual ratio | mismatch ratio | polish s |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(
            postquant_rows,
            key=lambda item: (int(item["layer_index"]), str(item["variant"])),
        ):
            lines.append(
                "| "
                f"{row['layer_index']} | "
                f"{row['variant']} | "
                f"{row['postquant_polish_mode']} | "
                f"{row['postquant_polish_accepted_steps']}/{row['postquant_polish_steps']} | "
                f"{_fmt(row['postquant_polish_relative_gain'])} | "
                f"{_fmt(row['postquant_polish_active_code_changed_frac'])} | "
                f"{_fmt(row['postquant_polish_scale_rel_change'])} | "
                f"{_fmt(row['postquant_obr_foc_ratio'])} | "
                f"{_fmt(row['postquant_active_residual_ratio'])} | "
                f"{_fmt(row['postquant_mismatch_ratio'])} | "
                f"{_fmt(row['postquant_polish_s'])} |"
            )
    discrete_rows = [
        row
        for row in rows
        if bool(row.get("discrete_diagnostics"))
        or str(row.get("discrete_polish_mode") or "none") != "none"
    ]
    if discrete_rows:
        lines.extend(
            [
                "",
                "## Discrete KKT And Polish Diagnostics",
                "",
                "| layer | variant | pre norm | scale proj | code gain | code improv | block gain | block improv | support gain | support improv | polish | blocks | polish gain | mask changed | code changed | discrete s |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(
            discrete_rows,
            key=lambda item: (int(item["layer_index"]), str(item["variant"])),
        ):
            lines.append(
                "| "
                f"{row['layer_index']} | "
                f"{row['variant']} | "
                f"{_fmt(row['pre_refit_loss_norm'])} | "
                f"{_fmt(row['scale_projection_ratio_to_active'])} | "
                f"{_fmt(row['active_code_best_gain_norm'])} | "
                f"{_fmt(row['active_code_improvable_frac'])} | "
                f"{_fmt(row['fixed_mask_block_code_gain_norm'])} | "
                f"{_fmt(row['fixed_mask_block_code_improvable_frac'])} | "
                f"{_fmt(row['support70_best_gain_norm'])} | "
                f"{_fmt(row['support70_improvable_group_frac'])} | "
                f"{row['discrete_polish_mode']} | "
                f"{row['discrete_polish_accepted_blocks']} | "
                f"{_fmt(row['discrete_polish_relative_gain'])} | "
                f"{_fmt(row['discrete_polish_mask_changed_frac'])} | "
                f"{_fmt(row['discrete_polish_active_code_changed_frac'])} | "
                f"{_fmt(row['discrete_polish_s'])} |"
            )
    traced_rows = [row for row in rows if int(row.get("trace_points") or 0) > 0]
    if traced_rows:
        lines.extend(
            [
                "",
                "## Final Trace Diagnostics",
                "",
                "| layer | variant | final step | trace step | hard norm | best trace step | best trace norm | hard gain | prev gain | margin p05 | margin p50 | switchable | turnover | teacher KL | teacher shift | gain std | mirror eta | mirror update | sat | y rms | scale update | grad ratio |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(traced_rows, key=lambda item: (int(item["layer_index"]), str(item["variant"]))):
            lines.append(
                "| "
                f"{row['layer_index']} | "
                f"{row['variant']} | "
                f"{_fmt(row['best_step'])} | "
                f"{_fmt(row['last_trace_step'])} | "
                f"{_fmt(row['last_hard_loss_norm'])} | "
                f"{_fmt(row['best_trace_step'])} | "
                f"{_fmt(row['best_trace_hard_loss_norm'])} | "
                f"{_fmt(row['last_hard_gain_vs_initial_pcg'])} | "
                f"{_fmt(row['last_hard_gain_vs_prev_eval'])} | "
                f"{_fmt(row['last_p05_top4_margin'])} | "
                f"{_fmt(row['last_p50_top4_margin'])} | "
                f"{_fmt(row['last_switchable_group_frac'])} | "
                f"{_fmt(row['last_mask_turnover_group_frac_vs_prev'])} | "
                f"{_fmt(row['last_oracle_teacher_kl_from_model'])} | "
                f"{_fmt(row['last_oracle_teacher_top1_changed_frac'])} | "
                f"{_fmt(row['last_oracle_gain_std_mean'])} | "
                f"{_fmt(row['last_oracle_mirror_eta'])} | "
                f"{_fmt(row['last_oracle_mirror_update_rms'])} | "
                f"{_fmt(row['last_inactive_code_saturation_rate'])} | "
                f"{_fmt(row['last_inactive_y_add_rms'])} | "
                f"{_fmt(row['last_scale_rel_update_vs_prev'])} | "
                f"{_fmt(row['last_mask_scale_grad_ratio'])} |"
            )
    oracle_rows = [row for row in rows if bool(row.get("oracle_diagnostics"))]
    if oracle_rows:
        lines.extend(
            [
                "",
                "## Oracle Subset Diagnostics",
                "",
                "| layer | variant | target | improvable | gain norm | swap gain | same recode | all recode | current best | best gain p95 | best gain p99 | model rank | model prob | top1 match | corr logits | corr linear | oracle s |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(
            oracle_rows,
            key=lambda item: (int(item["layer_index"]), str(item["variant"])),
        ):
            lines.append(
                "| "
                f"{row['layer_index']} | "
                f"{row['variant']} | "
                f"{row['oracle_target_mode']} | "
                f"{_fmt(row['oracle_improvable_group_frac'])} | "
                f"{_fmt(row['oracle_best_gain_norm'])} | "
                f"{_fmt(row['oracle_swap_only_best_gain_norm'])} | "
                f"{_fmt(row['oracle_same_mask_recode_gain_norm'])} | "
                f"{_fmt(row['oracle_all_active_recode_best_gain_norm'])} | "
                f"{_fmt(row['oracle_top1_subset_is_current_frac'])} | "
                f"{_fmt(row['oracle_best_gain_p95'])} | "
                f"{_fmt(row['oracle_best_gain_p99'])} | "
                f"{_fmt(row['oracle_model_rank_of_oracle_subset_mean'])} | "
                f"{_fmt(row['oracle_model_prob_on_oracle_subset_mean'])} | "
                f"{_fmt(row['oracle_model_top1_matches_oracle_frac'])} | "
                f"{_fmt(row['oracle_corr_model_logits_gain'])} | "
                f"{_fmt(row['oracle_corr_soft_mask_direction_gain'])} | "
                f"{_fmt(row['oracle_diagnostics_s'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.6g}"


def _fmt_pct(value: Any) -> str:
    if value is None:
        return ""
    return f"{100.0 * float(value):.4g}%"
