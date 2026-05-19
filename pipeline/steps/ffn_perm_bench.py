from __future__ import annotations

import copy
import csv
import json
import math
import time
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.steps.obr import (
    _build_standalone_config,
    _install_obr_standalone_path,
    _resolve_data_config,
    _resolve_execution_options,
    _resolve_layer_limit,
    _validate_runtime_state,
)


FFN_GROUPS = {
    2: ["mlp.up_proj", "mlp.gate_proj"],
    3: ["mlp.down_proj"],
}
FFN_MODULES = ["mlp.up_proj", "mlp.gate_proj", "mlp.down_proj"]


def ffn_perm_bench_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("FFN permutation bench requires model, tokenizer, and device.")

    _validate_ffn_perm_config(config)
    _validate_runtime_state(context)
    _install_obr_standalone_path()

    import torch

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
    selected_groups = sorted(int(group) for group in execution["selected_groups"] if int(group) in FFN_GROUPS)
    if not selected_groups:
        selected_groups = [2, 3]
    selected_modules = execution["selected_modules"]
    if selected_modules is not None:
        unknown = sorted(set(selected_modules) - set(FFN_MODULES))
        if unknown:
            raise ValueError(f"ffn_perm_bench supports only FFN modules, got: {unknown}")

    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    if not calibration_batches:
        raise ValueError("FFN permutation bench could not build calibration batches.")
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    standalone_config = replace(
        standalone_config,
        calibration=replace(
            standalone_config.calibration,
            nsamples=len(calibration_batches),
            seqlen=int(data_cfg.get("seq_len") or data_cfg.get("max_length") or 0),
        ),
    )
    if str(standalone_config.backend.name) not in {"pcg_hvp", "pcg_hvp_strict", "pcg_hvp_quantopt"}:
        raise ValueError(
            "ffn_perm_bench is intended for the PCG backend family; "
            f"got backend.name={standalone_config.backend.name!r}."
        )

    layers_prefix, layers = _resolve_decoder_layers(model)
    if not layers:
        raise ValueError("FFN permutation bench could not find decoder layers.")
    layer_limit = _resolve_layer_limit(
        len(layers),
        getattr(standalone_config.compression, "max_obr_layers", None),
    )
    layer_indices = _resolve_layer_indices(config.get("layers"), layer_limit)
    if not layer_indices:
        raise ValueError("FFN permutation bench selected no layers.")
    last_layer = max(layer_indices)
    decoder_parent = _resolve_decoder_parent(model, layers_prefix)
    backend_runner = load_backend_runner(standalone_config.backend.name)
    permutations = _resolve_permutations(config.get("permutations"))
    compare_cfg = _resolve_compare_config(config.get("compare"))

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

    rows: list[dict[str, Any]] = []
    variants: list[dict[str, Any]] = []
    started = time.perf_counter()
    total_collect_s = 0.0
    total_solve_s = 0.0

    log.info(
        "method: ffn_perm_bench/"
        f"{standalone_config.backend.name}  |  "
        f"W{standalone_config.compression.w_bits} "
        f"g{standalone_config.compression.w_groupsize}  |  "
        f"{standalone_config.compression.prune_n}:{standalone_config.compression.prune_m}"
    )

    for layer_index, layer in enumerate(
        log.progress(layers[: last_layer + 1], "ffn perm bench layers", total=last_layer + 1)
    ):
        if layer_index in layer_indices:
            result = _bench_layer_permutations(
                layer=layer,
                layer_prefix=f"{layers_prefix}.{layer_index}",
                layer_index=layer_index,
                samples=layer_samples,
                decoder_parent=decoder_parent,
                device=str(device),
                standalone_config=standalone_config,
                backend_runner=backend_runner,
                permutations=permutations,
                selected_groups=selected_groups,
                selected_modules=selected_modules,
                compare_cfg=compare_cfg,
                wrapper_cls=OBRWrapper,
                resolve_module=resolve_module,
                configure_weight_quantizer=configure_weight_quantizer,
                module_weight_spec=module_weight_spec,
                obr_kwargs=obr_kwargs,
                forward_layer_sample=_forward_layer_sample,
                extract_layer_hidden_state=_extract_layer_hidden_state,
                sync_device=sync_device,
                cleanup_memory=cleanup_memory,
                profile_stdout=bool(execution["profile_stdout"]),
                torch_module=torch,
            )
            rows.extend(result["rows"])
            variants.extend(result["variants"])
            total_collect_s += float(result["collect_s"])
            total_solve_s += float(result["solve_s"])
        if layer_index < last_layer:
            layer_samples = _propagate_layer_samples(
                layer=layer,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                samples=layer_samples,
                device=str(device),
                cache_device=str(execution["cache_device"]),
                progress_label=f"ffn perm bench propagate L{layer_index}",
            )
        cleanup_memory()

    if not rows:
        raise RuntimeError("FFN permutation bench did not process any modules.")

    _write_jsonl(artifacts.step_dir / "ffn_perm_results.jsonl", rows)
    _write_csv(artifacts.step_dir / "ffn_perm_results.csv", rows)
    context.write_json(artifacts.step_dir / "ffn_perm_variants.json", variants)
    context.write_text(artifacts.step_dir / "ffn_perm_summary.md", _summary_markdown(rows, variants))

    artifacts.metrics["layers"] = float(len(layer_indices))
    artifacts.metrics["variants"] = float(len(variants))
    artifacts.metrics["modules"] = float(len(rows))
    artifacts.metrics["collect_s"] = total_collect_s
    artifacts.metrics["solve_s"] = total_solve_s
    artifacts.metrics["total_s"] = time.perf_counter() - started


def _bench_layer_permutations(
    *,
    layer: Any,
    layer_prefix: str,
    layer_index: int,
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    standalone_config: Any,
    backend_runner: Any,
    permutations: list[dict[str, Any]],
    selected_groups: list[int],
    selected_modules: set[str] | None,
    compare_cfg: dict[str, Any],
    wrapper_cls: Any,
    resolve_module: Any,
    configure_weight_quantizer: Any,
    module_weight_spec: Any,
    obr_kwargs: Any,
    forward_layer_sample: Any,
    extract_layer_hidden_state: Any,
    sync_device: Any,
    cleanup_memory: Any,
    profile_stdout: bool,
    torch_module: Any,
) -> dict[str, Any]:
    original_state = _capture_ffn_state(
        layer=layer,
        resolve_module=resolve_module,
        torch_module=torch_module,
    )
    reference_layer = copy.deepcopy(layer).to(device)
    reference_layer.eval()
    _freeze(reference_layer)
    permutation_context = _build_permutation_context(
        layer=layer,
        layer_index=layer_index,
        samples=samples,
        decoder_parent=decoder_parent,
        device=device,
        permutations=permutations,
        standalone_config=standalone_config,
        wrapper_cls=wrapper_cls,
        resolve_module=resolve_module,
        forward_layer_sample=forward_layer_sample,
        sync_device=sync_device,
        torch_module=torch_module,
    )

    rows: list[dict[str, Any]] = []
    variant_results: list[dict[str, Any]] = []
    total_collect_s = 0.0
    total_solve_s = 0.0

    try:
        for perm_cfg in permutations:
            _restore_ffn_state(
                layer,
                original_state,
                resolve_module=resolve_module,
                torch_module=torch_module,
            )
            perm = _build_permutation(
                layer,
                perm_cfg,
                resolve_module=resolve_module,
                torch_module=torch_module,
                context=permutation_context,
            )
            projection = _wanda_projection_metrics(
                permutation_context.get("down_wanda_keep_mask"),
                perm=perm,
                torch_module=torch_module,
            )
            projection.update(
                dict(
                    permutation_context.get("swap_stats_by_name", {}).get(
                        str(perm_cfg["name"]),
                        {},
                    )
                )
            )
            _apply_ffn_permutation(
                layer,
                perm,
                resolve_module=resolve_module,
                torch_module=torch_module,
            )
            d_scale, d_stats = _build_d_transform_scale(
                perm_cfg,
                perm=perm,
                context=permutation_context,
                torch_module=torch_module,
            )
            if d_scale is not None:
                _apply_ffn_hidden_scale(
                    layer,
                    d_scale,
                    resolve_module=resolve_module,
                    torch_module=torch_module,
                )
                projection.update(d_stats)
            sync_device(torch_module.device(device))

            invariance = _compare_layers(
                reference_layer,
                layer,
                samples,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
                max_samples=int(compare_cfg["invariance_samples"]),
                batch_label=f"L{layer_index}:{perm_cfg['name']}:invariance",
                forward_layer_sample=forward_layer_sample,
                extract_layer_hidden_state=extract_layer_hidden_state,
                sync_device=sync_device,
                torch_module=torch_module,
            )
            dense_layer = copy.deepcopy(layer).to(device)
            dense_layer.eval()
            _freeze(dense_layer)

            variant_collect_s = 0.0
            variant_solve_s = 0.0
            variant_rows: list[dict[str, Any]] = []
            for group_index in selected_groups:
                relative_names = _filter_group_names(
                    FFN_GROUPS[group_index],
                    selected_modules=selected_modules,
                )
                if not relative_names:
                    continue
                group_result = _run_permuted_group(
                    layer=layer,
                    reference_layer=dense_layer,
                    layer_prefix=layer_prefix,
                    layer_index=layer_index,
                    relative_names=relative_names,
                    group_index=group_index,
                    samples=samples,
                    decoder_parent=decoder_parent,
                    device=device,
                    standalone_config=standalone_config,
                    backend_runner=backend_runner,
                    wrapper_cls=wrapper_cls,
                    resolve_module=resolve_module,
                    configure_weight_quantizer=configure_weight_quantizer,
                    module_weight_spec=module_weight_spec,
                    obr_kwargs=obr_kwargs,
                    forward_layer_sample=forward_layer_sample,
                    sync_device=sync_device,
                    cleanup_memory=cleanup_memory,
                    profile_stdout=profile_stdout,
                    torch_module=torch_module,
                    permutation_name=str(perm_cfg["name"]),
                )
                variant_collect_s += float(group_result["collect_s"])
                variant_solve_s += float(group_result["solve_s"])
                variant_rows.extend(group_result["rows"])

            compressed_vs_dense = _compare_layers(
                dense_layer,
                layer,
                samples,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
                max_samples=int(compare_cfg["compressed_samples"]),
                batch_label=f"L{layer_index}:{perm_cfg['name']}:compressed",
                forward_layer_sample=forward_layer_sample,
                extract_layer_hidden_state=extract_layer_hidden_state,
                sync_device=sync_device,
                torch_module=torch_module,
            )
            for row in variant_rows:
                row.update(
                    {
                        "invariance_max_abs": _scalar_or_none(invariance["max_abs"]),
                        "invariance_rel_mse": _scalar_or_none(invariance["relative_mse"]),
                        "compressed_output_kl_mean": _scalar_or_none(
                            compressed_vs_dense["kl_mean"]
                        ),
                        "compressed_output_kl_p95": _scalar_or_none(
                            compressed_vs_dense["kl_p95"]
                        ),
                        "compressed_output_top1_agree": _scalar_or_none(
                            compressed_vs_dense["top1_agree"]
                        ),
                        "compressed_output_rel_mse": _scalar_or_none(
                            compressed_vs_dense["relative_mse"]
                        ),
                        "compressed_output_max_abs": _scalar_or_none(
                            compressed_vs_dense["max_abs"]
                        ),
                        "wanda_projection_abs_dev_mean": _scalar_or_none(
                            projection.get("abs_dev_mean")
                        ),
                        "wanda_projection_abs_dev_p95": _scalar_or_none(
                            projection.get("abs_dev_p95")
                        ),
                        "wanda_projection_exact_group_frac": _scalar_or_none(
                            projection.get("exact_group_frac")
                        ),
                        "wanda_projection_edit_frac": _scalar_or_none(
                            projection.get("edit_frac")
                        ),
                        "wanda_projection_abs_dev_p99": _scalar_or_none(
                            projection.get("abs_dev_p99")
                        ),
                        "wanda_projection_underfull_group_frac": _scalar_or_none(
                            projection.get("underfull_group_frac")
                        ),
                        "wanda_projection_overfull_group_frac": _scalar_or_none(
                            projection.get("overfull_group_frac")
                        ),
                        "wanda_projection_swap_trials": int(
                            projection.get("swap_trials") or 0
                        ),
                        "wanda_projection_swap_accepted": int(
                            projection.get("swap_accepted") or 0
                        ),
                        "wanda_projection_swap_accept_rate": _scalar_or_none(
                            projection.get("swap_accept_rate")
                        ),
                        "wanda_projection_swap_score_mode": projection.get(
                            "swap_score_mode"
                        ),
                        "wanda_projection_swap_beam_size": int(
                            projection.get("swap_beam_size") or 0
                        ),
                        "wanda_projection_swap_initial_score": _scalar_or_none(
                            projection.get("swap_initial_score")
                        ),
                        "wanda_projection_swap_final_score": _scalar_or_none(
                            projection.get("swap_final_score")
                        ),
                        "wanda_projection_swap_score_gain_sum": _scalar_or_none(
                            projection.get("swap_score_gain_sum")
                        ),
                        "d_transform_kind": projection.get("d_transform_kind"),
                        "d_transform_beta": _scalar_or_none(
                            projection.get("d_transform_beta")
                        ),
                        "d_transform_clip": _scalar_or_none(
                            projection.get("d_transform_clip")
                        ),
                        "d_transform_normalize": projection.get("d_transform_normalize"),
                        "d_transform_scale_min": _scalar_or_none(
                            projection.get("d_transform_scale_min")
                        ),
                        "d_transform_scale_p95": _scalar_or_none(
                            projection.get("d_transform_scale_p95")
                        ),
                        "d_transform_scale_max": _scalar_or_none(
                            projection.get("d_transform_scale_max")
                        ),
                        "d_transform_learn_steps": int(
                            projection.get("d_transform_learn_steps") or 0
                        ),
                        "d_transform_learn_down_proxy": projection.get(
                            "d_transform_learn_down_proxy"
                        ),
                        "d_transform_learn_up_proxy": projection.get(
                            "d_transform_learn_up_proxy"
                        ),
                        "d_transform_learn_block_size": int(
                            projection.get("d_transform_learn_block_size") or 0
                        ),
                        "d_transform_learn_tail_weight": _scalar_or_none(
                            projection.get("d_transform_learn_tail_weight")
                        ),
                        "d_transform_learn_peak_weight": _scalar_or_none(
                            projection.get("d_transform_learn_peak_weight")
                        ),
                        "d_transform_learn_schur_damp": _scalar_or_none(
                            projection.get("d_transform_learn_schur_damp")
                        ),
                        "d_transform_learn_loss_initial": _scalar_or_none(
                            projection.get("d_transform_learn_loss_initial")
                        ),
                        "d_transform_learn_loss_final": _scalar_or_none(
                            projection.get("d_transform_learn_loss_final")
                        ),
                        "d_transform_learn_down_loss_initial": _scalar_or_none(
                            projection.get("d_transform_learn_down_loss_initial")
                        ),
                        "d_transform_learn_down_loss_final": _scalar_or_none(
                            projection.get("d_transform_learn_down_loss_final")
                        ),
                        "d_transform_learn_up_loss_initial": _scalar_or_none(
                            projection.get("d_transform_learn_up_loss_initial")
                        ),
                        "d_transform_learn_up_loss_final": _scalar_or_none(
                            projection.get("d_transform_learn_up_loss_final")
                        ),
                    }
                )
            rows.extend(variant_rows)
            variant_results.append(
                {
                    "layer_index": int(layer_index),
                    "permutation": str(perm_cfg["name"]),
                    "kind": str(perm_cfg["kind"]),
                    "groups": list(selected_groups),
                    "perm_checksum": int(perm.detach().long().sum().item()),
                    "perm_first16": [int(x) for x in perm.detach().cpu()[:16].tolist()],
                    "wanda_projection": projection,
                    "invariance": invariance,
                    "compressed_vs_dense": compressed_vs_dense,
                    "collect_s": variant_collect_s,
                    "solve_s": variant_solve_s,
                    "module_rows": variant_rows,
                }
            )
            total_collect_s += variant_collect_s
            total_solve_s += variant_solve_s
            cleanup_memory()
            del dense_layer
    finally:
        _restore_ffn_state(
            layer,
            original_state,
            resolve_module=resolve_module,
            torch_module=torch_module,
        )
        del reference_layer

    return {
        "rows": rows,
        "variants": variant_results,
        "collect_s": total_collect_s,
        "solve_s": total_solve_s,
    }


def _run_permuted_group(
    *,
    layer: Any,
    reference_layer: Any,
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
    torch_module: Any,
    permutation_name: str,
) -> dict[str, Any]:
    wrappers: dict[str, Any] = {}
    target_inputs: dict[str, Any] = {}
    handles = []
    reference_handles = []
    use_qep = float(standalone_config.compression.qep_alpha) != 0.0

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
        if use_qep:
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
        with torch_module.no_grad():
            for sample in log.progress(
                samples,
                f"ffn perm collect {permutation_name} L{layer_index} G{group_index}",
                total=len(samples),
            ):
                target_inputs.clear()
                if use_qep:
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
        sync_device(torch_module.device(device))
    finally:
        for handle in handles:
            handle.remove()
        for handle in reference_handles:
            handle.remove()
    collect_s = time.perf_counter() - collect_start

    rows: list[dict[str, Any]] = []
    solve_start = time.perf_counter()
    kwargs = obr_kwargs(standalone_config)
    for relative_name, wrapper in wrappers.items():
        module = resolve_module(layer, relative_name)
        ref_module = resolve_module(reference_layer, relative_name)
        full_name = f"{layer_prefix}.{relative_name}"
        H = wrapper.H
        reference_weight = ref_module.weight.detach().float()
        module_start = time.perf_counter()
        backend_runner(wrapper, standalone_config.backend, **kwargs)
        sync_device(torch_module.device(device))
        method_s = time.perf_counter() - module_start
        compressed_weight = module.weight.detach().float()
        zero_loss = _h_loss(reference_weight, torch_module.zeros_like(reference_weight), H)
        loss = _h_loss(reference_weight, compressed_weight, H)
        sparsity = float((module.weight.detach() == 0).float().mean().item())
        rows.append(
            {
                "layer_index": int(layer_index),
                "group_index": int(group_index),
                "module": full_name,
                "relative_name": relative_name,
                "permutation": permutation_name,
                "backend": str(standalone_config.backend.name),
                "weights": dict(getattr(wrapper, "weight_spec", {}) or {}),
                "rows": int(module.weight.shape[0]),
                "columns": int(module.weight.shape[1]),
                "nsamples": int(wrapper.nsamples),
                "h_loss": float(loss),
                "h_loss_zero": float(zero_loss),
                "h_loss_norm": float(loss / max(zero_loss, torch_module.finfo(torch_module.float32).eps)),
                "sparsity": sparsity,
                "method_s": method_s,
                "collect_s": collect_s,
            }
        )
        wrapper.free()
    solve_s = time.perf_counter() - solve_start
    cleanup_memory()

    if profile_stdout:
        print(
            "FFN_PERM_ONE_GROUP "
            f"variant={permutation_name} group={group_index} modules={','.join(relative_names)} "
            f"collect_s={collect_s:.6f} solve_s={solve_s:.6f}",
            flush=True,
        )

    return {"collect_s": collect_s, "solve_s": solve_s, "rows": rows}


def _capture_ffn_state(*, layer: Any, resolve_module: Any, torch_module: Any) -> dict[str, dict[str, Any]]:
    state: dict[str, dict[str, Any]] = {}
    for name in FFN_MODULES:
        module = resolve_module(layer, name)
        entry = {"weight": module.weight.detach().clone()}
        bias = getattr(module, "bias", None)
        if bias is not None:
            entry["bias"] = bias.detach().clone()
        state[name] = entry
    return state


def _restore_ffn_state(
    layer: Any,
    state: dict[str, dict[str, Any]],
    *,
    resolve_module: Any,
    torch_module: Any,
) -> None:
    with torch_module.no_grad():
        for name, entry in state.items():
            module = resolve_module(layer, name)
            module.weight.copy_(entry["weight"].to(device=module.weight.device, dtype=module.weight.dtype))
            if "bias" in entry and getattr(module, "bias", None) is not None:
                module.bias.copy_(entry["bias"].to(device=module.bias.device, dtype=module.bias.dtype))


def _apply_ffn_permutation(
    layer: Any,
    perm: Any,
    *,
    resolve_module: Any,
    torch_module: Any,
) -> None:
    up = resolve_module(layer, "mlp.up_proj")
    gate = resolve_module(layer, "mlp.gate_proj")
    down = resolve_module(layer, "mlp.down_proj")
    perm = perm.to(device=up.weight.device)
    _validate_permutation_shapes(up, gate, down, perm)
    with torch_module.no_grad():
        up.weight.copy_(up.weight.index_select(0, perm))
        gate.weight.copy_(gate.weight.index_select(0, perm))
        down.weight.copy_(down.weight.index_select(1, perm.to(device=down.weight.device)))
        if getattr(up, "bias", None) is not None:
            up.bias.copy_(up.bias.index_select(0, perm))
        if getattr(gate, "bias", None) is not None:
            gate.bias.copy_(gate.bias.index_select(0, perm))


def _apply_ffn_hidden_scale(
    layer: Any,
    scale: Any,
    *,
    resolve_module: Any,
    torch_module: Any,
) -> None:
    up = resolve_module(layer, "mlp.up_proj")
    down = resolve_module(layer, "mlp.down_proj")
    if int(scale.numel()) != int(up.weight.shape[0]):
        raise ValueError(
            f"FFN hidden scale length mismatch: got {scale.numel()}, "
            f"expected {up.weight.shape[0]}."
        )
    with torch_module.no_grad():
        up_scale = scale.to(device=up.weight.device, dtype=up.weight.dtype).clamp_min(1.0e-12)
        down_scale = scale.to(device=down.weight.device, dtype=down.weight.dtype).clamp_min(1.0e-12)
        up.weight.mul_(up_scale[:, None])
        if getattr(up, "bias", None) is not None:
            up.bias.mul_(up_scale)
        down.weight.div_(down_scale[None, :])


def _validate_permutation_shapes(up: Any, gate: Any, down: Any, perm: Any) -> None:
    intermediate = int(up.weight.shape[0])
    if int(gate.weight.shape[0]) != intermediate:
        raise ValueError("FFN gate/up output dimensions do not match.")
    if int(down.weight.shape[1]) != intermediate:
        raise ValueError("FFN down input dimension does not match gate/up output dimension.")
    if int(perm.numel()) != intermediate:
        raise ValueError(f"Permutation length mismatch: got {perm.numel()}, expected {intermediate}.")


def _build_permutation(
    layer: Any,
    cfg: dict[str, Any],
    *,
    resolve_module: Any,
    torch_module: Any,
    context: dict[str, Any],
) -> Any:
    kind = str(cfg["kind"]).lower()
    down = resolve_module(layer, "mlp.down_proj")
    up = resolve_module(layer, "mlp.up_proj")
    gate = resolve_module(layer, "mlp.gate_proj")
    size = int(down.weight.shape[1])
    if kind == "identity":
        return torch_module.arange(size, dtype=torch_module.long, device=down.weight.device)
    if kind == "reverse":
        return torch_module.arange(size - 1, -1, -1, dtype=torch_module.long, device=down.weight.device)
    if kind == "random":
        seed = int(cfg.get("seed", 0))
        generator = torch_module.Generator(device="cpu")
        generator.manual_seed(seed)
        return torch_module.randperm(size, generator=generator).to(device=down.weight.device)
    if kind in {"down_col_norm_desc", "down_col_norm_balanced", "ffn_weight_norm_desc", "ffn_weight_norm_balanced"}:
        score = _permutation_score(
            kind,
            up=up,
            gate=gate,
            down=down,
            torch_module=torch_module,
        )
        order = torch_module.argsort(score, descending=True)
        if kind.endswith("_balanced"):
            order = _balanced_order(order, block_size=int(cfg.get("block_size", 8)), torch_module=torch_module)
        return order.to(device=down.weight.device)
    if kind in {
        "wanda_unstructured_desc",
        "wanda_unstructured_balanced",
        "wanda_unstruct_desc",
        "wanda_unstruct_balanced",
    }:
        score = context.get("down_wanda_keep_rate")
        if score is None:
            raise RuntimeError(
                f"Permutation kind {kind!r} requires down_proj Wanda unstructured context."
            )
        order = torch_module.argsort(score.to(device=down.weight.device), descending=True)
        if kind.endswith("_balanced"):
            order = _balanced_order(
                order,
                block_size=int(cfg.get("block_size", 8)),
                torch_module=torch_module,
            )
        return order.to(device=down.weight.device)
    if kind in {
        "wanda_unstructured_swap_hillclimb",
        "wanda_unstructured_swaps",
        "wanda_unstruct_swap_hillclimb",
        "wanda_unstruct_swaps",
        "wanda_unstructured_schur_beam_search",
        "wanda_unstructured_schur_beam",
        "wanda_unstruct_schur_beam_search",
        "wanda_unstruct_schur_beam",
        "wanda_unstructured_projection_beam_search",
        "wanda_unstructured_projection_beam",
        "wanda_unstruct_projection_beam_search",
        "wanda_unstruct_projection_beam",
        "wanda_unstruct_proj_beam",
    }:
        keep_mask = context.get("down_wanda_keep_mask")
        keep_rate = context.get("down_wanda_keep_rate")
        if keep_mask is None or keep_rate is None:
            raise RuntimeError(
                f"Permutation kind {kind!r} requires down_proj Wanda unstructured context."
            )
        base = torch_module.argsort(keep_rate.to(device=down.weight.device), descending=True)
        init = str(cfg.get("init", "balanced")).lower()
        if init == "identity":
            base = torch_module.arange(size, dtype=torch_module.long, device=down.weight.device)
        elif init == "random":
            generator = torch_module.Generator(device="cpu")
            generator.manual_seed(int(cfg.get("seed", 0)))
            base = torch_module.randperm(size, generator=generator).to(device=down.weight.device)
        elif init == "desc":
            pass
        elif init == "balanced":
            base = _balanced_order(
                base,
                block_size=int(cfg.get("block_size", 8)),
                torch_module=torch_module,
            )
        else:
            raise ValueError(f"Unsupported Wanda swap init: {init!r}")
        if "schur" in kind:
            down_weight = context.get("down_weight")
            down_hessian = context.get("down_hessian")
            if down_weight is None or down_hessian is None:
                raise RuntimeError(
                    f"Permutation kind {kind!r} requires down_proj Hessian context."
                )
            perm, stats = _wanda_schur_beam_swap_search(
                down_weight,
                down_hessian,
                base_perm=base,
                trials=int(cfg.get("trials", 5000)),
                seed=int(cfg.get("seed", 0)),
                beam_size=int(cfg.get("beam_size", 4)),
                score_mode=str(cfg.get("score_mode", "schur_block_gram")),
                score_rows=int(cfg.get("score_rows", 0)),
                swap_sampler=str(cfg.get("swap_sampler", cfg.get("sampler", "uniform"))),
                bad_group_topk=int(cfg.get("bad_group_topk", cfg.get("topk", 0))),
                bad_group_power=float(cfg.get("bad_group_power", 1.0)),
                prune_n=int(cfg.get("prune_n", context.get("prune_n", 4))),
                prune_m=int(cfg.get("prune_m", context.get("prune_m", 8))),
                damp=float(cfg.get("score_damp", 1.0e-4)),
                torch_module=torch_module,
            )
        elif "beam" in kind:
            perm, stats = _wanda_projection_beam_swap_search(
                keep_mask,
                base_perm=base,
                trials=int(cfg.get("trials", 100000)),
                seed=int(cfg.get("seed", 0)),
                beam_size=int(cfg.get("beam_size", 4)),
                expand_all=bool(cfg.get("expand_all", False)),
                torch_module=torch_module,
            )
        else:
            perm, stats = _wanda_projection_swap_hillclimb(
                keep_mask,
                base_perm=base,
                trials=int(cfg.get("trials", 20000)),
                seed=int(cfg.get("seed", 0)),
                torch_module=torch_module,
            )
        context.setdefault("swap_stats_by_name", {})[str(cfg["name"])] = stats
        return perm.to(device=down.weight.device)
    if kind in {
        "schur_group_swap_hillclimb",
        "schur_group_swaps",
        "schur_group_beam_search",
        "schur_group_beam",
        "direct_schur_group_swap_hillclimb",
        "direct_schur_group_swaps",
        "direct_schur_group_beam_search",
        "direct_schur_group_beam",
    }:
        down_weight = context.get("down_weight")
        down_hessian = context.get("down_hessian")
        if down_weight is None or down_hessian is None:
            raise RuntimeError(f"Permutation kind {kind!r} requires down_proj Hessian context.")
        base = _initial_schur_group_permutation(
            cfg,
            size=size,
            up=up,
            gate=gate,
            down=down,
            torch_module=torch_module,
            context=context,
        )
        perm, stats = _schur_group_beam_swap_search(
            down_weight,
            down_hessian,
            base_perm=base,
            trials=int(cfg.get("trials", 5000)),
            seed=int(cfg.get("seed", 0)),
            beam_size=int(cfg.get("beam_size", 4)),
            expand_all=bool(cfg.get("expand_all", False)),
            score_mode=str(cfg.get("score_mode", "schur_block_gram")),
            score_rows=int(cfg.get("score_rows", 0)),
            swap_sampler=str(cfg.get("swap_sampler", cfg.get("sampler", "uniform"))),
            bad_group_topk=int(cfg.get("bad_group_topk", cfg.get("topk", 0))),
            bad_group_power=float(cfg.get("bad_group_power", 1.0)),
            prune_n=int(cfg.get("prune_n", context.get("prune_n", 4))),
            prune_m=int(cfg.get("prune_m", context.get("prune_m", 8))),
            damp=float(cfg.get("score_damp", 1.0e-4)),
            torch_module=torch_module,
        )
        context.setdefault("swap_stats_by_name", {})[str(cfg["name"])] = stats
        return perm.to(device=down.weight.device)
    if kind in {
        "schur_group_softsort",
        "schur_group_softsort_search",
        "direct_schur_group_softsort",
        "direct_schur_group_softsort_search",
    }:
        down_weight = context.get("down_weight")
        down_hessian = context.get("down_hessian")
        if down_weight is None or down_hessian is None:
            raise RuntimeError(f"Permutation kind {kind!r} requires down_proj Hessian context.")
        base = _initial_schur_group_permutation(
            cfg,
            size=size,
            up=up,
            gate=gate,
            down=down,
            torch_module=torch_module,
            context=context,
        )
        perm, stats = _schur_group_softsort_search(
            down_weight,
            down_hessian,
            base_perm=base,
            steps=int(cfg.get("steps", 64)),
            seed=int(cfg.get("seed", 0)),
            lr=float(cfg.get("lr", 0.05)),
            tau_start=float(cfg.get("tau_start", cfg.get("tau", 1.0))),
            tau_end=float(cfg.get("tau_end", cfg.get("tau", 0.25))),
            score_span=float(cfg.get("score_span", 1.0)),
            window_blocks=int(cfg.get("window_blocks", 8)),
            windows_per_step=int(cfg.get("windows_per_step", 2)),
            window_sampler=str(cfg.get("window_sampler", cfg.get("sampler", "bad_group"))),
            bad_group_topk=int(cfg.get("bad_group_topk", cfg.get("topk", 128))),
            bad_group_power=float(cfg.get("bad_group_power", 1.0)),
            softmin_tau=float(cfg.get("softmin_tau", 0.0)),
            sinkhorn_iters=int(cfg.get("sinkhorn_iters", 0)),
            prune_n=int(cfg.get("prune_n", context.get("prune_n", 4))),
            prune_m=int(cfg.get("prune_m", context.get("prune_m", 8))),
            damp=float(cfg.get("score_damp", 1.0e-4)),
            torch_module=torch_module,
        )
        context.setdefault("swap_stats_by_name", {})[str(cfg["name"])] = stats
        return perm.to(device=down.weight.device)
    if kind in {
        "schur_group_transport",
        "schur_group_transport_search",
        "direct_schur_group_transport",
        "direct_schur_group_transport_search",
    }:
        down_weight = context.get("down_weight")
        down_hessian = context.get("down_hessian")
        if down_weight is None or down_hessian is None:
            raise RuntimeError(f"Permutation kind {kind!r} requires down_proj Hessian context.")
        base = _initial_schur_group_permutation(
            cfg,
            size=size,
            up=up,
            gate=gate,
            down=down,
            torch_module=torch_module,
            context=context,
        )
        perm, stats = _schur_group_transport_search(
            down_weight,
            down_hessian,
            base_perm=base,
            steps=int(cfg.get("steps", 128)),
            seed=int(cfg.get("seed", 0)),
            lr=float(cfg.get("lr", 0.05)),
            tau_start=float(cfg.get("tau_start", cfg.get("tau", 1.0))),
            tau_end=float(cfg.get("tau_end", cfg.get("tau", 0.25))),
            init_logit_gap=float(cfg.get("init_logit_gap", 4.0)),
            window_blocks=int(cfg.get("window_blocks", 8)),
            windows_per_step=int(cfg.get("windows_per_step", 4)),
            window_sampler=str(cfg.get("window_sampler", cfg.get("sampler", "bad_group"))),
            bad_group_topk=int(cfg.get("bad_group_topk", cfg.get("topk", 128))),
            bad_group_power=float(cfg.get("bad_group_power", 1.0)),
            sinkhorn_iters=int(cfg.get("sinkhorn_iters", 20)),
            hard_topk=int(cfg.get("hard_topk", 16)),
            normalize_pair_cost=bool(cfg.get("normalize_pair_cost", True)),
            prune_n=int(cfg.get("prune_n", context.get("prune_n", 4))),
            prune_m=int(cfg.get("prune_m", context.get("prune_m", 8))),
            damp=float(cfg.get("score_damp", 1.0e-4)),
            torch_module=torch_module,
        )
        context.setdefault("swap_stats_by_name", {})[str(cfg["name"])] = stats
        return perm.to(device=down.weight.device)
    raise ValueError(f"Unsupported FFN permutation kind: {kind!r}")


def _permutation_score(kind: str, *, up: Any, gate: Any, down: Any, torch_module: Any) -> Any:
    down_score = down.weight.detach().float().pow(2).sum(dim=0)
    if kind.startswith("down_col_norm"):
        return down_score
    up_score = up.weight.detach().float().pow(2).sum(dim=1)
    gate_score = gate.weight.detach().float().pow(2).sum(dim=1)
    return down_score + 0.5 * (up_score + gate_score)


def _initial_schur_group_permutation(
    cfg: dict[str, Any],
    *,
    size: int,
    up: Any,
    gate: Any,
    down: Any,
    torch_module: Any,
    context: dict[str, Any],
) -> Any:
    init = str(cfg.get("init", "identity")).lower()
    device = down.weight.device
    if init == "identity":
        return torch_module.arange(size, dtype=torch_module.long, device=device)
    if init == "random":
        generator = torch_module.Generator(device="cpu")
        generator.manual_seed(int(cfg.get("seed", 0)))
        return torch_module.randperm(size, generator=generator).to(device=device)
    if init in {
        "down_col_norm_desc",
        "down_norm_desc",
        "down_desc",
        "ffn_weight_norm_desc",
        "ffn_norm_desc",
    }:
        score_kind = "down_col_norm_desc" if init.startswith("down") else "ffn_weight_norm_desc"
        score = _permutation_score(
            score_kind,
            up=up,
            gate=gate,
            down=down,
            torch_module=torch_module,
        )
        return torch_module.argsort(score, descending=True).to(device=device)
    if init in {
        "down_col_norm_balanced",
        "down_norm_balanced",
        "down_balanced",
        "ffn_weight_norm_balanced",
        "ffn_norm_balanced",
    }:
        score_kind = "down_col_norm_balanced" if init.startswith("down") else "ffn_weight_norm_balanced"
        score = _permutation_score(
            score_kind,
            up=up,
            gate=gate,
            down=down,
            torch_module=torch_module,
        )
        order = torch_module.argsort(score, descending=True)
        return _balanced_order(
            order,
            block_size=int(cfg.get("block_size", 8)),
            torch_module=torch_module,
        ).to(device=device)
    if init in {"wanda_desc", "wanda_unstruct_desc", "wanda_balanced", "wanda_unstruct_balanced"}:
        keep_rate = context.get("down_wanda_keep_rate")
        if keep_rate is None:
            raise RuntimeError(
                f"Schur group permutation init {init!r} requires down_proj Wanda context."
            )
        order = torch_module.argsort(keep_rate.to(device=device), descending=True)
        if init.endswith("_balanced") or init == "wanda_balanced":
            order = _balanced_order(
                order,
                block_size=int(cfg.get("block_size", 8)),
                torch_module=torch_module,
            )
        return order.to(device=device)
    raise ValueError(f"Unsupported Schur group permutation init: {init!r}")


def _build_d_transform_scale(
    cfg: dict[str, Any],
    *,
    perm: Any,
    context: dict[str, Any],
    torch_module: Any,
) -> tuple[Any | None, dict[str, Any]]:
    raw = cfg.get("d_transform")
    if raw is None or raw is False:
        return None, {}
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("d_transform must be a mapping, true, or omitted.")

    kind = str(raw.get("kind") or raw.get("score") or "column_norm").lower()
    normalize = str(raw.get("normalize") or raw.get("norm") or "global_median").lower()
    beta = float(raw.get("beta", 0.5))
    clip = float(raw.get("clip", raw.get("max", 2.0)))
    group_size = int(raw.get("group_size", 64))
    if clip <= 0.0:
        raise ValueError(f"d_transform clip must be positive, got {clip}.")
    if group_size <= 0:
        raise ValueError(f"d_transform group_size must be positive, got {group_size}.")

    down_weight = context.get("down_weight")
    if down_weight is None:
        raise RuntimeError("d_transform requires down_proj weight context.")

    if kind in {"learned", "learned_quant", "learned_quant_proxy", "quant_proxy"}:
        return _learn_d_transform_scale(
            raw,
            perm=perm,
            context=context,
            torch_module=torch_module,
        )

    perm_cpu = perm.detach().to(device="cpu", dtype=torch_module.long)
    W = down_weight.detach().to(device="cpu", dtype=torch_module.float32).index_select(1, perm_cpu)
    score = W.pow(2).sum(dim=0).sqrt()

    if kind in {"column_norm", "col_norm", "down_col_norm", "l2"}:
        pass
    elif kind in {"h_aware", "haware", "column_norm_hessian", "col_norm_hessian"}:
        down_hessian = context.get("down_hessian")
        if down_hessian is None:
            raise RuntimeError(f"d_transform kind {kind!r} requires down_proj Hessian context.")
        h_diag = (
            down_hessian.detach()
            .to(device="cpu", dtype=torch_module.float32)
            .diagonal()
            .index_select(0, perm_cpu)
            .clamp_min(0.0)
            .sqrt()
        )
        score = score * h_diag
    else:
        raise ValueError(f"Unsupported d_transform kind: {kind!r}")

    score = score.clamp_min(1.0e-12)
    reference = _d_transform_reference(
        score,
        normalize=normalize,
        group_size=group_size,
        torch_module=torch_module,
    ).clamp_min(1.0e-12)
    scale = (score / reference).pow(beta).clamp(1.0 / clip, clip)
    scale = scale.to(dtype=torch_module.float32, device="cpu")
    quantiles = torch_module.quantile(
        scale,
        torch_module.tensor([0.05, 0.50, 0.95], dtype=scale.dtype, device=scale.device),
    )
    stats = {
        "d_transform_kind": str(kind),
        "d_transform_beta": float(beta),
        "d_transform_clip": float(clip),
        "d_transform_normalize": str(normalize),
        "d_transform_group_size": int(group_size),
        "d_transform_scale_min": float(scale.min().item()),
        "d_transform_scale_p05": float(quantiles[0].item()),
        "d_transform_scale_p50": float(quantiles[1].item()),
        "d_transform_scale_p95": float(quantiles[2].item()),
        "d_transform_scale_max": float(scale.max().item()),
        "d_transform_scale_mean": float(scale.mean().item()),
    }
    return scale, stats


def _d_transform_reference(
    score: Any,
    *,
    normalize: str,
    group_size: int,
    torch_module: Any,
) -> Any:
    if normalize in {"global", "global_median", "median"}:
        return score.median().expand_as(score)
    if normalize in {"g64", "group64", "group_median", "local_median"}:
        return _blockwise_median_reference(
            score,
            block_size=int(group_size),
            torch_module=torch_module,
        )
    if normalize in {"block8", "nm8", "eight", "8"}:
        return _blockwise_median_reference(score, block_size=8, torch_module=torch_module)
    raise ValueError(f"Unsupported d_transform normalize mode: {normalize!r}")


def _blockwise_median_reference(score: Any, *, block_size: int, torch_module: Any) -> Any:
    reference = torch_module.empty_like(score)
    for start in range(0, int(score.numel()), max(1, int(block_size))):
        end = min(int(score.numel()), start + max(1, int(block_size)))
        reference[start:end] = score[start:end].median()
    return reference


def _learn_d_transform_scale(
    raw: dict[str, Any],
    *,
    perm: Any,
    context: dict[str, Any],
    torch_module: Any,
) -> tuple[Any, dict[str, Any]]:
    down_weight = context.get("down_weight")
    up_weight = context.get("up_weight")
    down_hessian = context.get("down_hessian")
    if down_weight is None or up_weight is None or down_hessian is None:
        raise RuntimeError("learned d_transform requires down_weight, up_weight, and down_hessian context.")

    steps = int(raw.get("steps", 80))
    lr = float(raw.get("lr", 0.03))
    clip = float(raw.get("clip", raw.get("max", 2.0)))
    group_size = int(raw.get("group_size", 64))
    prune_n = int(raw.get("prune_n", context.get("prune_n", 4)))
    prune_m = int(raw.get("prune_m", context.get("prune_m", 8)))
    up_weight_factor = float(raw.get("up_weight", raw.get("lambda_up", 0.5)))
    reg_weight = float(raw.get("reg", raw.get("log_d_reg", 0.005)))
    down_proxy = str(raw.get("down_proxy", raw.get("proxy", "diag"))).lower()
    up_proxy = str(raw.get("up_proxy", raw.get("up_loss", "weight"))).lower()
    block_size = int(raw.get("block_size", group_size))
    tail_weight = float(raw.get("tail_weight", raw.get("block_tail_weight", 0.0)))
    peak_weight = float(raw.get("peak_weight", raw.get("group_peak_weight", 0.0)))
    schur_damp = float(raw.get("schur_damp", raw.get("score_damp", 1.0e-4)))
    if steps < 0:
        raise ValueError(f"learned d_transform steps must be non-negative, got {steps}.")
    if lr <= 0.0:
        raise ValueError(f"learned d_transform lr must be positive, got {lr}.")
    if clip <= 1.0:
        raise ValueError(f"learned d_transform clip must be > 1, got {clip}.")
    if group_size <= 0:
        raise ValueError(f"learned d_transform group_size must be positive, got {group_size}.")
    if block_size <= 0:
        raise ValueError(f"learned d_transform block_size must be positive, got {block_size}.")
    if down_proxy not in {
        "diag",
        "diagonal",
        "block",
        "block_diag",
        "block64",
        "block64_schur8",
        "block_schur8",
        "schur8",
    }:
        raise ValueError(f"Unsupported learned d_transform down_proxy: {down_proxy!r}.")
    if up_proxy in {"plain", "weight", "weights", "diag", "diagonal", "mse"}:
        up_proxy = "weight"
    elif up_proxy in {
        "sens",
        "sensitivity",
        "sensitive",
        "gate_sens",
        "gate_sensitivity",
        "ffn_sens",
        "ffn_sensitivity",
    }:
        up_proxy = "sensitivity"
    else:
        raise ValueError(f"Unsupported learned d_transform up_proxy: {up_proxy!r}.")
    if tail_weight < 0.0:
        raise ValueError(f"learned d_transform tail_weight must be non-negative, got {tail_weight}.")
    if peak_weight < 0.0:
        raise ValueError(f"learned d_transform peak_weight must be non-negative, got {peak_weight}.")
    if schur_damp < 0.0:
        raise ValueError(f"learned d_transform schur_damp must be non-negative, got {schur_damp}.")

    init_raw = raw.get("init")
    if init_raw is None:
        init_raw = {
            "kind": "column_norm",
            "beta": float(raw.get("init_beta", raw.get("beta", 0.75))),
            "clip": clip,
            "normalize": str(raw.get("init_normalize", raw.get("normalize", "g64"))),
            "group_size": group_size,
        }
    elif not isinstance(init_raw, dict):
        raise ValueError("learned d_transform init must be a mapping when provided.")
    init_raw = dict(init_raw)
    init_raw.setdefault("clip", clip)
    init_raw.setdefault("group_size", group_size)
    init_scale, init_stats = _build_d_transform_scale(
        {"d_transform": init_raw},
        perm=perm,
        context=context,
        torch_module=torch_module,
    )
    if init_scale is None:
        init_scale = torch_module.ones(
            int(perm.numel()),
            dtype=torch_module.float32,
            device="cpu",
        )

    learn_device = str(
        raw.get(
            "device",
            "cuda" if getattr(torch_module, "cuda", None) is not None and torch_module.cuda.is_available() else "cpu",
        )
    )
    perm_cpu = perm.detach().to(device="cpu", dtype=torch_module.long)
    W_down = (
        down_weight.detach()
        .to(device="cpu", dtype=torch_module.float32)
        .index_select(1, perm_cpu)
        .to(device=learn_device)
    )
    W_up = (
        up_weight.detach()
        .to(device="cpu", dtype=torch_module.float32)
        .index_select(0, perm_cpu)
        .to(device=learn_device)
    )
    h_down_diag = (
        down_hessian.detach()
        .to(device="cpu", dtype=torch_module.float32)
        .diagonal()
        .index_select(0, perm_cpu)
        .clamp_min(1.0e-8)
        .to(device=learn_device)
    )
    h_down_diag = h_down_diag / h_down_diag.mean().clamp_min(1.0e-8)
    H_down = None
    if down_proxy in {"block", "block_diag", "block64", "block64_schur8", "block_schur8", "schur8"}:
        H_down = (
            down_hessian.detach()
            .to(device="cpu", dtype=torch_module.float32)
            .index_select(0, perm_cpu)
            .index_select(1, perm_cpu)
            .to(device=learn_device)
        )
        h_mean = H_down.diagonal().mean().clamp_min(1.0e-8)
        H_down = H_down / h_mean
    gate_sensitivity = None
    if up_proxy == "sensitivity":
        gate_mean_sq = context.get("gate_act_mean_sq")
        if gate_mean_sq is None:
            raise RuntimeError("learned d_transform up_proxy='sensitivity' requires gate activation statistics.")
        gate_sensitivity = (
            gate_mean_sq.detach()
            .to(device="cpu", dtype=torch_module.float32)
            .index_select(0, perm_cpu)
            .clamp_min(1.0e-12)
            .to(device=learn_device)
        )
        gate_sensitivity = gate_sensitivity / gate_sensitivity.mean().clamp_min(1.0e-12)

    max_log = float(math.log(clip))
    init_log = init_scale.detach().to(device=learn_device, dtype=torch_module.float32).clamp(
        1.0 / clip,
        clip,
    ).log()
    init_unit = (init_log / max_log).clamp(-0.999, 0.999)
    raw_param = torch_module.atanh(init_unit).detach().clone().requires_grad_(True)
    optimizer = torch_module.optim.Adam([raw_param], lr=lr)

    def current_log_d() -> Any:
        return max_log * torch_module.tanh(raw_param)

    with torch_module.enable_grad():
        with torch_module.no_grad():
            log_d0 = current_log_d()
            down0 = _d_transform_down_proxy_loss(
                W_down,
                h_down_diag,
                log_d0,
                H_down=H_down,
                down_proxy=down_proxy,
                block_size=block_size,
                tail_weight=tail_weight,
                peak_weight=peak_weight,
                schur_damp=schur_damp,
                group_size=group_size,
                prune_n=prune_n,
                prune_m=prune_m,
                torch_module=torch_module,
            ).detach().clamp_min(1.0e-12)
            up0 = _d_transform_up_proxy_loss(
                W_up,
                log_d0,
                up_proxy=up_proxy,
                W_down_sensitivity=W_down,
                gate_sensitivity=gate_sensitivity,
                group_size=group_size,
                prune_n=prune_n,
                prune_m=prune_m,
                torch_module=torch_module,
            ).detach().clamp_min(1.0e-12)
            total0 = 1.0 + up_weight_factor + reg_weight * float(
                (log_d0 - init_log).pow(2).mean().item()
            )

        final_down = down0
        final_up = up0
        final_total = torch_module.tensor(float(total0), device=learn_device)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            log_d = current_log_d()
            down_loss = _d_transform_down_proxy_loss(
                W_down,
                h_down_diag,
                log_d,
                H_down=H_down,
                down_proxy=down_proxy,
                block_size=block_size,
                tail_weight=tail_weight,
                peak_weight=peak_weight,
                schur_damp=schur_damp,
                group_size=group_size,
                prune_n=prune_n,
                prune_m=prune_m,
                torch_module=torch_module,
            )
            up_loss = _d_transform_up_proxy_loss(
                W_up,
                log_d,
                up_proxy=up_proxy,
                W_down_sensitivity=W_down,
                gate_sensitivity=gate_sensitivity,
                group_size=group_size,
                prune_n=prune_n,
                prune_m=prune_m,
                torch_module=torch_module,
            )
            reg = (log_d - init_log).pow(2).mean()
            loss = down_loss / down0 + up_weight_factor * (up_loss / up0) + reg_weight * reg
            loss.backward()
            optimizer.step()
            final_down = down_loss.detach()
            final_up = up_loss.detach()
            final_total = loss.detach()

    with torch_module.no_grad():
        scale = current_log_d().detach().exp().to(device="cpu", dtype=torch_module.float32)
    quantiles = torch_module.quantile(
        scale,
        torch_module.tensor([0.05, 0.50, 0.95], dtype=scale.dtype, device=scale.device),
    )
    stats = {
        "d_transform_kind": "learned_quant_proxy",
        "d_transform_beta": _scalar_or_none(init_stats.get("d_transform_beta")),
        "d_transform_clip": float(clip),
        "d_transform_normalize": f"learned_from_{init_stats.get('d_transform_normalize', 'custom')}",
        "d_transform_group_size": int(group_size),
        "d_transform_scale_min": float(scale.min().item()),
        "d_transform_scale_p05": float(quantiles[0].item()),
        "d_transform_scale_p50": float(quantiles[1].item()),
        "d_transform_scale_p95": float(quantiles[2].item()),
        "d_transform_scale_max": float(scale.max().item()),
        "d_transform_scale_mean": float(scale.mean().item()),
        "d_transform_learn_steps": int(steps),
        "d_transform_learn_lr": float(lr),
        "d_transform_learn_up_weight": float(up_weight_factor),
        "d_transform_learn_reg": float(reg_weight),
        "d_transform_learn_down_proxy": str(down_proxy),
        "d_transform_learn_up_proxy": str(up_proxy),
        "d_transform_learn_block_size": int(block_size),
        "d_transform_learn_tail_weight": float(tail_weight),
        "d_transform_learn_peak_weight": float(peak_weight),
        "d_transform_learn_schur_damp": float(schur_damp),
        "d_transform_learn_loss_initial": float(total0),
        "d_transform_learn_loss_final": float(final_total.detach().cpu().item()),
        "d_transform_learn_down_loss_initial": float(down0.detach().cpu().item()),
        "d_transform_learn_down_loss_final": float(final_down.detach().cpu().item()),
        "d_transform_learn_up_loss_initial": float(up0.detach().cpu().item()),
        "d_transform_learn_up_loss_final": float(final_up.detach().cpu().item()),
    }
    return scale, stats


def _d_transform_down_proxy_loss(
    W_down: Any,
    h_diag: Any,
    log_d: Any,
    *,
    H_down: Any | None = None,
    down_proxy: str = "diag",
    block_size: int = 64,
    tail_weight: float = 0.0,
    peak_weight: float = 0.0,
    schur_damp: float = 1.0e-4,
    group_size: int,
    prune_n: int,
    prune_m: int,
    torch_module: Any,
) -> Any:
    d = log_d.exp()
    transformed = W_down / d.reshape(1, -1).clamp_min(1.0e-12)
    col_weight = (h_diag * d.pow(2)).clamp_min(1.0e-8)
    col_weight = col_weight / col_weight.mean().clamp_min(1.0e-8)
    if down_proxy in {"block", "block_diag", "block64", "block64_schur8", "block_schur8", "schur8"}:
        if H_down is None:
            raise RuntimeError("block learned d_transform down proxy requires H_down.")
        mask_mode = "schur8" if down_proxy in {"block64_schur8", "block_schur8", "schur8"} else "topk"
        return _sparse_group_quant_block_loss(
            transformed,
            H_down,
            d,
            col_weight=col_weight,
            mask_mode=mask_mode,
            block_size=block_size,
            tail_weight=tail_weight,
            peak_weight=peak_weight,
            schur_damp=schur_damp,
            group_size=group_size,
            prune_n=prune_n,
            prune_m=prune_m,
            torch_module=torch_module,
        )
    return _sparse_group_quant_diag_loss(
        transformed,
        col_weight,
        group_size=group_size,
        prune_n=prune_n,
        prune_m=prune_m,
        torch_module=torch_module,
    )


def _d_transform_up_proxy_loss(
    W_up: Any,
    log_d: Any,
    *,
    up_proxy: str = "weight",
    W_down_sensitivity: Any | None = None,
    gate_sensitivity: Any | None = None,
    group_size: int,
    prune_n: int,
    prune_m: int,
    torch_module: Any,
) -> Any:
    d = log_d.exp()
    transformed = W_up * d.reshape(-1, 1)
    if str(up_proxy) == "sensitivity":
        if W_down_sensitivity is None or gate_sensitivity is None:
            raise RuntimeError("up_proxy='sensitivity' requires W_down_sensitivity and gate_sensitivity.")
        down_transformed = W_down_sensitivity.to(
            device=W_up.device,
            dtype=W_up.dtype,
        ) / d.reshape(1, -1).clamp_min(1.0e-12)
        row_weight = gate_sensitivity.to(device=W_up.device, dtype=W_up.dtype)
        row_weight = row_weight * down_transformed.pow(2).sum(dim=0).clamp_min(1.0e-12)
        row_weight = row_weight / row_weight.mean().clamp_min(1.0e-12)
        return _sparse_group_quant_row_loss(
            transformed,
            row_weight,
            group_size=group_size,
            prune_n=prune_n,
            prune_m=prune_m,
            torch_module=torch_module,
        )
    return _sparse_group_quant_diag_loss(
        transformed,
        None,
        group_size=group_size,
        prune_n=prune_n,
        prune_m=prune_m,
        torch_module=torch_module,
    )


def _sparse_group_quant_diag_loss(
    W: Any,
    col_weight: Any | None,
    *,
    group_size: int,
    prune_n: int,
    prune_m: int,
    torch_module: Any,
) -> Any:
    if col_weight is None:
        weight = 1.0
    else:
        weight = col_weight.reshape(1, -1).to(device=W.device, dtype=W.dtype)
    masked = _proxy_nm_masked_weight(
        W,
        col_weight=col_weight,
        prune_n=prune_n,
        prune_m=prune_m,
        torch_module=torch_module,
    )
    quantized = _proxy_group_quantize(masked, group_size=group_size, torch_module=torch_module)
    error = quantized - W
    return (error.pow(2) * weight).mean()


def _sparse_group_quant_row_loss(
    W: Any,
    row_weight: Any,
    *,
    group_size: int,
    prune_n: int,
    prune_m: int,
    torch_module: Any,
) -> Any:
    masked = _proxy_nm_masked_weight(
        W,
        col_weight=None,
        prune_n=prune_n,
        prune_m=prune_m,
        torch_module=torch_module,
    )
    quantized = _proxy_group_quantize(masked, group_size=group_size, torch_module=torch_module)
    error = quantized - W
    weight = row_weight.reshape(-1).to(device=W.device, dtype=W.dtype)
    weight = weight / weight.mean().clamp_min(1.0e-12)
    return (error.pow(2).mean(dim=1) * weight).mean()


def _sparse_group_quant_block_loss(
    W: Any,
    H: Any,
    d: Any,
    *,
    col_weight: Any,
    mask_mode: str,
    block_size: int,
    tail_weight: float,
    peak_weight: float,
    schur_damp: float,
    group_size: int,
    prune_n: int,
    prune_m: int,
    torch_module: Any,
) -> Any:
    if str(mask_mode) == "schur8":
        masked = _proxy_nm_schur_masked_weight(
            W,
            H,
            d,
            prune_n=prune_n,
            prune_m=prune_m,
            damp=schur_damp,
            torch_module=torch_module,
        )
    else:
        masked = _proxy_nm_masked_weight(
            W,
            col_weight=col_weight,
            prune_n=prune_n,
            prune_m=prune_m,
            torch_module=torch_module,
        )
    quantized = _proxy_group_quantize(masked, group_size=group_size, torch_module=torch_module)
    error = quantized - W
    rows, columns = int(error.shape[0]), int(error.shape[1])
    block_losses = []
    for start in range(0, columns, max(1, int(block_size))):
        end = min(columns, start + max(1, int(block_size)))
        width = max(1, end - start)
        err_block = error[:, start:end]
        d_block = d[start:end].to(device=error.device, dtype=error.dtype)
        h_block = H[start:end, start:end].to(device=error.device, dtype=error.dtype)
        h_transformed = h_block * d_block.reshape(-1, 1) * d_block.reshape(1, -1)
        loss = 0.5 * (err_block.matmul(h_transformed) * err_block).sum()
        block_losses.append(loss / float(max(1, rows * width)))
    if not block_losses:
        return error.pow(2).mean()
    losses = torch_module.stack(block_losses)
    objective = losses.mean()
    if tail_weight > 0.0 and int(losses.numel()) > 1:
        objective = objective + float(tail_weight) * torch_module.quantile(losses, 0.95)
    if peak_weight > 0.0:
        peak = _group_peakiness_loss(
            W,
            group_size=group_size,
            torch_module=torch_module,
        )
        objective = objective * (1.0 + float(peak_weight) * peak)
    return objective


def _group_peakiness_loss(
    W: Any,
    *,
    group_size: int,
    torch_module: Any,
) -> Any:
    rows, columns = int(W.shape[0]), int(W.shape[1])
    group_size = max(1, int(group_size))
    usable = (columns // group_size) * group_size
    if rows <= 0 or usable <= 0:
        return W.new_zeros(())
    grouped = W[:, :usable].abs().reshape(rows, usable // group_size, group_size)
    rms = grouped.pow(2).mean(dim=-1).sqrt().clamp_min(1.0e-8)
    peak = grouped.amax(dim=-1).clamp_min(1.0e-8)
    return (peak / rms).log().mean()


def _proxy_nm_schur_masked_weight(
    W: Any,
    H: Any,
    d: Any,
    *,
    prune_n: int,
    prune_m: int,
    damp: float,
    torch_module: Any,
) -> Any:
    if prune_n <= 0:
        return torch_module.zeros_like(W)
    if prune_m <= 0 or prune_n >= prune_m:
        return W
    rows, columns = int(W.shape[0]), int(W.shape[1])
    usable = (columns // prune_m) * prune_m
    if usable <= 0:
        return W

    keep_idx, pruned_idx = _nm_retain_candidate_indices(
        retain_n=int(prune_n),
        prune_m=int(prune_m),
        device=W.device,
        torch_module=torch_module,
    )
    candidate_count = int(keep_idx.shape[0])
    mask_main = torch_module.empty_like(W[:, :usable])
    W_select = W.detach()
    H_select = H.detach().to(device=W.device, dtype=W.dtype)
    d_select = d.detach().to(device=W.device, dtype=W.dtype)
    with torch_module.no_grad():
        for start in range(0, usable, int(prune_m)):
            end = start + int(prune_m)
            W_block = W_select[:, start:end]
            d_block = d_select[start:end]
            H_block = H_select[start:end, start:end]
            H_transformed = H_block * d_block.reshape(-1, 1) * d_block.reshape(1, -1)
            kernels = _schur_candidate_kernels(
                H_transformed,
                keep_idx=keep_idx,
                pruned_idx=pruned_idx,
                damp=float(damp),
                torch_module=torch_module,
            )
            gathered = torch_module.gather(
                W_block.unsqueeze(0).expand(candidate_count, -1, -1),
                -1,
                pruned_idx[:, None, :].expand(-1, rows, -1),
            )
            scores = torch_module.einsum("cri,cij,crj->cr", gathered, kernels, gathered)
            best = scores.argmin(dim=0)
            row_keep = keep_idx.index_select(0, best)
            mask = torch_module.zeros(
                (rows, int(prune_m)),
                dtype=W.dtype,
                device=W.device,
            )
            mask.scatter_(1, row_keep, 1.0)
            mask_main[:, start:end] = mask
    masked_main = W[:, :usable] * mask_main
    if usable < columns:
        return torch_module.cat([masked_main, W[:, usable:]], dim=1)
    return masked_main


def _nm_retain_candidate_indices(
    *,
    retain_n: int,
    prune_m: int,
    device: Any,
    torch_module: Any,
) -> tuple[Any, Any]:
    retain_n = int(max(0, min(int(retain_n), int(prune_m))))
    prune_m = int(prune_m)
    choices = list(combinations(range(prune_m), retain_n))
    keep_idx = torch_module.tensor(choices, dtype=torch_module.long, device=device)
    all_cols = set(range(prune_m))
    pruned = [sorted(all_cols - set(choice)) for choice in choices]
    pruned_idx = torch_module.tensor(pruned, dtype=torch_module.long, device=device)
    return keep_idx, pruned_idx


def _proxy_nm_masked_weight(
    W: Any,
    *,
    col_weight: Any | None,
    prune_n: int,
    prune_m: int,
    torch_module: Any,
) -> Any:
    if prune_n <= 0:
        return torch_module.zeros_like(W)
    if prune_m <= 0 or prune_n >= prune_m:
        return W
    rows, columns = int(W.shape[0]), int(W.shape[1])
    usable = (columns // prune_m) * prune_m
    if usable <= 0:
        return W
    if col_weight is None:
        importance = W[:, :usable].abs()
    else:
        importance = W[:, :usable].abs() * col_weight[:usable].to(
            device=W.device,
            dtype=W.dtype,
        ).sqrt().reshape(1, -1)
    block_importance = importance.reshape(rows, usable // prune_m, prune_m)
    keep = torch_module.topk(
        block_importance,
        k=min(prune_n, prune_m),
        dim=-1,
        largest=True,
    ).indices
    block_mask = torch_module.zeros_like(block_importance)
    block_mask.scatter_(-1, keep, 1.0)
    masked_main = W[:, :usable] * block_mask.reshape(rows, usable)
    if usable < columns:
        return torch_module.cat([masked_main, W[:, usable:]], dim=1)
    return masked_main


def _proxy_group_quantize(W: Any, *, group_size: int, torch_module: Any) -> Any:
    rows, columns = int(W.shape[0]), int(W.shape[1])
    usable = (columns // group_size) * group_size
    if usable <= 0:
        return W
    qmax = 7.0
    main = W[:, :usable].reshape(rows, usable // group_size, group_size)
    scale = main.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) / qmax
    codes = torch_module.round(main / scale).clamp(-qmax, qmax).detach()
    quantized_main = (scale * codes).reshape(rows, usable)
    if usable < columns:
        tail = W[:, usable:]
        tail_scale = tail.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) / qmax
        tail_codes = torch_module.round(tail / tail_scale).clamp(-qmax, qmax).detach()
        return torch_module.cat([quantized_main, tail_scale * tail_codes], dim=1)
    return quantized_main


def _build_permutation_context(
    *,
    layer: Any,
    layer_index: int,
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    permutations: list[dict[str, Any]],
    standalone_config: Any,
    wrapper_cls: Any,
    resolve_module: Any,
    forward_layer_sample: Any,
    sync_device: Any,
    torch_module: Any,
) -> dict[str, Any]:
    kinds = {str(item.get("kind") or "").lower() for item in permutations}
    needs_d_transform = any(bool(item.get("d_transform")) for item in permutations)
    needs_wanda = any(kind.startswith("wanda_unstruct") for kind in kinds)
    needs_down_hessian = any("schur" in kind for kind in kinds) or needs_d_transform
    needs_up_sensitivity = any(
        _d_transform_needs_up_sensitivity(item.get("d_transform"))
        for item in permutations
    )
    if not needs_wanda and not needs_down_hessian:
        return {}

    down_stats = _collect_down_statistics(
        layer=layer,
        layer_index=layer_index,
        samples=samples,
        decoder_parent=decoder_parent,
        device=device,
        include_hessian=needs_down_hessian,
        include_ffn_sensitivity=needs_up_sensitivity,
        wrapper_cls=wrapper_cls,
        resolve_module=resolve_module,
        forward_layer_sample=forward_layer_sample,
        sync_device=sync_device,
        torch_module=torch_module,
    )
    down = resolve_module(layer, "mlp.down_proj")
    up = resolve_module(layer, "mlp.up_proj")
    context = {
        "prune_n": int(getattr(standalone_config.compression, "prune_n", 4)),
        "prune_m": int(getattr(standalone_config.compression, "prune_m", 8)),
    }
    scaler_row = down_stats["scaler_row"]
    if needs_wanda:
        sparsity_ratio = getattr(standalone_config.compression, "sparsity_ratio", None)
        if sparsity_ratio is None:
            sparsity_ratio = 0.5
        keep_mask, keep_rate = _wanda_unstructured_keep_mask(
            down.weight.detach(),
            scaler_row,
            sparsity_ratio=float(sparsity_ratio),
            torch_module=torch_module,
        )
        context.update(
            {
                "down_wanda_scaler_row": scaler_row.detach(),
                "down_wanda_keep_mask": keep_mask.detach(),
                "down_wanda_keep_rate": keep_rate.detach(),
                "down_wanda_sparsity_ratio": float(sparsity_ratio),
            }
        )
    if needs_down_hessian:
        context.update(
            {
                "down_weight": down.weight.detach().float().cpu(),
                "up_weight": up.weight.detach().float().cpu(),
                "down_hessian": down_stats["hessian"],
            }
        )
    if needs_up_sensitivity:
        gate_act_mean_sq = down_stats.get("gate_act_mean_sq")
        up_out_mean_sq = down_stats.get("up_out_mean_sq")
        if gate_act_mean_sq is not None:
            context["gate_act_mean_sq"] = gate_act_mean_sq
        if up_out_mean_sq is not None:
            context["up_out_mean_sq"] = up_out_mean_sq
    return context


def _d_transform_needs_up_sensitivity(raw: Any) -> bool:
    if not isinstance(raw, dict):
        return False
    kind = str(raw.get("kind") or raw.get("score") or "column_norm").lower()
    if kind not in {"learned", "learned_quant", "learned_quant_proxy", "quant_proxy"}:
        return False
    up_proxy = str(raw.get("up_proxy", raw.get("up_loss", "weight"))).lower()
    return up_proxy in {
        "sens",
        "sensitivity",
        "sensitive",
        "gate_sens",
        "gate_sensitivity",
        "ffn_sens",
        "ffn_sensitivity",
    }


def _collect_down_statistics(
    *,
    layer: Any,
    layer_index: int,
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    include_hessian: bool,
    include_ffn_sensitivity: bool,
    wrapper_cls: Any,
    resolve_module: Any,
    forward_layer_sample: Any,
    sync_device: Any,
    torch_module: Any,
) -> Any:
    down = resolve_module(layer, "mlp.down_proj")
    wrapper = wrapper_cls(down)
    up_sq_sum = None
    gate_sq_sum = None
    up_token_count = 0
    gate_token_count = 0

    def _first_tensor(value: Any) -> Any:
        if isinstance(value, (tuple, list)):
            if not value:
                return None
            return value[0]
        return value

    def _sum_last_dim_square(value: Any) -> tuple[Any, int]:
        flat = value.detach().float().reshape(-1, int(value.shape[-1]))
        return flat.pow(2).sum(dim=0).detach().cpu(), int(flat.shape[0])

    mlp = getattr(layer, "mlp", None)
    act_fn = getattr(mlp, "act_fn", None)

    def _add_batch(_module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs:
            return
        wrapper.add_batch(
            inputs[0].detach(),
            output.detach() if hasattr(output, "detach") else output,
        )

    def _add_up_stats(_module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        nonlocal up_sq_sum, up_token_count
        value = _first_tensor(output)
        if value is None:
            return
        current, tokens = _sum_last_dim_square(value)
        up_sq_sum = current if up_sq_sum is None else up_sq_sum + current
        up_token_count += tokens

    def _add_gate_stats(_module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        nonlocal gate_sq_sum, gate_token_count
        value = _first_tensor(output)
        if value is None:
            return
        activated = act_fn(value) if callable(act_fn) else value
        current, tokens = _sum_last_dim_square(activated)
        gate_sq_sum = current if gate_sq_sum is None else gate_sq_sum + current
        gate_token_count += tokens

    handles = [down.register_forward_hook(_add_batch)]
    if include_ffn_sensitivity:
        up = resolve_module(layer, "mlp.up_proj")
        gate = resolve_module(layer, "mlp.gate_proj")
        handles.append(up.register_forward_hook(_add_up_stats))
        handles.append(gate.register_forward_hook(_add_gate_stats))
    try:
        with torch_module.no_grad():
            for sample in log.progress(
                samples,
                f"ffn perm collect down stats L{layer_index} down_proj",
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
        stats = {"scaler_row": wrapper.scaler_row.detach().clone()}
        if include_hessian:
            stats["hessian"] = wrapper.H.detach().float().cpu().clone()
        if include_ffn_sensitivity:
            if gate_sq_sum is not None and gate_token_count > 0:
                stats["gate_act_mean_sq"] = (gate_sq_sum / float(gate_token_count)).float().cpu()
            if up_sq_sum is not None and up_token_count > 0:
                stats["up_out_mean_sq"] = (up_sq_sum / float(up_token_count)).float().cpu()
        return stats
    finally:
        for handle in handles:
            handle.remove()
        wrapper.free()


def _wanda_unstructured_keep_mask(
    weight: Any,
    scaler_row: Any,
    *,
    sparsity_ratio: float,
    torch_module: Any,
) -> tuple[Any, Any]:
    W = weight.detach().float()
    activation = torch_module.sqrt(scaler_row.detach().float().reshape(1, -1).clamp_min(0.0))
    metric = W.abs() * activation
    columns = int(metric.shape[1])
    prune_count = int(columns * float(sparsity_ratio))
    retain_count = max(1, min(columns, columns - prune_count))
    retained = torch_module.topk(metric, retain_count, dim=1, largest=True).indices
    keep_mask = torch_module.zeros_like(metric, dtype=torch_module.bool)
    keep_mask.scatter_(1, retained, True)
    keep_rate = keep_mask.float().mean(dim=0)
    return keep_mask, keep_rate


def _wanda_projection_metrics(keep_mask: Any, *, perm: Any, torch_module: Any) -> dict[str, Any]:
    if keep_mask is None:
        return {}
    columns = int(keep_mask.shape[1])
    block_count = columns // 8
    usable = block_count * 8
    if usable <= 0:
        return {}
    perm_cpu = perm.detach().to(device=keep_mask.device)
    projected = keep_mask[:, perm_cpu[:usable]].reshape(int(keep_mask.shape[0]), block_count, 8)
    counts = projected.float().sum(dim=-1)
    abs_dev = (counts - 4.0).abs()
    row_abs_dev = abs_dev.mean(dim=1)
    row_exact = (counts == 4).float().mean(dim=1)
    return {
        "abs_dev_mean": float(abs_dev.mean().item()),
        "abs_dev_p50": float(torch_module.quantile(abs_dev.reshape(-1), 0.50).item()),
        "abs_dev_p90": float(torch_module.quantile(abs_dev.reshape(-1), 0.90).item()),
        "abs_dev_p95": float(torch_module.quantile(abs_dev.reshape(-1), 0.95).item()),
        "abs_dev_p99": float(torch_module.quantile(abs_dev.reshape(-1), 0.99).item()),
        "abs_dev_max": float(abs_dev.max().item()),
        "edit_frac": float((abs_dev / 8.0).mean().item()),
        "exact_group_frac": float((counts == 4).float().mean().item()),
        "underfull_group_frac": float((counts < 4).float().mean().item()),
        "overfull_group_frac": float((counts > 4).float().mean().item()),
        "row_abs_dev_mean_p50": float(torch_module.quantile(row_abs_dev, 0.50).item()),
        "row_abs_dev_mean_p95": float(torch_module.quantile(row_abs_dev, 0.95).item()),
        "row_exact_group_frac_p50": float(torch_module.quantile(row_exact, 0.50).item()),
        "row_exact_group_frac_p05": float(torch_module.quantile(row_exact, 0.05).item()),
    }


def _wanda_projection_swap_hillclimb(
    keep_mask: Any,
    *,
    base_perm: Any,
    trials: int,
    seed: int,
    torch_module: Any,
) -> tuple[Any, dict[str, Any]]:
    columns = int(keep_mask.shape[1])
    block_count = columns // 8
    usable = block_count * 8
    if usable <= 0 or trials <= 0:
        return base_perm, {
            "swap_trials": int(max(trials, 0)),
            "swap_accepted": 0,
            "swap_accept_rate": 0.0,
        }

    keep_cpu = keep_mask.detach().to(device="cpu", dtype=torch_module.int16)
    perm_cpu = base_perm.detach().to(device="cpu", dtype=torch_module.long).clone()
    projected = keep_cpu[:, perm_cpu[:usable]].reshape(int(keep_cpu.shape[0]), block_count, 8)
    counts = projected.sum(dim=-1).contiguous()
    initial_abs_dev = (counts.float() - 4.0).abs().mean().item()
    initial_exact = (counts == 4).float().mean().item()

    generator = torch_module.Generator(device="cpu")
    generator.manual_seed(int(seed))
    pairs = torch_module.randint(0, usable, (int(trials), 2), generator=generator)
    accepted = 0
    score_gain = 0.0
    for left, right in pairs.tolist():
        if left == right:
            continue
        left_block = int(left) // 8
        right_block = int(right) // 8
        if left_block == right_block:
            continue

        left_col = int(perm_cpu[left].item())
        right_col = int(perm_cpu[right].item())
        left_keep = keep_cpu[:, left_col]
        right_keep = keep_cpu[:, right_col]
        left_counts = counts[:, left_block]
        right_counts = counts[:, right_block]

        old_score = (
            (left_counts.float() - 4.0).abs().sum()
            + (right_counts.float() - 4.0).abs().sum()
        )
        new_left_counts = left_counts - left_keep + right_keep
        new_right_counts = right_counts - right_keep + left_keep
        new_score = (
            (new_left_counts.float() - 4.0).abs().sum()
            + (new_right_counts.float() - 4.0).abs().sum()
        )
        delta = float((old_score - new_score).item())
        if delta <= 0.0:
            continue

        counts[:, left_block] = new_left_counts
        counts[:, right_block] = new_right_counts
        perm_cpu[left] = right_col
        perm_cpu[right] = left_col
        accepted += 1
        score_gain += delta

    final_abs_dev = (counts.float() - 4.0).abs().mean().item()
    final_exact = (counts == 4).float().mean().item()
    stats = {
        "swap_trials": int(trials),
        "swap_accepted": int(accepted),
        "swap_accept_rate": float(accepted / max(int(trials), 1)),
        "swap_score_mode": "projection_abs_dev_greedy",
        "swap_score_gain_sum": float(score_gain),
        "swap_initial_abs_dev_mean": float(initial_abs_dev),
        "swap_final_abs_dev_mean": float(final_abs_dev),
        "swap_initial_exact_group_frac": float(initial_exact),
        "swap_final_exact_group_frac": float(final_exact),
    }
    return perm_cpu.to(device=base_perm.device), stats


def _wanda_projection_beam_swap_search(
    keep_mask: Any,
    *,
    base_perm: Any,
    trials: int,
    seed: int,
    beam_size: int,
    expand_all: bool,
    torch_module: Any,
) -> tuple[Any, dict[str, Any]]:
    columns = int(keep_mask.shape[1])
    block_size = 8
    block_count = columns // block_size
    usable = block_count * block_size
    beam_size = max(1, int(beam_size))
    trials = int(max(trials, 0))
    if usable <= 0 or trials <= 0:
        return base_perm, {
            "swap_trials": trials,
            "swap_accepted": 0,
            "swap_accept_rate": 0.0,
            "swap_score_mode": "projection_abs_dev_beam",
            "swap_beam_size": beam_size,
        }

    keep_cpu = keep_mask.detach().to(device="cpu", dtype=torch_module.int16)
    perm0 = base_perm.detach().to(device="cpu", dtype=torch_module.long).clone()
    counts0 = keep_cpu[:, perm0[:usable]].reshape(int(keep_cpu.shape[0]), block_count, block_size)
    counts0 = counts0.sum(dim=-1).contiguous()
    initial_score = float((counts0.float() - 4.0).abs().sum().item())
    initial_abs_dev = float((counts0.float() - 4.0).abs().mean().item())
    initial_exact = float((counts0 == 4).float().mean().item())

    states: list[dict[str, Any]] = [
        {
            "score": initial_score,
            "perm": perm0,
            "counts": counts0,
        }
    ]
    generator = torch_module.Generator(device="cpu")
    generator.manual_seed(int(seed))
    pairs = torch_module.randint(0, usable, (trials, 2), generator=generator)
    accepted = 0
    evaluated = 0
    skipped_same_block = 0

    for trial, pair in enumerate(pairs.tolist()):
        left, right = int(pair[0]), int(pair[1])
        if left == right:
            continue
        left_block = left // block_size
        right_block = right // block_size
        if left_block == right_block:
            skipped_same_block += 1
            continue

        parent_indices = range(len(states)) if expand_all else [trial % len(states)]
        new_states: list[dict[str, Any]] = []
        for parent_index in parent_indices:
            parent = states[int(parent_index)]
            perm_cpu = parent["perm"]
            counts = parent["counts"]
            left_col = int(perm_cpu[left].item())
            right_col = int(perm_cpu[right].item())
            left_keep = keep_cpu[:, left_col]
            right_keep = keep_cpu[:, right_col]
            left_counts = counts[:, left_block]
            right_counts = counts[:, right_block]

            old_score = (
                (left_counts.float() - 4.0).abs().sum()
                + (right_counts.float() - 4.0).abs().sum()
            )
            new_left_counts = left_counts - left_keep + right_keep
            new_right_counts = right_counts - right_keep + left_keep
            new_score = (
                (new_left_counts.float() - 4.0).abs().sum()
                + (new_right_counts.float() - 4.0).abs().sum()
            )
            delta = float((old_score - new_score).item())
            evaluated += 1
            if delta <= 0.0:
                continue

            child_perm = perm_cpu.clone()
            child_counts = counts.clone()
            child_perm[left] = right_col
            child_perm[right] = left_col
            child_counts[:, left_block] = new_left_counts
            child_counts[:, right_block] = new_right_counts
            new_states.append(
                {
                    "score": float(parent["score"] - delta),
                    "perm": child_perm,
                    "counts": child_counts,
                }
            )
            accepted += 1

        if not new_states:
            continue
        states.extend(new_states)
        states.sort(key=lambda item: float(item["score"]))
        if len(states) > beam_size:
            states = states[:beam_size]

    best = min(states, key=lambda item: float(item["score"]))
    final_counts = best["counts"]
    final_abs_dev = float((final_counts.float() - 4.0).abs().mean().item())
    final_exact = float((final_counts == 4).float().mean().item())
    final_score = float(best["score"])
    stats = {
        "swap_trials": int(trials),
        "swap_evaluated": int(evaluated),
        "swap_accepted": int(accepted),
        "swap_accept_rate": float(accepted / max(evaluated, 1)),
        "swap_skipped_same_block": int(skipped_same_block),
        "swap_score_mode": "projection_abs_dev_beam",
        "swap_beam_size": int(beam_size),
        "swap_expand_all": bool(expand_all),
        "swap_initial_score": float(initial_score),
        "swap_final_score": float(final_score),
        "swap_score_gain_sum": float(initial_score - final_score),
        "swap_initial_abs_dev_mean": float(initial_abs_dev),
        "swap_final_abs_dev_mean": float(final_abs_dev),
        "swap_initial_exact_group_frac": float(initial_exact),
        "swap_final_exact_group_frac": float(final_exact),
    }
    return best["perm"].to(device=base_perm.device), stats


def _wanda_schur_beam_swap_search(
    weight: Any,
    hessian: Any,
    *,
    base_perm: Any,
    trials: int,
    seed: int,
    beam_size: int,
    score_mode: str,
    score_rows: int,
    swap_sampler: str,
    bad_group_topk: int,
    bad_group_power: float,
    prune_n: int,
    prune_m: int,
    damp: float,
    torch_module: Any,
    expand_all: bool = False,
) -> tuple[Any, dict[str, Any]]:
    columns = int(weight.shape[1])
    block_size = int(prune_m)
    block_count = columns // block_size
    usable = block_count * block_size
    beam_size = max(1, int(beam_size))
    trials = int(max(trials, 0))
    if usable <= 0 or trials <= 0:
        return base_perm, {
            "swap_trials": trials,
            "swap_accepted": 0,
            "swap_accept_rate": 0.0,
            "swap_score_mode": str(score_mode),
            "swap_beam_size": beam_size,
        }

    weight_cpu = weight.detach().to(device="cpu", dtype=torch_module.float32)
    hessian_cpu = hessian.detach().to(device="cpu", dtype=torch_module.float32)
    swap_sampler = str(swap_sampler or "uniform").lower()
    if swap_sampler in {"uniform", "uniform_positions", "random", "random_positions"}:
        swap_sampler = "uniform"
    elif swap_sampler in {"bad_group", "bad_groups", "bad_block", "bad_blocks", "score_weighted"}:
        swap_sampler = "bad_group"
    else:
        raise ValueError(f"Unsupported Schur swap_sampler: {swap_sampler!r}")
    bad_group_topk = int(max(0, bad_group_topk))
    bad_group_power = float(bad_group_power)
    score_mode = str(score_mode).lower()
    if score_mode in {"schur_row_sample", "schur_rows", "schur_rowwise"}:
        row_count = int(weight_cpu.shape[0])
        if int(score_rows) > 0 and int(score_rows) < row_count:
            row_generator = torch_module.Generator(device="cpu")
            row_generator.manual_seed(int(seed) + 9973)
            row_idx = torch_module.randperm(row_count, generator=row_generator)[: int(score_rows)]
            weight_score = weight_cpu.index_select(0, row_idx)
        else:
            weight_score = weight_cpu
        score_mode = "schur_row_sample"
    elif score_mode in {"schur_block_gram", "schur_gram", "schur"}:
        weight_score = weight_cpu
        score_mode = "schur_block_gram"
    elif score_mode in {
        "salience_prune_loss",
        "no_comp_prune_loss",
        "absolute_prune_loss",
        "hdiag_prune_loss",
    }:
        weight_score = weight_cpu
        score_mode = "salience_prune_loss"
    elif score_mode in {
        "salience_prune_ratio",
        "no_comp_prune_ratio",
        "relative_prune_loss",
        "hdiag_prune_ratio",
    }:
        weight_score = weight_cpu
        score_mode = "salience_prune_ratio"
    else:
        raise ValueError(f"Unsupported Wanda Schur beam score_mode: {score_mode!r}")
    perm0 = base_perm.detach().to(device="cpu", dtype=torch_module.long).clone()
    keep_idx, pruned_idx = _nm_candidate_indices(
        prune_n=int(prune_n),
        prune_m=block_size,
        torch_module=torch_module,
    )
    score_cache: dict[tuple[int, ...], float] = {}

    def block_score(perm_cpu: Any, block: int) -> float:
        start = int(block) * block_size
        cols = perm_cpu[start : start + block_size]
        key = tuple(sorted(int(col) for col in cols.detach().cpu().tolist()))
        cached = score_cache.get(key)
        if cached is not None:
            return cached
        if score_mode == "schur_row_sample":
            score = _schur_block_row_sample_score(
                weight_score,
                hessian_cpu,
                cols,
                keep_idx=keep_idx,
                pruned_idx=pruned_idx,
                damp=float(damp),
                torch_module=torch_module,
            )
        elif score_mode == "schur_block_gram":
            score = _schur_block_gram_score(
                weight_score,
                hessian_cpu,
                cols,
                keep_idx=keep_idx,
                pruned_idx=pruned_idx,
                damp=float(damp),
                torch_module=torch_module,
            )
        elif score_mode == "salience_prune_loss":
            score = _salience_prune_block_score(
                weight_score,
                hessian_cpu,
                cols,
                pruned_idx=pruned_idx,
                ratio=False,
                torch_module=torch_module,
            )
        elif score_mode == "salience_prune_ratio":
            score = _salience_prune_block_score(
                weight_score,
                hessian_cpu,
                cols,
                pruned_idx=pruned_idx,
                ratio=True,
                torch_module=torch_module,
            )
        else:
            raise AssertionError(f"Unhandled Schur beam score_mode: {score_mode!r}")
        score_cache[key] = float(score)
        return float(score)

    initial_scores = torch_module.empty(block_count, dtype=torch_module.float64)
    for block in range(block_count):
        initial_scores[block] = block_score(perm0, block)
    initial_total = float(initial_scores.sum().item())

    states: list[dict[str, Any]] = [
        {
            "score": initial_total,
            "perm": perm0,
            "block_scores": initial_scores,
        }
    ]
    generator = torch_module.Generator(device="cpu")
    generator.manual_seed(int(seed))
    pairs = (
        torch_module.randint(0, usable, (trials, 2), generator=generator)
        if swap_sampler == "uniform"
        else None
    )
    accepted = 0
    evaluated = 0
    skipped_same_block = 0

    for trial in range(trials):
        if pairs is None:
            sample_state = states[trial % len(states)]
            left, right = _sample_bad_group_swap_positions(
                sample_state["block_scores"],
                block_size=block_size,
                block_count=block_count,
                topk=bad_group_topk,
                power=bad_group_power,
                generator=generator,
                torch_module=torch_module,
            )
        else:
            pair = pairs[trial]
            left, right = int(pair[0]), int(pair[1])
        if left == right:
            continue
        left_block = left // block_size
        right_block = right // block_size
        if left_block == right_block:
            skipped_same_block += 1
            continue

        parent_indices = range(len(states)) if bool(expand_all) else [trial % len(states)]
        new_states: list[dict[str, Any]] = []
        for parent_index in parent_indices:
            parent = states[int(parent_index)]
            perm_cpu = parent["perm"]
            block_scores = parent["block_scores"]
            old_local = float(block_scores[left_block].item() + block_scores[right_block].item())

            candidate_perm = perm_cpu.clone()
            left_col = int(candidate_perm[left].item())
            right_col = int(candidate_perm[right].item())
            candidate_perm[left] = right_col
            candidate_perm[right] = left_col
            new_left = block_score(candidate_perm, left_block)
            new_right = block_score(candidate_perm, right_block)
            new_score = float(parent["score"] - old_local + new_left + new_right)
            evaluated += 1

            if new_score >= float(parent["score"]) - 1.0e-12:
                continue

            candidate_scores = block_scores.clone()
            candidate_scores[left_block] = new_left
            candidate_scores[right_block] = new_right
            new_states.append(
                {
                    "score": new_score,
                    "perm": candidate_perm,
                    "block_scores": candidate_scores,
                }
            )
            accepted += 1
        if not new_states:
            continue
        states.extend(new_states)
        states.sort(key=lambda item: float(item["score"]))
        if len(states) > beam_size:
            states = states[:beam_size]

    best = min(states, key=lambda item: float(item["score"]))
    final_score = float(best["score"])
    stats = {
        "swap_trials": int(trials),
        "swap_evaluated": int(evaluated),
        "swap_accepted": int(accepted),
        "swap_accept_rate": float(accepted / max(evaluated, 1)),
        "swap_skipped_same_block": int(skipped_same_block),
        "swap_score_mode": str(score_mode),
        "swap_score_rows": int(weight_score.shape[0]) if score_mode == "schur_row_sample" else 0,
        "swap_sampler": str(swap_sampler),
        "swap_bad_group_topk": int(bad_group_topk),
        "swap_bad_group_power": float(bad_group_power),
        "swap_beam_size": int(beam_size),
        "swap_expand_all": bool(expand_all),
        "swap_initial_score": float(initial_total),
        "swap_final_score": float(final_score),
        "swap_score_gain_sum": float(initial_total - final_score),
        "swap_score_cache_entries": int(len(score_cache)),
    }
    return best["perm"].to(device=base_perm.device), stats


def _schur_group_beam_swap_search(
    weight: Any,
    hessian: Any,
    *,
    base_perm: Any,
    trials: int,
    seed: int,
    beam_size: int,
    expand_all: bool,
    score_mode: str,
    score_rows: int,
    swap_sampler: str,
    bad_group_topk: int,
    bad_group_power: float,
    prune_n: int,
    prune_m: int,
    damp: float,
    torch_module: Any,
) -> tuple[Any, dict[str, Any]]:
    perm, stats = _wanda_schur_beam_swap_search(
        weight,
        hessian,
        base_perm=base_perm,
        trials=trials,
        seed=seed,
        beam_size=beam_size,
        score_mode=score_mode,
        score_rows=score_rows,
        swap_sampler=swap_sampler,
        bad_group_topk=bad_group_topk,
        bad_group_power=bad_group_power,
        prune_n=prune_n,
        prune_m=prune_m,
        damp=damp,
        expand_all=expand_all,
        torch_module=torch_module,
    )
    stats = dict(stats)
    stats["swap_score_mode"] = f"direct_{stats.get('swap_score_mode', score_mode)}"
    stats["swap_teacher"] = "schur_group_cost"
    return perm, stats


def _schur_group_softsort_search(
    weight: Any,
    hessian: Any,
    *,
    base_perm: Any,
    steps: int,
    seed: int,
    lr: float,
    tau_start: float,
    tau_end: float,
    score_span: float,
    window_blocks: int,
    windows_per_step: int,
    window_sampler: str,
    bad_group_topk: int,
    bad_group_power: float,
    softmin_tau: float,
    sinkhorn_iters: int,
    prune_n: int,
    prune_m: int,
    damp: float,
    torch_module: Any,
) -> tuple[Any, dict[str, Any]]:
    columns = int(weight.shape[1])
    block_size = int(prune_m)
    block_count = columns // block_size
    usable = block_count * block_size
    steps = int(max(steps, 0))
    window_blocks = int(max(1, window_blocks))
    windows_per_step = int(max(1, windows_per_step))
    if usable <= 0 or steps <= 0:
        return base_perm, {
            "swap_trials": int(steps * windows_per_step),
            "swap_accepted": 0,
            "swap_accept_rate": 0.0,
            "swap_score_mode": "direct_schur_block_gram_softsort",
        }

    weight_cpu = weight.detach().to(device="cpu", dtype=torch_module.float32)
    hessian_cpu = hessian.detach().to(device="cpu", dtype=torch_module.float32)
    perm0 = base_perm.detach().to(device="cpu", dtype=torch_module.long).clone()
    tail = perm0[usable:].clone()
    keep_idx, pruned_idx = _nm_candidate_indices(
        prune_n=int(prune_n),
        prune_m=block_size,
        torch_module=torch_module,
    )

    initial_block_scores = _hard_perm_schur_group_scores(
        weight_cpu,
        hessian_cpu,
        perm0,
        block_count=block_count,
        block_size=block_size,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=float(damp),
        torch_module=torch_module,
    )
    initial_score = float(initial_block_scores.sum().item())

    # Use a small monotone score span so argsort reproduces base_perm but Adam can
    # still cross neighboring ranks during a short experimental run.
    rank_values = torch_module.linspace(
        float(score_span),
        0.0,
        columns,
        dtype=torch_module.float32,
    )
    scores = torch_module.empty(columns, dtype=torch_module.float32, device="cpu")
    scores[perm0] = rank_values
    scores.requires_grad_(True)

    optimizer = torch_module.optim.Adam([scores], lr=float(lr))
    generator = torch_module.Generator(device="cpu")
    generator.manual_seed(int(seed))
    sampler = _normalize_softsort_window_sampler(window_sampler)
    usable_window_blocks = min(window_blocks, block_count)
    window_size = usable_window_blocks * block_size
    loss_trace: list[float] = []
    started = time.perf_counter()

    for step in range(steps):
        if steps <= 1:
            tau = float(tau_end)
        else:
            ratio = float(step) / float(max(steps - 1, 1))
            tau = float(tau_start) * ((float(tau_end) / max(float(tau_start), 1.0e-12)) ** ratio)
        tau = max(float(tau), 1.0e-6)
        current_order = torch_module.argsort(scores.detach(), descending=True)
        step_loss = None
        for _ in range(windows_per_step):
            start_block = _sample_softsort_window_start(
                initial_block_scores,
                block_count=block_count,
                window_blocks=usable_window_blocks,
                sampler=sampler,
                topk=bad_group_topk,
                power=bad_group_power,
                generator=generator,
                torch_module=torch_module,
            )
            start = int(start_block) * block_size
            cols = current_order[start : start + window_size]
            local_scores = scores.index_select(0, cols)
            P = _softsort_matrix(
                local_scores,
                tau=tau,
                sinkhorn_iters=sinkhorn_iters,
                torch_module=torch_module,
            )
            W_window = weight_cpu.index_select(1, cols)
            H_window = hessian_cpu.index_select(0, cols).index_select(1, cols)
            W_soft = W_window.matmul(P.t())
            H_soft = P.matmul(H_window).matmul(P.t())
            window_loss = torch_module.zeros((), dtype=torch_module.float32, device="cpu")
            for block in range(usable_window_blocks):
                left = block * block_size
                right = left + block_size
                window_loss = window_loss + _schur_block_gram_score_tensor(
                    W_soft[:, left:right],
                    H_soft[left:right, left:right],
                    keep_idx=keep_idx,
                    pruned_idx=pruned_idx,
                    damp=float(damp),
                    softmin_tau=float(softmin_tau),
                    torch_module=torch_module,
                )
            window_loss = window_loss / float(max(usable_window_blocks, 1))
            step_loss = window_loss if step_loss is None else step_loss + window_loss
        assert step_loss is not None
        step_loss = step_loss / float(windows_per_step)
        optimizer.zero_grad(set_to_none=True)
        step_loss.backward()
        optimizer.step()
        loss_trace.append(float(step_loss.detach().item()))

    final_order = torch_module.argsort(scores.detach(), descending=True)
    if int(tail.numel()) > 0:
        usable_set = set(int(x) for x in perm0[:usable].tolist())
        head_values = [int(x) for x in final_order.tolist() if int(x) in usable_set][:usable]
        head_set = set(head_values)
        tail_values = [int(x) for x in final_order.tolist() if int(x) not in head_set]
        final_perm = torch_module.tensor(
            head_values + tail_values,
            dtype=torch_module.long,
            device="cpu",
        )
    else:
        final_perm = final_order

    final_block_scores = _hard_perm_schur_group_scores(
        weight_cpu,
        hessian_cpu,
        final_perm,
        block_count=block_count,
        block_size=block_size,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=float(damp),
        torch_module=torch_module,
    )
    final_score = float(final_block_scores.sum().item())
    changed_frac = float((final_perm[:usable] != perm0[:usable]).float().mean().item())
    displacement = (
        torch_module.argsort(final_perm[:usable])
        - torch_module.argsort(perm0[:usable])
    ).float().abs()
    stats = {
        "swap_trials": int(steps * windows_per_step),
        "swap_evaluated": int(steps * windows_per_step),
        "swap_accepted": int((final_perm[:usable] != perm0[:usable]).sum().item()),
        "swap_accept_rate": float(changed_frac),
        "swap_skipped_same_block": 0,
        "swap_score_mode": "direct_schur_block_gram_softsort",
        "swap_sampler": str(sampler),
        "swap_bad_group_topk": int(bad_group_topk),
        "swap_bad_group_power": float(bad_group_power),
        "swap_beam_size": 1,
        "swap_initial_score": float(initial_score),
        "swap_final_score": float(final_score),
        "swap_score_gain_sum": float(initial_score - final_score),
        "softsort_steps": int(steps),
        "softsort_lr": float(lr),
        "softsort_tau_start": float(tau_start),
        "softsort_tau_end": float(tau_end),
        "softsort_score_span": float(score_span),
        "softsort_window_blocks": int(usable_window_blocks),
        "softsort_windows_per_step": int(windows_per_step),
        "softsort_softmin_tau": float(softmin_tau),
        "softsort_sinkhorn_iters": int(sinkhorn_iters),
        "softsort_initial_loss": float(loss_trace[0]) if loss_trace else None,
        "softsort_final_loss": float(loss_trace[-1]) if loss_trace else None,
        "softsort_changed_frac": float(changed_frac),
        "softsort_mean_abs_rank_displacement": float(displacement.mean().item()),
        "softsort_p95_abs_rank_displacement": float(torch_module.quantile(displacement, 0.95).item()),
        "softsort_seconds": float(time.perf_counter() - started),
    }
    return final_perm.to(device=base_perm.device), stats


def _normalize_softsort_window_sampler(raw: str) -> str:
    sampler = str(raw or "bad_group").lower()
    if sampler in {"uniform", "uniform_positions", "random", "random_positions"}:
        return "uniform"
    if sampler in {"bad_group", "bad_groups", "bad_block", "bad_blocks", "score_weighted"}:
        return "bad_group"
    raise ValueError(f"Unsupported SoftSort window_sampler: {sampler!r}")


def _schur_group_transport_search(
    weight: Any,
    hessian: Any,
    *,
    base_perm: Any,
    steps: int,
    seed: int,
    lr: float,
    tau_start: float,
    tau_end: float,
    init_logit_gap: float,
    window_blocks: int,
    windows_per_step: int,
    window_sampler: str,
    bad_group_topk: int,
    bad_group_power: float,
    sinkhorn_iters: int,
    hard_topk: int,
    normalize_pair_cost: bool,
    prune_n: int,
    prune_m: int,
    damp: float,
    torch_module: Any,
) -> tuple[Any, dict[str, Any]]:
    columns = int(weight.shape[1])
    block_size = int(prune_m)
    block_count = columns // block_size
    usable = block_count * block_size
    steps = int(max(steps, 0))
    window_blocks = int(max(1, window_blocks))
    windows_per_step = int(max(1, windows_per_step))
    if usable <= 0 or steps <= 0:
        return base_perm, {
            "swap_trials": int(steps * windows_per_step),
            "swap_accepted": 0,
            "swap_accept_rate": 0.0,
            "swap_score_mode": "direct_schur_transport_pair",
        }

    weight_cpu = weight.detach().to(device="cpu", dtype=torch_module.float32)
    hessian_cpu = hessian.detach().to(device="cpu", dtype=torch_module.float32)
    perm0 = base_perm.detach().to(device="cpu", dtype=torch_module.long).clone()
    keep_idx, pruned_idx = _nm_candidate_indices(
        prune_n=int(prune_n),
        prune_m=block_size,
        torch_module=torch_module,
    )
    initial_block_scores = _hard_perm_schur_group_scores(
        weight_cpu,
        hessian_cpu,
        perm0,
        block_count=block_count,
        block_size=block_size,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=float(damp),
        torch_module=torch_module,
    )
    initial_score = float(initial_block_scores.sum().item())

    logits = torch_module.zeros((columns, block_count), dtype=torch_module.float32, device="cpu")
    for block in range(block_count):
        start = block * block_size
        cols = perm0[start : start + block_size]
        logits[cols, block] = float(init_logit_gap)
    logits.requires_grad_(True)

    optimizer = torch_module.optim.Adam([logits], lr=float(lr))
    generator = torch_module.Generator(device="cpu")
    generator.manual_seed(int(seed))
    sampler = _normalize_softsort_window_sampler(window_sampler)
    usable_window_blocks = min(window_blocks, block_count)
    loss_trace: list[float] = []
    started = time.perf_counter()

    for step in range(steps):
        if steps <= 1:
            tau = float(tau_end)
        else:
            ratio = float(step) / float(max(steps - 1, 1))
            tau = float(tau_start) * ((float(tau_end) / max(float(tau_start), 1.0e-12)) ** ratio)
        tau = max(float(tau), 1.0e-6)
        step_loss = None
        for _ in range(windows_per_step):
            start_block = _sample_softsort_window_start(
                initial_block_scores,
                block_count=block_count,
                window_blocks=usable_window_blocks,
                sampler=sampler,
                topk=bad_group_topk,
                power=bad_group_power,
                generator=generator,
                torch_module=torch_module,
            )
            start = int(start_block) * block_size
            cols = perm0[start : start + usable_window_blocks * block_size]
            groups = torch_module.arange(
                int(start_block),
                int(start_block) + usable_window_blocks,
                dtype=torch_module.long,
                device="cpu",
            )
            local_logits = logits.index_select(0, cols).index_select(1, groups)
            assignment = _capacity_sinkhorn(
                local_logits / tau,
                capacity=float(block_size),
                iterations=int(sinkhorn_iters),
                torch_module=torch_module,
            )
            window_loss = _transport_pair_window_loss(
                weight_cpu,
                hessian_cpu,
                cols,
                assignment,
                normalize_pair_cost=bool(normalize_pair_cost),
                torch_module=torch_module,
            )
            step_loss = window_loss if step_loss is None else step_loss + window_loss
        assert step_loss is not None
        step_loss = step_loss / float(windows_per_step)
        optimizer.zero_grad(set_to_none=True)
        step_loss.backward()
        optimizer.step()
        loss_trace.append(float(step_loss.detach().item()))

    final_perm = _capacity_round_assignment(
        logits.detach(),
        base_perm=perm0,
        usable=usable,
        block_count=block_count,
        block_size=block_size,
        hard_topk=int(hard_topk),
        torch_module=torch_module,
    )
    final_block_scores = _hard_perm_schur_group_scores(
        weight_cpu,
        hessian_cpu,
        final_perm,
        block_count=block_count,
        block_size=block_size,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=float(damp),
        torch_module=torch_module,
    )
    final_score = float(final_block_scores.sum().item())
    base_group, final_group = _column_group_assignments(
        perm0,
        final_perm,
        columns=columns,
        usable=usable,
        block_size=block_size,
        torch_module=torch_module,
    )
    usable_cols = perm0[:usable]
    moved = base_group.index_select(0, usable_cols) != final_group.index_select(0, usable_cols)
    moved_frac = float(moved.float().mean().item())
    position_changed_frac = float((final_perm[:usable] != perm0[:usable]).float().mean().item())
    stats = {
        "swap_trials": int(steps * windows_per_step),
        "swap_evaluated": int(steps * windows_per_step),
        "swap_accepted": int(moved.sum().item()),
        "swap_accept_rate": float(moved_frac),
        "swap_skipped_same_block": 0,
        "swap_score_mode": "direct_schur_transport_pair",
        "swap_sampler": str(sampler),
        "swap_bad_group_topk": int(bad_group_topk),
        "swap_bad_group_power": float(bad_group_power),
        "swap_beam_size": 1,
        "swap_initial_score": float(initial_score),
        "swap_final_score": float(final_score),
        "swap_score_gain_sum": float(initial_score - final_score),
        "transport_steps": int(steps),
        "transport_lr": float(lr),
        "transport_tau_start": float(tau_start),
        "transport_tau_end": float(tau_end),
        "transport_init_logit_gap": float(init_logit_gap),
        "transport_window_blocks": int(usable_window_blocks),
        "transport_windows_per_step": int(windows_per_step),
        "transport_sinkhorn_iters": int(sinkhorn_iters),
        "transport_hard_topk": int(hard_topk),
        "transport_normalize_pair_cost": bool(normalize_pair_cost),
        "transport_initial_loss": float(loss_trace[0]) if loss_trace else None,
        "transport_final_loss": float(loss_trace[-1]) if loss_trace else None,
        "transport_moved_group_frac": float(moved_frac),
        "transport_position_changed_frac": float(position_changed_frac),
        "transport_seconds": float(time.perf_counter() - started),
    }
    return final_perm.to(device=base_perm.device), stats


def _capacity_sinkhorn(
    logits: Any,
    *,
    capacity: float,
    iterations: int,
    torch_module: Any,
) -> Any:
    scaled = logits - logits.max()
    assignment = torch_module.exp(scaled).clamp_min(1.0e-12)
    for _ in range(max(1, int(iterations))):
        assignment = assignment / assignment.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
        assignment = assignment * (
            float(capacity) / assignment.sum(dim=0, keepdim=True).clamp_min(1.0e-12)
        )
    assignment = assignment / assignment.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
    assignment = assignment * (
        float(capacity) / assignment.sum(dim=0, keepdim=True).clamp_min(1.0e-12)
    )
    return assignment


def _transport_pair_window_loss(
    weight: Any,
    hessian: Any,
    cols: Any,
    assignment: Any,
    *,
    normalize_pair_cost: bool,
    torch_module: Any,
) -> Any:
    W = weight.index_select(1, cols)
    H = hessian.index_select(0, cols).index_select(1, cols)
    pair_cost = W.t().matmul(W) * H
    pair_cost = 0.5 * (pair_cost + pair_cost.t())
    if bool(normalize_pair_cost):
        pair_cost = pair_cost / pair_cost.abs().mean().clamp_min(1.0e-12)
    return 0.5 * (assignment * pair_cost.matmul(assignment)).sum() / float(assignment.shape[1])


def _capacity_round_assignment(
    logits: Any,
    *,
    base_perm: Any,
    usable: int,
    block_count: int,
    block_size: int,
    hard_topk: int,
    torch_module: Any,
) -> Any:
    usable_cols = [int(col) for col in base_perm[:usable].detach().cpu().tolist()]
    tail = [int(col) for col in base_perm[usable:].detach().cpu().tolist()]
    local_scores = logits.index_select(
        0,
        torch_module.tensor(usable_cols, dtype=torch_module.long, device="cpu"),
    )
    topk = max(1, min(int(hard_topk), int(block_count)))
    top_values, top_groups = torch_module.topk(local_scores, topk, dim=1, largest=True)
    candidates: list[tuple[float, int, int]] = []
    for local_index, col in enumerate(usable_cols):
        for rank in range(topk):
            candidates.append(
                (
                    float(top_values[local_index, rank].item()),
                    int(col),
                    int(top_groups[local_index, rank].item()),
                )
            )
    candidates.sort(key=lambda item: item[0], reverse=True)

    groups: list[list[int]] = [[] for _ in range(int(block_count))]
    assigned: set[int] = set()
    for _, col, group in candidates:
        if col in assigned or len(groups[group]) >= block_size:
            continue
        groups[group].append(col)
        assigned.add(col)

    open_groups = [group for group in range(int(block_count)) if len(groups[group]) < block_size]
    for position, col in enumerate(usable_cols):
        if col in assigned:
            continue
        base_group = int(position) // int(block_size)
        if len(groups[base_group]) < block_size:
            target = base_group
        else:
            while open_groups and len(groups[open_groups[0]]) >= block_size:
                open_groups.pop(0)
            if not open_groups:
                raise RuntimeError("Capacity rounding failed: no open groups left.")
            target = int(open_groups[0])
        groups[target].append(col)
        assigned.add(col)

    flat: list[int] = []
    for group in groups:
        if len(group) != block_size:
            raise RuntimeError(
                f"Capacity rounding produced group with {len(group)} columns; expected {block_size}."
            )
        flat.extend(group)
    return torch_module.tensor(flat + tail, dtype=torch_module.long, device="cpu")


def _column_group_assignments(
    base_perm: Any,
    final_perm: Any,
    *,
    columns: int,
    usable: int,
    block_size: int,
    torch_module: Any,
) -> tuple[Any, Any]:
    base_group = torch_module.full((int(columns),), -1, dtype=torch_module.long, device="cpu")
    final_group = torch_module.full((int(columns),), -1, dtype=torch_module.long, device="cpu")
    for pos, col in enumerate(base_perm[:usable].detach().cpu().tolist()):
        base_group[int(col)] = int(pos) // int(block_size)
    for pos, col in enumerate(final_perm[:usable].detach().cpu().tolist()):
        final_group[int(col)] = int(pos) // int(block_size)
    return base_group, final_group


def _softsort_matrix(
    scores: Any,
    *,
    tau: float,
    sinkhorn_iters: int,
    torch_module: Any,
) -> Any:
    sorted_values = torch_module.sort(scores, descending=True).values.detach()
    distances = (sorted_values[:, None] - scores[None, :]).abs()
    P = torch_module.nn.functional.softmax(-distances / max(float(tau), 1.0e-6), dim=-1)
    for _ in range(max(0, int(sinkhorn_iters))):
        P = P / P.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        P = P / P.sum(dim=-2, keepdim=True).clamp_min(1.0e-12)
    return P / P.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)


def _schur_block_gram_score_tensor(
    W: Any,
    H: Any,
    *,
    keep_idx: Any,
    pruned_idx: Any,
    damp: float,
    softmin_tau: float,
    torch_module: Any,
) -> Any:
    gram = W.t().matmul(W)
    kernels = _schur_candidate_kernels(
        H,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=damp,
        torch_module=torch_module,
    )
    pruned_gram = _candidate_subblocks_local(gram, pruned_idx, pruned_idx)
    candidate_scores = (kernels * pruned_gram).sum(dim=(-1, -2))
    if float(softmin_tau) > 0.0:
        tau = max(float(softmin_tau), 1.0e-12)
        return -tau * torch_module.logsumexp(-candidate_scores / tau, dim=0)
    return candidate_scores.min()


def _hard_perm_schur_group_scores(
    weight: Any,
    hessian: Any,
    perm: Any,
    *,
    block_count: int,
    block_size: int,
    keep_idx: Any,
    pruned_idx: Any,
    damp: float,
    torch_module: Any,
) -> Any:
    scores = torch_module.empty(int(block_count), dtype=torch_module.float64, device="cpu")
    score_cache: dict[tuple[int, ...], float] = {}
    for block in range(int(block_count)):
        start = block * block_size
        cols = perm[start : start + block_size]
        key = tuple(sorted(int(col) for col in cols.detach().cpu().tolist()))
        cached = score_cache.get(key)
        if cached is None:
            cached = _schur_block_gram_score(
                weight,
                hessian,
                cols,
                keep_idx=keep_idx,
                pruned_idx=pruned_idx,
                damp=float(damp),
                torch_module=torch_module,
            )
            score_cache[key] = float(cached)
        scores[block] = float(cached)
    return scores


def _sample_softsort_window_start(
    block_scores: Any,
    *,
    block_count: int,
    window_blocks: int,
    sampler: str,
    topk: int,
    power: float,
    generator: Any,
    torch_module: Any,
) -> int:
    max_start = max(0, int(block_count) - int(window_blocks))
    if max_start <= 0:
        return 0
    if sampler == "uniform":
        return int(torch_module.randint(0, max_start + 1, (), generator=generator).item())

    scores = block_scores.detach().to(device="cpu", dtype=torch_module.float64)
    if int(topk) > 0 and int(topk) < int(block_count):
        values, blocks = torch_module.topk(scores, int(topk), largest=True)
    else:
        values = scores
        blocks = torch_module.arange(int(block_count), dtype=torch_module.long, device="cpu")
    weights = (values - values.min()).clamp_min(0.0)
    if float(power) != 1.0:
        weights = weights.pow(float(power))
    weights = weights + 1.0e-12
    if not bool(torch_module.isfinite(weights).all()) or float(weights.sum().item()) <= 0.0:
        anchor = int(torch_module.randint(0, int(block_count), (), generator=generator).item())
    else:
        sampled = torch_module.multinomial(weights, 1, generator=generator)
        anchor = int(blocks[int(sampled.item())].item())
    offset = int(torch_module.randint(0, int(window_blocks), (), generator=generator).item())
    return max(0, min(max_start, anchor - offset))


def _sample_bad_group_swap_positions(
    block_scores: Any,
    *,
    block_size: int,
    block_count: int,
    topk: int,
    power: float,
    generator: Any,
    torch_module: Any,
) -> tuple[int, int]:
    if block_count <= 1:
        return 0, 0
    scores = block_scores.detach().to(device="cpu", dtype=torch_module.float64)
    if int(topk) > 0 and int(topk) < block_count:
        values, blocks = torch_module.topk(scores, int(topk), largest=True)
    else:
        values = scores
        blocks = torch_module.arange(block_count, dtype=torch_module.long, device="cpu")

    weights = (values - values.min()).clamp_min(0.0)
    if float(power) != 1.0:
        weights = weights.pow(float(power))
    weights = weights + 1.0e-12
    if not bool(torch_module.isfinite(weights).all()) or float(weights.sum().item()) <= 0.0:
        left_block = int(torch_module.randint(0, block_count, (), generator=generator).item())
    else:
        sampled = torch_module.multinomial(weights, 1, generator=generator)
        left_block = int(blocks[int(sampled.item())].item())

    right_block = int(torch_module.randint(0, block_count - 1, (), generator=generator).item())
    if right_block >= left_block:
        right_block += 1
    left_offset = int(torch_module.randint(0, block_size, (), generator=generator).item())
    right_offset = int(torch_module.randint(0, block_size, (), generator=generator).item())
    return left_block * block_size + left_offset, right_block * block_size + right_offset


def _nm_candidate_indices(
    *,
    prune_n: int,
    prune_m: int,
    torch_module: Any,
) -> tuple[Any, Any]:
    prune_n = int(prune_n)
    prune_m = int(prune_m)
    keep_count = prune_m - prune_n
    if prune_n <= 0 or keep_count <= 0:
        raise ValueError(f"Expected 0 < prune_n < prune_m, got {prune_n}:{prune_m}")
    choices = list(combinations(range(prune_m), keep_count))
    keep_idx = torch_module.tensor(choices, dtype=torch_module.long, device="cpu")
    all_cols = set(range(prune_m))
    pruned = [sorted(all_cols - set(choice)) for choice in choices]
    pruned_idx = torch_module.tensor(pruned, dtype=torch_module.long, device="cpu")
    return keep_idx, pruned_idx


def _schur_block_gram_score(
    weight: Any,
    hessian: Any,
    cols: Any,
    *,
    keep_idx: Any,
    pruned_idx: Any,
    damp: float,
    torch_module: Any,
) -> float:
    W = weight.index_select(1, cols)
    gram = W.t().matmul(W)
    H = hessian.index_select(0, cols).index_select(1, cols)
    kernels = _schur_candidate_kernels(
        H,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=damp,
        torch_module=torch_module,
    )
    pruned_gram = _candidate_subblocks_local(gram, pruned_idx, pruned_idx)
    scores = (kernels * pruned_gram).sum(dim=(-1, -2))
    return float(scores.min().item())


def _schur_block_row_sample_score(
    weight: Any,
    hessian: Any,
    cols: Any,
    *,
    keep_idx: Any,
    pruned_idx: Any,
    damp: float,
    torch_module: Any,
) -> float:
    W = weight.index_select(1, cols)
    H = hessian.index_select(0, cols).index_select(1, cols)
    kernels = _schur_candidate_kernels(
        H,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=damp,
        torch_module=torch_module,
    )
    candidate_count = int(pruned_idx.shape[0])
    rows = int(W.shape[0])
    gathered = torch_module.gather(
        W.unsqueeze(0).expand(candidate_count, -1, -1),
        -1,
        pruned_idx[:, None, :].expand(-1, rows, -1),
    )
    scores = torch_module.einsum("cri,cij,crj->cr", gathered, kernels, gathered)
    return float(scores.min(dim=0).values.sum().item())


def _salience_prune_block_score(
    weight: Any,
    hessian: Any,
    cols: Any,
    *,
    pruned_idx: Any,
    ratio: bool,
    torch_module: Any,
) -> float:
    W = weight.index_select(1, cols)
    h_diag = hessian.diagonal().index_select(0, cols).clamp_min(0.0)
    salience = W.pow(2) * h_diag.unsqueeze(0)
    candidate_count = int(pruned_idx.shape[0])
    rows = int(salience.shape[0])
    gathered = torch_module.gather(
        salience.unsqueeze(0).expand(candidate_count, -1, -1),
        -1,
        pruned_idx[:, None, :].expand(-1, rows, -1),
    )
    dropped = gathered.sum(dim=-1)
    if bool(ratio):
        total = salience.sum(dim=-1).clamp_min(1.0e-12)
        return float((dropped / total.unsqueeze(0)).min(dim=0).values.mean().item())
    return float(dropped.min(dim=0).values.sum().item())


def _schur_candidate_kernels(
    H: Any,
    *,
    keep_idx: Any,
    pruned_idx: Any,
    damp: float,
    torch_module: Any,
) -> Any:
    H = 0.5 * (H + H.t())
    retained = _candidate_subblocks_local(H, keep_idx, keep_idx)
    pruned = _candidate_subblocks_local(H, pruned_idx, pruned_idx)
    cross = _candidate_subblocks_local(H, pruned_idx, keep_idx)
    eye = torch_module.eye(int(keep_idx.shape[1]), dtype=H.dtype, device=H.device)
    retained = retained + float(damp) * eye
    solved = torch_module.linalg.solve(retained, cross.transpose(-1, -2))
    kernels = pruned - cross @ solved
    return 0.5 * (kernels + kernels.transpose(-1, -2))


def _candidate_subblocks_local(block: Any, row_idx: Any, col_idx: Any) -> Any:
    return block[row_idx.unsqueeze(-1), col_idx.unsqueeze(-2)]


def _balanced_order(order: Any, *, block_size: int, torch_module: Any) -> Any:
    block_size = max(1, int(block_size))
    size = int(order.numel())
    block_count = int(math.ceil(size / block_size))
    buckets: list[list[int]] = [[] for _ in range(block_count)]
    for rank, index in enumerate(order.detach().cpu().tolist()):
        buckets[rank % block_count].append(int(index))
    flattened = [index for bucket in buckets for index in bucket]
    return torch_module.tensor(flattened[:size], dtype=torch_module.long, device=order.device)


def _compare_layers(
    reference_layer: Any,
    candidate_layer: Any,
    samples: list[Any],
    *,
    decoder_parent: Any,
    layer_index: int,
    device: str,
    max_samples: int,
    batch_label: str,
    forward_layer_sample: Any,
    extract_layer_hidden_state: Any,
    sync_device: Any,
    torch_module: Any,
) -> dict[str, Any]:
    total = len(samples) if max_samples <= 0 else min(len(samples), int(max_samples))
    if total <= 0:
        return _empty_compare()
    sq_sum = 0.0
    ref_sq_sum = 0.0
    abs_sum = 0.0
    max_abs = 0.0
    count = 0
    top1_matches = 0
    token_count = 0
    kl_values = []
    started = time.perf_counter()
    with torch_module.no_grad():
        for sample in log.progress(samples[:total], batch_label, total=total):
            ref = extract_layer_hidden_state(
                forward_layer_sample(
                    reference_layer,
                    sample,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                )
            ).float()
            cand = extract_layer_hidden_state(
                forward_layer_sample(
                    candidate_layer,
                    sample,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                )
            ).float()
            diff = cand - ref
            sq_sum += float(diff.pow(2).sum().item())
            ref_sq_sum += float(ref.pow(2).sum().item())
            abs_sum += float(diff.abs().sum().item())
            max_abs = max(max_abs, float(diff.abs().max().item()))
            count += int(diff.numel())
            ref_flat = ref.reshape(-1, ref.shape[-1])
            cand_flat = cand.reshape(-1, cand.shape[-1])
            ref_probs = torch_module.nn.functional.softmax(ref_flat, dim=-1)
            cand_log_probs = torch_module.nn.functional.log_softmax(cand_flat, dim=-1)
            kl = torch_module.nn.functional.kl_div(
                cand_log_probs,
                ref_probs,
                reduction="none",
            ).sum(dim=-1)
            kl_values.append(kl.detach().cpu())
            top1_matches += int((cand_flat.argmax(dim=-1) == ref_flat.argmax(dim=-1)).sum().item())
            token_count += int(ref_flat.shape[0])
    sync_device(torch_module.device(device))
    kl_all = torch_module.cat(kl_values).float() if kl_values else None
    mse = sq_sum / max(count, 1)
    rel_mse = sq_sum / max(ref_sq_sum, torch_module.finfo(torch_module.float32).eps)
    return {
        "samples": int(total),
        "tokens": int(token_count),
        "mse": float(mse),
        "rmse": float(mse**0.5),
        "relative_mse": float(rel_mse),
        "relative_rmse": float(rel_mse**0.5),
        "mae": float(abs_sum / max(count, 1)),
        "max_abs": float(max_abs),
        "kl_mean": float(kl_all.mean().item()) if kl_all is not None else None,
        "kl_p95": float(torch_module.quantile(kl_all, 0.95).item()) if kl_all is not None else None,
        "kl_max": float(kl_all.max().item()) if kl_all is not None else None,
        "top1_agree": float(top1_matches / max(token_count, 1)),
        "seconds": float(time.perf_counter() - started),
    }


def _empty_compare() -> dict[str, Any]:
    return {
        "samples": 0,
        "tokens": 0,
        "mse": None,
        "rmse": None,
        "relative_mse": None,
        "relative_rmse": None,
        "mae": None,
        "max_abs": None,
        "kl_mean": None,
        "kl_p95": None,
        "kl_max": None,
        "top1_agree": None,
        "seconds": 0.0,
    }


def _h_loss(reference_weight: Any, candidate_weight: Any, hessian: Any, *, row_chunk_size: int = 128) -> float:
    err = (candidate_weight - reference_weight).float()
    H = hessian.float()
    total = 0.0
    for start in range(0, int(err.shape[0]), max(1, int(row_chunk_size))):
        chunk = err[start : start + row_chunk_size]
        total += float((chunk.matmul(H) * chunk).sum().item())
    return 0.5 * total


def _filter_group_names(names: list[str], *, selected_modules: set[str] | None) -> list[str]:
    if selected_modules is None:
        return list(names)
    return [name for name in names if name in selected_modules]


def _freeze(module: Any) -> None:
    for param in module.parameters():
        param.requires_grad_(False)


def _resolve_layer_indices(raw: Any, layer_limit: int) -> list[int]:
    if raw is None or raw == "":
        return list(range(layer_limit))
    values = [int(item) for item in (raw.split(",") if isinstance(raw, str) else raw)]
    unknown = sorted(index for index in values if index < 0 or index >= layer_limit)
    if unknown:
        raise ValueError(f"FFN permutation bench layer indices out of range: {unknown}")
    return sorted(set(values))


def _resolve_permutations(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        raw = [{"name": "identity", "kind": "identity"}]
    if not isinstance(raw, list):
        raise ValueError("ffn_perm_bench permutations must be a list.")
    result: list[dict[str, Any]] = []
    names = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each ffn_perm_bench permutation must be a mapping.")
        kind = str(item.get("kind") or item.get("name") or "identity")
        name = str(item.get("name") or kind)
        if name in names:
            raise ValueError(f"Duplicate ffn_perm_bench permutation name: {name}")
        names.add(name)
        result.append({"name": name, "kind": kind, **dict(item)})
    return result


def _resolve_compare_config(raw: Any) -> dict[str, Any]:
    cfg = dict(raw or {})
    return {
        "invariance_samples": int(cfg.get("invariance_samples", 2)),
        "compressed_samples": int(cfg.get("compressed_samples", 4)),
    }


def _validate_ffn_perm_config(config: dict[str, Any]) -> None:
    if "data" not in config:
        raise ValueError("step: ffn_perm_bench requires data: {...}.")
    unsupported = sorted(key for key in ("include_module_patterns", "exclude_module_patterns") if key in config)
    if unsupported:
        raise ValueError(
            "step: ffn_perm_bench uses explicit FFN layer/module selection and does not "
            f"support selector keys: {unsupported}."
        )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _summary_markdown(rows: list[dict[str, Any]], variants: list[dict[str, Any]]) -> str:
    lines = [
        "# FFN Permutation Bench",
        "",
        "## Variant Output Proxy",
        "",
        "| layer | permutation | Wanda dev | edit frac | exact | p99 dev | swaps | score mode | score gain | inv max abs | inv rel mse | compressed KL | compressed rel MSE | compressed top1 | collect s | solve s |",
        "|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in sorted(variants, key=lambda item: (int(item["layer_index"]), str(item["permutation"]))):
        inv = dict(variant.get("invariance") or {})
        comp = dict(variant.get("compressed_vs_dense") or {})
        projection = dict(variant.get("wanda_projection") or {})
        score_label = str(projection.get("swap_score_mode") or "")
        sampler_label = str(projection.get("swap_sampler") or "")
        if sampler_label and sampler_label != "uniform":
            score_label = f"{score_label}/{sampler_label}" if score_label else sampler_label
        lines.append(
            "| "
            f"{variant['layer_index']} | "
            f"{variant['permutation']} | "
            f"{_fmt(projection.get('abs_dev_mean'))} | "
            f"{_fmt(projection.get('edit_frac'))} | "
            f"{_fmt(projection.get('exact_group_frac'))} | "
            f"{_fmt(projection.get('abs_dev_p99'))} | "
            f"{projection.get('swap_accepted', '')} | "
            f"{score_label} | "
            f"{_fmt(projection.get('swap_score_gain_sum'))} | "
            f"{_fmt(inv.get('max_abs'))} | "
            f"{_fmt(inv.get('relative_mse'))} | "
            f"{_fmt(comp.get('kl_mean'))} | "
            f"{_fmt(comp.get('relative_mse'))} | "
            f"{_fmt(comp.get('top1_agree'))} | "
            f"{_fmt(variant.get('collect_s'))} | "
            f"{_fmt(variant.get('solve_s'))} |"
        )
    lines.extend(
        [
            "",
            "## Module H-Loss",
            "",
            "| layer | permutation | module | H-loss norm | sparsity | method s |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for row in sorted(
        rows,
        key=lambda item: (int(item["layer_index"]), str(item["permutation"]), str(item["relative_name"])),
    ):
        lines.append(
            "| "
            f"{row['layer_index']} | "
            f"{row['permutation']} | "
            f"{row['relative_name']} | "
            f"{_fmt(row.get('h_loss_norm'))} | "
            f"{_fmt(row.get('sparsity'))} | "
            f"{_fmt(row.get('method_s'))} |"
        )
    return "\n".join(lines) + "\n"


def _scalar_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any) -> str:
    scalar = _scalar_or_none(value)
    if scalar is None:
        return ""
    if scalar == 0:
        return "0"
    if abs(scalar) < 1e-4 or abs(scalar) >= 1e4:
        return f"{scalar:.4e}"
    return f"{scalar:.6f}"
