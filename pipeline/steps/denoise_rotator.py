from __future__ import annotations

import copy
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


ROTATOR_MODULES = [
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
]
INPUT_SIDE_MODULES = {
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
}
OUTPUT_SIDE_MODULES = {"self_attn.o_proj", "mlp.down_proj"}


def denoise_rotator_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("denoise_rotator requires model, tokenizer, and device.")

    _validate_runtime_state(context)
    _install_obr_standalone_path()

    import torch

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
    from obr_standalone.layer_runner import LayerRunnerOptions, resolve_module, sync_device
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
    calibration_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    if not calibration_batches:
        raise ValueError("denoise_rotator could not build calibration batches.")
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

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
    standalone_config = replace(
        standalone_config,
        calibration=replace(
            standalone_config.calibration,
            nsamples=len(calibration_batches),
            seqlen=int(data_cfg.get("seq_len") or data_cfg.get("max_length") or 0),
        ),
    )
    execution = _resolve_execution_options(config, layer_runner_options_cls=LayerRunnerOptions)
    train_cfg = _resolve_rotator_train_config(config)

    layers_prefix, layers = _resolve_decoder_layers(model)
    if not layers:
        raise ValueError("denoise_rotator could not find decoder layers.")
    layer_limit = _resolve_layer_limit(
        len(layers),
        getattr(standalone_config.compression, "max_obr_layers", None),
    )
    layer_indices = _resolve_layer_indices(config.get("layers"), layer_limit)
    if not layer_indices:
        raise ValueError("denoise_rotator selected no layers.")
    last_layer = max(layer_indices)
    decoder_parent = _resolve_decoder_parent(model, layers_prefix)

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
    started = time.perf_counter()
    for layer_index in log.progress(range(last_layer + 1), "denoise rotator layers", total=last_layer + 1):
        layer = layers[layer_index]
        if layer_index in layer_indices:
            layer_prefix = f"{layers_prefix}.{layer_index}"
            row = _train_and_apply_layer_rotation(
                layer=layer,
                layers=layers,
                layer_index=layer_index,
                layer_prefix=layer_prefix,
                samples=layer_samples,
                decoder_parent=decoder_parent,
                device=str(device),
                config=train_cfg,
                resolve_module=resolve_module,
                wrapper_cls=OBRWrapper,
                forward_layer_sample=_forward_layer_sample,
                extract_layer_hidden_state=_extract_layer_hidden_state,
                sync_device=sync_device,
                torch_module=torch,
            )
            rows.append(row)
            layer = layers[layer_index]
        if layer_index < last_layer:
            layer_samples = _propagate_layer_samples(
                layer=layer,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                samples=layer_samples,
                device=str(device),
                cache_device=str(execution["cache_device"]),
                progress_label=f"denoise rotator propagate L{layer_index}",
            )

    _write_jsonl(artifacts.step_dir / "denoise_rotator_layers.jsonl", rows)
    context.write_text(
        artifacts.step_dir / "denoise_rotator_summary.md",
        _summary_markdown(rows, config=train_cfg),
    )
    context.replace_runtime_namespace(
        "denoise_rotator",
        {
            "enabled": True,
            "layers": [int(index) for index in layer_indices],
            "block_size": int(train_cfg["block_size"]),
            "objective": str(train_cfg["objective"]),
            "scope": str(train_cfg["scope"]),
            "axis": str(train_cfg["axis"]),
        },
    )
    artifacts.metrics["layers"] = float(len(rows))
    artifacts.metrics["total_s"] = time.perf_counter() - started
    artifacts.metrics["mean_loss_gain"] = (
        sum(float(row["loss_initial"]) - float(row["loss_final"]) for row in rows)
        / float(len(rows))
        if rows
        else 0.0
    )


def _resolve_rotator_train_config(config: dict[str, Any]) -> dict[str, Any]:
    raw = copy.deepcopy(config.get("rotator") or config.get("denoise_rotator") or {})
    if not isinstance(raw, dict):
        raise ValueError("denoise_rotator rotator config must be a mapping.")
    raw.setdefault("modules", list(ROTATOR_MODULES))
    raw.setdefault("scope", "shared_layer")
    raw.setdefault("axis", "denoise_residual")
    raw.setdefault("objective", "nm_entropy")
    raw.setdefault("score", "no_comp")
    raw.setdefault("block_size", 64)
    raw.setdefault("steps", 80)
    raw.setdefault("lr", 0.01)
    raw.setdefault("weight_decay", 0.0)
    raw.setdefault("grad_clip_norm", 1.0)
    raw.setdefault("init_noise", 0.01)
    raw.setdefault("loss_input_weight", 1.0)
    raw.setdefault("loss_output_weight", 1.0)
    raw.setdefault("max_train_samples", None)
    raw.setdefault("objective_max_rows", None)
    raw.setdefault("objective_row_select", "top_norm")
    raw.setdefault("schur_damp", 1.0e-4)
    raw.setdefault("compare_samples", 2)
    raw.setdefault("log_every", 10)
    raw.setdefault("rope_pairing", "half")
    raw.setdefault("rope_rotary_dim", "auto")
    objective = str(raw["objective"])
    if objective not in {"nm_entropy", "nm_gap", "nm_prune_ratio", "nm_prune_loss", "schur_prune_ratio", "mixed"}:
        raise ValueError(f"Unsupported denoise rotator objective: {objective!r}")
    scope = str(raw["scope"])
    if scope not in {"shared_layer", "per_module"}:
        raise ValueError(f"Unsupported denoise rotator scope: {scope!r}")
    axis = str(raw["axis"])
    if axis not in {"denoise_residual", "columns", "attention_value_gauge", "attention_qk_rope_gauge"}:
        raise ValueError(f"Unsupported denoise rotator axis: {axis!r}")
    score = str(raw["score"])
    if score not in {"no_comp", "wanda", "magnitude"}:
        raise ValueError(f"Unsupported denoise rotator score: {score!r}")
    row_select = str(raw["objective_row_select"])
    if row_select not in {"top_norm", "stride", "first"}:
        raise ValueError(f"Unsupported denoise rotator objective_row_select: {row_select!r}")
    rope_pairing = str(raw["rope_pairing"])
    if rope_pairing not in {"half", "interleaved"}:
        raise ValueError(f"Unsupported denoise rotator rope_pairing: {rope_pairing!r}")
    modules = [str(name) for name in raw.get("modules") or []]
    unknown = sorted(set(modules) - set(ROTATOR_MODULES))
    if unknown:
        raise ValueError(f"denoise_rotator supports only standard block modules, got: {unknown}")
    raw["modules"] = modules
    return raw


def _resolve_layer_indices(raw: Any, layer_limit: int) -> list[int]:
    if raw is None:
        return list(range(layer_limit))
    if isinstance(raw, int):
        values = [raw]
    else:
        values = [int(value) for value in raw]
    selected = sorted({value for value in values if 0 <= value < layer_limit})
    if len(selected) != len(set(values)):
        invalid = sorted(set(values) - set(selected))
        raise ValueError(f"denoise_rotator layer indices out of range: {invalid}")
    return selected


def _train_and_apply_layer_rotation(
    *,
    layer: Any,
    layers: Any,
    layer_index: int,
    layer_prefix: str,
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    config: dict[str, Any],
    resolve_module: Any,
    wrapper_cls: Any,
    forward_layer_sample: Any,
    extract_layer_hidden_state: Any,
    sync_device: Any,
    torch_module: Any,
) -> dict[str, Any]:
    torch = torch_module
    layer = layer.to(device)
    layer.eval()
    _freeze(layer)
    reference_layer = copy.deepcopy(layer).to(device)
    reference_layer.eval()
    _freeze(reference_layer)

    modules = _available_modules(layer, config["modules"], resolve_module)
    if not modules:
        raise ValueError(f"{layer_prefix}: denoise_rotator matched no modules.")

    collect_started = time.perf_counter()
    module_stats = _collect_module_statistics(
        layer=layer,
        layer_index=layer_index,
        modules=modules,
        samples=samples,
        decoder_parent=decoder_parent,
        device=device,
        resolve_module=resolve_module,
        wrapper_cls=wrapper_cls,
        forward_layer_sample=forward_layer_sample,
        torch_module=torch,
        max_train_samples=config.get("max_train_samples"),
        axis=str(config["axis"]),
    )
    collect_s = time.perf_counter() - collect_started

    hidden_size = _infer_hidden_size(layer)
    train_started = time.perf_counter()
    if str(config["axis"]) == "attention_value_gauge":
        runtime_mode = "attention_value_gauge_folded"
        train_result = _train_attention_value_gauge_rotation(
            module_stats,
            config=config,
            device=torch.device(device),
            torch_module=torch,
        )
        _apply_attention_value_gauge_rotation(
            layer,
            rotation=train_result["rotation"],
            resolve_module=resolve_module,
            torch_module=torch,
        )
        hidden_size = int(train_result["rotation"].shape[0])
    elif str(config["axis"]) == "attention_qk_rope_gauge":
        runtime_mode = "attention_qk_rope_gauge_folded"
        qk_geometry = _infer_attention_qk_geometry(
            layer,
            layer_index=layer_index,
            resolve_module=resolve_module,
            rotary_dim_config=config.get("rope_rotary_dim", "auto"),
        )
        train_result = _train_attention_qk_rope_gauge_rotation(
            module_stats,
            head_dim=int(qk_geometry["head_dim"]),
            rotary_dim=int(qk_geometry["rotary_dim"]),
            q_heads=int(qk_geometry["q_heads"]),
            k_heads=int(qk_geometry["k_heads"]),
            config=config,
            device=torch.device(device),
            torch_module=torch,
        )
        _apply_attention_qk_rope_gauge_rotation(
            layer,
            rotation=train_result["rotation"],
            head_dim=int(qk_geometry["head_dim"]),
            rotary_dim=int(qk_geometry["rotary_dim"]),
            q_heads=int(qk_geometry["q_heads"]),
            k_heads=int(qk_geometry["k_heads"]),
            resolve_module=resolve_module,
            torch_module=torch,
        )
        hidden_size = int(qk_geometry["head_dim"])
    elif str(config["scope"]) == "per_module":
        runtime_mode = "module_local_hooks"
        train_result = _train_per_module_rotations(
            module_stats,
            config=config,
            device=torch.device(device),
            torch_module=torch,
        )
        _apply_module_specific_rotations(
            layer,
            rotations=train_result["rotations"],
            resolve_module=resolve_module,
            torch_module=torch,
            axis=str(config["axis"]),
        )
    else:
        runtime_mode = "module_local_hooks"
        hidden_size = _infer_hidden_size(layer)
        train_result = _train_shared_rotation(
            hidden_size,
            module_stats,
            config=config,
            device=torch.device(device),
            torch_module=torch,
        )
        _apply_module_specific_rotations(
            layer,
            rotations={name: train_result["rotation"] for name in modules},
            resolve_module=resolve_module,
            torch_module=torch,
            axis=str(config["axis"]),
        )
    train_s = time.perf_counter() - train_started
    layers[layer_index] = layer
    sync_device(torch.device(device))

    invariance = _compare_layers(
        reference_layer,
        layer,
        samples,
        decoder_parent=decoder_parent,
        layer_index=layer_index,
        device=device,
        max_samples=int(config["compare_samples"]),
        forward_layer_sample=forward_layer_sample,
        extract_layer_hidden_state=extract_layer_hidden_state,
        sync_device=sync_device,
        torch_module=torch,
    )
    del reference_layer
    return {
        "layer_index": int(layer_index),
        "layer_prefix": layer_prefix,
        "modules": modules,
        "hidden_size": int(hidden_size),
        "scope": str(config["scope"]),
        "axis": str(config["axis"]),
        "block_size": int(config["block_size"]),
        "objective": str(config["objective"]),
        "score": str(config["score"]),
        "runtime_mode": runtime_mode,
        "steps": int(config["steps"]),
        "lr": float(config["lr"]),
        "loss_initial": float(train_result["loss_initial"]),
        "loss_final": float(train_result["loss_final"]),
        "loss_gain": float(train_result["loss_initial"] - train_result["loss_final"]),
        "collect_s": collect_s,
        "train_s": train_s,
        "loss_trace": train_result["loss_trace"],
        "per_module_loss": train_result.get("per_module_loss", {}),
        "module_stats": {
            name: {
                "shape": list(payload["weight"].shape),
                "side": payload["side"],
                "h_diag_mean": float(payload["h_diag"].mean().item()),
                "h_diag_max": float(payload["h_diag"].max().item()),
            }
            for name, payload in module_stats.items()
        },
        "invariance": invariance,
    }


def _available_modules(layer: Any, modules: list[str], resolve_module: Any) -> list[str]:
    available = []
    for name in modules:
        try:
            resolve_module(layer, name)
        except AttributeError:
            continue
        available.append(name)
    return available


def _train_shared_rotation(
    hidden_size: int,
    module_stats: dict[str, dict[str, Any]],
    *,
    config: dict[str, Any],
    device: Any,
    torch_module: Any,
) -> dict[str, Any]:
    torch = torch_module
    rotator = _BlockOrthogonalRotation(
        hidden_size,
        block_size=int(config["block_size"]),
        init_noise=float(config["init_noise"]),
        device=device,
        dtype=torch.float32,
        torch_module=torch,
    )
    loss_initial, loss_final, loss_trace = _optimize_rotator(
        rotator,
        lambda: _rotation_objective(rotator, module_stats, config=config, torch_module=torch),
        config=config,
        torch_module=torch,
    )
    return {
        "rotation": rotator.full_matrix().detach(),
        "loss_initial": loss_initial,
        "loss_final": loss_final,
        "loss_trace": loss_trace,
    }


def _train_per_module_rotations(
    module_stats: dict[str, dict[str, Any]],
    *,
    config: dict[str, Any],
    device: Any,
    torch_module: Any,
) -> dict[str, Any]:
    torch = torch_module
    rotations = {}
    per_module_loss = {}
    loss_trace = []
    total_initial = 0.0
    total_final = 0.0
    for name, payload in module_stats.items():
        dim = int(payload["weight"].shape[1] if payload["side"] == "input" else payload["weight"].shape[0])
        rotator = _BlockOrthogonalRotation(
            dim,
            block_size=min(int(config["block_size"]), dim),
            init_noise=float(config["init_noise"]),
            device=device,
            dtype=torch.float32,
            torch_module=torch,
        )
        one_stats = {name: payload}
        loss_initial, loss_final, trace = _optimize_rotator(
            rotator,
            lambda one_stats=one_stats, rotator=rotator: _rotation_objective(
                rotator,
                one_stats,
                config=config,
                torch_module=torch,
            ),
            config=config,
            torch_module=torch,
        )
        rotations[name] = rotator.full_matrix().detach()
        per_module_loss[name] = {
            "initial": loss_initial,
            "final": loss_final,
            "gain": loss_initial - loss_final,
        }
        total_initial += loss_initial
        total_final += loss_final
        for row in trace:
            tagged = dict(row)
            tagged["module"] = name
            loss_trace.append(tagged)
    return {
        "rotations": rotations,
        "loss_initial": total_initial,
        "loss_final": total_final,
        "loss_trace": loss_trace,
        "per_module_loss": per_module_loss,
    }


def _train_attention_value_gauge_rotation(
    module_stats: dict[str, dict[str, Any]],
    *,
    config: dict[str, Any],
    device: Any,
    torch_module: Any,
) -> dict[str, Any]:
    torch = torch_module
    v_stats = module_stats.get("self_attn.v_proj")
    o_stats = module_stats.get("self_attn.o_proj")
    if v_stats is None or o_stats is None:
        raise ValueError("attention_value_gauge requires self_attn.v_proj and self_attn.o_proj stats.")
    value_dim = int(v_stats["weight"].shape[0])
    if int(o_stats["weight"].shape[1]) % value_dim != 0:
        raise ValueError(
            "attention_value_gauge expected o_proj input dim to be a multiple of v_proj output dim, "
            f"got {tuple(o_stats['weight'].shape)} and v dim {value_dim}."
        )
    rotator = _BlockOrthogonalRotation(
        value_dim,
        block_size=min(int(config["block_size"]), value_dim),
        init_noise=float(config["init_noise"]),
        device=device,
        dtype=torch.float32,
        torch_module=torch,
    )
    loss_initial, loss_final, loss_trace = _optimize_rotator(
        rotator,
        lambda: _attention_value_gauge_objective(
            rotator,
            v_stats=v_stats,
            o_stats=o_stats,
            config=config,
            torch_module=torch,
        ),
        config=config,
        torch_module=torch,
    )
    return {
        "rotation": rotator.full_matrix().detach(),
        "loss_initial": loss_initial,
        "loss_final": loss_final,
        "loss_trace": loss_trace,
        "per_module_loss": {
            "self_attn.v_proj+self_attn.o_proj": {
                "initial": loss_initial,
                "final": loss_final,
                "gain": loss_initial - loss_final,
            }
        },
    }


def _train_attention_qk_rope_gauge_rotation(
    module_stats: dict[str, dict[str, Any]],
    *,
    head_dim: int,
    rotary_dim: int,
    q_heads: int,
    k_heads: int,
    config: dict[str, Any],
    device: Any,
    torch_module: Any,
) -> dict[str, Any]:
    torch = torch_module
    q_stats = module_stats.get("self_attn.q_proj")
    k_stats = module_stats.get("self_attn.k_proj")
    if q_stats is None or k_stats is None:
        raise ValueError("attention_qk_rope_gauge requires self_attn.q_proj and self_attn.k_proj stats.")
    rotator = _RopePairRotation(
        head_dim,
        rotary_dim=int(rotary_dim),
        tail_block_size=int(config["block_size"]),
        init_noise=float(config["init_noise"]),
        pairing=str(config.get("rope_pairing", "half")),
        device=device,
        dtype=torch.float32,
        torch_module=torch,
    )
    loss_initial, loss_final, loss_trace = _optimize_rotator(
        rotator,
        lambda: _attention_qk_rope_gauge_objective(
            rotator,
            q_stats=q_stats,
            k_stats=k_stats,
            q_heads=int(q_heads),
            k_heads=int(k_heads),
            config=config,
            torch_module=torch,
        ),
        config=config,
        torch_module=torch,
    )
    return {
        "rotation": rotator.head_matrix().detach(),
        "loss_initial": loss_initial,
        "loss_final": loss_final,
        "loss_trace": loss_trace,
        "per_module_loss": {
            "self_attn.q_proj+self_attn.k_proj": {
                "initial": loss_initial,
                "final": loss_final,
                "gain": loss_initial - loss_final,
            }
        },
    }


def _attention_value_gauge_objective(
    rotator: _BlockOrthogonalRotation,
    *,
    v_stats: dict[str, Any],
    o_stats: dict[str, Any],
    config: dict[str, Any],
    torch_module: Any,
) -> tuple[Any, dict[str, float]]:
    v_salience = _output_side_salience(rotator, v_stats, score=str(config["score"]), torch_module=torch_module)
    o_salience = _attention_output_side_input_salience(
        rotator,
        o_stats,
        score=str(config["score"]),
        torch_module=torch_module,
    )
    v_loss = _salience_loss(v_salience, objective=str(config["objective"]), torch_module=torch_module)
    o_loss = _salience_loss(o_salience, objective=str(config["objective"]), torch_module=torch_module)
    total = float(config["loss_input_weight"]) * v_loss + float(config["loss_output_weight"]) * o_loss
    return total, {
        "input_loss": float(v_loss.detach().item()),
        "output_loss": float(o_loss.detach().item()),
    }


def _attention_qk_rope_gauge_objective(
    rotator: "_RopePairRotation",
    *,
    q_stats: dict[str, Any],
    k_stats: dict[str, Any],
    q_heads: int,
    k_heads: int,
    config: dict[str, Any],
    torch_module: Any,
) -> tuple[Any, dict[str, float]]:
    q_salience = _rope_pair_output_salience(
        rotator,
        q_stats,
        head_count=int(q_heads),
        score=str(config["score"]),
        torch_module=torch_module,
    )
    k_salience = _rope_pair_output_salience(
        rotator,
        k_stats,
        head_count=int(k_heads),
        score=str(config["score"]),
        torch_module=torch_module,
    )
    q_loss = _salience_loss(q_salience, objective=str(config["objective"]), torch_module=torch_module)
    k_loss = _salience_loss(k_salience, objective=str(config["objective"]), torch_module=torch_module)
    total = float(config["loss_input_weight"]) * q_loss + float(config["loss_output_weight"]) * k_loss
    return total, {
        "input_loss": float(q_loss.detach().item()),
        "output_loss": float(k_loss.detach().item()),
    }


def _optimize_rotator(
    rotator: _BlockOrthogonalRotation,
    objective_fn: Any,
    *,
    config: dict[str, Any],
    torch_module: Any,
) -> tuple[float, float, list[dict[str, Any]]]:
    torch = torch_module
    optimizer = torch.optim.AdamW(
        rotator.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    loss_trace = []
    loss_initial = None
    loss_final = None
    log_every = max(0, int(config.get("log_every") or 0))
    for step in range(int(config["steps"]) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, parts = objective_fn()
        if loss_initial is None:
            loss_initial = float(loss.detach().item())
        if step == int(config["steps"]):
            loss_final = float(loss.detach().item())
            loss_trace.append({"step": step, "loss": loss_final, **parts})
            break
        loss.backward()
        grad_clip = float(config["grad_clip_norm"])
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(rotator.parameters(), grad_clip)
        optimizer.step()
        if log_every and (step == 0 or (step + 1) % log_every == 0):
            loss_trace.append({"step": step + 1, "loss": float(loss.detach().item()), **parts})
    return float(loss_initial), float(loss_final), loss_trace


def _collect_module_statistics(
    *,
    layer: Any,
    layer_index: int,
    modules: list[str],
    samples: list[Any],
    decoder_parent: Any,
    device: str,
    resolve_module: Any,
    wrapper_cls: Any,
    forward_layer_sample: Any,
    torch_module: Any,
    max_train_samples: int | None,
    axis: str,
) -> dict[str, dict[str, Any]]:
    torch = torch_module
    wrappers = {}
    handles = []
    sample_limit = len(samples) if max_train_samples is None else min(len(samples), int(max_train_samples))
    sample_limit = max(1, sample_limit)

    def _add_batch(_module: Any, inputs: tuple[Any, ...], output: Any, *, name: str) -> None:
        if not inputs:
            return
        wrappers[name].add_batch(
            inputs[0].detach(),
            output.detach() if hasattr(output, "detach") else output,
        )

    try:
        for name in modules:
            module = resolve_module(layer, name)
            wrapper = wrapper_cls(module)
            wrapper.name = name
            wrappers[name] = wrapper
            handles.append(
                module.register_forward_hook(
                    lambda module, inputs, output, name=name: _add_batch(
                        module,
                        inputs,
                        output,
                        name=name,
                    )
                )
            )
        with torch.no_grad():
            for sample in samples[:sample_limit]:
                forward_layer_sample(
                    layer,
                    sample,
                    decoder_parent=decoder_parent,
                    layer_index=layer_index,
                    device=device,
                )
    finally:
        for handle in handles:
            handle.remove()

    stats = {}
    for name, wrapper in wrappers.items():
        weight = wrapper.layer.weight.detach().float()
        hessian = wrapper.H.detach().float()
        h_diag = hessian.diagonal().detach().float().abs().clamp_min(1.0e-12)
        side = _module_rotation_side(name, axis=axis)
        stats[name] = {
            "weight": weight,
            "hessian": hessian,
            "h_diag": h_diag,
            "side": side,
        }
        wrapper.free()
    return stats


class _BlockOrthogonalRotation:
    def __init__(
        self,
        dim: int,
        *,
        block_size: int,
        init_noise: float,
        device: Any,
        dtype: Any,
        torch_module: Any,
    ) -> None:
        torch = torch_module
        self.dim = int(dim)
        self.block_size = max(1, int(block_size))
        self.slices = [
            slice(start, min(start + self.block_size, self.dim))
            for start in range(0, self.dim, self.block_size)
        ]
        self.params = torch.nn.ParameterList()
        for slc in self.slices:
            size = int(slc.stop - slc.start)
            init = torch.eye(size, device=device, dtype=dtype)
            if float(init_noise) > 0:
                init = init + float(init_noise) * torch.randn_like(init)
            self.params.append(torch.nn.Parameter(init))

    def parameters(self) -> Any:
        return self.params.parameters()

    def block_matrices(self) -> list[Any]:
        return [_qr_orthogonal(param) for param in self.params]

    def iter_blocks(self) -> Any:
        for slc, param in zip(self.slices, self.params, strict=True):
            q = _qr_orthogonal(param)
            yield slc, q

    def full_matrix(self) -> Any:
        first = self.params[0]
        torch = __import__("torch")
        out = torch.zeros(self.dim, self.dim, device=first.device, dtype=first.dtype)
        for slc, q in self.iter_blocks():
            out[slc, slc] = q
        return out


class _RopePairRotation:
    def __init__(
        self,
        head_dim: int,
        *,
        rotary_dim: int,
        tail_block_size: int,
        init_noise: float,
        pairing: str,
        device: Any,
        dtype: Any,
        torch_module: Any,
    ) -> None:
        torch = torch_module
        self.head_dim = int(head_dim)
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError(f"RoPE pair gauge requires an even positive head_dim, got {head_dim}.")
        self.rotary_dim = int(rotary_dim)
        if self.rotary_dim <= 0 or self.rotary_dim > self.head_dim or self.rotary_dim % 2 != 0:
            raise ValueError(
                f"RoPE pair gauge requires an even rotary_dim in (0, head_dim], "
                f"got rotary_dim={rotary_dim}, head_dim={head_dim}."
            )
        self.pairing = str(pairing)
        if self.pairing not in {"half", "interleaved"}:
            raise ValueError(f"Unsupported RoPE pairing: {pairing!r}")
        init = float(init_noise) * torch.randn(self.rotary_dim // 2, device=device, dtype=dtype)
        self.angles = torch.nn.Parameter(init)
        self.tail_slices = [
            slice(start, min(start + max(1, int(tail_block_size)), self.head_dim))
            for start in range(self.rotary_dim, self.head_dim, max(1, int(tail_block_size)))
        ]
        self.tail_params = torch.nn.ParameterList()
        for slc in self.tail_slices:
            size = int(slc.stop - slc.start)
            tail_init = torch.eye(size, device=device, dtype=dtype)
            if float(init_noise) > 0:
                tail_init = tail_init + float(init_noise) * torch.randn_like(tail_init)
            self.tail_params.append(torch.nn.Parameter(tail_init))

    def parameters(self) -> list[Any]:
        return [self.angles, *list(self.tail_params)]

    def head_matrix(self) -> Any:
        torch = __import__("torch")
        dtype = self.angles.dtype
        device = self.angles.device
        matrix = torch.eye(self.head_dim, device=device, dtype=dtype)
        cos = torch.cos(self.angles)
        sin = torch.sin(self.angles)
        half = self.rotary_dim // 2
        for index in range(half):
            if self.pairing == "half":
                first = index
                second = index + half
            else:
                first = 2 * index
                second = first + 1
            matrix[first, first] = cos[index]
            matrix[first, second] = -sin[index]
            matrix[second, first] = sin[index]
            matrix[second, second] = cos[index]
        for slc, param in zip(self.tail_slices, self.tail_params, strict=True):
            matrix[slc, slc] = _qr_orthogonal(param)
        return matrix


def _qr_orthogonal(param: Any) -> Any:
    import torch

    q, r = torch.linalg.qr(param)
    sign = torch.sign(torch.diagonal(r))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return q * sign.unsqueeze(0)


def _rotation_objective(
    rotator: _BlockOrthogonalRotation,
    module_stats: dict[str, dict[str, Any]],
    *,
    config: dict[str, Any],
    torch_module: Any,
) -> tuple[Any, dict[str, float]]:
    torch = torch_module
    total = None
    input_loss = None
    output_loss = None
    for name, payload in module_stats.items():
        if payload["side"] == "input":
            weight = float(config["loss_input_weight"])
            side_loss = _side_rotation_loss(
                rotator,
                payload,
                side="input",
                config=config,
                torch_module=torch,
            )
            input_loss = side_loss if input_loss is None else input_loss + side_loss
        else:
            weight = float(config["loss_output_weight"])
            side_loss = _side_rotation_loss(
                rotator,
                payload,
                side="output",
                config=config,
                torch_module=torch,
            )
            output_loss = side_loss if output_loss is None else output_loss + side_loss
        total = weight * side_loss if total is None else total + weight * side_loss
    if total is None:
        raise RuntimeError("denoise rotator objective received no module stats.")
    return total, {
        "input_loss": float(input_loss.detach().item()) if input_loss is not None else 0.0,
        "output_loss": float(output_loss.detach().item()) if output_loss is not None else 0.0,
    }


def _side_rotation_loss(
    rotator: _BlockOrthogonalRotation,
    payload: dict[str, Any],
    *,
    side: str,
    config: dict[str, Any],
    torch_module: Any,
) -> Any:
    objective = str(config["objective"])
    if objective == "schur_prune_ratio":
        if side != "input":
            raise ValueError("schur_prune_ratio is currently supported only for input/column rotations.")
        return _input_side_schur_prune_ratio_loss(
            rotator,
            payload,
            max_rows=config.get("objective_max_rows"),
            row_select=str(config.get("objective_row_select", "top_norm")),
            damp=float(config.get("schur_damp", 1.0e-4)),
            torch_module=torch_module,
        )
    if side == "input":
        salience = _input_side_salience(rotator, payload, score=str(config["score"]), torch_module=torch_module)
    else:
        salience = _output_side_salience(rotator, payload, score=str(config["score"]), torch_module=torch_module)
    return _salience_loss(salience, objective=objective, torch_module=torch_module)


def _input_side_salience(
    rotator: _BlockOrthogonalRotation,
    payload: dict[str, Any],
    *,
    score: str,
    torch_module: Any,
) -> Any:
    torch = torch_module
    weight = payload["weight"]
    hessian = payload["hessian"]
    blocks = []
    h_diag_blocks = []
    for slc, q in rotator.iter_blocks():
        blocks.append(weight[:, slc] @ q.T)
        h_block = hessian[slc, slc]
        h_diag_blocks.append(torch.diagonal(q @ h_block @ q.T).abs().clamp_min(1.0e-12))
    rotated_weight = torch.cat(blocks, dim=1)
    h_diag = torch.cat(h_diag_blocks, dim=0)
    return _score_salience(rotated_weight, h_diag, score=score, torch_module=torch)


def _attention_output_side_input_salience(
    rotator: _BlockOrthogonalRotation,
    payload: dict[str, Any],
    *,
    score: str,
    torch_module: Any,
) -> Any:
    torch = torch_module
    weight = payload["weight"]
    hessian = payload["hessian"]
    value_dim = int(rotator.dim)
    if int(weight.shape[1]) % value_dim != 0:
        raise ValueError(
            f"Expected o_proj input dim divisible by value dim {value_dim}, got {tuple(weight.shape)}."
        )
    repeated_heads = int(weight.shape[1]) // value_dim
    blocks = []
    h_diag_blocks = []
    for head in range(repeated_heads):
        head_offset = head * value_dim
        for slc, q in rotator.iter_blocks():
            col_slc = slice(head_offset + slc.start, head_offset + slc.stop)
            blocks.append(weight[:, col_slc] @ q.T)
            h_block = hessian[col_slc, col_slc]
            h_diag_blocks.append(torch.diagonal(q @ h_block @ q.T).abs().clamp_min(1.0e-12))
    rotated_weight = torch.cat(blocks, dim=1)
    h_diag = torch.cat(h_diag_blocks, dim=0)
    return _score_salience(rotated_weight, h_diag, score=score, torch_module=torch)


def _input_side_schur_prune_ratio_loss(
    rotator: _BlockOrthogonalRotation,
    payload: dict[str, Any],
    *,
    max_rows: Any,
    row_select: str,
    damp: float,
    torch_module: Any,
) -> Any:
    torch = torch_module
    weight = payload["weight"]
    hessian = payload["hessian"]
    row_index = _objective_row_index(
        weight,
        max_rows=max_rows,
        row_select=row_select,
        torch_module=torch,
    )
    if row_index is not None:
        weight = weight.index_select(0, row_index)
    losses = []
    for slc, q in rotator.iter_blocks():
        block_weight = weight[:, slc] @ q.T
        block_hessian = hessian[slc, slc]
        block_hessian = q @ block_hessian @ q.T
        losses.append(
            _schur_prune_ratio_loss_for_block(
                block_weight,
                block_hessian,
                damp=float(damp),
                torch_module=torch,
            )
        )
    if not losses:
        return weight.new_tensor(0.0)
    return torch.stack(losses).mean()


def _objective_row_index(
    weight: Any,
    *,
    max_rows: Any,
    row_select: str,
    torch_module: Any,
) -> Any | None:
    if max_rows is None:
        return None
    limit = int(max_rows)
    rows = int(weight.shape[0])
    if limit <= 0 or limit >= rows:
        return None
    torch = torch_module
    if row_select == "first":
        return torch.arange(limit, device=weight.device, dtype=torch.long)
    if row_select == "stride":
        return torch.linspace(0, rows - 1, steps=limit, device=weight.device).round().long()
    if row_select == "top_norm":
        score = weight.float().pow(2).sum(dim=1)
        return torch.topk(score, limit, largest=True).indices
    raise ValueError(f"Unsupported objective_row_select: {row_select!r}")


def _schur_prune_ratio_loss_for_block(
    weight: Any,
    hessian: Any,
    *,
    damp: float,
    torch_module: Any,
) -> Any:
    torch = torch_module
    prune_m = 8
    prune_n = 4
    usable = int(weight.shape[1]) - (int(weight.shape[1]) % prune_m)
    if usable <= 0:
        return weight.new_tensor(0.0)
    weight = weight[:, :usable]
    hessian = hessian[:usable, :usable]
    groups = usable // prune_m
    grouped = weight.reshape(weight.shape[0], groups, prune_m)
    h_blocks = hessian.reshape(groups, prune_m, groups, prune_m)
    h_blocks = h_blocks[torch.arange(groups, device=weight.device), :, torch.arange(groups, device=weight.device), :]
    h_blocks = 0.5 * (h_blocks + h_blocks.transpose(-1, -2))
    keep_idx, pruned_idx = _nm_candidate_indices(
        keep_count=prune_m - prune_n,
        prune_m=prune_m,
        device=weight.device,
        torch_module=torch,
    )
    kernels = _schur_candidate_kernels(
        h_blocks,
        keep_idx=keep_idx,
        pruned_idx=pruned_idx,
        damp=float(damp),
        torch_module=torch,
    )
    candidate_count = int(pruned_idx.shape[0])
    gathered = torch.gather(
        grouped.unsqueeze(0).expand(candidate_count, -1, -1, -1),
        -1,
        pruned_idx[:, None, None, :].expand(-1, grouped.shape[0], groups, -1),
    )
    scores = torch.einsum("crgi,cgij,crgj->crg", gathered, kernels, gathered)
    best = scores.min(dim=0).values
    h_diag = h_blocks.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1.0e-12)
    denom = (grouped.float().pow(2) * h_diag.unsqueeze(0)).sum(dim=-1).clamp_min(1.0e-12)
    return (best / denom).mean()


def _nm_candidate_indices(
    *,
    keep_count: int,
    prune_m: int,
    device: Any,
    torch_module: Any,
) -> tuple[Any, Any]:
    torch = torch_module
    choices = list(combinations(range(int(prune_m)), int(keep_count)))
    keep_idx = torch.tensor(choices, dtype=torch.long, device=device)
    all_cols = set(range(int(prune_m)))
    pruned = [sorted(all_cols - set(choice)) for choice in choices]
    pruned_idx = torch.tensor(pruned, dtype=torch.long, device=device)
    return keep_idx, pruned_idx


def _candidate_subblocks(blocks: Any, row_idx: Any, col_idx: Any) -> Any:
    torch = __import__("torch")
    candidate_count = int(row_idx.shape[0])
    group_count = int(blocks.shape[0])
    row_count = int(row_idx.shape[1])
    col_count = int(col_idx.shape[1])
    candidate_ix = torch.arange(candidate_count, device=blocks.device)[:, None, None, None]
    group_ix = torch.arange(group_count, device=blocks.device)[None, :, None, None]
    rows = row_idx[:, None, :, None].expand(candidate_count, group_count, row_count, col_count)
    cols = col_idx[:, None, None, :].expand(candidate_count, group_count, row_count, col_count)
    expanded = blocks.unsqueeze(0).expand(candidate_count, -1, -1, -1)
    return expanded[candidate_ix, group_ix, rows, cols]


def _schur_candidate_kernels(
    h_blocks: Any,
    *,
    keep_idx: Any,
    pruned_idx: Any,
    damp: float,
    torch_module: Any,
) -> Any:
    torch = torch_module
    retained = _candidate_subblocks(h_blocks, keep_idx, keep_idx)
    pruned = _candidate_subblocks(h_blocks, pruned_idx, pruned_idx)
    cross = _candidate_subblocks(h_blocks, pruned_idx, keep_idx)
    eye = torch.eye(int(keep_idx.shape[1]), dtype=h_blocks.dtype, device=h_blocks.device)
    retained = retained + float(damp) * eye
    solved = torch.linalg.solve(retained, cross.transpose(-1, -2))
    kernels = pruned - cross @ solved
    return 0.5 * (kernels + kernels.transpose(-1, -2))


def _output_side_salience(
    rotator: _BlockOrthogonalRotation,
    payload: dict[str, Any],
    *,
    score: str,
    torch_module: Any,
) -> Any:
    torch = torch_module
    weight = payload["weight"]
    rows = []
    for slc, q in rotator.iter_blocks():
        if slc.start >= weight.shape[0]:
            break
        row_slc = slice(slc.start, min(slc.stop, weight.shape[0]))
        q_local = q[: row_slc.stop - row_slc.start, : row_slc.stop - row_slc.start]
        rows.append(q_local @ weight[row_slc, :])
    rotated_weight = torch.cat(rows, dim=0)
    return _score_salience(rotated_weight, payload["h_diag"], score=score, torch_module=torch)


def _rope_pair_output_salience(
    rotator: _RopePairRotation,
    payload: dict[str, Any],
    *,
    head_count: int,
    score: str,
    torch_module: Any,
) -> Any:
    torch = torch_module
    weight = payload["weight"]
    head_dim = int(rotator.head_dim)
    expected_rows = int(head_count) * head_dim
    if int(weight.shape[0]) != expected_rows:
        raise ValueError(
            f"RoPE pair gauge expected {expected_rows} rows ({head_count} heads x {head_dim}), "
            f"got {tuple(weight.shape)}."
        )
    rotation = rotator.head_matrix()
    rows = []
    for head in range(int(head_count)):
        start = head * head_dim
        end = start + head_dim
        rows.append(rotation @ weight[start:end, :])
    rotated_weight = torch.cat(rows, dim=0)
    return _score_salience(rotated_weight, payload["h_diag"], score=score, torch_module=torch)


def _score_salience(weight: Any, h_diag: Any, *, score: str, torch_module: Any) -> Any:
    if score == "magnitude":
        return weight.float().pow(2)
    if score in {"no_comp", "wanda"}:
        if score == "wanda":
            scale = h_diag.float().sqrt()
            return (weight.float().abs() * scale.unsqueeze(0)).pow(2)
        return weight.float().pow(2) * h_diag.float().unsqueeze(0)
    raise ValueError(f"Unsupported score: {score!r}")


def _salience_loss(salience: Any, *, objective: str, torch_module: Any) -> Any:
    if salience.shape[1] % 8 != 0:
        usable = salience.shape[1] - (salience.shape[1] % 8)
        salience = salience[:, :usable]
    grouped = salience.reshape(salience.shape[0], salience.shape[1] // 8, 8).clamp_min(1.0e-20)
    if objective == "nm_entropy":
        return _group_entropy(grouped, torch_module=torch_module)
    if objective == "nm_gap":
        return _group_gap_loss(grouped, torch_module=torch_module)
    if objective == "nm_prune_ratio":
        return _group_prune_ratio_loss(grouped, torch_module=torch_module)
    if objective == "nm_prune_loss":
        return _group_prune_loss(grouped, torch_module=torch_module)
    if objective == "mixed":
        return _group_entropy(grouped, torch_module=torch_module) + 0.25 * _group_gap_loss(
            grouped,
            torch_module=torch_module,
        )
    raise ValueError(f"Unsupported objective: {objective!r}")


def _group_entropy(grouped: Any, *, torch_module: Any) -> Any:
    probs = grouped / grouped.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)
    return -(probs * probs.clamp_min(1.0e-20).log()).sum(dim=-1).mean()


def _group_gap_loss(grouped: Any, *, torch_module: Any) -> Any:
    torch = torch_module
    sorted_values = torch.sort(grouped, dim=-1, descending=True).values
    top = sorted_values[..., :4].mean(dim=-1)
    bottom = sorted_values[..., 4:].mean(dim=-1)
    return (bottom.add(1.0e-20).log() - top.add(1.0e-20).log()).mean()


def _group_prune_ratio_loss(grouped: Any, *, torch_module: Any) -> Any:
    torch = torch_module
    sorted_values = torch.sort(grouped, dim=-1, descending=True).values
    dropped = sorted_values[..., 4:].sum(dim=-1)
    total = sorted_values.sum(dim=-1).clamp_min(1.0e-20)
    return (dropped / total).mean()


def _group_prune_loss(grouped: Any, *, torch_module: Any) -> Any:
    torch = torch_module
    sorted_values = torch.sort(grouped, dim=-1, descending=True).values
    return sorted_values[..., 4:].sum(dim=-1).mean()


def _apply_module_specific_rotations(
    layer: Any,
    *,
    rotations: dict[str, Any],
    resolve_module: Any,
    torch_module: Any,
    axis: str,
) -> None:
    torch = torch_module
    handles = list(getattr(layer, "_denoise_rotator_hook_handles", []) or [])
    for handle in handles:
        handle.remove()
    handles = []

    def _rotate_input(rotation: Any) -> Any:
        def hook(_module: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
            if not inputs:
                return inputs
            hidden = inputs[0]
            rot = rotation.to(device=hidden.device, dtype=hidden.dtype)
            return (hidden @ rot.T,) + tuple(inputs[1:])

        return hook

    def _rotate_output(rotation: Any) -> Any:
        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not torch.is_tensor(output) and not isinstance(output, tuple):
                return output
            if isinstance(output, tuple):
                if not output:
                    return output
                first = output[0]
                rot = rotation.to(device=first.device, dtype=first.dtype)
                return (first @ rot,) + tuple(output[1:])
            rot = rotation.to(device=output.device, dtype=output.dtype)
            return output @ rot

        return hook

    with torch.no_grad():
        for name, raw_rotation in rotations.items():
            rotation = raw_rotation.to(device=next(layer.parameters()).device, dtype=torch.float32)
            try:
                module = resolve_module(layer, name)
            except AttributeError:
                continue
            side = _module_rotation_side(name, axis=axis)
            if side == "input":
                weight = module.weight.data.float()
                module.weight.data.copy_((weight @ rotation.T).to(dtype=module.weight.dtype))
                handles.append(module.register_forward_pre_hook(_rotate_input(rotation)))
            elif side == "output":
                weight = module.weight.data.float()
                rows = min(rotation.shape[0], weight.shape[0])
                updated = weight.clone()
                updated[:rows, :] = rotation[:rows, :rows] @ weight[:rows, :]
                module.weight.data.copy_(updated.to(dtype=module.weight.dtype))
                if getattr(module, "bias", None) is not None:
                    bias = module.bias.data.float()
                    module.bias.data.copy_((bias @ rotation[: rows, :rows].T).to(dtype=module.bias.dtype))
                handles.append(module.register_forward_hook(_rotate_output(rotation)))
    setattr(layer, "_denoise_rotator_hook_handles", handles)
    setattr(layer, "_denoise_rotator_runtime_mode", "module_local_hooks")


def _apply_attention_value_gauge_rotation(
    layer: Any,
    *,
    rotation: Any,
    resolve_module: Any,
    torch_module: Any,
) -> None:
    torch = torch_module
    handles = list(getattr(layer, "_denoise_rotator_hook_handles", []) or [])
    for handle in handles:
        handle.remove()
    setattr(layer, "_denoise_rotator_hook_handles", [])

    v_proj = resolve_module(layer, "self_attn.v_proj")
    o_proj = resolve_module(layer, "self_attn.o_proj")
    rotation = rotation.to(device=next(layer.parameters()).device, dtype=torch.float32)
    value_dim = int(rotation.shape[0])
    if int(v_proj.weight.shape[0]) != value_dim:
        raise ValueError(
            f"attention_value_gauge expected v_proj rows {value_dim}, got {tuple(v_proj.weight.shape)}."
        )
    if int(o_proj.weight.shape[1]) % value_dim != 0:
        raise ValueError(
            f"attention_value_gauge expected o_proj columns divisible by {value_dim}, got {tuple(o_proj.weight.shape)}."
        )
    with torch.no_grad():
        v_weight = v_proj.weight.data.float()
        v_proj.weight.data.copy_((rotation @ v_weight).to(dtype=v_proj.weight.dtype))
        if getattr(v_proj, "bias", None) is not None:
            v_bias = v_proj.bias.data.float()
            v_proj.bias.data.copy_((v_bias @ rotation.T).to(dtype=v_proj.bias.dtype))

        o_weight = o_proj.weight.data.float()
        updated = o_weight.clone()
        repeated_heads = int(o_weight.shape[1]) // value_dim
        for head in range(repeated_heads):
            start = head * value_dim
            end = start + value_dim
            updated[:, start:end] = o_weight[:, start:end] @ rotation.T
        o_proj.weight.data.copy_(updated.to(dtype=o_proj.weight.dtype))
    setattr(layer, "_denoise_rotator_runtime_mode", "attention_value_gauge_folded")


def _apply_attention_qk_rope_gauge_rotation(
    layer: Any,
    *,
    rotation: Any,
    head_dim: int,
    rotary_dim: int,
    q_heads: int,
    k_heads: int,
    resolve_module: Any,
    torch_module: Any,
) -> None:
    torch = torch_module
    handles = list(getattr(layer, "_denoise_rotator_hook_handles", []) or [])
    for handle in handles:
        handle.remove()
    setattr(layer, "_denoise_rotator_hook_handles", [])

    rotation = rotation.to(device=next(layer.parameters()).device, dtype=torch.float32)
    if int(rotation.shape[0]) != int(head_dim) or int(rotation.shape[1]) != int(head_dim):
        raise ValueError(
            f"attention_qk_rope_gauge expected a {head_dim}x{head_dim} rotation, got {tuple(rotation.shape)}."
        )
    if int(rotary_dim) <= 0 or int(rotary_dim) > int(head_dim):
        raise ValueError(f"Invalid rotary_dim={rotary_dim} for head_dim={head_dim}.")
    with torch.no_grad():
        for name, head_count in (("self_attn.q_proj", int(q_heads)), ("self_attn.k_proj", int(k_heads))):
            module = resolve_module(layer, name)
            expected_rows = int(head_count) * int(head_dim)
            if int(module.weight.shape[0]) != expected_rows:
                raise ValueError(
                    f"attention_qk_rope_gauge expected {name} rows {expected_rows}, "
                    f"got {tuple(module.weight.shape)}."
                )
            weight = module.weight.data.float()
            updated = weight.clone()
            for head in range(int(head_count)):
                start = head * int(head_dim)
                end = start + int(head_dim)
                updated[start:end, :] = rotation @ weight[start:end, :]
            module.weight.data.copy_(updated.to(dtype=module.weight.dtype))
            if getattr(module, "bias", None) is not None:
                bias = module.bias.data.float()
                updated_bias = bias.clone()
                for head in range(int(head_count)):
                    start = head * int(head_dim)
                    end = start + int(head_dim)
                    updated_bias[start:end] = rotation @ bias[start:end]
                module.bias.data.copy_(updated_bias.to(dtype=module.bias.dtype))
    setattr(layer, "_denoise_rotator_runtime_mode", "attention_qk_rope_gauge_folded")


def _module_rotation_side(name: str, *, axis: str) -> str:
    if axis == "attention_value_gauge":
        if name == "self_attn.v_proj":
            return "output"
        if name == "self_attn.o_proj":
            return "input"
        raise ValueError("attention_value_gauge supports only self_attn.v_proj and self_attn.o_proj.")
    if axis == "attention_qk_rope_gauge":
        if name in {"self_attn.q_proj", "self_attn.k_proj"}:
            return "output"
        raise ValueError("attention_qk_rope_gauge supports only self_attn.q_proj and self_attn.k_proj.")
    if axis == "columns":
        return "input"
    if name in INPUT_SIDE_MODULES:
        return "input"
    if name in OUTPUT_SIDE_MODULES:
        return "output"
    raise ValueError(f"Unsupported denoise rotator module: {name!r}")


def _infer_attention_qk_geometry(
    layer: Any,
    *,
    layer_index: int,
    resolve_module: Any,
    rotary_dim_config: Any,
) -> dict[str, int]:
    attn = getattr(layer, "self_attn", None)
    q_proj = resolve_module(layer, "self_attn.q_proj")
    k_proj = resolve_module(layer, "self_attn.k_proj")
    q_rows = int(q_proj.weight.shape[0])
    k_rows = int(k_proj.weight.shape[0])
    head_dim = getattr(attn, "head_dim", None)
    if head_dim is None and getattr(attn, "config", None) is not None:
        head_dim = getattr(attn.config, "head_dim", None)
    if head_dim is None:
        q_heads_attr = getattr(attn, "num_heads", None)
        if q_heads_attr is None:
            q_heads_attr = getattr(attn, "num_attention_heads", None)
        if q_heads_attr is None and getattr(attn, "config", None) is not None:
            q_heads_attr = getattr(attn.config, "num_attention_heads", None)
        if q_heads_attr is None:
            raise ValueError("Could not infer attention head_dim for q/k RoPE gauge.")
        head_dim = q_rows // int(q_heads_attr)
    head_dim = int(head_dim)
    if head_dim <= 0 or q_rows % head_dim != 0 or k_rows % head_dim != 0:
        raise ValueError(
            f"Invalid q/k geometry for RoPE gauge: q_rows={q_rows}, k_rows={k_rows}, head_dim={head_dim}."
        )
    rotary_dim = _infer_rope_rotary_dim(
        attn,
        layer_index=int(layer_index),
        head_dim=head_dim,
        rotary_dim_config=rotary_dim_config,
    )
    return {
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "q_heads": q_rows // head_dim,
        "k_heads": k_rows // head_dim,
    }


def _infer_rope_rotary_dim(
    attn: Any,
    *,
    layer_index: int,
    head_dim: int,
    rotary_dim_config: Any,
) -> int:
    if rotary_dim_config not in {None, "auto"}:
        rotary_dim = int(rotary_dim_config)
        if rotary_dim <= 0 or rotary_dim > int(head_dim) or rotary_dim % 2 != 0:
            raise ValueError(f"Invalid explicit rope_rotary_dim={rotary_dim} for head_dim={head_dim}.")
        return rotary_dim

    cfg = getattr(attn, "config", None)
    layer_type = getattr(attn, "layer_type", None)
    if layer_type is None and cfg is not None:
        layer_types = getattr(cfg, "layer_types", None)
        if layer_types is not None and 0 <= int(layer_index) < len(layer_types):
            layer_type = layer_types[int(layer_index)]
    partial = None
    if cfg is not None and layer_type is not None:
        rope_parameters = getattr(cfg, "rope_parameters", None)
        if isinstance(rope_parameters, dict):
            params = rope_parameters.get(str(layer_type)) or {}
            if isinstance(params, dict):
                partial = params.get("partial_rotary_factor")
    if partial is None:
        partial = getattr(attn, "partial_rotary_factor", None)
    if partial is None:
        return int(head_dim)
    rotary_dim = int(round(float(head_dim) * float(partial)))
    rotary_dim = max(2, min(int(head_dim), rotary_dim))
    rotary_dim -= rotary_dim % 2
    return rotary_dim


def _infer_hidden_size(layer: Any) -> int:
    for name in ("self_attn.q_proj", "mlp.up_proj", "mlp.down_proj"):
        try:
            module = _resolve_attr_path(layer, name)
        except AttributeError:
            continue
        weight = getattr(module, "weight", None)
        if weight is not None and weight.ndim == 2:
            if name == "mlp.down_proj":
                return int(weight.shape[0])
            return int(weight.shape[1])
    raise ValueError("Could not infer hidden size for denoise_rotator layer.")


def _resolve_attr_path(root: Any, path: str) -> Any:
    value = root
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _compare_layers(
    reference_layer: Any,
    candidate_layer: Any,
    samples: list[Any],
    *,
    decoder_parent: Any,
    layer_index: int,
    device: str,
    max_samples: int,
    forward_layer_sample: Any,
    extract_layer_hidden_state: Any,
    sync_device: Any,
    torch_module: Any,
) -> dict[str, float | None]:
    torch = torch_module
    if max_samples <= 0:
        return {"relative_mse": None, "max_abs": None}
    rel_mse = []
    max_abs = []
    with torch.no_grad():
        for sample in samples[:max_samples]:
            ref = forward_layer_sample(
                reference_layer,
                sample,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
            )
            cand = forward_layer_sample(
                candidate_layer,
                sample,
                decoder_parent=decoder_parent,
                layer_index=layer_index,
                device=device,
            )
            ref_hidden = extract_layer_hidden_state(ref).detach().float()
            cand_hidden = extract_layer_hidden_state(cand).detach().float()
            diff = cand_hidden - ref_hidden
            rel_mse.append(float(diff.pow(2).mean().div(ref_hidden.pow(2).mean().clamp_min(1.0e-12)).item()))
            max_abs.append(float(diff.abs().max().item()))
    sync_device(torch.device(device))
    return {
        "relative_mse": sum(rel_mse) / len(rel_mse) if rel_mse else None,
        "max_abs": max(max_abs) if max_abs else None,
    }


def _freeze(module: Any) -> None:
    for param in module.parameters():
        param.requires_grad_(False)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    import json

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _summary_markdown(rows: list[dict[str, Any]], *, config: dict[str, Any]) -> str:
    lines = [
        "# Denoise Rotator Summary",
        "",
        f"- objective: `{config['objective']}`",
        f"- score: `{config['score']}`",
        f"- scope: `{config['scope']}`",
        f"- axis: `{config['axis']}`",
        f"- block_size: `{config['block_size']}`",
        f"- steps: `{config['steps']}`",
        "",
        "| layer | initial | final | gain | invariance rel mse | invariance max abs | collect s | train s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        invariance = row.get("invariance") or {}
        lines.append(
            "| {layer} | {initial:.6g} | {final:.6g} | {gain:.6g} | {rel} | {max_abs} | {collect:.2f} | {train:.2f} |".format(
                layer=int(row["layer_index"]),
                initial=float(row["loss_initial"]),
                final=float(row["loss_final"]),
                gain=float(row["loss_gain"]),
                rel=_fmt_optional(invariance.get("relative_mse")),
                max_abs=_fmt_optional(invariance.get("max_abs")),
                collect=float(row["collect_s"]),
                train=float(row["train_s"]),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _fmt_optional(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.6g}"
