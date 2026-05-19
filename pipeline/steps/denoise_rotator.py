from __future__ import annotations

import copy
import time
from dataclasses import replace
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
                decoder_parent_for_replace=decoder_parent,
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
    raw.setdefault("compare_samples", 2)
    raw.setdefault("log_every", 10)
    objective = str(raw["objective"])
    if objective not in {"nm_entropy", "nm_gap", "mixed"}:
        raise ValueError(f"Unsupported denoise rotator objective: {objective!r}")
    score = str(raw["score"])
    if score not in {"no_comp", "wanda", "magnitude"}:
        raise ValueError(f"Unsupported denoise rotator score: {score!r}")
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
    decoder_parent_for_replace: Any,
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
    )
    collect_s = time.perf_counter() - collect_started

    hidden_size = _infer_hidden_size(layer)
    rotator = _BlockOrthogonalRotation(
        hidden_size,
        block_size=int(config["block_size"]),
        init_noise=float(config["init_noise"]),
        device=torch.device(device),
        dtype=torch.float32,
        torch_module=torch,
    )
    optimizer = torch.optim.AdamW(
        rotator.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    loss_trace = []
    train_started = time.perf_counter()
    loss_initial = None
    log_every = max(0, int(config.get("log_every") or 0))
    for step in range(int(config["steps"]) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, parts = _rotation_objective(rotator, module_stats, config=config, torch_module=torch)
        if loss_initial is None:
            loss_initial = float(loss.detach().item())
        if step == int(config["steps"]):
            loss_trace.append({"step": step, "loss": float(loss.detach().item()), **parts})
            break
        loss.backward()
        grad_clip = float(config["grad_clip_norm"])
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(rotator.parameters(), grad_clip)
        optimizer.step()
        if log_every and (step == 0 or (step + 1) % log_every == 0):
            loss_trace.append({"step": step + 1, "loss": float(loss.detach().item()), **parts})
    train_s = time.perf_counter() - train_started

    rotation = rotator.full_matrix().detach()
    _fuse_rmsnorm_gamma(layer, torch_module=torch)
    _apply_residual_rotation_to_layer_weights(
        layer,
        rotation=rotation,
        resolve_module=resolve_module,
        torch_module=torch,
    )
    wrapped = _DenoiseRotatedLayer(layer, rotation)
    _replace_decoder_layer(
        decoder_parent_for_replace,
        layers,
        layer_index=layer_index,
        wrapped=wrapped,
    )
    sync_device(torch.device(device))

    invariance = _compare_layers(
        reference_layer,
        wrapped,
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
        "block_size": int(config["block_size"]),
        "objective": str(config["objective"]),
        "score": str(config["score"]),
        "steps": int(config["steps"]),
        "lr": float(config["lr"]),
        "loss_initial": float(loss_initial if loss_initial is not None else 0.0),
        "loss_final": float(loss_trace[-1]["loss"]),
        "loss_gain": float((loss_initial if loss_initial is not None else 0.0) - loss_trace[-1]["loss"]),
        "collect_s": collect_s,
        "train_s": train_s,
        "loss_trace": loss_trace,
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


def _replace_decoder_layer(decoder_parent: Any, layers: Any, *, layer_index: int, wrapped: Any) -> None:
    if hasattr(decoder_parent, "layers"):
        layer_container = getattr(decoder_parent, "layers")
        layer_container[layer_index] = wrapped
    else:
        layers[layer_index] = wrapped
    layers[layer_index] = wrapped


def _available_modules(layer: Any, modules: list[str], resolve_module: Any) -> list[str]:
    available = []
    for name in modules:
        try:
            resolve_module(layer, name)
        except AttributeError:
            continue
        available.append(name)
    return available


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
        stats[name] = {
            "weight": weight,
            "hessian": hessian if name in INPUT_SIDE_MODULES else None,
            "h_diag": h_diag,
            "side": "input" if name in INPUT_SIDE_MODULES else "output",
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
            salience = _input_side_salience(rotator, payload, score=str(config["score"]), torch_module=torch)
            weight = float(config["loss_input_weight"])
            side_loss = _salience_loss(salience, objective=str(config["objective"]), torch_module=torch)
            input_loss = side_loss if input_loss is None else input_loss + side_loss
        else:
            salience = _output_side_salience(rotator, payload, score=str(config["score"]), torch_module=torch)
            weight = float(config["loss_output_weight"])
            side_loss = _salience_loss(salience, objective=str(config["objective"]), torch_module=torch)
            output_loss = side_loss if output_loss is None else output_loss + side_loss
        total = weight * side_loss if total is None else total + weight * side_loss
    if total is None:
        raise RuntimeError("denoise rotator objective received no module stats.")
    return total, {
        "input_loss": float(input_loss.detach().item()) if input_loss is not None else 0.0,
        "output_loss": float(output_loss.detach().item()) if output_loss is not None else 0.0,
    }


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


def _fuse_rmsnorm_gamma(layer: Any, *, torch_module: Any) -> None:
    torch = torch_module
    with torch.no_grad():
        input_norm = getattr(layer, "input_layernorm", None)
        if input_norm is not None and hasattr(input_norm, "weight"):
            gamma = input_norm.weight.detach().to(dtype=torch.float32)
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                module = _resolve_attr_path(layer, name)
                module.weight.data.mul_(gamma.to(device=module.weight.device, dtype=module.weight.dtype).unsqueeze(0))
            input_norm.weight.data.fill_(1)

        post_norm = getattr(layer, "post_attention_layernorm", None)
        if post_norm is not None and hasattr(post_norm, "weight"):
            gamma = post_norm.weight.detach().to(dtype=torch.float32)
            for name in ("mlp.up_proj", "mlp.gate_proj"):
                module = _resolve_attr_path(layer, name)
                module.weight.data.mul_(gamma.to(device=module.weight.device, dtype=module.weight.dtype).unsqueeze(0))
            post_norm.weight.data.fill_(1)


def _apply_residual_rotation_to_layer_weights(
    layer: Any,
    *,
    rotation: Any,
    resolve_module: Any,
    torch_module: Any,
) -> None:
    torch = torch_module
    rotation = rotation.to(device=next(layer.parameters()).device, dtype=torch.float32)
    with torch.no_grad():
        for name in INPUT_SIDE_MODULES:
            try:
                module = resolve_module(layer, name)
            except AttributeError:
                continue
            weight = module.weight.data.float()
            module.weight.data.copy_((weight @ rotation.T).to(dtype=module.weight.dtype))
        for name in OUTPUT_SIDE_MODULES:
            try:
                module = resolve_module(layer, name)
            except AttributeError:
                continue
            weight = module.weight.data.float()
            rows = min(rotation.shape[0], weight.shape[0])
            updated = weight.clone()
            updated[:rows, :] = rotation[:rows, :rows] @ weight[:rows, :]
            module.weight.data.copy_(updated.to(dtype=module.weight.dtype))


class _DenoiseRotatedLayer:
    pass


def _make_rotated_layer_class() -> type[Any]:
    import torch

    class DenoiseRotatedLayer(torch.nn.Module):
        def __init__(self, layer: Any, rotation: Any) -> None:
            super().__init__()
            object.__setattr__(self, "_wrapped_layer", layer)
            self.register_buffer("denoise_rotation", rotation.detach().to(dtype=torch.float32))
            for name in (
                "self_attn",
                "mlp",
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                if hasattr(layer, name):
                    setattr(self, name, getattr(layer, name))

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            if args:
                hidden_states = args[0]
                rest = args[1:]
            else:
                hidden_states = kwargs.pop("hidden_states")
                rest = ()
            rotation = self.denoise_rotation.to(device=hidden_states.device, dtype=hidden_states.dtype)
            hidden_rot = hidden_states @ rotation.T
            outputs = self._wrapped_layer(hidden_rot, *rest, **kwargs)
            if isinstance(outputs, tuple):
                return (outputs[0] @ rotation,) + outputs[1:]
            if hasattr(outputs, "last_hidden_state"):
                outputs.last_hidden_state = outputs.last_hidden_state @ rotation
                return outputs
            return outputs @ rotation

    return DenoiseRotatedLayer


_DenoiseRotatedLayer = _make_rotated_layer_class()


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
