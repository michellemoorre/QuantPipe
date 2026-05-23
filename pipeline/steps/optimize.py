from __future__ import annotations

import math
import os
import random
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.evaluation.distribution_proxy import (
    resolve_distribution_proxy_config,
    run_distribution_proxy_eval,
)
from pipeline.evaluation.perplexity import _model_supports_argument
from pipeline.steps.load import (
    _describe_model_loader_class,
    _describe_token_source,
    _load_hf_model,
    _resolve_hf_tokens,
    _resolve_model_loader_class,
)
from pipeline.transforms.spinquant_runtime import (
    activate_optimization_runtime,
    get_optimization_runtime,
    get_trainable_parameters_spec,
)


def _ensure_torch_pytree_compat() -> None:
    """Bridge older torch builds with newer transformers expectations.

    Some container images expose `torch.utils._pytree._register_pytree_node`
    but not the public `register_pytree_node` name expected by newer
    `transformers` imports that are pulled in during optimizer construction.
    """

    pytree = getattr(torch.utils, "_pytree", None)
    if pytree is None:
        return
    if hasattr(pytree, "register_pytree_node"):
        return
    fallback = getattr(pytree, "_register_pytree_node", None)
    if fallback is not None:
        def register_pytree_node(cls, flatten_fn, unflatten_fn, *args, **kwargs):
            return fallback(cls, flatten_fn, unflatten_fn)

        setattr(pytree, "register_pytree_node", register_pytree_node)


def optimize_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("optimize step requires model, tokenizer, and device in runtime state.")

    data_cfg = config.get("data") or {}
    if not data_cfg:
        raise ValueError("optimize step requires a data config.")

    optimizer_cfg = config.get("optimizer") or {}
    max_steps = int(config.get("max_steps", 0))
    epochs = int(config.get("epochs", 1))
    if epochs <= 0:
        raise ValueError("optimize.epochs must be positive.")
    if max_steps < 0:
        raise ValueError("optimize.max_steps must be non-negative.")

    train_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)
    if not train_batches:
        raise ValueError("optimize step could not build any batches.")

    validation_batches = None
    validation_cfg = config.get("validation_data") or config.get("eval_data")
    if validation_cfg:
        validation_batches, validation_snapshot = load_token_batches(
            data_cfg=validation_cfg,
            tokenizer=tokenizer,
            seed=context.seed + 1,
            processor=context.state.get("processor"),
        )
        context.write_json(artifacts.step_dir / "validation_data_snapshot.json", validation_snapshot)
        if not validation_batches:
            raise ValueError("optimize validation_data produced no batches.")

    optimization_runtime = get_optimization_runtime(context)
    requires_quantized_training = bool(
        getattr(optimization_runtime, "requires_quantized_training", False)
    )
    if requires_quantized_training and not _has_active_quantization_runtime(context):
        raise ValueError(
            "This optimization runtime requires an earlier quantize step so fake-quant "
            "or quantization parametrizations are already active on the model."
        )
    if optimization_runtime is not None:
        activate_optimization_runtime(context)

    named_params, stiefel_names = _resolve_trainable_parameters(model, context, config)
    manager_param_groups = _resolve_manager_param_groups(context, config)
    freeze_meta = _freeze_non_trainable_parameters(
        model,
        named_params=named_params,
        manager_param_groups=manager_param_groups,
        enabled=bool(config.get("freeze_non_trainable", True)),
    )
    optimizer = _build_optimizer(
        named_params,
        optimizer_cfg,
        stiefel_names,
        extra_param_groups=manager_param_groups,
    )
    if optimizer is None:
        raise ValueError("optimize step did not find any trainable parameters.")
    loss_kind = str(config.get("loss", "task")).lower()
    if loss_kind not in {"task", "teacher_kl"}:
        raise ValueError(f"Unsupported optimize.loss: {loss_kind}")
    scheduler = _build_scheduler(optimizer, config, max_steps=max_steps, num_batches=len(train_batches))
    teacher_bundle = _load_teacher_bundle(context, config, device=device) if loss_kind == "teacher_kl" else None
    regularizer = _build_l2_regularizer(named_params, manager_param_groups, config)

    log.info(
        f"optimizer: {optimizer_cfg.get('name', 'adamw')}  |  "
        f"epochs: {epochs}  |  max_steps: {max_steps or 'full'}  |  "
        f"trainable_tensors: {len(named_params)}  |  manager_param_groups: {len(manager_param_groups)}  |  "
        f"loss: {loss_kind}"
    )
    grad_clip = config.get("grad_clip_norm")
    model.train()
    if teacher_bundle is not None:
        teacher_bundle.model.eval()
    losses: list[float] = []
    kl_losses: list[float] = []
    reg_losses: list[float] = []
    trace_rows: list[dict[str, Any]] = []
    trace_path = artifacts.step_dir / "train_trace.jsonl"
    log_every = int(config.get("log_every", 0) or 0)
    eval_every = int(config.get("eval_every", 0) or 0)
    eval_max_batches = int(config.get("eval_max_batches", 0) or 0)
    checkpoint_every = int(config.get("checkpoint_every", config.get("save_every", 0)) or 0)
    dist_proxy_eval_cfg, dist_proxy_every = _resolve_periodic_dist_proxy_eval(config)
    if dist_proxy_every > 0 and checkpoint_every <= 0:
        checkpoint_every = dist_proxy_every
    checkpoint_records: list[dict[str, Any]] = []
    steps = 0

    for epoch in range(epochs):
        for batch_index, batch in enumerate(train_batches):
            if max_steps and steps >= max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            if teacher_bundle is None:
                loss = _run_task_loss_step(model, batch, device)
                kl_loss = None
            else:
                loss, kl_loss = _run_teacher_kl_loss_step(
                    model,
                    teacher_bundle.model,
                    batch,
                    student_device=device,
                    teacher_device=teacher_bundle.device,
                    temperature=teacher_bundle.temperature,
                )
            reg_loss = regularizer()
            if reg_loss is not None:
                loss = loss + reg_loss
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    _optimizer_trainable_parameters(named_params, manager_param_groups),
                    max_norm=float(grad_clip),
                )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            steps += 1
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            kl_value = None
            if kl_loss is not None:
                kl_value = float(kl_loss.detach().cpu())
                kl_losses.append(kl_value)
            reg_value = None
            if reg_loss is not None:
                reg_value = float(reg_loss.detach().cpu())
                reg_losses.append(reg_value)
            should_log = bool(log_every and (steps == 1 or steps % log_every == 0))
            should_eval = bool(
                teacher_bundle is not None
                and validation_batches
                and eval_every
                and (steps == 1 or steps % eval_every == 0)
            )
            should_checkpoint = bool(checkpoint_every > 0 and steps % checkpoint_every == 0)
            should_dist_proxy = bool(
                dist_proxy_eval_cfg is not None
                and dist_proxy_every > 0
                and steps % dist_proxy_every == 0
            )
            val_metrics = None
            if should_eval and validation_batches is not None and teacher_bundle is not None:
                val_metrics = _evaluate_teacher_kl_batches(
                    model,
                    teacher_bundle.model,
                    validation_batches,
                    student_device=device,
                    teacher_device=teacher_bundle.device,
                    temperature=teacher_bundle.temperature,
                    max_batches=eval_max_batches,
                )
            checkpoint_meta = None
            dist_proxy_metrics = None
            if should_checkpoint or should_dist_proxy:
                checkpoint_meta = _save_adapter_checkpoint(
                    named_params,
                    manager_param_groups,
                    artifacts.step_dir / "checkpoints" / f"step_{steps:08d}",
                    step=steps,
                    epoch=epoch,
                    batch_index=batch_index,
                    loss=loss_value,
                    kl=kl_value,
                    regularizer=reg_value,
                    lr=[
                        float(group.get("lr", 0.0))
                        for group in optimizer.param_groups
                    ],
                )
                checkpoint_records.append(checkpoint_meta)
            if should_dist_proxy:
                if dist_proxy_eval_cfg is None:
                    raise AssertionError("internal error: should_dist_proxy without config")
                if checkpoint_meta is None:
                    raise AssertionError("internal error: dist proxy checkpoint was not saved")
                dist_proxy_metrics = _run_periodic_dist_proxy_eval(
                    context,
                    candidate_model=model,
                    tokenizer=tokenizer,
                    processor=context.state.get("processor"),
                    device=device,
                    config=dist_proxy_eval_cfg,
                    output_dir=Path(checkpoint_meta["checkpoint_dir"]) / "dist_proxy",
                    step=steps,
                )
                checkpoint_meta["dist_proxy"] = {
                    "dir": str(Path(checkpoint_meta["checkpoint_dir"]) / "dist_proxy"),
                    "metrics": dist_proxy_metrics,
                }
                with (Path(checkpoint_meta["checkpoint_dir"]) / "meta.json").open(
                    "w",
                    encoding="utf-8",
                ) as handle:
                    json.dump(checkpoint_meta, handle, indent=2, sort_keys=True)
            if should_log or val_metrics is not None or checkpoint_meta is not None or dist_proxy_metrics is not None:
                lr_values = [
                    float(group.get("lr", 0.0))
                    for group in optimizer.param_groups
                ]
                row = {
                    "step": steps,
                    "epoch": epoch,
                    "batch_index": batch_index,
                    "loss": loss_value,
                    "kl": kl_value,
                    "regularizer": reg_value,
                    "lr": lr_values[0] if lr_values else None,
                }
                if val_metrics is not None:
                    row.update({f"val_{key}": value for key, value in val_metrics.items()})
                if checkpoint_meta is not None:
                    row["checkpoint"] = checkpoint_meta["adapter_state_path"]
                if dist_proxy_metrics is not None:
                    row.update({f"dist_proxy_{key}": value for key, value in dist_proxy_metrics.items()})
                trace_rows.append(row)
                with trace_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                val_text = ""
                if val_metrics is not None:
                    val_text = (
                        f"  val_kl={val_metrics['kl_mean']:.6f}"
                        f"/{val_metrics['kl_p95']:.6f}"
                    )
                dist_proxy_text = ""
                if dist_proxy_metrics is not None:
                    dist_proxy_text = (
                        f"  dist_proxy_kl={dist_proxy_metrics['kl_mean']:.6f}"
                        f"/{dist_proxy_metrics['kl_p95']:.6f}"
                        f"  dist_proxy_top1={dist_proxy_metrics['top1_agree']:.6f}"
                    )
                checkpoint_text = ""
                if checkpoint_meta is not None:
                    checkpoint_text = f"  checkpoint={checkpoint_meta['adapter_state_path']}"
                kl_text = f"  kl={kl_value:.6f}" if kl_value is not None else ""
                reg_text = f"  reg={reg_value:.3e}" if reg_value is not None else ""
                lr_text = f"  lr={row['lr']:.3e}" if row["lr"] is not None else ""
                log.info(
                    f"optimize step {steps}/{max_steps or 'full'}:"
                    f" loss={loss_value:.6f}{kl_text}{reg_text}{lr_text}{val_text}"
                    f"{dist_proxy_text}{checkpoint_text}"
                )
        if max_steps and steps >= max_steps:
            break

    model.eval()
    if not losses:
        raise ValueError("optimize step completed zero optimizer steps.")

    checkpoint_path = artifacts.step_dir / "adapter_state.pt"
    torch.save(_adapter_state_dict(named_params, manager_param_groups), checkpoint_path)
    optimize_meta = {
        "step_kind": "optimize",
        "optimizer": optimizer_cfg.get("name", "adamw"),
        "epochs": epochs,
        "max_steps": max_steps,
        "completed_steps": steps,
        "trainable_parameters": [name for name, _ in named_params],
        "stiefel_parameters": sorted(stiefel_names),
        "manager_param_groups": list(config.get("manager_param_groups") or []),
        "checkpoint": str(checkpoint_path),
        "periodic_checkpoints": checkpoint_records,
        "loss": loss_kind,
        "freeze_non_trainable": freeze_meta,
        "trace": str(trace_path),
        "checkpoint_every": checkpoint_every,
        "dist_proxy_every": dist_proxy_every,
    }
    if dist_proxy_eval_cfg is not None:
        optimize_meta["dist_proxy_eval"] = dist_proxy_eval_cfg
    if teacher_bundle is not None:
        optimize_meta["teacher"] = teacher_bundle.meta
    context.write_json(artifacts.step_dir / "optimize_meta.json", optimize_meta)
    context.write_json(artifacts.step_dir / "meta.json", optimize_meta)
    context.replace_runtime_namespace(
        "optimization",
        {
            **context.runtime_namespace("optimization"),
            "completed_steps": steps,
            "checkpoint_path": checkpoint_path,
            "selected_parameters": [name for name, _ in named_params],
            "manager_param_groups": list(config.get("manager_param_groups") or []),
            "objective": loss_kind,
            "artifacts_dir": artifacts.step_dir,
        },
    )

    artifacts.metrics["epochs"] = float(epochs)
    artifacts.metrics["max_steps"] = float(max_steps)
    artifacts.metrics["completed_steps"] = float(steps)
    artifacts.metrics["trainable_tensors"] = float(len(named_params))
    artifacts.metrics["trainable_parameters"] = int(
        sum(param.numel() for _, param in named_params)
    )
    artifacts.metrics["manager_param_groups"] = float(len(manager_param_groups))
    artifacts.metrics["loss_initial"] = losses[0]
    artifacts.metrics["loss_final"] = losses[-1]
    artifacts.metrics["loss_mean"] = sum(losses) / len(losses)
    artifacts.metrics["trace_rows"] = float(len(trace_rows))
    artifacts.metrics["periodic_checkpoints"] = float(len(checkpoint_records))
    if kl_losses:
        artifacts.metrics["kl_loss_initial"] = kl_losses[0]
        artifacts.metrics["kl_loss_final"] = kl_losses[-1]
        artifacts.metrics["kl_loss_mean"] = sum(kl_losses) / len(kl_losses)
    if reg_losses:
        artifacts.metrics["regularizer_initial"] = reg_losses[0]
        artifacts.metrics["regularizer_final"] = reg_losses[-1]
        artifacts.metrics["regularizer_mean"] = sum(reg_losses) / len(reg_losses)
    artifacts.metrics["loss_kind"] = 2.0 if loss_kind == "teacher_kl" else 1.0


def _run_task_loss_step(model: Any, batch: dict[str, Any], device: str) -> torch.Tensor:
    batch_on_device = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }
    if "labels" not in batch_on_device:
        labels = batch_on_device["input_ids"].clone()
        attention_mask = batch_on_device.get("attention_mask")
        if attention_mask is not None:
            labels = labels.masked_fill(attention_mask == 0, -100)
        batch_on_device["labels"] = labels

    outputs = model(**batch_on_device)
    loss = getattr(outputs, "loss", None)
    if loss is None:
        raise RuntimeError("Model forward must return an object with .loss during optimize step.")
    return loss


class _TeacherBundle:
    def __init__(self, *, model: Any, device: str, temperature: float, meta: dict[str, Any]) -> None:
        self.model = model
        self.device = device
        self.temperature = temperature
        self.meta = meta


def _load_teacher_bundle(context: RunContext, config: dict[str, Any], *, device: str) -> _TeacherBundle:
    teacher_cfg = dict(config.get("teacher") or {})
    if not teacher_cfg:
        raise ValueError("optimize loss=teacher_kl requires a teacher config.")

    _ensure_torch_pytree_compat()
    try:
        import transformers
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers and huggingface_hub are required for teacher_kl optimize.") from exc

    dtype_name = str(teacher_cfg.get("dtype", "bfloat16"))
    teacher_device = str(teacher_cfg.get("device", device))
    teacher_dtype = getattr(torch, dtype_name)
    hf_id = str(teacher_cfg["hf_id"])
    processor_mode = str(teacher_cfg.get("processor", "none"))
    teacher_loader_cls = _resolve_model_loader_class(
        transformers_module=transformers,
        model_class_name=teacher_cfg.get("model_class"),
        default_class=AutoModelForCausalLM,
    )
    tokens = _resolve_hf_tokens(teacher_cfg, env=os.environ, cached_token=hf_get_token())

    log.info(f"teacher: {hf_id}  [{dtype_name} -> {teacher_device}]")
    teacher_inputs, teacher_model, used_token = _load_hf_model(
        hf_id=hf_id,
        dtype=teacher_dtype,
        tokens=tokens,
        auto_tokenizer_cls=AutoTokenizer,
        auto_processor_cls=getattr(transformers, "AutoProcessor", None),
        processor_mode=processor_mode,
        model_loader_cls=teacher_loader_cls,
    )
    del teacher_inputs
    teacher_model.eval()
    teacher_model.requires_grad_(False)
    teacher_model.to(teacher_device)
    temperature = float(config.get("teacher_temperature", config.get("temperature", 1.0)))
    if temperature <= 0:
        raise ValueError(f"teacher_temperature must be positive, got {temperature}")
    return _TeacherBundle(
        model=teacher_model,
        device=teacher_device,
        temperature=temperature,
        meta={
            "hf_id": hf_id,
            "model_class": _describe_model_loader_class(teacher_loader_cls),
            "dtype": dtype_name,
            "device": teacher_device,
            "temperature": temperature,
            "hf_token_source": _describe_token_source(used_token),
        },
    )


def _run_teacher_kl_loss_step(
    student_model: Any,
    teacher_model: Any,
    batch: dict[str, Any],
    *,
    student_device: str,
    teacher_device: str,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = _teacher_kl_values_for_batch(
        student_model,
        teacher_model,
        batch,
        student_device=student_device,
        teacher_device=teacher_device,
        temperature=temperature,
    )
    loss = values.mean()
    return loss, loss


def _teacher_kl_values_for_batch(
    student_model: Any,
    teacher_model: Any,
    batch: dict[str, Any],
    *,
    student_device: str,
    teacher_device: str,
    temperature: float,
) -> torch.Tensor:
    student_batch = {
        key: value.to(student_device) if hasattr(value, "to") else value
        for key, value in batch.items()
        if key != "labels"
    }
    teacher_batch = {
        key: value.to(teacher_device) if hasattr(value, "to") else value
        for key, value in batch.items()
        if key != "labels"
    }
    with torch.no_grad():
        teacher_logits = _forward_logits(teacher_model, teacher_batch).to(
            device=student_device,
            dtype=torch.float32,
        )
    student_logits = _forward_logits(student_model, student_batch).to(torch.float32)
    if teacher_logits.shape != student_logits.shape:
        raise RuntimeError(
            "Teacher and student logits have different shapes: "
            f"teacher={tuple(teacher_logits.shape)}, student={tuple(student_logits.shape)}"
        )
    if teacher_logits.shape[1] < 2:
        raise RuntimeError("teacher_kl optimize received a sequence with fewer than 2 tokens.")
    per_token_kl = _shifted_teacher_kl_per_position(
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        temperature=temperature,
    )
    valid_mask = _next_token_mask(student_batch, per_token_kl)
    if not bool(valid_mask.any()):
        raise RuntimeError("teacher_kl optimize produced zero valid next-token positions.")
    return per_token_kl[valid_mask]


def _evaluate_teacher_kl_batches(
    student_model: Any,
    teacher_model: Any,
    batches: list[dict[str, Any]],
    *,
    student_device: str,
    teacher_device: str,
    temperature: float,
    max_batches: int,
) -> dict[str, float]:
    was_training = bool(student_model.training)
    student_model.eval()
    values: list[torch.Tensor] = []
    selected = batches if max_batches <= 0 else batches[:max_batches]
    with torch.no_grad():
        for batch in selected:
            batch_values = _teacher_kl_values_for_batch(
                student_model,
                teacher_model,
                batch,
                student_device=student_device,
                teacher_device=teacher_device,
                temperature=temperature,
            )
            values.append(batch_values.detach().cpu())
    if was_training:
        student_model.train()
    if not values:
        raise RuntimeError("teacher_kl validation produced no values.")
    all_values = torch.cat(values).float()
    return {
        "kl_mean": float(all_values.mean().item()),
        "kl_p50": float(torch.quantile(all_values, 0.50).item()),
        "kl_p95": float(torch.quantile(all_values, 0.95).item()),
        "kl_tokens": float(all_values.numel()),
    }


def _forward_logits(model: Any, batch: dict[str, Any]) -> torch.Tensor:
    forward_kwargs = dict(batch)
    if _model_supports_argument(model, "use_cache"):
        forward_kwargs["use_cache"] = False
    outputs = model(**forward_kwargs)
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Model output did not include logits.")
    return logits


def _shifted_teacher_kl_per_position(
    *,
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    teacher_next = teacher_logits[:, :-1, :]
    student_next = student_logits[:, :-1, :]
    teacher_logp = F.log_softmax(teacher_next / temperature, dim=-1)
    student_logp = F.log_softmax(student_next / temperature, dim=-1)
    teacher_prob = teacher_logp.exp()
    return (teacher_prob * (teacher_logp - student_logp)).sum(dim=-1) * (temperature * temperature)


def _next_token_mask(batch: dict[str, Any], per_token_loss: torch.Tensor) -> torch.Tensor:
    attention_mask = batch.get("attention_mask")
    if attention_mask is None:
        return torch.ones_like(per_token_loss, dtype=torch.bool)
    return attention_mask[:, 1:].to(dtype=torch.bool)


def _build_l2_regularizer(
    named_params: list[tuple[str, torch.nn.Parameter]],
    manager_param_groups: list[dict[str, Any]],
    config: dict[str, Any],
) -> Any:
    coefficient = float(config.get("l2_to_init", config.get("l2_regularization", 0.0)) or 0.0)
    checkpoint_params = _checkpoint_named_params(named_params, manager_param_groups)
    if coefficient <= 0 or not checkpoint_params:
        return lambda: None
    initial = {
        name: param.detach().clone().float()
        for name, param in checkpoint_params
    }

    def regularizer() -> torch.Tensor:
        total: torch.Tensor | None = None
        for name, param in checkpoint_params:
            diff = param.float() - initial[name].to(device=param.device)
            value = diff.square().mean()
            total = value if total is None else total + value
        if total is None:
            return torch.zeros((), device=checkpoint_params[0][1].device)
        return total * coefficient

    return regularizer


def _adapter_state_dict(
    named_params: list[tuple[str, torch.nn.Parameter]],
    manager_param_groups: list[dict[str, Any]] | None = None,
) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in _checkpoint_named_params(named_params, manager_param_groups or [])
    }


def _save_adapter_checkpoint(
    named_params: list[tuple[str, torch.nn.Parameter]],
    manager_param_groups: list[dict[str, Any]],
    checkpoint_dir: Path,
    *,
    step: int,
    epoch: int,
    batch_index: int,
    loss: float,
    kl: float | None,
    regularizer: float | None,
    lr: list[float],
) -> dict[str, Any]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "adapter_state.pt"
    checkpoint_params = _checkpoint_named_params(named_params, manager_param_groups)
    torch.save({name: param.detach().cpu() for name, param in checkpoint_params}, checkpoint_path)
    meta = {
        "step_kind": "optimize_periodic_checkpoint",
        "step": int(step),
        "epoch": int(epoch),
        "batch_index": int(batch_index),
        "adapter_state_path": str(checkpoint_path),
        "checkpoint_dir": str(checkpoint_dir),
        "trainable_parameters": [name for name, _ in named_params],
        "manager_trainable_parameters": [
            name
            for name, _ in _manager_checkpoint_named_params(manager_param_groups)
        ],
        "trainable_parameter_count": int(sum(param.numel() for _, param in checkpoint_params)),
        "loss": float(loss),
        "kl": float(kl) if kl is not None else None,
        "regularizer": float(regularizer) if regularizer is not None else None,
        "lr": [float(value) for value in lr],
    }
    with (checkpoint_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    return meta


def _checkpoint_named_params(
    named_params: list[tuple[str, torch.nn.Parameter]],
    manager_param_groups: list[dict[str, Any]],
) -> list[tuple[str, torch.nn.Parameter]]:
    result = list(named_params)
    seen = {id(param) for _, param in result}
    for name, param in _manager_checkpoint_named_params(manager_param_groups):
        if id(param) in seen:
            continue
        seen.add(id(param))
        result.append((name, param))
    return result


def _manager_checkpoint_named_params(
    manager_param_groups: list[dict[str, Any]],
) -> list[tuple[str, torch.nn.Parameter]]:
    named: list[tuple[str, torch.nn.Parameter]] = []
    for group_index, group in enumerate(manager_param_groups):
        group_name = str(group.get("name") or group.get("namespace") or f"group_{group_index}")
        raw_names = group.get("param_names") or group.get("names") or []
        names = [str(name) for name in raw_names] if isinstance(raw_names, (list, tuple)) else []
        for param_index, param in enumerate(group.get("params") or []):
            if not isinstance(param, torch.nn.Parameter):
                continue
            name = names[param_index] if param_index < len(names) else f"{group_name}.param_{param_index}"
            named.append((f"manager.{group_name}.{name}", param))
    return named


def _resolve_periodic_dist_proxy_eval(config: dict[str, Any]) -> tuple[dict[str, Any] | None, int]:
    raw = config.get("dist_proxy_eval", config.get("periodic_dist_proxy"))
    if raw is None:
        every = int(config.get("dist_proxy_every", 0) or 0)
        if every <= 0:
            return None, 0
        raw = {"profile": config.get("dist_proxy_profile", "e2b_standard")}
    if isinstance(raw, bool):
        if not raw:
            return None, 0
        raw = {"profile": config.get("dist_proxy_profile", "e2b_standard")}
    if not isinstance(raw, Mapping):
        raise ValueError("optimize.dist_proxy_eval must be a mapping or boolean.")
    raw_cfg = dict(raw)
    every = int(
        raw_cfg.pop(
            "every",
            raw_cfg.pop("eval_every", config.get("dist_proxy_every", 0)),
        )
        or 0
    )
    if every <= 0:
        return None, 0
    raw_cfg.pop("method", None)
    raw_cfg.setdefault("profile", config.get("dist_proxy_profile", "e2b_standard"))
    return resolve_distribution_proxy_config(raw_cfg), every


def _run_periodic_dist_proxy_eval(
    context: RunContext,
    *,
    candidate_model: Any,
    tokenizer: Any,
    processor: Any | None,
    device: str,
    config: dict[str, Any],
    output_dir: Path,
    step: int,
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = run_distribution_proxy_eval(
        candidate_model=candidate_model,
        tokenizer=tokenizer,
        processor=processor,
        config=config,
        device=device,
        seed=context.seed,
    )
    per_prompt_path = output_dir / "per_prompt_summary.jsonl"
    with per_prompt_path.open("w", encoding="utf-8") as handle:
        for item in results["per_prompt"]:
            handle.write(json.dumps(item, sort_keys=True) + "\n")
    context.write_json(output_dir / "data_snapshot.json", results["data_snapshot"])
    context.write_json(output_dir / "dist_proxy_results.json", results["results"])
    context.write_json(output_dir / "dist_proxy_by_slice.json", results["results"]["by_slice"])
    context.write_json(output_dir / "metrics.json", results["metrics"])
    context.write_json(
        output_dir / "meta.json",
        {
            "step_kind": "optimize_periodic_dist_proxy",
            "step": int(step),
            "teacher": results["teacher"],
            "profile": config.get("profile"),
            "data": dict(config["data"]),
            "generation": dict(config.get("generation") or {}),
            "metrics_config": dict(config.get("metrics") or {}),
            "results": results["results"]["overall"],
            "per_prompt_summary": str(per_prompt_path),
        },
    )
    overall = results["results"]["overall"]
    return {
        "kl_mean": float(overall.get("kl_mean", 0.0)),
        "kl_p95": float(overall.get("kl_p95", 0.0)),
        "top1_agree": float(overall.get("top1_agree", 0.0)),
        "confident_flip_rate": float(overall.get("confident_flip_rate", 0.0)),
        "bf16_path_nll_gap": float(overall.get("bf16_path_nll_gap", 0.0)),
        "n_prompts": float(overall.get("n_prompts", 0.0)),
        "n_positions": float(overall.get("n_positions", 0.0)),
    }


def _resolve_trainable_parameters(
    model: torch.nn.Module,
    context: RunContext,
    config: dict[str, Any],
) -> tuple[list[tuple[str, torch.nn.Parameter]], set[str]]:
    patterns, stiefel_patterns = _resolve_trainable_parameter_names(context, config)

    named_params: list[tuple[str, torch.nn.Parameter]] = []
    stiefel_names: set[str] = set()

    for name, param in model.named_parameters():
        if not _matches_any(name, patterns):
            continue
        if not param.requires_grad:
            continue
        named_params.append((name, param))
        if _matches_any(name, stiefel_patterns):
            stiefel_names.add(name)

    if patterns and not named_params:
        raise ValueError(
            "optimize step did not match any requires_grad parameters. "
            f"patterns={patterns}"
        )

    return named_params, stiefel_names


def _freeze_non_trainable_parameters(
    model: torch.nn.Module,
    *,
    named_params: list[tuple[str, torch.nn.Parameter]],
    manager_param_groups: list[dict[str, Any]],
    enabled: bool,
) -> dict[str, Any]:
    trainable_ids = {id(param) for _, param in named_params}
    for group in manager_param_groups:
        for param in group.get("params") or []:
            trainable_ids.add(id(param))
    if not enabled:
        return {
            "enabled": False,
            "frozen_parameters": 0,
            "trainable_parameters": int(sum(param.numel() for _, param in named_params)),
        }

    frozen_count = 0
    frozen_params = 0
    kept_params = 0
    for _, param in model.named_parameters():
        if id(param) in trainable_ids:
            param.requires_grad_(True)
            kept_params += int(param.numel())
        else:
            if param.requires_grad:
                frozen_count += 1
                frozen_params += int(param.numel())
            param.requires_grad_(False)
    return {
        "enabled": True,
        "frozen_tensors": frozen_count,
        "frozen_parameters": frozen_params,
        "trainable_parameters": kept_params,
    }


def _resolve_trainable_parameter_names(
    context: RunContext,
    config: dict[str, Any],
) -> tuple[list[str], list[str]]:
    spec = get_trainable_parameters_spec(
        context,
        fallback_names=[str(item) for item in (config.get("parameter_patterns") or [])],
        fallback_stiefel_names=[str(item) for item in (config.get("stiefel_patterns") or [])],
    )
    return list(spec.names), list(spec.stiefel_names)


def _resolve_manager_param_groups(
    context: RunContext,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    manager_sources = [str(item) for item in (config.get("manager_param_groups") or [])]
    resolved_groups: list[dict[str, Any]] = []
    for namespace in manager_sources:
        namespace_state = context.state.get("runtime", {}).get(namespace)
        if not isinstance(namespace_state, dict):
            raise ValueError(
                f"optimize.manager_param_groups references missing runtime namespace: {namespace}"
            )
        raw_groups = namespace_state.get("param_groups")
        if raw_groups is None:
            raise ValueError(
                f"Runtime namespace '{namespace}' does not expose param_groups."
            )
        if not isinstance(raw_groups, list):
            raise TypeError(
                f"Runtime namespace '{namespace}' returned invalid param_groups payload."
            )
        for raw_group in raw_groups:
            if not isinstance(raw_group, dict):
                raise TypeError(
                    f"Runtime namespace '{namespace}' returned a non-mapping param group."
                )
            params = [
                param
                for param in (raw_group.get("params") or [])
                if getattr(param, "requires_grad", False)
            ]
            if not params:
                continue
            resolved_groups.append(
                {
                    **{key: value for key, value in raw_group.items() if key != "params"},
                    "params": params,
                }
            )
    return resolved_groups


def _optimizer_trainable_parameters(
    named_params: list[tuple[str, torch.nn.Parameter]],
    manager_param_groups: list[dict[str, Any]],
) -> list[torch.nn.Parameter]:
    params = [param for _, param in named_params]
    seen = {id(param) for param in params}
    for group in manager_param_groups:
        for param in group.get("params") or []:
            if not isinstance(param, torch.nn.Parameter) or id(param) in seen:
                continue
            seen.add(id(param))
            params.append(param)
    return params


def _has_active_quantization_runtime(context: RunContext) -> bool:
    quantization_runtime = context.state.get("runtime", {}).get("quantization")
    return isinstance(quantization_runtime, dict) and bool(quantization_runtime.get("backend"))


def _matches_any(name: str, patterns: Iterable[str]) -> bool:
    # These selectors are substring filters, not glob or regex patterns.
    return any(pattern in name for pattern in patterns)


class CayleySGD(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        stiefel: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            stiefel=stiefel,
        )
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires momentum and zero dampening.")
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            momentum = group["momentum"]
            dampening = group["dampening"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]
            stiefel = group["stiefel"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data

                if stiefel and p.ndim == 2:
                    _cayley_update_(p, grad, lr=group["lr"], momentum=momentum, state=self.state[p])
                    continue

                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)
                if momentum != 0:
                    state = self.state[p]
                    buf = state.setdefault("momentum_buffer", torch.clone(grad).detach())
                    buf.mul_(momentum).add_(grad, alpha=1.0 - dampening)
                    grad = grad.add(buf, alpha=momentum) if nesterov else buf
                p.data.add_(grad, alpha=-group["lr"])

        return loss


def _cayley_update_(
    param: torch.nn.Parameter,
    grad: torch.Tensor,
    *,
    lr: float,
    momentum: float,
    state: dict[str, Any],
) -> None:
    unity = _normalized_rows(param.data.view(param.size(0), -1))
    if unity.size(0) > unity.size(1):
        param.data.copy_(unity.view_as(param.data))
        return

    if random.randint(0, 99) == 0:
        unity = _qr_retraction(unity)

    tangent_grad = grad.view(param.size(0), -1)
    velocity = state.setdefault("momentum_buffer", torch.zeros_like(tangent_grad.t()))
    velocity.mul_(momentum).add_(tangent_grad.t(), alpha=-1.0)
    mx = velocity @ unity
    xmx = unity @ mx
    xxmx = unity.t() @ xmx
    w_hat = mx - 0.5 * xxmx
    skew = w_hat - w_hat.t()
    step_bound = 1.0 / (_matrix_norm_one(skew) + 1e-8)
    alpha = min(step_bound, lr)
    updated = _cayley_loop(unity.t(), skew, velocity, alpha)
    param.data.copy_(updated.view_as(param.data))
    velocity.copy_(skew @ unity.t())


def _normalized_rows(weight: torch.Tensor) -> torch.Tensor:
    return weight / weight.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)


def _matrix_norm_one(weight: torch.Tensor) -> float:
    return float(torch.abs(weight).sum(dim=0).amax().item())


def _qr_retraction(tangent: torch.Tensor) -> torch.Tensor:
    q, r = torch.linalg.qr(tangent.t())
    phases = torch.diag(r).sign()
    q = q * phases.expand_as(q)
    return q.t()


def _cayley_loop(x: torch.Tensor, skew: torch.Tensor, tan_vec: torch.Tensor, step: float) -> torch.Tensor:
    y = x + step * tan_vec
    # A short fixed-point loop is enough for the small skew update used in CayleySGD and keeps
    # the step cheap inside the training loop.
    for _ in range(5):
        y = x + step * (skew @ (0.5 * (x + y)))
    return y.t()


def _build_optimizer(
    named_params: list[tuple[str, torch.nn.Parameter]],
    config: dict[str, Any],
    stiefel_names: set[str],
    *,
    extra_param_groups: list[dict[str, Any]] | None = None,
) -> torch.optim.Optimizer | None:
    _ensure_torch_pytree_compat()
    extra_param_groups = list(extra_param_groups or [])
    if not named_params and not extra_param_groups:
        return None

    optimizer_name = str(config.get("name", "adamw")).lower()
    lr = float(config.get("lr", 1e-4))
    weight_decay = float(config.get("weight_decay", 0.0))

    if optimizer_name == "adamw":
        param_groups: list[dict[str, Any]] = []
        if named_params:
            param_groups.append(
                {
                    "params": [param for _, param in named_params],
                    "lr": lr,
                    "weight_decay": weight_decay,
                }
            )
        for extra_group in extra_param_groups:
            param_groups.append(
                {
                    "params": list(extra_group["params"]),
                    "lr": float(extra_group.get("lr", lr)),
                    "weight_decay": float(extra_group.get("weight_decay", weight_decay)),
                    **{
                        key: value
                        for key, value in extra_group.items()
                        if key not in {"params", "lr", "weight_decay", "param_names", "names"}
                    },
                }
            )
        return torch.optim.AdamW(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
        )

    if optimizer_name != "cayley_sgd":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    momentum = float(config.get("momentum", 0.0))
    dampening = float(config.get("dampening", 0.0))
    nesterov = bool(config.get("nesterov", False))
    stiefel_group = [
        param for name, param in named_params if name in stiefel_names
    ]
    euclidean_group = [
        param for name, param in named_params if name not in stiefel_names
    ]
    groups: list[dict[str, Any]] = []
    if stiefel_group:
        groups.append(
            {
                "params": stiefel_group,
                "stiefel": True,
                "lr": lr,
                "momentum": momentum,
                "dampening": dampening,
                "weight_decay": weight_decay,
                "nesterov": nesterov,
            }
        )
    if euclidean_group:
        groups.append(
            {
                "params": euclidean_group,
                "stiefel": False,
                "lr": lr,
                "momentum": momentum,
                "dampening": dampening,
                "weight_decay": weight_decay,
                "nesterov": nesterov,
            }
        )
    for extra_group in extra_param_groups:
        groups.append(
            {
                "params": list(extra_group["params"]),
                "stiefel": bool(extra_group.get("stiefel", False)),
                "lr": float(extra_group.get("lr", lr)),
                "momentum": float(extra_group.get("momentum", momentum)),
                "dampening": float(extra_group.get("dampening", dampening)),
                "weight_decay": float(extra_group.get("weight_decay", weight_decay)),
                "nesterov": bool(extra_group.get("nesterov", nesterov)),
            }
        )
    return CayleySGD(groups, lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay, nesterov=nesterov)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    *,
    max_steps: int,
    num_batches: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    scheduler_cfg = config.get("scheduler") or {}
    scheduler_name = str(scheduler_cfg.get("name", "constant")).lower()
    if scheduler_name == "constant":
        return None

    total_steps = max_steps if max_steps > 0 else num_batches * int(config.get("epochs", 1))
    if total_steps <= 0:
        raise ValueError("scheduler requires a positive total step count.")

    if scheduler_name != "cosine":
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    min_lr_scale = float(scheduler_cfg.get("min_lr_scale", 0.0))

    def lr_lambda(step: int) -> float:
        progress = min(max(step, 0), total_steps) / total_steps
        cosine = 0.5 * (1.0 + math.cos(progress * math.pi))
        return float(min_lr_scale + (1.0 - min_lr_scale) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
