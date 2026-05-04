from __future__ import annotations

import math
import random
from collections.abc import Iterable
from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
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
    optimizer = _build_optimizer(
        named_params,
        optimizer_cfg,
        stiefel_names,
        extra_param_groups=manager_param_groups,
    )
    if optimizer is None:
        raise ValueError("optimize step did not find any trainable parameters.")
    scheduler = _build_scheduler(optimizer, config, max_steps=max_steps, num_batches=len(train_batches))

    log.info(
        f"optimizer: {optimizer_cfg.get('name', 'adamw')}  |  "
        f"epochs: {epochs}  |  max_steps: {max_steps or 'full'}  |  "
        f"trainable_tensors: {len(named_params)}  |  manager_param_groups: {len(manager_param_groups)}"
    )
    grad_clip = config.get("grad_clip_norm")
    model.train()
    losses: list[float] = []
    steps = 0

    for epoch in range(epochs):
        for batch in train_batches:
            if max_steps and steps >= max_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            loss = _run_task_loss_step(model, batch, device)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    [param for _, param in named_params],
                    max_norm=float(grad_clip),
                )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            steps += 1
            losses.append(float(loss.detach().cpu()))
        if max_steps and steps >= max_steps:
            break

    model.eval()
    if not losses:
        raise ValueError("optimize step completed zero optimizer steps.")

    checkpoint_path = artifacts.step_dir / "adapter_state.pt"
    torch.save(_adapter_state_dict(named_params), checkpoint_path)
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
    }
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
            "objective": str(config.get("loss", "task")),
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
    artifacts.metrics["loss_kind"] = 1.0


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


def _adapter_state_dict(named_params: list[tuple[str, torch.nn.Parameter]]) -> dict[str, torch.Tensor]:
    return {name: param.detach().cpu() for name, param in named_params}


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
                        if key not in {"params", "lr", "weight_decay"}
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
