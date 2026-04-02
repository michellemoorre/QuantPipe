from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.rotations import register_trainable_r1
from pipeline.steps.quantize import run_qlip_quantization


def train_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("train step requires model, tokenizer, and device in runtime state.")

    data_cfg = config.get("data") or {}
    if not data_cfg:
        raise ValueError("train step requires a data config.")

    optimizer_cfg = config.get("optimizer") or {}
    max_steps = int(config.get("max_steps", 0))
    epochs = int(config.get("epochs", 1))
    if epochs <= 0:
        raise ValueError("train.epochs must be positive.")
    if max_steps < 0:
        raise ValueError("train.max_steps must be non-negative.")

    named_params, stiefel_names = _resolve_trainable_parameters(model, context, config)
    optimizer = _build_optimizer(named_params, optimizer_cfg, stiefel_names)
    if optimizer is None:
        raise ValueError("train step did not find any trainable parameters.")

    log.info(
        f"optimizer: {optimizer_cfg.get('name', 'adamw')}  |  "
        f"epochs: {epochs}  |  max_steps: {max_steps or 'full'}  |  "
        f"trainable_tensors: {len(named_params)}"
    )

    train_batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)
    if not train_batches:
        raise ValueError("train step could not build any batches.")

    quantization_cfg = config.get("quantization")
    requires_quantized_training = any(name == "_sq_R1" for name, _ in named_params)
    if requires_quantized_training:
        runtime_cfg = context.state.get("objects", {}).get("spinquant_trainable_runtime") or {}
        if not runtime_cfg.get("activated", False):
            log.info("activating train-time SpinQuant rotations ...")
            register_trainable_r1(
                model,
                model._sq_R1.detach(),
                r2_rotations=runtime_cfg.get("r2_rotations"),
                apply_r2=bool(runtime_cfg.get("apply_r2", True)),
                apply_r4=bool(runtime_cfg.get("apply_r4", True)),
            )
            runtime_cfg["activated"] = True
            context.state["objects"]["spinquant_trainable_runtime"] = runtime_cfg
            context.state["objects"]["down_proj_hadamard_hooks"] = getattr(
                model,
                "_spinquant_down_proj_hadamard_hooks",
                None,
            )
    if quantization_cfg:
        log.info("setting up QLIP fake-quant for train-time rotation optimization ...")
        model, qlip_meta = run_qlip_quantization(
            model=model,
            config=_merge_train_quantization_config(quantization_cfg, data_cfg),
            calibration_batches=train_batches,
            device=device,
        )
        context.state["model"] = model
        qlip_dir = artifacts.step_dir / "qlip"
        qlip_dir.mkdir(parents=True, exist_ok=True)
        context.write_json(qlip_dir / "config.json", qlip_meta)
    elif requires_quantized_training:
        raise ValueError(
            "SpinQuant rotation training requires train.quantization so QLIP fake-quant is "
            "active inside the optimization loop."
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
            steps += 1
            losses.append(float(loss.detach().cpu()))
        if max_steps and steps >= max_steps:
            break

    model.eval()
    if not losses:
        raise ValueError("train step completed zero optimizer steps.")

    checkpoint_path = artifacts.step_dir / "adapter_state.pt"
    torch.save(_adapter_state_dict(named_params), checkpoint_path)
    train_meta = {
        "optimizer": optimizer_cfg.get("name", "adamw"),
        "epochs": epochs,
        "max_steps": max_steps,
        "completed_steps": steps,
        "trainable_parameters": [name for name, _ in named_params],
        "stiefel_parameters": sorted(stiefel_names),
        "checkpoint": str(checkpoint_path),
    }
    context.write_json(artifacts.step_dir / "train_meta.json", train_meta)

    artifacts.metrics["optimizer"] = optimizer_cfg.get("name", "adamw")
    artifacts.metrics["epochs"] = epochs
    artifacts.metrics["max_steps"] = max_steps
    artifacts.metrics["completed_steps"] = steps
    artifacts.metrics["trainable_tensors"] = len(named_params)
    artifacts.metrics["trainable_parameters"] = int(
        sum(param.numel() for _, param in named_params)
    )
    artifacts.metrics["loss_initial"] = losses[0]
    artifacts.metrics["loss_final"] = losses[-1]
    artifacts.metrics["loss_mean"] = sum(losses) / len(losses)
    artifacts.metrics["quantized_training"] = bool(quantization_cfg)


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
        raise RuntimeError("Model forward must return an object with .loss during train step.")
    return loss


def _adapter_state_dict(named_params: list[tuple[str, torch.nn.Parameter]]) -> dict[str, torch.Tensor]:
    return {name: param.detach().cpu() for name, param in named_params}


def _merge_train_quantization_config(
    quantization_cfg: dict[str, Any],
    train_data_cfg: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(quantization_cfg)
    merged.setdefault("backend", "qlip")
    merged.setdefault("method", "ptq")
    merged.setdefault("data", dict(train_data_cfg))
    return merged


def _resolve_trainable_parameters(
    model: torch.nn.Module,
    context: RunContext,
    config: dict[str, Any],
) -> tuple[list[tuple[str, torch.nn.Parameter]], set[str]]:
    patterns = [str(item) for item in (config.get("parameter_patterns") or [])]
    stiefel_patterns = [str(item) for item in (config.get("stiefel_patterns") or [])]

    state_entry = context.state.get("objects", {}).get("trainable_parameters")
    if isinstance(state_entry, dict):
        patterns = [str(item) for item in state_entry.get("names", patterns)]
        stiefel_patterns = [str(item) for item in state_entry.get("stiefel_names", stiefel_patterns)]

    if not patterns:
        raise ValueError(
            "train step requires explicit parameter selection via "
            "config.parameter_patterns or state.objects.trainable_parameters."
        )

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

    if not named_params:
        raise ValueError(
            "train step did not match any requires_grad parameters. "
            f"patterns={patterns}"
        )

    return named_params, stiefel_names


def _matches_any(name: str, patterns: Iterable[str]) -> bool:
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
    transposed = False
    weight = param.data
    tangent_grad = grad
    if weight.shape[0] > weight.shape[1]:
        weight = weight.t()
        tangent_grad = tangent_grad.t()
        transposed = True

    q = _normalized_columns(weight)
    velocity = state.setdefault("momentum_buffer", torch.zeros_like(q.t()))
    velocity.mul_(momentum).add_(-tangent_grad.t())
    mx = velocity @ q
    xmx = q @ mx
    xxmx = q.t() @ xmx
    w_hat = mx - 0.5 * xxmx
    skew = w_hat - w_hat.t()
    step_bound = 1.0 / (torch.abs(skew).sum(dim=0).amax().item() + 1e-8)
    alpha = min(step_bound, lr)
    updated = _cayley_loop(q.t(), skew, velocity, alpha)
    if transposed:
        param.data.copy_(updated.view_as(weight).t())
    else:
        param.data.copy_(updated.view_as(weight))
    velocity.copy_(skew @ q.t())


def _normalized_columns(weight: torch.Tensor) -> torch.Tensor:
    return weight / weight.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)


def _cayley_loop(x: torch.Tensor, skew: torch.Tensor, tan_vec: torch.Tensor, step: float) -> torch.Tensor:
    y = x + step * tan_vec
    for _ in range(5):
        y = x + step * (skew @ (0.5 * (x + y)))
    return y.t()


def _build_optimizer(
    named_params: list[tuple[str, torch.nn.Parameter]],
    config: dict[str, Any],
    stiefel_names: set[str],
) -> torch.optim.Optimizer | None:
    if not named_params:
        return None

    optimizer_name = str(config.get("name", "adamw")).lower()
    lr = float(config.get("lr", 1e-4))
    weight_decay = float(config.get("weight_decay", 0.0))

    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            [param for _, param in named_params],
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
    return CayleySGD(groups, lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay, nesterov=nesterov)
