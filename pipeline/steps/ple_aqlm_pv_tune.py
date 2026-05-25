from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
from pipeline.steps.optimize import (
    _evaluate_teacher_kl_batches,
    _load_teacher_bundle,
    _resolve_periodic_dist_proxy_eval,
    _run_periodic_dist_proxy_eval,
    _teacher_kl_values_for_batch,
)
from pipeline.steps.ple_aqlm_coding import _resolve_module_attr


def ple_aqlm_pv_tune_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("ple_aqlm_pv_tune step requires model, tokenizer, and device in runtime state.")

    from experiments.ple_sparse_coding.clean_aqlm_codec import (
        CleanAQLMPLEEmbedding,
        save_clean_aqlm_payload,
    )

    target = str(config.get("target", "model.language_model.embed_tokens_per_layer"))
    owner, attr = _resolve_module_attr(model, target)
    ple_module = getattr(owner, attr)
    if not isinstance(ple_module, CleanAQLMPLEEmbedding):
        raise TypeError(
            f"ple_aqlm_pv_tune target {target!r} must be CleanAQLMPLEEmbedding, "
            f"got {type(ple_module).__name__}."
        )

    data_cfg = config.get("data") or {}
    if not data_cfg:
        raise ValueError("ple_aqlm_pv_tune requires a data config.")
    train_batches, data_snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
        processor=context.state.get("processor"),
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", data_snapshot)
    if not train_batches:
        raise ValueError("ple_aqlm_pv_tune could not build any train batches.")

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
            raise ValueError("ple_aqlm_pv_tune validation_data produced no batches.")

    max_steps = int(config.get("max_steps", config.get("steps", 0)) or 0)
    epochs = int(config.get("epochs", 1))
    if max_steps <= 0:
        raise ValueError("ple_aqlm_pv_tune max_steps must be positive.")
    if epochs <= 0:
        raise ValueError("ple_aqlm_pv_tune epochs must be positive.")

    lr = float((config.get("optimizer") or {}).get("lr", config.get("lr", 1.0e-5)))
    weight_decay = float((config.get("optimizer") or {}).get("weight_decay", config.get("weight_decay", 0.0)))
    l2_to_init = float(config.get("l2_to_init", config.get("l2_regularization", 1.0e-4)) or 0.0)
    grad_clip_norm = config.get("grad_clip_norm")
    final_dtype = _resolve_codebook_dtype(
        config.get("final_codebook_dtype", "compute_dtype"),
        compute_dtype=ple_module.compute_dtype,
    )
    log_every = int(config.get("log_every", 50) or 0)
    eval_every = int(config.get("eval_every", 0) or 0)
    eval_max_batches = int(config.get("eval_max_batches", 0) or 0)
    checkpoint_every = int(config.get("checkpoint_every", 0) or 0)
    dist_proxy_eval_cfg, dist_proxy_every = _resolve_periodic_dist_proxy_eval(config)
    if dist_proxy_every > 0 and checkpoint_every <= 0:
        checkpoint_every = dist_proxy_every

    for param in model.parameters():
        param.requires_grad_(False)
    teacher_bundle = _load_teacher_bundle(context, config, device=str(device))
    teacher_bundle.model.eval()
    teacher_bundle.model.requires_grad_(False)

    initial_codebooks = ple_module.codebooks.detach().to(device=device, dtype=torch.float32).clone()
    ple_module._buffers.pop("codebooks", None)
    ple_module.register_parameter("codebooks", torch.nn.Parameter(initial_codebooks.clone(), requires_grad=True))
    ple_module.to(device)
    optimizer = torch.optim.AdamW([ple_module.codebooks], lr=lr, weight_decay=weight_decay)

    old_use_cache = getattr(model.config, "use_cache", None) if hasattr(model, "config") else None
    was_training = bool(model.training)
    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False

    trace_path = artifacts.step_dir / "train_trace.jsonl"
    checkpoint_records: list[dict[str, Any]] = []
    losses: list[float] = []
    kl_losses: list[float] = []
    steps = 0

    log.info(
        "PLE AQLM PV tune existing codebooks: "
        f"target={target} steps={max_steps} lr={lr:.3e} l2={l2_to_init:.3e} "
        f"train_batches={len(train_batches)} val_batches={len(validation_batches or [])} "
        f"trainable_params={int(ple_module.codebooks.numel())} final_dtype={final_dtype}"
    )

    try:
        for epoch in range(epochs):
            for batch_index, batch in enumerate(train_batches):
                if steps >= max_steps:
                    break
                optimizer.zero_grad(set_to_none=True)
                values = _teacher_kl_values_for_batch(
                    model,
                    teacher_bundle.model,
                    batch,
                    student_device=str(device),
                    teacher_device=str(teacher_bundle.device),
                    temperature=float(teacher_bundle.temperature),
                )
                kl_loss = values.mean()
                delta = ple_module.codebooks.float() - initial_codebooks
                reg_loss = l2_to_init * delta.square().sum()
                loss = kl_loss + reg_loss
                loss.backward()
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_([ple_module.codebooks], max_norm=float(grad_clip_norm))
                optimizer.step()
                steps += 1

                loss_value = float(loss.detach().cpu())
                kl_value = float(kl_loss.detach().cpu())
                reg_value = float(reg_loss.detach().cpu())
                losses.append(loss_value)
                kl_losses.append(kl_value)

                should_log = bool(log_every and (steps == 1 or steps % log_every == 0))
                should_eval = bool(
                    validation_batches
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
                if should_eval and validation_batches is not None:
                    val_metrics = _evaluate_teacher_kl_batches(
                        model,
                        teacher_bundle.model,
                        validation_batches,
                        student_device=str(device),
                        teacher_device=str(teacher_bundle.device),
                        temperature=float(teacher_bundle.temperature),
                        max_batches=eval_max_batches,
                    )

                checkpoint_meta = None
                if should_checkpoint or should_dist_proxy:
                    checkpoint_meta = _save_pv_payload_checkpoint(
                        ple_module,
                        artifacts.step_dir / "checkpoints" / f"step_{steps:08d}",
                        target=target,
                        step=steps,
                    )
                    checkpoint_records.append(checkpoint_meta)

                dist_proxy_metrics = None
                if should_dist_proxy:
                    if checkpoint_meta is None:
                        raise AssertionError("internal error: dist proxy without checkpoint")
                    dist_proxy_metrics = _run_periodic_dist_proxy_eval(
                        context,
                        candidate_model=model,
                        tokenizer=tokenizer,
                        processor=context.state.get("processor"),
                        device=str(device),
                        config=dist_proxy_eval_cfg,
                        output_dir=Path(checkpoint_meta["checkpoint_dir"]) / "dist_proxy",
                        step=steps,
                    )
                    checkpoint_meta["dist_proxy"] = {
                        "dir": str(Path(checkpoint_meta["checkpoint_dir"]) / "dist_proxy"),
                        "metrics": dist_proxy_metrics,
                    }
                    context.write_json(Path(checkpoint_meta["checkpoint_dir"]) / "meta.json", checkpoint_meta)

                if should_log or val_metrics is not None or checkpoint_meta is not None or dist_proxy_metrics is not None:
                    with torch.no_grad():
                        delta_now = (ple_module.codebooks.detach() - initial_codebooks).float()
                        delta_rms = float(delta_now.square().mean().sqrt().item())
                        delta_max = float(delta_now.abs().max().item())
                    row: dict[str, Any] = {
                        "step": steps,
                        "epoch": epoch,
                        "batch_index": batch_index,
                        "loss": loss_value,
                        "kl": kl_value,
                        "regularizer": reg_value,
                        "lr": lr,
                        "codebook_delta_rms": delta_rms,
                        "codebook_delta_max": delta_max,
                    }
                    if val_metrics is not None:
                        row.update({f"val_{key}": value for key, value in val_metrics.items()})
                    if checkpoint_meta is not None:
                        row["checkpoint"] = checkpoint_meta["payload_path"]
                    if dist_proxy_metrics is not None:
                        row.update({f"dist_proxy_{key}": value for key, value in dist_proxy_metrics.items()})
                    with trace_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
                    val_text = ""
                    if val_metrics is not None:
                        val_text = f"  val_kl={val_metrics['kl_mean']:.6f}/{val_metrics['kl_p95']:.6f}"
                    dist_proxy_text = ""
                    if dist_proxy_metrics is not None:
                        dist_proxy_text = (
                            f"  dist_proxy_kl={dist_proxy_metrics['kl_mean']:.6f}"
                            f"/{dist_proxy_metrics['kl_p95']:.6f}"
                            f"  dist_proxy_top1={dist_proxy_metrics['top1_agree']:.6f}"
                        )
                    log.info(
                        f"PLE PV step {steps}/{max_steps}: loss={loss_value:.6f} kl={kl_value:.6f} "
                        f"reg={reg_value:.3e} delta_rms={delta_rms:.3e}{val_text}{dist_proxy_text}"
                    )

                del values, kl_loss, delta, reg_loss, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if steps >= max_steps:
                break
    finally:
        if hasattr(model, "config"):
            model.config.use_cache = old_use_cache
        if was_training:
            model.train()
        else:
            model.eval()

    with torch.no_grad():
        tuned = ple_module.codebooks.detach()
        final_delta = (tuned.float() - initial_codebooks.float()).float()
        delta_rms = float(final_delta.square().mean().sqrt().item())
        delta_max = float(final_delta.abs().max().item())
        delta_l2_sum = float(final_delta.square().sum().item())
        dtype_survival = _codebook_delta_survival(
            tuned=tuned,
            init=initial_codebooks,
            dtype_names=str(config.get("eval_storage_dtypes", "bfloat16,float16")),
            compute_dtype=ple_module.compute_dtype,
        )
        restored = tuned.to(dtype=final_dtype).contiguous()
        ple_module._parameters.pop("codebooks", None)
        ple_module._buffers.pop("codebooks", None)
        ple_module.register_buffer("codebooks", restored, persistent=True)
    ple_module.to(device)
    model.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload_path = artifacts.step_dir / "clean_aqlm_ple_pv_tuned.pt"
    save_clean_aqlm_payload(payload_path, ple_module)
    payload_file_bytes = int(payload_path.stat().st_size)
    context.record_runtime_value(
        "ple_aqlm_coding",
        artifacts.step_name,
        {
            "target": target,
            "payload_path": str(payload_path),
            "payload_file_bytes": payload_file_bytes,
            "final_storage": ple_module.storage_bytes(),
            "pv_tuned": True,
        },
    )

    meta = {
        "step_kind": "ple_aqlm_pv_tune",
        "target": target,
        "completed_steps": steps,
        "train_batches": len(train_batches),
        "validation_batches": len(validation_batches or []),
        "teacher": teacher_bundle.meta,
        "lr": lr,
        "weight_decay": weight_decay,
        "l2_to_init": l2_to_init,
        "final_codebook_dtype": str(final_dtype).removeprefix("torch."),
        "payload_path": str(payload_path),
        "payload_file_bytes": payload_file_bytes,
        "checkpoint_every": checkpoint_every,
        "periodic_checkpoints": checkpoint_records,
        "dist_proxy_every": dist_proxy_every,
        "trace": str(trace_path),
        "loss_mean": float(sum(losses) / len(losses)) if losses else None,
        "kl_mean": float(sum(kl_losses) / len(kl_losses)) if kl_losses else None,
        "codebook_delta_rms": delta_rms,
        "codebook_delta_max": delta_max,
        "codebook_delta_l2_sum": delta_l2_sum,
        "dtype_survival": dtype_survival,
    }
    context.write_json(artifacts.step_dir / "meta.json", meta)
    artifacts.metrics.update(
        {
            "completed_steps": float(steps),
            "trainable_parameters": float(ple_module.codebooks.numel()),
            "loss_mean": float(meta["loss_mean"] or 0.0),
            "kl_mean": float(meta["kl_mean"] or 0.0),
            "codebook_delta_rms": delta_rms,
            "codebook_delta_max": delta_max,
            "payload_file_bytes": float(payload_file_bytes),
        }
    )


def _save_pv_payload_checkpoint(module: Any, checkpoint_dir: Path, *, target: str, step: int) -> dict[str, Any]:
    from experiments.ple_sparse_coding.clean_aqlm_codec import save_clean_aqlm_payload

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload_path = checkpoint_dir / "clean_aqlm_ple_pv_tuned.pt"
    save_clean_aqlm_payload(payload_path, module)
    return {
        "step": int(step),
        "target": target,
        "checkpoint_dir": str(checkpoint_dir),
        "payload_path": str(payload_path),
        "payload_file_bytes": int(payload_path.stat().st_size),
    }


def _resolve_codebook_dtype(value: Any, *, compute_dtype: torch.dtype) -> torch.dtype:
    normalized = str(value or "compute_dtype").strip().lower().removeprefix("torch.")
    if normalized in {"", "default", "compute", "compute_dtype"}:
        return compute_dtype
    aliases = {
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp16": "float16",
        "float16": "float16",
        "half": "float16",
        "fp32": "float32",
        "float32": "float32",
    }
    attr = aliases.get(normalized, normalized)
    dtype = getattr(torch, attr, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown codebook dtype: {value!r}")
    return dtype


def _codebook_delta_survival(
    *,
    tuned: torch.Tensor,
    init: torch.Tensor,
    dtype_names: str,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    delta = tuned.detach().float() - init.detach().float()
    denom = delta.norm().clamp_min(1.0e-12)
    out: dict[str, Any] = {
        "float32_live": {
            "survival_norm": 1.0,
            "changed_frac": float((delta != 0).float().mean().item()),
            "delta_rms": float(delta.square().mean().sqrt().item()),
            "delta_max": float(delta.abs().max().item()),
        }
    }
    names = [part.strip() for part in str(dtype_names or "").split(",") if part.strip()]
    for dtype_name in names or ["bfloat16", "float16"]:
        dtype = _resolve_codebook_dtype(dtype_name, compute_dtype=compute_dtype)
        key = str(dtype).removeprefix("torch.")
        tuned_q = tuned.detach().to(dtype=dtype)
        init_q = init.detach().to(dtype=dtype)
        delta_q = tuned_q.float() - init_q.float()
        out[key] = {
            "survival_norm": float((delta_q.norm() / denom).item()),
            "changed_frac": float((tuned_q != init_q).float().mean().item()),
            "delta_rms": float(delta_q.square().mean().sqrt().item()),
            "delta_max": float(delta_q.abs().max().item()),
        }
    return out
