#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file
from torch import nn

from experiments.maskllm_lite_4x8.data import collate_token_batches, load_data_mixture
from experiments.maskllm_lite_4x8.masking import (
    MaskedLinear,
    cleanup_all_logits,
    get_module,
    hard_topk_mask,
    init_logits_from_mask_and_score,
    make_grouped_topk_mask,
    mask_parameters,
    replace_module,
    select_linear_module_names,
    set_gumbel_scale,
    set_mask_mode,
    set_tau,
)


def main() -> int:
    args = parse_args()
    cfg = load_yaml(args.config)
    seed = int(cfg.get("run", {}).get("seed", 42))
    set_seed(seed)

    run_name = args.run_name or str(cfg.get("run", {}).get("name", args.config.stem))
    runs_root = Path(args.runs_root or default_runs_root())
    run_dir = runs_root / run_name
    prepare_run_dir(run_dir, force=args.force)

    write_yaml(run_dir / "config.yaml", cfg)
    write_json(
        run_dir / "manifest.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "script": str(Path(__file__).relative_to(ROOT)),
            "method": "maskllm_lite_4x8",
            "forbidden_paths": ["obr", "pcg", "schur", "quantization"],
        },
    )

    print(f"[maskllm-lite] run_dir={run_dir}", flush=True)
    model, tokenizer, processor = load_model(cfg.get("model", {}))
    device = torch.device(str(cfg.get("model", {}).get("device", "cuda")))
    model.eval()
    model.config.use_cache = False
    freeze_model(model)

    train_batches, val_batches, data_snapshot = load_data_mixture(
        cfg["data"],
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    write_json(run_dir / "data_snapshot.json", data_snapshot)
    print(
        f"[maskllm-lite] data train={len(train_batches)} val={len(val_batches)} seq_len={data_snapshot['seq_len']}",
        flush=True,
    )

    target_names = select_targets(model, cfg.get("target", {}))
    if not target_names:
        raise RuntimeError("No target Linear modules selected.")
    write_json(run_dir / "target_modules.json", {"modules": target_names})
    print(f"[maskllm-lite] selected {len(target_names)} target modules", flush=True)

    rms = collect_activation_rms(
        model,
        target_names,
        train_batches,
        tokenizer=tokenizer,
        device=device,
        max_sequences=int(cfg.get("wanda", {}).get("max_sequences", 256)),
        micro_batch_size=int(cfg.get("wanda", {}).get("micro_batch_size", 1)),
    )
    wrappers = wrap_targets(model, target_names, rms, cfg)
    write_json(
        run_dir / "masked_modules.json",
        {"modules": [asdict(wrapper.summary()) for wrapper in wrappers]},
    )
    trainable_count = sum(param.numel() for param in mask_parameters(wrappers))
    frozen_count = sum(param.numel() for param in model.parameters() if not param.requires_grad)
    write_json(
        run_dir / "parameter_check.json",
        {
            "frozen_parameter_count": frozen_count,
            "trainable_mask_logit_count": trainable_count,
            "trainable_model_parameter_count": sum(
                param.numel() for param in model.parameters() if param.requires_grad
            ),
        },
    )
    print(f"[maskllm-lite] trainable mask logits={trainable_count:,}", flush=True)

    baselines = evaluate_baselines(model, wrappers, val_batches, tokenizer, cfg, device=device, seed=seed)
    write_json(run_dir / "baselines.json", baselines)
    reset_to_initial_logits(wrappers)

    training_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("eval", {})
    metrics_path = run_dir / "metrics.jsonl"

    initial_metrics = evaluate_sparse_model(
        model,
        wrappers,
        val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        mode="hard",
        max_sequences=int(eval_cfg.get("max_sequences", len(val_batches))),
    )
    initial_metrics.update(mask_diagnostics(wrappers, tau=float(training_cfg.get("tau_start", 2.0))))
    best = {"step": 0, **initial_metrics}
    save_best_artifacts(run_dir, wrappers, best, cfg)
    append_jsonl(metrics_path, {"phase": "eval", "step": 0, **initial_metrics})

    optimizer = torch.optim.AdamW(
        mask_parameters(wrappers),
        lr=float(training_cfg.get("lr", 3e-3)),
        betas=tuple(training_cfg.get("betas", [0.9, 0.999])),
        eps=float(training_cfg.get("eps", 1e-8)),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
    )
    iterator = BatchIterator(train_batches, seed=seed + 404)
    train_steps = int(training_cfg.get("train_steps", 200))
    grad_accum_steps = int(training_cfg.get("grad_accum_steps", 8))
    micro_batch_size = int(training_cfg.get("micro_batch_size", 1))
    eval_every = int(training_cfg.get("eval_every", 25))
    clamp_abs = float(training_cfg.get("logit_clamp_abs", 10.0))
    grad_clip_norm = float(training_cfg.get("grad_clip_norm", 1.0))
    amp_dtype = resolve_amp_dtype(training_cfg.get("amp_dtype"))

    for step in range(1, train_steps + 1):
        tau = schedule_value(
            start=float(training_cfg.get("tau_start", 2.0)),
            end=float(training_cfg.get("tau_end", 0.3)),
            step=step - 1,
            total=max(train_steps - 1, 1),
            mode=str(training_cfg.get("tau_schedule", "linear")),
        )
        gumbel = schedule_value(
            start=float(training_cfg.get("gumbel_noise_start", 0.0)),
            end=float(training_cfg.get("gumbel_noise_end", 0.0)),
            step=step - 1,
            total=max(train_steps - 1, 1),
            mode=str(training_cfg.get("gumbel_schedule", "linear")),
        )
        set_tau(wrappers, tau)
        set_gumbel_scale(wrappers, gumbel)

        optimizer.zero_grad(set_to_none=True)
        train_kl_sum = 0.0
        train_ce_sum = 0.0
        train_tokens = 0.0
        for _ in range(grad_accum_steps):
            items = iterator.next(micro_batch_size)
            batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
            loss, loss_parts = teacher_student_loss(
                model,
                wrappers,
                batch,
                cfg=cfg,
                tau=tau,
                amp_dtype=amp_dtype,
            )
            (loss / float(grad_accum_steps)).backward()
            train_kl_sum += float(loss_parts["kl_sum"])
            train_ce_sum += float(loss_parts["ce_sum"])
            train_tokens += float(loss_parts["token_count"])

        grad_norm = torch.nn.utils.clip_grad_norm_(mask_parameters(wrappers), max_norm=grad_clip_norm)
        optimizer.step()
        cleanup_all_logits(wrappers, clamp_abs=clamp_abs)

        train_metrics = {
            "phase": "train",
            "step": step,
            "tau": tau,
            "gumbel_scale": gumbel,
            "train_kl": train_kl_sum / max(train_tokens, 1.0),
            "train_ce": train_ce_sum / max(train_tokens, 1.0),
            "train_ppl": safe_exp(train_ce_sum / max(train_tokens, 1.0)),
            "grad_norm_logits": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
            "token_count": train_tokens,
        }
        train_metrics.update(mask_diagnostics(wrappers, tau=tau))
        append_jsonl(metrics_path, train_metrics)

        if step % eval_every == 0 or step == train_steps:
            eval_metrics = evaluate_sparse_model(
                model,
                wrappers,
                val_batches,
                tokenizer=tokenizer,
                cfg=cfg,
                device=device,
                mode="hard",
                max_sequences=int(eval_cfg.get("max_sequences", len(val_batches))),
            )
            eval_metrics.update(mask_diagnostics(wrappers, tau=tau))
            eval_payload = {"phase": "eval", "step": step, "tau": tau, **eval_metrics}
            append_jsonl(metrics_path, eval_payload)
            print(
                "[maskllm-lite] "
                f"step={step} val_kl={eval_metrics['val_hard_kl']:.6f} "
                f"val_ppl={eval_metrics['val_hard_ppl']:.4f} "
                f"change={eval_metrics['mask_change_rate_vs_init']:.4f}",
                flush=True,
            )
            if eval_metrics["val_hard_kl"] < best["val_hard_kl"]:
                best = {"step": step, **eval_metrics}
                save_best_artifacts(run_dir, wrappers, best, cfg)

    final_metrics = evaluate_sparse_model(
        model,
        wrappers,
        val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        mode="hard",
        max_sequences=int(eval_cfg.get("final_max_sequences", len(val_batches))),
    )
    final_metrics.update(mask_diagnostics(wrappers, tau=float(training_cfg.get("tau_end", 0.3))))
    write_json(run_dir / "final_metrics.json", final_metrics)
    write_json(run_dir / "best_metrics.json", best)
    write_summary(run_dir / "summary.md", cfg=cfg, baselines=baselines, best=best, final=final_metrics)
    print(
        f"[maskllm-lite] done best_step={best['step']} best_val_kl={best['val_hard_kl']:.6f}",
        flush=True,
    )
    return 0


class BatchIterator:
    def __init__(self, batches: list[dict[str, Any]], *, seed: int) -> None:
        self.batches = batches
        self.rng = random.Random(seed)
        self.order = list(range(len(batches)))
        self.position = 0
        self.rng.shuffle(self.order)

    def next(self, count: int) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        while len(items) < count:
            if self.position >= len(self.order):
                self.rng.shuffle(self.order)
                self.position = 0
            take = min(count - len(items), len(self.order) - self.position)
            indices = self.order[self.position : self.position + take]
            self.position += take
            items.extend(self.batches[index] for index in indices)
        return items


def load_model(model_cfg: dict[str, Any]) -> tuple[nn.Module, Any, Any | None]:
    from huggingface_hub import get_token as hf_get_token
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    hf_id = str(model_cfg["hf_id"])
    dtype = resolve_torch_dtype(model_cfg.get("dtype", "bfloat16"))
    device = str(model_cfg.get("device", "cuda"))
    token = (
        model_cfg.get("hf_token")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or hf_get_token()
    )
    processor = None
    if str(model_cfg.get("processor", "auto")) == "auto":
        print("[maskllm-lite] loading processor ...", flush=True)
        processor = AutoProcessor.from_pretrained(hf_id, token=token)
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(hf_id, token=token)
    else:
        tokenizer = AutoTokenizer.from_pretrained(hf_id, token=token)
    print("[maskllm-lite] loading model weights ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype, token=token)
    model.to(device)
    return model, tokenizer, processor


def freeze_model(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(False)


def select_targets(model: nn.Module, target_cfg: dict[str, Any]) -> list[str]:
    return select_linear_module_names(
        model,
        include_patterns=target_cfg.get("include_patterns") or ["*.mlp.down_proj"],
        exclude_patterns=target_cfg.get("exclude_patterns") or ["lm_head", "*.embed_tokens"],
        require_in_features_multiple_of=int(target_cfg.get("require_in_features_multiple_of", 8)),
        max_modules=target_cfg.get("max_modules"),
    )


@torch.no_grad()
def collect_activation_rms(
    model: nn.Module,
    target_names: list[str],
    train_batches: list[dict[str, Any]],
    *,
    tokenizer: Any,
    device: torch.device,
    max_sequences: int,
    micro_batch_size: int,
) -> dict[str, torch.Tensor]:
    stats = {
        name: {
            "sum_x2": torch.zeros(get_module(model, name).in_features, dtype=torch.float64),
            "count": 0,
        }
        for name in target_names
    }
    handles = []

    def make_hook(module_name: str):
        def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs:
                return
            x = inputs[0].detach()
            if x.shape[-1] != stats[module_name]["sum_x2"].numel():
                return
            flat = x.reshape(-1, x.shape[-1]).float().cpu()
            stats[module_name]["sum_x2"] += flat.pow(2).sum(dim=0, dtype=torch.float64)
            stats[module_name]["count"] += int(flat.shape[0])

        return hook

    for name in target_names:
        handles.append(get_module(model, name).register_forward_pre_hook(make_hook(name)))

    set_model_cache(model, enabled=False)
    try:
        model.eval()
        limit = min(max_sequences, len(train_batches))
        for start in range(0, limit, micro_batch_size):
            items = train_batches[start : start + micro_batch_size]
            batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
            model_forward(model, batch)
    finally:
        for handle in handles:
            handle.remove()

    rms: dict[str, torch.Tensor] = {}
    for name, payload in stats.items():
        count = max(int(payload["count"]), 1)
        rms[name] = (payload["sum_x2"] / float(count)).clamp_min(1e-24).sqrt().to(torch.float32)
    return rms


def wrap_targets(
    model: nn.Module,
    target_names: list[str],
    rms: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> list[MaskedLinear]:
    group_size = int(cfg.get("mask", {}).get("group_size", 8))
    keep = int(cfg.get("mask", {}).get("keep", 4))
    init_margin = float(cfg.get("wanda", {}).get("init_margin", 1.0))
    init_beta = float(cfg.get("wanda", {}).get("score_beta", 0.1))
    logit_dtype = resolve_torch_dtype(cfg.get("mask", {}).get("logit_dtype", "float16"))
    wrappers: list[MaskedLinear] = []
    for name in target_names:
        linear = get_module(model, name)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{name} is not a torch.nn.Linear.")
        weight = linear.weight.detach()
        rms_device = rms[name].to(device=weight.device, dtype=torch.float32)
        score = weight.abs().float() * rms_device.reshape(1, -1)
        mask = make_grouped_topk_mask(score, group_size=group_size, keep=keep)
        score_grouped = score.reshape(linear.out_features, linear.in_features // group_size, group_size)
        logits = init_logits_from_mask_and_score(
            mask,
            score_grouped,
            margin=init_margin,
            beta=init_beta,
        )
        wrapper = MaskedLinear(
            name=name,
            linear=linear,
            init_mask_grouped=mask,
            init_logits_grouped=logits,
            group_size=group_size,
            keep=keep,
            logit_dtype=logit_dtype,
            tau=float(cfg.get("training", {}).get("tau_start", 2.0)),
            bisection_iters=int(cfg.get("mask", {}).get("bisection_iters", 10)),
        )
        replace_module(model, name, wrapper)
        wrappers.append(wrapper)
    return wrappers


def evaluate_baselines(
    model: nn.Module,
    wrappers: list[MaskedLinear],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    max_sequences = int(cfg.get("eval", {}).get("baseline_max_sequences", cfg.get("eval", {}).get("max_sequences", len(val_batches))))
    for kind in ("random", "magnitude", "wanda"):
        apply_baseline_mask(wrappers, kind=kind, seed=seed)
        metrics = evaluate_sparse_model(
            model,
            wrappers,
            val_batches,
            tokenizer=tokenizer,
            cfg=cfg,
            device=device,
            mode="hard",
            max_sequences=max_sequences,
        )
        output[kind] = metrics
        print(
            f"[maskllm-lite] baseline={kind} val_kl={metrics['val_hard_kl']:.6f} "
            f"val_ppl={metrics['val_hard_ppl']:.4f}",
            flush=True,
        )
    return output


@torch.no_grad()
def apply_baseline_mask(wrappers: list[MaskedLinear], *, kind: str, seed: int) -> None:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    for wrapper in wrappers:
        if kind == "wanda":
            mask = wrapper.init_mask_grouped.detach()
        elif kind == "magnitude":
            score = wrapper.linear.weight.detach().abs().float()
            mask = make_grouped_topk_mask(score, group_size=wrapper.group_size, keep=wrapper.keep)
        elif kind == "random":
            random_scores = torch.rand(
                tuple(wrapper.mask_logits.shape),
                generator=generator,
                dtype=torch.float32,
                device="cpu",
            ).to(wrapper.mask_logits.device)
            mask = hard_topk_mask(random_scores, keep=wrapper.keep).to(torch.bool)
        else:
            raise ValueError(f"Unsupported baseline kind: {kind!r}")
        wrapper.set_logits_from_grouped_mask(mask.to(wrapper.mask_logits.device), margin=1.0)


@torch.no_grad()
def reset_to_initial_logits(wrappers: list[MaskedLinear]) -> None:
    for wrapper in wrappers:
        wrapper.reset_to_initial_logits()


def teacher_student_loss(
    model: nn.Module,
    wrappers: list[MaskedLinear],
    batch: dict[str, torch.Tensor],
    *,
    cfg: dict[str, Any],
    tau: float,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    train_cfg = cfg.get("training", {})
    temperature = float(train_cfg.get("teacher_temperature", 2.0))
    alpha_ce = float(train_cfg.get("alpha_ce", 0.0))
    set_mask_mode(wrappers, "dense")
    with torch.no_grad(), amp_context(batch=batch, amp_dtype=amp_dtype):
        teacher_logits = model_forward(model, batch).logits

    set_tau(wrappers, tau)
    set_mask_mode(wrappers, "soft_st")
    with amp_context(batch=batch, amp_dtype=amp_dtype):
        student_logits = model_forward(model, batch).logits

    kl_loss, token_count, kl_sum = teacher_kl_loss(
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        attention_mask=batch.get("attention_mask"),
        temperature=temperature,
    )
    if alpha_ce:
        ce_loss, ce_sum = student_ce_loss(
            student_logits=student_logits,
            labels=batch["labels"],
            attention_mask=batch.get("attention_mask"),
        )
    else:
        ce_loss = student_logits.new_tensor(0.0)
        ce_sum = 0.0
    loss = kl_loss + alpha_ce * ce_loss
    return loss, {
        "kl_sum": float(kl_sum),
        "ce_sum": float(ce_sum),
        "token_count": float(token_count),
    }


@torch.no_grad()
def evaluate_sparse_model(
    model: nn.Module,
    wrappers: list[MaskedLinear],
    val_batches: list[dict[str, Any]],
    *,
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    mode: str,
    max_sequences: int,
) -> dict[str, float]:
    eval_cfg = cfg.get("eval", {})
    micro_batch_size = int(eval_cfg.get("micro_batch_size", 1))
    temperature = float(cfg.get("training", {}).get("teacher_temperature", 2.0))
    set_gumbel_scale(wrappers, 0.0)
    total_kl = 0.0
    total_ce = 0.0
    total_tokens = 0.0
    total_top1 = 0.0

    limit = min(max_sequences, len(val_batches))
    for start in range(0, limit, micro_batch_size):
        items = val_batches[start : start + micro_batch_size]
        batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
        set_mask_mode(wrappers, "dense")
        teacher_logits = model_forward(model, batch).logits
        set_mask_mode(wrappers, mode)
        student_logits = model_forward(model, batch).logits

        _kl_loss, token_count, kl_sum = teacher_kl_loss(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            attention_mask=batch.get("attention_mask"),
            temperature=temperature,
        )
        _ce_loss, ce_sum = student_ce_loss(
            student_logits=student_logits,
            labels=batch["labels"],
            attention_mask=batch.get("attention_mask"),
        )
        top1_sum = top1_agreement_sum(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            attention_mask=batch.get("attention_mask"),
        )
        total_kl += float(kl_sum)
        total_ce += float(ce_sum)
        total_tokens += float(token_count)
        total_top1 += float(top1_sum)

    prefix = "val_hard" if mode == "hard" else f"val_{mode}"
    avg_kl = total_kl / max(total_tokens, 1.0)
    avg_ce = total_ce / max(total_tokens, 1.0)
    return {
        f"{prefix}_kl": avg_kl,
        f"{prefix}_ce": avg_ce,
        f"{prefix}_ppl": safe_exp(avg_ce),
        f"{prefix}_top1_agreement": total_top1 / max(total_tokens, 1.0),
        f"{prefix}_token_count": total_tokens,
        f"{prefix}_sequence_count": float(limit),
    }


def teacher_kl_loss(
    *,
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    attention_mask: torch.Tensor | None,
    temperature: float,
) -> tuple[torch.Tensor, float, float]:
    teacher = teacher_logits[:, :-1, :].float() / float(temperature)
    student = student_logits[:, :-1, :].float() / float(temperature)
    valid = shifted_valid_mask(attention_mask, teacher_logits.device)
    teacher_log_probs = F.log_softmax(teacher, dim=-1)
    teacher_probs = teacher_log_probs.exp()
    student_log_probs = F.log_softmax(student, dim=-1)
    per_token = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    per_token = per_token * (float(temperature) ** 2)
    valid_f = valid.to(dtype=per_token.dtype)
    kl_sum = (per_token * valid_f).sum()
    token_count = valid_f.sum().clamp_min(1.0)
    return kl_sum / token_count, float(token_count.detach().item()), float(kl_sum.detach().item())


def student_ce_loss(
    *,
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, float]:
    logits = student_logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:].to(torch.long)
    valid = shifted_valid_mask(attention_mask, student_logits.device)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        shifted_labels.reshape(-1),
        reduction="none",
    ).reshape_as(shifted_labels)
    valid_f = valid.to(dtype=loss.dtype)
    ce_sum = (loss * valid_f).sum()
    token_count = valid_f.sum().clamp_min(1.0)
    return ce_sum / token_count, float(ce_sum.detach().item())


def top1_agreement_sum(
    *,
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> float:
    teacher_top1 = teacher_logits[:, :-1, :].argmax(dim=-1)
    student_top1 = student_logits[:, :-1, :].argmax(dim=-1)
    valid = shifted_valid_mask(attention_mask, teacher_logits.device)
    return float(((teacher_top1 == student_top1) & valid).sum().item())


def shifted_valid_mask(attention_mask: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    if attention_mask is None:
        raise ValueError("attention_mask is required for token-normalized loss.")
    return attention_mask[:, 1:].to(device=device, dtype=torch.bool)


def model_forward(model: nn.Module, batch: dict[str, torch.Tensor]) -> Any:
    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask"),
        use_cache=False,
    )


def mask_diagnostics(wrappers: list[MaskedLinear], *, tau: float) -> dict[str, float]:
    weighted: dict[str, float] = {}
    total = 0
    for wrapper in wrappers:
        diag = wrapper.diagnostics(tau=tau)
        weight = wrapper.mask_logits.numel()
        total += weight
        for key, value in diag.items():
            weighted[key] = weighted.get(key, 0.0) + float(value) * weight
    return {key: value / max(total, 1) for key, value in weighted.items()}


def save_best_artifacts(run_dir: Path, wrappers: list[MaskedLinear], metrics: dict[str, Any], cfg: dict[str, Any]) -> None:
    mask_indices = {wrapper.name: wrapper.export_mask_indices().cpu() for wrapper in wrappers}
    save_file(mask_indices, str(run_dir / "best_mask_indices.safetensors"))
    if bool(cfg.get("export", {}).get("save_mask_bool", False)):
        mask_bool = {
            wrapper.name: wrapper.hard_mask_flat().to(torch.uint8).cpu()
            for wrapper in wrappers
        }
        save_file(mask_bool, str(run_dir / "best_mask_bool.safetensors"))
    if bool(cfg.get("export", {}).get("save_logits", True)):
        logits = {
            wrapper.name: wrapper.mask_logits.detach().to(torch.float16).cpu()
            for wrapper in wrappers
        }
        save_file(logits, str(run_dir / "best_logits.safetensors"))
    write_json(run_dir / "best_metrics.json", metrics)


def write_summary(path: Path, *, cfg: dict[str, Any], baselines: dict[str, Any], best: dict[str, Any], final: dict[str, Any]) -> None:
    target = ", ".join(cfg.get("target", {}).get("include_patterns") or [])
    rows = [
        "| row | val KL | val PPL | top1 | change |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in baselines.items():
        rows.append(
            f"| baseline `{name}` | {metrics['val_hard_kl']:.6f} | "
            f"{metrics['val_hard_ppl']:.4f} | {metrics['val_hard_top1_agreement']:.4f} | - |"
        )
    rows.append(
        f"| best step `{best['step']}` | {best['val_hard_kl']:.6f} | "
        f"{best['val_hard_ppl']:.4f} | {best['val_hard_top1_agreement']:.4f} | "
        f"{best.get('mask_change_rate_vs_init', 0.0):.4f} |"
    )
    rows.append(
        f"| final | {final['val_hard_kl']:.6f} | {final['val_hard_ppl']:.4f} | "
        f"{final['val_hard_top1_agreement']:.4f} | {final.get('mask_change_rate_vs_init', 0.0):.4f} |"
    )
    text = "\n".join(
        [
            "# MaskLLM-lite 4:8 result",
            "",
            f"- Target patterns: `{target}`",
            f"- Best step: `{best['step']}`",
            "",
            *rows,
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")


def set_model_cache(model: nn.Module, *, enabled: bool) -> None:
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "use_cache"):
        setattr(config, "use_cache", bool(enabled))


def resolve_torch_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    text = str(value).lower()
    aliases = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if text not in aliases:
        raise ValueError(f"Unsupported torch dtype: {value!r}")
    return aliases[text]


def resolve_amp_dtype(value: Any) -> torch.dtype | None:
    if value in (None, "none", "None", False):
        return None
    return resolve_torch_dtype(value)


@contextmanager
def amp_context(*, batch: dict[str, torch.Tensor], amp_dtype: torch.dtype | None):
    if amp_dtype is None or not batch["input_ids"].is_cuda:
        with nullcontext():
            yield
        return
    with torch.autocast("cuda", dtype=amp_dtype):
        yield


def schedule_value(*, start: float, end: float, step: int, total: int, mode: str) -> float:
    if total <= 0:
        return float(end)
    ratio = min(max(float(step) / float(total), 0.0), 1.0)
    if mode == "cosine":
        ratio = 0.5 - 0.5 * math.cos(math.pi * ratio)
    elif mode != "linear":
        raise ValueError(f"Unsupported schedule mode: {mode!r}")
    return float(start) + (float(end) - float(start)) * ratio


def safe_exp(value: float) -> float:
    return float(math.exp(min(float(value), 80.0)))


def prepare_run_dir(path: Path, *, force: bool) -> None:
    if path.exists():
        if not force:
            raise FileExistsError(f"Run directory already exists: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=False)


def default_runs_root() -> str:
    if os.environ.get("TORSIONQUANT_RUNS_ROOT"):
        return str(os.environ["TORSIONQUANT_RUNS_ROOT"])
    if Path("/mount/mikhail").exists():
        return "/mount/mikhail/logs"
    if Path("/workspace").exists():
        return "/workspace/logs"
    return "runs"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Config root must be a mapping: {path}")
    return payload


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MaskLLM-lite 4:8 mask training.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
