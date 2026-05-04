from __future__ import annotations

import os
from typing import Any

import pipeline.logging as log
from pipeline.datasets import load_token_batches
from pipeline.evaluation.perplexity import _model_supports_argument
from pipeline.steps.load import (
    _describe_model_loader_class,
    _describe_token_source,
    _load_hf_model,
    _resolve_hf_tokens,
    _resolve_model_loader_class,
)


def run_kl_divergence_eval(
    *,
    candidate_model: Any,
    tokenizer: Any,
    processor: Any | None,
    config: dict[str, Any],
    device: str,
    seed: int,
) -> dict[str, Any]:
    try:
        import torch
        import torch.nn.functional as F
        import transformers
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("torch, transformers, and huggingface_hub are required for KL eval.") from exc

    teacher_cfg = dict(config["teacher"])
    teacher_hf_id = teacher_cfg["hf_id"]
    teacher_dtype_name = str(teacher_cfg.get("dtype", config.get("dtype", "bfloat16")))
    teacher_device = str(teacher_cfg.get("device", device))
    teacher_dtype = getattr(torch, teacher_dtype_name)
    teacher_loader_cls = _resolve_model_loader_class(
        transformers_module=transformers,
        model_class_name=teacher_cfg.get("model_class"),
        default_class=AutoModelForCausalLM,
    )
    tokens = _resolve_hf_tokens(teacher_cfg, env=os.environ, cached_token=hf_get_token())

    log.info(f"teacher: {teacher_hf_id}  [{teacher_dtype_name} -> {teacher_device}]")
    teacher_bundle, teacher_model, used_token = _load_hf_model(
        hf_id=teacher_hf_id,
        dtype=teacher_dtype,
        tokens=tokens,
        auto_tokenizer_cls=AutoTokenizer,
        auto_processor_cls=getattr(transformers, "AutoProcessor", None),
        processor_mode="none",
        model_loader_cls=teacher_loader_cls,
    )
    del teacher_bundle
    teacher_model.eval()
    teacher_model.to(teacher_device)

    data_cfg = config["data"]
    batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    log.info(f"kl data: {data_cfg['dataset']}:{data_cfg['split']}  batches={len(batches)}")

    was_training = bool(candidate_model.training)
    candidate_model.eval()
    kl_chunks = []
    with torch.no_grad():
        for batch in log.progress(batches, "kl forward", total=len(batches)):
            candidate_batch = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }
            teacher_batch = {
                key: value.to(teacher_device)
                for key, value in batch.items()
                if key != "labels"
            }
            teacher_logits = _forward_logits(model=teacher_model, batch=teacher_batch).to(
                device=device,
                dtype=torch.float32,
            )
            candidate_logits = _forward_logits(model=candidate_model, batch=candidate_batch).to(torch.float32)
            if teacher_logits.shape != candidate_logits.shape:
                raise RuntimeError(
                    "Teacher and candidate logits have different shapes: "
                    f"teacher={tuple(teacher_logits.shape)}, candidate={tuple(candidate_logits.shape)}"
                )
            if teacher_logits.shape[1] < 2:
                continue

            teacher_next = teacher_logits[:, :-1, :]
            candidate_next = candidate_logits[:, :-1, :]
            per_token_kl = F.kl_div(
                F.log_softmax(candidate_next, dim=-1),
                F.softmax(teacher_next, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            valid_mask = _next_token_mask(candidate_batch, per_token_kl)
            kl_chunks.append(per_token_kl[valid_mask].detach().cpu())

    if was_training:
        candidate_model.train()

    if not kl_chunks:
        raise RuntimeError("KL eval produced zero valid next-token positions.")

    kl_values = torch.cat(kl_chunks).to(torch.float32)
    token_count = int(kl_values.numel())
    results = {
        "kl_mean": float(kl_values.mean().item()),
        "kl_p95": float(torch.quantile(kl_values, 0.95).item()),
        "kl_max": float(kl_values.max().item()),
        "token_count": token_count,
        "batch_count": len(batches),
    }
    return {
        "teacher": {
            "hf_id": teacher_hf_id,
            "model_class": _describe_model_loader_class(teacher_loader_cls),
            "dtype": teacher_dtype_name,
            "device": teacher_device,
            "hf_token_source": _describe_token_source(used_token),
        },
        "data_snapshot": snapshot,
        "results": results,
        "metrics": {
            "kl_mean": results["kl_mean"],
            "kl_p95": results["kl_p95"],
            "kl_max": results["kl_max"],
            "kl_tokens": float(token_count),
        },
    }


def _forward_logits(*, model: Any, batch: dict[str, Any]) -> Any:
    forward_kwargs = dict(batch)
    if _model_supports_argument(model, "use_cache"):
        forward_kwargs["use_cache"] = False
    outputs = model(**forward_kwargs)
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Model output did not include logits.")
    return logits


def _next_token_mask(batch: dict[str, Any], per_token_kl: Any) -> Any:
    import torch

    attention_mask = batch.get("attention_mask")
    if attention_mask is None:
        return torch.ones_like(per_token_kl, dtype=torch.bool)
    return attention_mask[:, 1:].to(dtype=torch.bool)
