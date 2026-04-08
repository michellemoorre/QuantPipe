from __future__ import annotations

import math
from typing import Any

import torch


def resolve_perplexity_protocol(
    config: dict[str, Any],
    *,
    model_profile: str | None,
) -> str:
    protocol = str(config.get("protocol") or model_profile or "causal_lm")
    allowed_protocols = {"causal_lm", "multimodal_text"}
    if protocol not in allowed_protocols:
        raise ValueError(f"Unsupported eval.protocol: {protocol!r}")
    return protocol


def accumulate_perplexity_nll(
    *,
    model: Any,
    batch: dict[str, torch.Tensor],
    protocol: str,
    pad_token_id: int | None,
) -> tuple[float, int]:
    if protocol == "causal_lm":
        return _causal_lm_batch_nll(model=model, batch=batch)
    if protocol == "multimodal_text":
        return _multimodal_text_batch_nll(
            model=model,
            batch=batch,
            pad_token_id=pad_token_id,
        )
    raise ValueError(f"Unsupported eval.protocol: {protocol!r}")


def finalize_perplexity(*, total_nll: float, token_count: int) -> float:
    perplexity = math.exp(total_nll / token_count)
    if not math.isfinite(perplexity):
        raise RuntimeError(
            f"Non-finite perplexity computed from total_nll={total_nll} and token_count={token_count}."
        )
    return perplexity


def _causal_lm_batch_nll(
    *,
    model: Any,
    batch: dict[str, torch.Tensor],
) -> tuple[float, int]:
    outputs = model(**batch, labels=batch["input_ids"])
    loss = float(outputs.loss.detach().cpu())
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite eval loss from model.loss. Model outputs are numerically unstable.")

    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        token_count = int(attention_mask[:, 1:].sum().item())
    else:
        token_count = int(batch["input_ids"][:, 1:].numel())
    return loss * token_count, token_count


def _multimodal_text_batch_nll(
    *,
    model: Any,
    batch: dict[str, torch.Tensor],
    pad_token_id: int | None,
) -> tuple[float, int]:
    forward_kwargs = dict(batch)
    if _model_supports_argument(model, "use_cache"):
        forward_kwargs["use_cache"] = False

    outputs = model(**forward_kwargs)
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Multimodal text perplexity requires model outputs to expose logits.")

    input_ids = batch["input_ids"]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    valid_tokens = torch.ones_like(shift_labels, dtype=torch.bool)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        valid_tokens &= attention_mask[:, 1:].bool()
    if pad_token_id is not None:
        valid_tokens &= shift_labels.ne(pad_token_id)

    token_count = int(valid_tokens.sum().item())
    if token_count == 0:
        raise RuntimeError("Perplexity batch has zero valid target tokens after masking.")

    token_losses = torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape_as(shift_labels)
    selected_losses = token_losses[valid_tokens]
    mean_loss = float(selected_losses.mean().detach().cpu())
    if not math.isfinite(mean_loss):
        raise RuntimeError("Non-finite eval loss from manual cross-entropy. Model outputs are numerically unstable.")
    total_nll = float(selected_losses.sum().detach().cpu())
    return total_nll, token_count
def _model_supports_argument(model: Any, argument_name: str) -> bool:
    import inspect

    forward = getattr(model, "forward", None)
    if forward is None:
        return False
    try:
        signature = inspect.signature(forward)
    except (TypeError, ValueError):
        return False
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return argument_name in signature.parameters
