from __future__ import annotations

import math
from typing import Any

import torch


def resolve_perplexity_protocol(config: dict[str, Any]) -> str:
    protocol = config.get("protocol")
    if protocol is None:
        raise ValueError("eval.protocol is required for eval.method=perplexity.")
    protocol_name = str(protocol)
    allowed_protocols = {"sliding_window", "blockwise"}
    if protocol_name not in allowed_protocols:
        raise ValueError(f"Unsupported eval.protocol: {protocol_name!r}")
    return protocol_name


def build_perplexity_batches(
    *,
    encoded: dict[str, torch.Tensor],
    protocol: str,
    data_cfg: dict[str, Any],
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    if protocol == "sliding_window":
        return _build_sliding_window_batches(encoded=encoded, data_cfg=data_cfg)
    if protocol == "blockwise":
        return _build_blockwise_batches(encoded=encoded, data_cfg=data_cfg)
    raise ValueError(f"Unsupported eval.protocol: {protocol!r}")


def accumulate_perplexity_nll(
    *,
    model: Any,
    batch: dict[str, torch.Tensor],
) -> tuple[float, int]:
    outputs = _forward_for_perplexity(model=model, batch=batch)
    loss = float(outputs.loss.detach().cpu())
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite eval loss from model.loss. Model outputs are numerically unstable.")

    labels = batch["labels"]
    valid_labels = int(labels.ne(-100).sum().item())
    token_count = valid_labels - labels.shape[0]
    if token_count <= 0:
        raise RuntimeError("Perplexity batch has zero valid target tokens after label shift.")
    return loss * token_count, token_count


def finalize_perplexity(*, total_nll: float, token_count: int) -> float:
    perplexity = math.exp(total_nll / token_count)
    if not math.isfinite(perplexity):
        raise RuntimeError(
            f"Non-finite perplexity computed from total_nll={total_nll} and token_count={token_count}."
        )
    return perplexity


def _build_sliding_window_batches(
    *,
    encoded: dict[str, torch.Tensor],
    data_cfg: dict[str, Any],
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    max_length = int(data_cfg["max_length"])
    stride = int(data_cfg["stride"])
    if max_length <= 1:
        raise ValueError("perplexity.sliding_window requires data.max_length > 1.")
    if stride <= 0:
        raise ValueError("perplexity.sliding_window requires data.stride > 0.")

    input_ids = encoded["input_ids"]
    total_tokens = int(input_ids.shape[1])
    batches: list[dict[str, torch.Tensor]] = []
    prev_end = 0

    for begin in range(0, total_tokens, stride):
        end = min(begin + max_length, total_tokens)
        trg_len = end - prev_end
        window = _slice_encoded_tensors(encoded, begin, end)
        labels = window["input_ids"].clone()
        if trg_len < labels.shape[1]:
            labels[:, :-trg_len] = -100
        window["labels"] = labels
        batches.append(window)
        prev_end = end
        if end >= total_tokens:
            break

    if not batches:
        raise ValueError("perplexity.sliding_window produced zero windows.")

    return batches, {
        "max_length": max_length,
        "stride": stride,
        "window_count": len(batches),
        "total_token_count": total_tokens,
    }


def _build_blockwise_batches(
    *,
    encoded: dict[str, torch.Tensor],
    data_cfg: dict[str, Any],
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    seq_len = int(data_cfg["seq_len"])
    if seq_len <= 1:
        raise ValueError("perplexity.blockwise requires data.seq_len > 1.")

    input_ids = encoded["input_ids"]
    total_tokens = int(input_ids.shape[1])
    total_length = (total_tokens // seq_len) * seq_len
    if total_length == 0:
        raise ValueError(
            f"Joined token stream has only {total_tokens} tokens, less than one block of length {seq_len}."
        )

    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, total_length, seq_len):
        end = start + seq_len
        block = _slice_encoded_tensors(encoded, start, end)
        block["labels"] = block["input_ids"].clone()
        batches.append(block)

    return batches, {
        "seq_len": seq_len,
        "block_count": len(batches),
        "total_token_count": total_tokens,
        "truncated_tail_tokens": total_tokens - total_length,
    }


def _forward_for_perplexity(
    *,
    model: Any,
    batch: dict[str, torch.Tensor],
) -> Any:
    forward_kwargs = dict(batch)
    if _model_supports_argument(model, "use_cache"):
        forward_kwargs["use_cache"] = False
    return model(**forward_kwargs)


def _slice_encoded_tensors(encoded: dict[str, torch.Tensor], start: int, end: int) -> dict[str, torch.Tensor]:
    return {key: value[:, start:end] for key, value in encoded.items()}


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
