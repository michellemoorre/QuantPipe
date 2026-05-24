from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts
import pipeline.logging as log
from pipeline.transforms.kill_exp_fg import transform_kill_exp_fg
from pipeline.transforms.spinquant import transform_rotate, setup_trainable_r1


def transform_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    method = config.get("method")
    if method == "rotate":
        transform_rotate(context, config, artifacts)
        return
    if method == "kill_exp_fg":
        transform_kill_exp_fg(context, config, artifacts)
        return
    if method == "detach_lm_head":
        artifacts.metrics.update(_detach_lm_head(context.state["model"]))
        return
    if method == "tie_lm_head_to_input_embeddings":
        artifacts.metrics.update(_tie_lm_head_to_input_embeddings(context.state["model"]))
        return
    if method == "obr":
        raise ValueError("transform.method=obr is no longer supported. Use step: obr instead.")
    if method == "spinquant":
        raise ValueError("transform.method=spinquant is no longer supported. Use method=rotate.")
    raise ValueError(f"Unsupported transform.method: {method}")


_setup_trainable_r1 = setup_trainable_r1


def _input_embeddings_and_lm_head(model: Any) -> tuple[Any, Any]:
    input_embeddings = None
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_input_embeddings):
        input_embeddings = get_input_embeddings()
    if input_embeddings is None:
        from pipeline.selectors import get_named_module

        input_embeddings = get_named_module(model, "model.language_model.embed_tokens")
    lm_head = getattr(model, "lm_head", None)
    if input_embeddings is None or lm_head is None:
        raise ValueError("Could not resolve input embeddings and lm_head.")
    return input_embeddings, lm_head


def _weight_data_ptr(module: Any) -> int | None:
    weight = getattr(module, "weight", None)
    if weight is None:
        return None
    return int(weight.data_ptr())


def _detach_lm_head(model: Any) -> dict[str, Any]:
    import torch

    input_embeddings, lm_head = _input_embeddings_and_lm_head(model)
    input_weight = getattr(input_embeddings, "weight", None)
    head_weight = getattr(lm_head, "weight", None)
    if not isinstance(input_weight, torch.Tensor) or not isinstance(head_weight, torch.Tensor):
        raise ValueError("input embeddings and lm_head must both expose tensor weights.")

    tied_before = input_weight.data_ptr() == head_weight.data_ptr()
    if tied_before:
        lm_head.weight = torch.nn.Parameter(head_weight.detach().clone())
        if hasattr(model, "config"):
            model.config.tie_word_embeddings = False
    tied_after = input_weight.data_ptr() == lm_head.weight.data_ptr()
    log.info(f"detach_lm_head: tied_before={tied_before} tied_after={tied_after}")
    return {
        "detached_lm_head": bool(tied_before),
        "tied_before": bool(tied_before),
        "tied_after": bool(tied_after),
        "input_weight_shape": list(input_weight.shape),
        "lm_head_weight_shape": list(lm_head.weight.shape),
    }


def _tie_lm_head_to_input_embeddings(model: Any) -> dict[str, Any]:
    input_embeddings, lm_head = _input_embeddings_and_lm_head(model)
    input_weight = getattr(input_embeddings, "weight", None)
    head_weight = getattr(lm_head, "weight", None)
    if input_weight is None or head_weight is None:
        raise ValueError("input embeddings and lm_head must both expose weights.")

    tied_before = _weight_data_ptr(input_embeddings) == _weight_data_ptr(lm_head)
    lm_head.weight = input_weight
    if hasattr(model, "config"):
        model.config.tie_word_embeddings = True
    tied_after = _weight_data_ptr(input_embeddings) == _weight_data_ptr(lm_head)
    log.info(f"tie_lm_head_to_input_embeddings: tied_before={tied_before} tied_after={tied_after}")
    return {
        "tied_lm_head_to_input_embeddings": True,
        "tied_before": bool(tied_before),
        "tied_after": bool(tied_after),
        "input_weight_shape": list(input_weight.shape),
        "lm_head_weight_shape": list(lm_head.weight.shape),
    }
