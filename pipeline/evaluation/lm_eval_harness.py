from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import inspect
from typing import Any

import pipeline.logging as log


def _make_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _make_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run_lm_eval_harness(
    model: Any,
    tokenizer: Any,
    config: dict[str, Any],
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Run lm-evaluation-harness tasks on an already-loaded model.

    The model may be a plain HF causal LM, a QLIP-quantized model, a sparse
    model, or a SpinQuant-transformed model — all are standard nn.Module
    instances and are handled transparently by HFLM.
    """
    try:
        import lm_eval
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise RuntimeError(
            "lm-evaluation-harness is required for eval.method=lm_eval. "
            "Install with: pip install lm-eval"
        ) from exc

    tasks = config["tasks"]
    num_fewshot = config.get("num_fewshot")
    limit = config.get("limit")
    batch_size = config.get("batch_size", 1)
    max_batch_size = config.get("max_batch_size")
    max_length = config.get("max_length")
    add_bos_token = bool(config.get("add_bos_token", True))
    apply_chat_template = config.get("apply_chat_template")
    fewshot_as_multiturn = config.get("fewshot_as_multiturn")
    effective_fewshot_as_multiturn = _resolve_fewshot_as_multiturn(
        apply_chat_template,
        fewshot_as_multiturn,
    )
    system_instruction = config.get("system_instruction")
    enable_thinking = config.get("enable_thinking")
    chat_template_args = config.get("chat_template_args")
    gen_kwargs = config.get("gen_kwargs")
    log_samples = bool(config.get("log_samples", False))

    log.info(f"tasks:    {tasks}")
    log.info(f"fewshot:  {num_fewshot if num_fewshot is not None else 'task default'}")
    log.info(f"limit:    {limit if limit is not None else 'full'}")
    log.info(
        f"batch:    {batch_size}"
        f"{f' (max={max_batch_size})' if max_batch_size is not None else ''}"
        f"  |  add_bos: {add_bos_token}"
    )
    if max_length is not None:
        log.info(f"max_len:  {int(max_length)}")
    if apply_chat_template is not None:
        log.info(f"chat_template: {bool(apply_chat_template)}")
    if effective_fewshot_as_multiturn is not None:
        log.info(f"fewshot_as_multiturn: {effective_fewshot_as_multiturn}")
        if bool(apply_chat_template) and fewshot_as_multiturn is False:
            log.info("fewshot_as_multiturn forced on for chat-template eval")
    if enable_thinking is not None:
        log.info(f"enable_thinking: {bool(enable_thinking)}")
    if log_samples:
        log.info("samples:  log")

    lm_kwargs: dict[str, Any] = dict(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
        add_bos_token=add_bos_token,
    )
    if max_batch_size is not None:
        lm_kwargs["max_batch_size"] = int(max_batch_size)
    if max_length is not None:
        lm_kwargs["max_length"] = int(max_length)
    _add_hflm_kwarg_if_requested(
        HFLM,
        lm_kwargs,
        "enable_thinking",
        bool(enable_thinking) if enable_thinking is not None else None,
    )
    _add_hflm_kwarg_if_requested(HFLM, lm_kwargs, "chat_template_args", chat_template_args)

    lm = HFLM(**lm_kwargs)

    simple_evaluate_kwargs: dict[str, Any] = dict(
        model=lm,
        tasks=tasks,
        num_fewshot=num_fewshot,
        limit=limit,
        log_samples=log_samples,
        gen_kwargs=gen_kwargs,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
    )
    _add_evaluator_kwarg_if_requested(
        evaluator.simple_evaluate,
        simple_evaluate_kwargs,
        "apply_chat_template",
        bool(apply_chat_template) if apply_chat_template is not None else None,
    )
    _add_evaluator_kwarg_if_requested(
        evaluator.simple_evaluate,
        simple_evaluate_kwargs,
        "fewshot_as_multiturn",
        effective_fewshot_as_multiturn,
    )
    _add_evaluator_kwarg_if_requested(
        evaluator.simple_evaluate,
        simple_evaluate_kwargs,
        "system_instruction",
        system_instruction,
    )

    with _forced_chat_template_thinking(lm.tokenizer, enable_thinking):
        results = evaluator.simple_evaluate(**simple_evaluate_kwargs)

    task_results: dict[str, Any] = {}
    for task_name, task_metrics in results["results"].items():
        task_results[task_name] = {
            k: v
            for k, v in task_metrics.items()
            if not k.endswith(",stderr") and k != "alias"
        }

    raw_results = _make_jsonable({k: v for k, v in results.items() if k != "samples"})
    samples = _make_jsonable(results.get("samples", {})) if log_samples else {}

    return {
        "tasks": task_results,
        "groups": results.get("groups", {}),
        "group_subtasks": results.get("group_subtasks", {}),
        "samples": samples,
        "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
        "raw_results": raw_results,
    }


def _add_hflm_kwarg_if_requested(
    hflm_cls: Any,
    lm_kwargs: dict[str, Any],
    key: str,
    value: Any,
) -> None:
    if value is None:
        return
    if _supports_hflm_kwarg(hflm_cls, key):
        lm_kwargs[key] = value
        return
    raise RuntimeError(
        f"Installed lm-evaluation-harness HFLM does not support {key!r}. "
        "Update lm-evaluation-harness or remove the option from the eval config."
    )


def _resolve_fewshot_as_multiturn(
    apply_chat_template: Any,
    fewshot_as_multiturn: Any,
) -> bool | None:
    if bool(apply_chat_template):
        return True
    if fewshot_as_multiturn is None:
        return None
    return bool(fewshot_as_multiturn)


def _supports_hflm_kwarg(hflm_cls: Any, key: str) -> bool:
    try:
        signature = inspect.signature(hflm_cls)
    except (TypeError, ValueError):
        signature = inspect.signature(hflm_cls.__init__)
    return key in signature.parameters


def _add_evaluator_kwarg_if_requested(
    evaluator_fn: Callable[..., Any],
    kwargs: dict[str, Any],
    key: str,
    value: Any,
) -> None:
    if value is None:
        return
    if _supports_kwarg(evaluator_fn, key):
        kwargs[key] = value
        return
    raise RuntimeError(
        f"Installed lm-evaluation-harness evaluator does not support {key!r}. "
        "Update lm-evaluation-harness or remove the option from the eval config."
    )


def _supports_kwarg(fn: Callable[..., Any], key: str) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return key in signature.parameters


@contextmanager
def _forced_chat_template_thinking(tokenizer: Any, enable_thinking: Any):
    if enable_thinking is None:
        yield
        return
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if apply_chat_template is None:
        yield
        return
    instance_dict = getattr(tokenizer, "__dict__", None)
    had_instance_attr = (
        isinstance(instance_dict, dict) and "apply_chat_template" in instance_dict
    )
    original_instance_attr = (
        instance_dict.get("apply_chat_template") if had_instance_attr else None
    )

    def patched_apply_chat_template(*args: Any, **kwargs: Any) -> Any:
        kwargs["enable_thinking"] = bool(enable_thinking)
        return apply_chat_template(*args, **kwargs)

    tokenizer.apply_chat_template = patched_apply_chat_template
    try:
        yield
    finally:
        if had_instance_attr:
            tokenizer.apply_chat_template = original_instance_attr
        else:
            del tokenizer.apply_chat_template
