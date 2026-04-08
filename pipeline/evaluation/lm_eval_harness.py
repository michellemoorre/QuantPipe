from __future__ import annotations

from typing import Any

import pipeline.logging as log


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

    BOS note: the load step sets tokenizer.add_bos_token = False for perplexity
    benchmark alignment (SpinQuant setup). lm-eval standard is add_bos_token=True.
    This function defaults add_bos_token to True so that results are comparable
    with published benchmarks. Set add_bos_token: false in config to override.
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
    add_bos_token = bool(config.get("add_bos_token", True))

    log.info(f"tasks:    {tasks}")
    log.info(f"fewshot:  {num_fewshot if num_fewshot is not None else 'task default'}")
    log.info(f"limit:    {limit if limit is not None else 'full'}")
    log.info(f"batch:    {batch_size}  |  add_bos: {add_bos_token}")

    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
        add_bos_token=add_bos_token,
    )

    results = evaluator.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=num_fewshot,
        limit=limit,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
    )

    task_results: dict[str, Any] = {}
    for task_name, task_metrics in results["results"].items():
        task_results[task_name] = {
            k: v
            for k, v in task_metrics.items()
            if not k.endswith(",stderr") and k != "alias"
        }

    return {
        "tasks": task_results,
        "lm_eval_version": getattr(lm_eval, "__version__", "unknown"),
    }
