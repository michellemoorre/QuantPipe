from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pipeline.activations import (
    build_capture_hook,
    compare_activations,
    iter_activation_modules,
    write_activations,
)
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_token_batches
import pipeline.logging as log


def eval_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("eval step requires model, tokenizer, and device in runtime state.")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for eval.") from exc

    data_cfg = config["data"]
    metrics_cfg = config.get("metrics") or {}
    activations_cfg = config.get("activations") or {}
    dump_activations = bool(activations_cfg.get("dump"))
    sample_mode = data_cfg.get("sample_mode", "random_rows")
    sample_count = data_cfg.get("n_samples")
    sample_spec = f"all×{data_cfg['seq_len']}" if sample_count is None else f"{sample_count}×{data_cfg['seq_len']}"

    enabled_metrics = list(metrics_cfg.keys())
    log.info(
        f"data:    {data_cfg['dataset']}:{data_cfg['split']}  "
        f"{sample_spec}  [{sample_mode}]"
    )
    log.info(f"metrics: {', '.join(enabled_metrics) or 'none'}{'  +activations' if dump_activations else ''}")

    batches, snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=context.seed,
    )
    context.write_json(artifacts.step_dir / "data_snapshot.json", snapshot)

    capture_store: dict[str, list[Any]] = {}
    layer_meta: dict[str, dict[str, Any]] = {}
    hooks = []

    if dump_activations:
        for alias, module_name, module in iter_activation_modules(model, activations_cfg.get("layers") or []):
            capture_store[alias] = []
            layer_meta[alias] = {"module": module_name}
            hooks.append(module.register_forward_hook(build_capture_hook(alias, capture_store)))

    token_count = 0
    total_nll = 0.0
    model.eval()
    with torch.no_grad():
        for batch in log.progress(batches, "forward pass", total=len(batches)):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch, labels=batch["input_ids"])
            if "perplexity" in metrics_cfg:
                labels = batch["input_ids"][:, 1:]
                token_count += int(labels.numel())
                total_nll += float(outputs.loss.detach().cpu()) * int(labels.numel())

    for hook in hooks:
        hook.remove()

    results: dict[str, Any] = {}
    if "perplexity" in metrics_cfg:
        results["perplexity"] = math.exp(total_nll / token_count)

    activations_dir: Path | None = None
    if dump_activations:
        log.info(f"writing activations ({len(capture_store)} layers) ...")
        activations_dir = write_activations(
            capture_store=capture_store,
            layer_meta=layer_meta,
            activations_cfg=activations_cfg,
            data_cfg=data_cfg,
            output_dir=artifacts.step_dir / "activations",
            run_name=context.run_name,
            step_name=artifacts.step_name,
            model_id=context.state.get("model_id", "unknown"),
        )

    if "activations_match" in metrics_cfg:
        if activations_dir is None:
            raise ValueError("activations_match metric requires activations.dump: true")
        log.info("comparing activations ...")
        results["activations_match"] = compare_activations(
            current_dir=activations_dir,
            reference_dir=Path(metrics_cfg["activations_match"]["reference"]),
        )

    artifacts.metrics.update(results)
