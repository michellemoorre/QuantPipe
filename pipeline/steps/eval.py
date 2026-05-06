from __future__ import annotations
from pathlib import Path
from typing import Any

from pipeline.activations import (
    build_capture_hook,
    compare_activations,
    iter_activation_modules,
    validate_activation_match,
    write_activations,
)
from pipeline.context import RunContext, StepArtifacts
from pipeline.datasets import load_joined_text_encoding
from pipeline.evaluation.perplexity import (
    accumulate_perplexity_nll,
    build_perplexity_batches,
    finalize_perplexity,
    resolve_perplexity_protocol,
)
from pipeline.evaluation.distribution_proxy import (
    resolve_distribution_proxy_config,
    run_distribution_proxy_eval,
)
from pipeline.evaluation.kl_divergence import run_kl_divergence_eval
import pipeline.logging as log


def eval_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("eval step requires model, tokenizer, and device in runtime state.")

    method = config.get("method", "perplexity")
    if method == "lm_eval":
        _lm_eval_step(context, config, artifacts, model=model, tokenizer=tokenizer, device=device)
        return
    if method == "kl_divergence":
        _kl_divergence_step(
            context,
            config,
            artifacts,
            model=model,
            tokenizer=tokenizer,
            processor=context.state.get("processor"),
            device=device,
        )
        return
    if method == "distribution_proxy":
        _distribution_proxy_step(
            context,
            config,
            artifacts,
            model=model,
            tokenizer=tokenizer,
            processor=context.state.get("processor"),
            device=device,
        )
        return
    if method != "perplexity":
        raise ValueError(f"Unsupported eval.method: {method!r}")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for eval.") from exc

    data_cfg = config["data"]
    metrics_cfg = config.get("metrics") or {}
    activations_cfg = config.get("activations") or {}
    dump_activations = bool(activations_cfg.get("dump"))
    protocol = resolve_perplexity_protocol(config)

    enabled_metrics = list(metrics_cfg.keys())
    log.info(f"data:    {data_cfg['dataset']}:{data_cfg['split']}")
    log.info(
        f"metrics: {', '.join(enabled_metrics) or 'none'}{'  +activations' if dump_activations else ''}"
    )
    log.info(f"protocol: {protocol}")

    encoded, snapshot = load_joined_text_encoding(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        processor=context.state.get("processor"),
    )
    batches, protocol_snapshot = build_perplexity_batches(
        encoded=encoded,
        protocol=protocol,
        data_cfg=data_cfg,
    )
    snapshot = {**snapshot, "protocol": protocol, **protocol_snapshot}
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
        for batch_index, batch in enumerate(log.progress(batches, "forward pass", total=len(batches))):
            batch = {k: v.to(device) for k, v in batch.items()}
            if "perplexity" in metrics_cfg:
                try:
                    batch_nll, batch_tokens = accumulate_perplexity_nll(
                        model=model,
                        batch=batch,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(f"{exc} [batch={batch_index}, protocol={protocol}]") from exc
                token_count += batch_tokens
                total_nll += batch_nll

    for hook in hooks:
        hook.remove()

    results: dict[str, Any] = {}
    if "perplexity" in metrics_cfg:
        results["perplexity"] = finalize_perplexity(total_nll=total_nll, token_count=token_count)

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
        match_cfg = metrics_cfg["activations_match"]
        current_align_basis_r1 = None
        align_basis = match_cfg.get("align_basis")
        if match_cfg.get("unwind_r1"):
            align_basis = "residual_r1"
        if align_basis == "residual_r1":
            rotations = context.get_runtime_value(
                "transforms",
                "rotate",
            )
            if not rotations or "R1" not in rotations:
                raise ValueError(
                    "activations_match.align_basis=residual_r1 requires rotate R1 in runtime state."
                )
            current_align_basis_r1 = rotations["R1"].detach().cpu().to(torch.float32)
        log.info("comparing activations ...")
        results["activations_match"] = compare_activations(
            current_dir=activations_dir,
            reference_dir=Path(match_cfg["reference"]),
            current_align_basis_r1=current_align_basis_r1,
        )
        validate_activation_match(
            results["activations_match"],
            max_abs_diff=(
                float(match_cfg["max_abs_diff"])
                if match_cfg.get("max_abs_diff") is not None
                else None
            ),
            mean_abs_diff=(
                float(match_cfg["mean_abs_diff"])
                if match_cfg.get("mean_abs_diff") is not None
                else None
            ),
            require_all_layers=bool(match_cfg.get("require_all_layers", True)),
        )

    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "eval",
            "method": "perplexity",
            "data": dict(data_cfg),
            "metrics": list(metrics_cfg.keys()),
            "protocol": protocol,
            "dump_activations": dump_activations,
            "activation_layers": list((activations_cfg.get("layers") or [])),
            "results": results,
            "activations_dir": str(activations_dir) if activations_dir is not None else None,
        },
    )
    artifacts.metrics.update(results)


def _kl_divergence_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
    *,
    model: Any,
    tokenizer: Any,
    processor: Any | None,
    device: str,
) -> None:
    results = run_kl_divergence_eval(
        candidate_model=model,
        tokenizer=tokenizer,
        processor=processor,
        config=config,
        device=device,
        seed=context.seed,
    )

    context.write_json(artifacts.step_dir / "data_snapshot.json", results["data_snapshot"])
    context.write_json(artifacts.step_dir / "kl_results.json", results["results"])
    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "eval",
            "method": "kl_divergence",
            "teacher": results["teacher"],
            "data": dict(config["data"]),
            "results": results["results"],
        },
    )
    artifacts.metrics.update(results["metrics"])


def _distribution_proxy_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
    *,
    model: Any,
    tokenizer: Any,
    processor: Any | None,
    device: str,
) -> None:
    resolved_config = resolve_distribution_proxy_config(config)
    results = run_distribution_proxy_eval(
        candidate_model=model,
        tokenizer=tokenizer,
        processor=processor,
        config=resolved_config,
        device=device,
        seed=context.seed,
    )

    per_prompt_path = artifacts.step_dir / "per_prompt_summary.jsonl"
    with per_prompt_path.open("w", encoding="utf-8") as handle:
        import json

        for item in results["per_prompt"]:
            handle.write(json.dumps(item, sort_keys=True) + "\n")
    context.write_json(artifacts.step_dir / "data_snapshot.json", results["data_snapshot"])
    context.write_json(artifacts.step_dir / "dist_proxy_results.json", results["results"])
    context.write_json(artifacts.step_dir / "dist_proxy_by_slice.json", results["results"]["by_slice"])
    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "eval",
            "method": "distribution_proxy",
            "teacher": results["teacher"],
            "profile": resolved_config.get("profile"),
            "data": dict(resolved_config["data"]),
            "generation": dict(resolved_config.get("generation") or {}),
            "metrics_config": dict(resolved_config.get("metrics") or {}),
            "results": results["results"]["overall"],
            "per_prompt_summary": str(per_prompt_path),
        },
    )
    artifacts.metrics.update(results["metrics"])


def _lm_eval_step(
    context: RunContext,
    config: dict[str, Any],
    artifacts: StepArtifacts,
    *,
    model: Any,
    tokenizer: Any,
    device: str,
) -> None:
    from pipeline.evaluation.lm_eval_harness import run_lm_eval_harness

    results = run_lm_eval_harness(
        model=model,
        tokenizer=tokenizer,
        config=config,
        device=device,
        seed=context.seed,
    )

    context.write_json(
        artifacts.step_dir / "lm_eval_results.json",
        results["raw_results"],
    )
    tasks_dir = artifacts.step_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    sample_results = results.get("samples") or {}
    sample_counts = {
        task_name: len(samples)
        for task_name, samples in sample_results.items()
        if isinstance(samples, list)
    }
    for task_name, task_metrics in results["tasks"].items():
        task_payload: dict[str, Any] = {
            "task": task_name,
            "metrics": task_metrics,
        }
        if task_name in sample_counts:
            task_payload["sample_count"] = sample_counts[task_name]
        group_subtasks = results.get("group_subtasks", {})
        if task_name in group_subtasks:
            task_payload["subtasks"] = group_subtasks[task_name]
            context.write_json(
                tasks_dir / f"{task_name}_subtasks.json",
                {
                    "task": task_name,
                    "subtasks": group_subtasks[task_name],
                },
            )
        context.write_json(tasks_dir / f"{task_name}.json", task_payload)

    if sample_results:
        samples_dir = artifacts.step_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        for task_name, samples in sample_results.items():
            context.write_json(
                samples_dir / f"{task_name}.json",
                {
                    "task": task_name,
                    "samples": samples,
                },
            )

    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "eval",
            "method": "lm_eval",
            "tasks": config["tasks"],
            "results": results,
        },
    )
    artifacts.metrics.update(results["tasks"])
