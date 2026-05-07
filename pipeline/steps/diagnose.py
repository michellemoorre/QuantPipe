from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts


def diagnose_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    method = str(config.get("method") or "")
    if method != "gemma4_internal_tables":
        raise ValueError(f"Unsupported diagnose.method: {method!r}")

    model = context.state.get("model")
    tokenizer = context.state.get("tokenizer")
    device = context.state.get("device")
    if model is None or tokenizer is None or device is None:
        raise RuntimeError("diagnose step requires model, tokenizer, and device in runtime state.")

    from pipeline.diagnostics.gemma4_internal import run_gemma4_internal_diagnostics

    results = run_gemma4_internal_diagnostics(
        model=model,
        tokenizer=tokenizer,
        processor=context.state.get("processor"),
        config=config,
        device=str(device),
        seed=context.seed,
        output_dir=artifacts.step_dir,
    )
    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "diagnose",
            "method": method,
            "results": results,
        },
    )
    artifacts.metrics.update(results["metrics"])

