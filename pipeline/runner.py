from __future__ import annotations

from pathlib import Path

from pipeline.config import build_resolved_config_payload, dump_yaml, load_config
from pipeline.context import RunContext, collect_manifest
import pipeline.logging as log
from pipeline.steps import STEP_REGISTRY, set_global_seed
from pipeline.tensorboard import create_summary_writer, log_step_metrics


def run_pipeline(
    config_path: Path,
    runs_root: Path,
    run_name_override: str | None = None,
    force: bool = False,
) -> RunContext:
    resolved = load_config(config_path)
    run_name = run_name_override or resolved.run["name"]
    seed = int(resolved.run.get("seed", 0))

    context = RunContext(
        run_name=run_name,
        seed=seed,
        root_dir=runs_root / run_name,
    )
    context.ensure(force=force)
    tb_writer = create_summary_writer(context.root_dir)

    set_global_seed(seed)
    dump_yaml(resolved.raw, context.root_dir / "config.yaml")
    dump_yaml(resolved.raw, context.root_dir / "config.authored.yaml")
    dump_yaml(build_resolved_config_payload(resolved), context.root_dir / "config.resolved.yaml")
    context.write_json(context.root_dir / "manifest.json", collect_manifest(seed))

    log.header(run_name, seed, len(resolved.steps))
    log.config_summary(resolved.steps)

    try:
        for i, step in enumerate(resolved.steps, 1):
            log.step_start(i, len(resolved.steps), step.step, step.name)
            artifacts = context.step_artifacts(step.name)
            context.write_json(
                artifacts.step_dir / "config.json",
                {
                    "step": step.step,
                    "name": step.name,
                    "use": step.use,
                    "config": step.config,
                },
            )
            step_runner = STEP_REGISTRY.get(step.step)
            if step_runner is None:
                raise ValueError(f"Unsupported step type: {step.step}")
            step_runner(context, step.config, artifacts)
            context.metrics[step.name] = artifacts.metrics
            context.write_json(artifacts.step_dir / "metrics.json", artifacts.metrics)
            log_step_metrics(tb_writer, step.step, step.name, i, artifacts.metrics)
            log.step_done(artifacts.metrics)

        context.write_json(context.root_dir / "metrics.json", context.metrics)
        log.run_done(run_name, str(runs_root))
        return context
    finally:
        if tb_writer is not None:
            tb_writer.close()
