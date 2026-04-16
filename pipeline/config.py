from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StepConfig:
    step: str
    name: str
    use: str | None  # None when config is defined inline
    config: dict[str, Any]


@dataclass(frozen=True)
class ResolvedConfig:
    raw: dict[str, Any]
    run: dict[str, Any]
    steps: list[StepConfig]


def _require_yaml():
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load pipeline configs. Install project dependencies first."
        ) from exc
    return yaml


def load_config(path: Path) -> ResolvedConfig:
    yaml = _require_yaml()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")
    if "prepare" in raw:
        raise ValueError("Top-level legacy namespace 'prepare' is unsupported. Use 'transform' instead.")
    if "train" in raw:
        raise ValueError("Top-level legacy namespace 'train' is unsupported. Use 'optimize' instead.")

    run_cfg = dict(raw.get("run") or {})
    if "name" not in run_cfg:
        raise ValueError("Config must define run.name.")

    pipeline_cfg = raw.get("pipeline")
    if not isinstance(pipeline_cfg, list) or not pipeline_cfg:
        raise ValueError("Config must define a non-empty pipeline list.")

    steps: list[StepConfig] = []
    names: set[str] = set()
    for item in pipeline_cfg:
        if not isinstance(item, dict):
            raise ValueError("Each pipeline item must be a mapping.")
        step_kind = item.get("step")
        name = item.get("name")
        use = item.get("use")
        has_inline_cfg = "config" in item
        inline_cfg = item.get("config")
        if not step_kind or not name:
            raise ValueError("Each pipeline item must include step and name.")
        if use and has_inline_cfg:
            raise ValueError(f"Step '{name}' specifies both 'use' and 'config'. Use one.")
        if not use and not has_inline_cfg:
            raise ValueError(f"Step '{name}' must specify either 'use' (named preset) or 'config' (inline).")
        if name in names:
            raise ValueError(f"Duplicate step name: {name}")
        names.add(name)
        if step_kind == "prepare":
            raise ValueError(
                f"Step '{name}' uses legacy step type 'prepare'. "
                "Use 'transform' instead."
            )
        if step_kind == "train":
            raise ValueError(
                f"Step '{name}' uses legacy step type 'train'. "
                "Use 'optimize' instead."
            )

        if use:
            namespace = raw.get(step_kind)
            if namespace is None:
                raise ValueError(f"Missing config for {step_kind}.{use}")
            if not isinstance(namespace, dict):
                raise ValueError(f"Config namespace '{step_kind}' must be a mapping.")
            if use not in namespace:
                raise ValueError(f"Missing config for {step_kind}.{use}")
            config = namespace[use]
        else:
            config = inline_cfg

        if not isinstance(config, dict):
            raise ValueError(f"Config for step '{name}' must be a mapping.")
        if step_kind == "transform":
            transform_method = config.get("method")
            if transform_method == "spinquant":
                raise ValueError(
                    f"Step '{name}' uses legacy transform.method 'spinquant'. "
                    "Use 'rotate' instead."
                )
            if transform_method == "obr":
                raise ValueError(
                    f"Step '{name}' uses legacy transform.method 'obr'. "
                    "Use step: obr instead."
                )

        steps.append(
            StepConfig(
                step=step_kind,
                name=name,
                use=use,
                config=config,
            )
        )

    return ResolvedConfig(raw=raw, run=run_cfg, steps=steps)


def dump_yaml(data: dict[str, Any], path: Path) -> None:
    yaml = _require_yaml()
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def build_resolved_config_payload(resolved: ResolvedConfig) -> dict[str, Any]:
    return {
        "run": dict(resolved.run),
        "pipeline": [
            {
                "step": step.step,
                "name": step.name,
                "use": step.use,
                "config": step.config,
            }
            for step in resolved.steps
        ],
    }
