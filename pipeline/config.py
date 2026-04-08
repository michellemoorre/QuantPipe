from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


STEP_NAMESPACE_ALIASES: dict[str, tuple[str, ...]] = {
    "prepare": ("prepare", "transform"),
    "transform": ("transform", "prepare"),
}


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
            "PyYAML is required to load pipeline configs. Install dependencies from requirements.txt."
        ) from exc
    return yaml


def load_config(path: Path) -> ResolvedConfig:
    yaml = _require_yaml()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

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
        inline_cfg = item.get("config")
        if not step_kind or not name:
            raise ValueError("Each pipeline item must include step and name.")
        if use and inline_cfg:
            raise ValueError(f"Step '{name}' specifies both 'use' and 'config'. Use one.")
        if not use and not inline_cfg:
            raise ValueError(f"Step '{name}' must specify either 'use' (named preset) or 'config' (inline).")
        if name in names:
            raise ValueError(f"Duplicate step name: {name}")
        names.add(name)

        if use:
            namespace = _resolve_step_namespace(raw, str(step_kind), use)
            if namespace is None:
                raise ValueError(f"Missing config for {step_kind}.{use}")
            config = namespace[use]
        else:
            config = inline_cfg

        if not isinstance(config, dict):
            raise ValueError(f"Config for step '{name}' must be a mapping.")

        steps.append(
            StepConfig(
                step=step_kind,
                name=name,
                use=use,
                config=config,
            )
        )

    return ResolvedConfig(raw=raw, run=run_cfg, steps=steps)


def _resolve_step_namespace(
    raw: dict[str, Any],
    step_kind: str,
    preset_name: str,
) -> dict[str, Any] | None:
    candidate_names = STEP_NAMESPACE_ALIASES.get(step_kind, (step_kind,))
    for namespace_name in candidate_names:
        namespace = raw.get(namespace_name)
        if isinstance(namespace, dict) and preset_name in namespace:
            return namespace
    return None


def dump_yaml(data: dict[str, Any], path: Path) -> None:
    yaml = _require_yaml()
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
