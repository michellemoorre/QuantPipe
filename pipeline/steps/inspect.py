from __future__ import annotations

from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.selectors import (
    collect_matching_module_names,
    iter_named_linear_modules,
    resolve_protected_module_patterns,
)


def inspect_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    model = context.state.get("model")
    if model is None:
        raise RuntimeError("inspect step requires model in runtime state.")

    method = str(config.get("method", "modules"))
    if method != "modules":
        raise ValueError(f"Unsupported inspect.method: {method!r}")

    modules = [
        {
            "name": name,
            "class": module.__class__.__name__,
            "module": module.__class__.__module__,
            "parameter_count": int(sum(param.numel() for param in module.parameters(recurse=False))),
        }
        for name, module in model.named_modules()
        if name
    ]
    linear_names = [name for name, _module in iter_named_linear_modules(model)]
    protected_patterns = resolve_protected_module_patterns(config)
    protected_matches = (
        collect_matching_module_names(model, protected_patterns)
        if protected_patterns
        else []
    )

    payload = {
        "step_kind": "inspect",
        "method": method,
        "module_count": len(modules),
        "linear_count": len(linear_names),
        "linear_modules": linear_names,
        "protected_module_patterns": protected_patterns,
        "protected_module_matches": protected_matches,
    }
    context.write_json(artifacts.step_dir / "meta.json", payload)
    context.write_json(artifacts.step_dir / "modules.json", modules)
    artifacts.metrics["modules"] = float(len(modules))
    artifacts.metrics["linear_modules"] = float(len(linear_names))
    artifacts.metrics["protected_module_matches"] = float(len(protected_matches))
