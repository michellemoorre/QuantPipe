from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any


def iter_named_linear_modules(module: Any) -> Iterator[tuple[str, Any]]:
    import torch

    for name, child in module.named_modules():
        if isinstance(child, torch.nn.Linear):
            yield name, child


def resolve_excluded_module_names(
    config: dict[str, Any],
    *,
    exclude_lm_head_default: bool = True,
) -> set[str]:
    exclude = {str(name) for name in (config.get("exclude_modules") or [])}
    if bool(config.get("exclude_lm_head", exclude_lm_head_default)):
        exclude.add("lm_head")
    return exclude


def is_excluded_module_name(name: str, exclude: set[str]) -> bool:
    name_parts = name.split(".")
    for candidate in exclude:
        if name == candidate:
            return True
        candidate_parts = candidate.split(".")
        if len(candidate_parts) > len(name_parts):
            continue
        for start in range(len(name_parts) - len(candidate_parts) + 1):
            if name_parts[start : start + len(candidate_parts)] == candidate_parts:
                return True
    return False


def filter_named_modules(
    named_modules: Iterable[tuple[str, Any]],
    *,
    exclude: set[str],
) -> list[tuple[str, Any]]:
    return [(name, module) for name, module in named_modules if not is_excluded_module_name(name, exclude)]


def get_named_module(module: Any, name: str) -> Any:
    if not name:
        return module
    get_submodule = getattr(module, "get_submodule", None)
    if callable(get_submodule):
        return get_submodule(name)

    current = module
    for part in name.split("."):
        current = getattr(current, part)
    return current
