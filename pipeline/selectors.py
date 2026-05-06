from __future__ import annotations

import fnmatch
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
    exclude.update(str(name) for name in (config.get("exclude_module_patterns") or []))
    if bool(config.get("exclude_lm_head", exclude_lm_head_default)):
        exclude.add("lm_head")
    return exclude


def resolve_included_module_names(config: dict[str, Any]) -> set[str]:
    include = {str(name) for name in (config.get("include_modules") or [])}
    include.update(str(name) for name in (config.get("include_module_patterns") or []))
    return include


def is_included_module_name(name: str, include: set[str]) -> bool:
    if not include:
        return True
    return _module_name_matches(name, include)


def is_excluded_module_name(name: str, exclude: set[str]) -> bool:
    return _module_name_matches(name, exclude)


def _module_name_matches(name: str, candidates: set[str]) -> bool:
    if _matches_any_pattern(name, candidates):
        return True

    name_parts = name.split(".")
    for candidate in candidates:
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
    include: set[str] | None = None,
) -> list[tuple[str, Any]]:
    include = include or set()
    return [
        (name, module)
        for name, module in named_modules
        if is_included_module_name(name, include)
        and not is_excluded_module_name(name, exclude)
    ]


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


def resolve_protected_module_patterns(config: dict[str, Any]) -> list[str]:
    return [str(pattern) for pattern in (config.get("protected_module_patterns") or [])]


def validate_protected_module_selection(
    model: Any,
    selected_modules: Iterable[tuple[str, Any]],
    config: dict[str, Any],
    *,
    action: str,
) -> dict[str, Any]:
    patterns = resolve_protected_module_patterns(config)
    if not patterns:
        return {
            "protected_module_patterns": [],
            "protected_module_matches": [],
            "selected_protected_modules": [],
        }

    protected_matches = collect_matching_module_names(model, patterns)
    if bool(config.get("require_protected_module_match", False)) and not protected_matches:
        raise ValueError(
            f"{action} requires at least one protected module match, but none were found "
            f"for patterns: {patterns}"
        )

    selected_matches = [
        _module_match_payload(name, module)
        for name, module in selected_modules
        if module_matches_any_pattern(name, module, patterns)
    ]
    if selected_matches:
        names = ", ".join(match["name"] for match in selected_matches[:20])
        raise ValueError(
            f"{action} selected protected modules that must be excluded first: {names}"
        )

    return {
        "protected_module_patterns": patterns,
        "protected_module_matches": protected_matches,
        "selected_protected_modules": [],
    }


def collect_matching_module_names(model: Any, patterns: Iterable[str]) -> list[dict[str, str]]:
    return [
        _module_match_payload(name, module)
        for name, module in model.named_modules()
        if name and module_matches_any_pattern(name, module, patterns)
    ]


def module_matches_any_pattern(name: str, module: Any, patterns: Iterable[str]) -> bool:
    values = {
        name,
        name.lower(),
        module.__class__.__name__,
        module.__class__.__name__.lower(),
        f"{module.__class__.__module__}.{module.__class__.__name__}",
        f"{module.__class__.__module__}.{module.__class__.__name__}".lower(),
    }
    return any(_matches_any_pattern(value, patterns) for value in values)


def _module_match_payload(name: str, module: Any) -> dict[str, str]:
    return {
        "name": name,
        "class": module.__class__.__name__,
        "module": module.__class__.__module__,
    }


def _matches_any_pattern(value: str, patterns: Iterable[str]) -> bool:
    value_lower = value.lower()
    for pattern in patterns:
        pattern_text = str(pattern)
        pattern_lower = pattern_text.lower()
        if _has_wildcards(pattern_text):
            if fnmatch.fnmatchcase(value_lower, pattern_lower):
                return True
        elif value_lower == pattern_lower:
            return True
    return False


def _has_wildcards(value: str) -> bool:
    return any(char in value for char in "*?[")
