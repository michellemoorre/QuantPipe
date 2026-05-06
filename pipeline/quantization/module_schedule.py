from __future__ import annotations

import fnmatch
from typing import Any

from pipeline.selectors import (
    filter_named_modules,
    iter_named_linear_modules,
)


def build_weight_scheduled_module_groups(
    *,
    model: Any,
    config: dict[str, Any],
    except_layers: list[str],
    base_config: dict[str, Any],
    named_modules: list[tuple[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    schedule_cfg = config.get("weight_schedule")
    if not schedule_cfg:
        return [], None
    if not isinstance(schedule_cfg, dict):
        raise ValueError("weight_schedule must be a mapping.")

    named_linears = (
        list(named_modules)
        if named_modules is not None
        else filter_named_modules(
            iter_named_linear_modules(model),
            exclude=set(except_layers),
        )
    )
    modules_by_name = {name: module for name, module in named_linears}
    if not modules_by_name:
        return [], None

    default_weights = _resolve_default_weights(schedule_cfg=schedule_cfg, config=config)
    default_group_config = _apply_weight_overrides(base_config, default_weights)
    default_n_bit = int(default_group_config["weights_scheme"]["n_bit"])

    config_by_name = {name: dict(default_group_config) for name in modules_by_name}
    assigned_by_name: dict[str, str] = {}
    groups_meta: list[dict[str, Any]] = []
    for index, raw_group in enumerate(schedule_cfg.get("groups") or []):
        if not isinstance(raw_group, dict):
            raise ValueError("weight_schedule.groups entries must be mappings.")
        group_name = str(raw_group.get("name") or f"group_{index}")
        group_weights = raw_group.get("weights")
        if not isinstance(group_weights, dict):
            raise ValueError(f"weight_schedule group {group_name!r} must define weights.")
        group_config = _apply_weight_overrides(default_group_config, group_weights)
        group_n_bit = int(group_config["weights_scheme"]["n_bit"])
        match_cfg = _resolve_match_config(raw_group, group_name=group_name)
        matched_names = _resolve_schedule_group_names(
            match_cfg,
            modules_by_name,
            group_name=group_name,
        )
        if not matched_names and not bool(match_cfg.get("allow_empty", False)):
            raise ValueError(f"weight_schedule group {group_name!r} matched no modules.")
        for module_name in matched_names:
            previous_group = assigned_by_name.get(module_name)
            if previous_group is not None and config_by_name[module_name] != group_config:
                previous_n_bit = int(config_by_name[module_name]["weights_scheme"]["n_bit"])
                raise ValueError(
                    "weight_schedule assigns conflicting weights to "
                    f"{module_name}: W{previous_n_bit} via {previous_group}, "
                    f"W{group_n_bit} via {group_name}"
                )
            config_by_name[module_name] = dict(group_config)
            assigned_by_name[module_name] = group_name
        groups_meta.append(
            {
                "name": group_name,
                "weights": _weights_meta(group_config),
                "matched_count": len(matched_names),
            }
        )

    names_by_signature: dict[tuple[Any, ...], list[str]] = {}
    config_by_signature: dict[tuple[Any, ...], dict[str, Any]] = {}
    for module_name, group_config in config_by_name.items():
        signature = _weight_config_signature(group_config)
        names_by_signature.setdefault(signature, []).append(module_name)
        config_by_signature[signature] = group_config

    module_groups: list[dict[str, Any]] = []
    for signature in sorted(names_by_signature, key=_signature_sort_key):
        module_names = sorted(names_by_signature[signature])
        group_config = dict(config_by_signature[signature])
        n_bit = int(group_config["weights_scheme"]["n_bit"])
        module_groups.append(
            {
                "name": f"w{n_bit}",
                "modules": [modules_by_name[name] for name in module_names],
                "config": group_config,
                "schedule": {
                    "weights": _weights_meta(group_config),
                    "module_names": module_names,
                },
            }
        )

    schedule_meta = {
        "default": {"weights": {"n_bit": default_n_bit}},
        "groups": groups_meta,
        "counts": {
            group["name"]: len(group["modules"])
            for group in module_groups
        },
    }
    return module_groups, schedule_meta


def _resolve_default_weights(*, schedule_cfg: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    default_cfg = schedule_cfg.get("default") or {}
    if not isinstance(default_cfg, dict):
        raise ValueError("weight_schedule.default must be a mapping.")
    weights_cfg = default_cfg.get("weights") or {"n_bit": config["weights"]["n_bit"]}
    if not isinstance(weights_cfg, dict):
        raise ValueError("weight_schedule.default.weights must be a mapping.")
    return dict(weights_cfg)


def _apply_weight_overrides(base_config: dict[str, Any], weights_cfg: dict[str, Any]) -> dict[str, Any]:
    group_config = dict(base_config)
    weights_scheme = dict(group_config["weights_scheme"])
    for key in ("type", "n_bit", "symmetric"):
        if key in weights_cfg:
            weights_scheme[key] = weights_cfg[key]
    if "n_bit" in weights_scheme:
        weights_scheme["n_bit"] = int(weights_scheme["n_bit"])
    if "symmetric" in weights_scheme:
        weights_scheme["symmetric"] = bool(weights_scheme["symmetric"])
    group_config["weights_scheme"] = weights_scheme
    if "granularity" in weights_cfg:
        group_config["weights_granularity"] = weights_cfg["granularity"]
    return group_config


def _resolve_match_config(group: dict[str, Any], *, group_name: str) -> dict[str, Any]:
    match_cfg = group.get("match")
    if not isinstance(match_cfg, dict):
        raise ValueError(f"weight_schedule group {group_name!r} must define match.")
    return dict(match_cfg)


def _resolve_schedule_group_names(
    match_cfg: dict[str, Any],
    modules_by_name: dict[str, Any],
    *,
    group_name: str,
) -> list[str]:
    names: set[str] = set()
    for module_name in match_cfg.get("modules") or []:
        module_name = str(module_name)
        if module_name not in modules_by_name:
            raise ValueError(
                f"weight_schedule group {group_name!r} references missing module: {module_name}"
            )
        names.add(module_name)

    for pattern in match_cfg.get("patterns") or []:
        pattern = str(pattern)
        names.update(
            name
            for name in modules_by_name
            if fnmatch.fnmatchcase(name.lower(), pattern.lower())
        )

    suffixes = [str(suffix) for suffix in match_cfg.get("suffixes") or []]
    if suffixes:
        for layer_index in _resolve_schedule_layers(match_cfg):
            for suffix in suffixes:
                module_name = f"{_schedule_layer_prefix(match_cfg)}.{layer_index}.{suffix}"
                if module_name not in modules_by_name:
                    if bool(match_cfg.get("allow_missing", False)):
                        continue
                    raise ValueError(
                        f"weight_schedule group {group_name!r} references "
                        f"missing module: {module_name}"
                    )
                names.add(module_name)

    return sorted(names)


def _resolve_schedule_layers(match_cfg: dict[str, Any]) -> list[int]:
    layers = [int(layer) for layer in match_cfg.get("layers") or []]
    if "layer_range" in match_cfg:
        raw_range = list(match_cfg["layer_range"])
        if len(raw_range) != 2:
            raise ValueError("weight_schedule match.layer_range must have [start, end].")
        start, end = int(raw_range[0]), int(raw_range[1])
        layers.extend(range(start, end + 1))
    return sorted(set(layers))


def _schedule_layer_prefix(match_cfg: dict[str, Any]) -> str:
    return str(match_cfg.get("layer_prefix") or "model.language_model.layers")


def _weight_config_signature(group_config: dict[str, Any]) -> tuple[Any, ...]:
    weights_scheme = group_config["weights_scheme"]
    return (
        weights_scheme.get("type"),
        int(weights_scheme["n_bit"]),
        bool(weights_scheme.get("symmetric", True)),
        repr(group_config.get("weights_granularity")),
    )


def _signature_sort_key(signature: tuple[Any, ...]) -> tuple[int, str]:
    return int(signature[1]), repr(signature)


def _weights_meta(group_config: dict[str, Any]) -> dict[str, Any]:
    weights_scheme = group_config["weights_scheme"]
    return {
        "type": weights_scheme.get("type"),
        "n_bit": int(weights_scheme["n_bit"]),
        "symmetric": bool(weights_scheme.get("symmetric", True)),
        "granularity": group_config.get("weights_granularity"),
    }
