#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect static compression assignments in pipeline YAML configs."
    )
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    reports = [_inspect_config(path) for path in args.configs]
    if args.output_json:
        args.output_json.write_text(
            json.dumps(reports, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(reports, indent=2, ensure_ascii=False))
    else:
        for report in reports:
            _print_report(report)


def _inspect_config(path: Path) -> dict[str, Any]:
    cfg = _load_yaml(path)
    steps = _pipeline_steps(cfg)
    step_reports: list[dict[str, Any]] = []
    warnings: list[str] = []

    for step in steps:
        kind = str(step.get("step") or "")
        use = str(step.get("use") or step.get("name") or "")
        block = _step_block(cfg, kind, use)
        if block is None:
            step_reports.append({"step": kind, "use": use, "missing": True})
            warnings.append(f"{kind}:{use} is referenced by pipeline but missing in config.")
            continue
        if kind == "obr":
            step_reports.append(_obr_step_report(use, block))
        elif kind == "quantize":
            step_reports.append(_quantize_step_report(use, block))
        elif kind == "sparsify":
            step_reports.append(_sparsify_step_report(use, block))
        else:
            step_reports.append({"step": kind, "use": use})

    warnings.extend(_cross_step_warnings(step_reports, cfg.get("metadata") or {}))
    return {
        "path": str(path),
        "run": (cfg.get("run") or {}).get("name"),
        "metadata": cfg.get("metadata") or {},
        "steps": step_reports,
        "warnings": warnings,
    }


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in {path}")
    return loaded


def _pipeline_steps(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    steps = cfg.get("pipeline") or []
    if not isinstance(steps, list):
        raise ValueError("pipeline must be a list")
    return [dict(step) for step in steps if isinstance(step, dict)]


def _step_block(cfg: dict[str, Any], kind: str, use: str) -> dict[str, Any] | None:
    section = cfg.get(kind)
    if not isinstance(section, dict):
        return None
    block = section.get(use)
    return dict(block) if isinstance(block, dict) else None


def _obr_step_report(use: str, block: dict[str, Any]) -> dict[str, Any]:
    compression = block.get("compression") or {}
    if not isinstance(compression, dict):
        compression = {}
    return {
        "step": "obr",
        "use": use,
        "backend": (
            (block.get("backend") or {}).get("name")
            if isinstance(block.get("backend"), dict)
            else None
        ),
        "include_module_patterns": _strings(block.get("include_module_patterns")),
        "exclude_module_patterns": _strings(block.get("exclude_module_patterns")),
        "protected_module_patterns": _strings(block.get("protected_module_patterns")),
        "require_protected_module_match": bool(block.get("require_protected_module_match", False)),
        "weights": {
            "n_bit": _maybe_int(compression.get("w_bits")),
            "symmetric": _maybe_bool(compression.get("w_symmetric")),
            "group_size": _maybe_int(compression.get("w_groupsize")),
            "module_weight_specs": len(compression.get("module_weight_specs") or {}),
        },
        "sparsity": {
            "ratio": _maybe_float(compression.get("sparsity_ratio")),
            "prune_n": _maybe_int(compression.get("prune_n")),
            "prune_m": _maybe_int(compression.get("prune_m")),
            "score": compression.get("prune_score"),
        },
        "weight_schedule": _weight_schedule_report(block.get("weight_schedule")),
        "execution_groups": _strings(
            (block.get("execution") or {}).get("groups")
            if isinstance(block.get("execution"), dict)
            else []
        ),
    }


def _quantize_step_report(use: str, block: dict[str, Any]) -> dict[str, Any]:
    weights = block.get("weights") or {}
    if not isinstance(weights, dict):
        weights = {}
    gptq = block.get("gptq") or {}
    if not isinstance(gptq, dict):
        gptq = {}
    return {
        "step": "quantize",
        "use": use,
        "backend": block.get("backend"),
        "method": block.get("method"),
        "include_module_patterns": _strings(block.get("include_module_patterns")),
        "extra_weight_module_patterns": _strings(block.get("extra_weight_module_patterns")),
        "exclude_module_patterns": _strings(block.get("exclude_module_patterns")),
        "protected_module_patterns": _strings(block.get("protected_module_patterns")),
        "require_protected_module_match": bool(block.get("require_protected_module_match", False)),
        "weights": {
            "n_bit": _maybe_int(weights.get("n_bit")),
            "symmetric": _maybe_bool(weights.get("symmetric")),
            "group_size": _group_size(weights.get("granularity")),
        },
        "gptq": {
            "sequential_groups": gptq.get("sequential_groups"),
            "hessian_aggregation": gptq.get("hessian_aggregation"),
            "qep_alpha": (
                (gptq.get("qep") or {}).get("alpha")
                if isinstance(gptq.get("qep"), dict)
                else None
            ),
        },
        "weight_schedule": _weight_schedule_report(block.get("weight_schedule")),
    }


def _sparsify_step_report(use: str, block: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": "sparsify",
        "use": use,
        "method": block.get("method"),
        "include_module_patterns": _strings(block.get("include_module_patterns")),
        "exclude_module_patterns": _strings(block.get("exclude_module_patterns")),
        "protected_module_patterns": _strings(block.get("protected_module_patterns")),
        "require_protected_module_match": bool(block.get("require_protected_module_match", False)),
        "sparsity": {
            "type": block.get("pruning_type"),
            "n": _maybe_int(block.get("n")),
            "m": _maybe_int(block.get("m")),
        },
    }


def _weight_schedule_report(schedule: Any) -> dict[str, Any] | None:
    if not isinstance(schedule, dict):
        return None
    default_weights = ((schedule.get("default") or {}).get("weights") or {})
    groups = []
    for group in schedule.get("groups") or []:
        if not isinstance(group, dict):
            continue
        weights = group.get("weights") or {}
        match = group.get("match") or {}
        groups.append(
            {
                "name": group.get("name"),
                "weights": _weights_report(weights if isinstance(weights, dict) else {}),
                "match_keys": sorted(match) if isinstance(match, dict) else [],
                "pattern_count": len(match.get("patterns") or []) if isinstance(match, dict) else 0,
                "suffix_count": len(match.get("suffixes") or []) if isinstance(match, dict) else 0,
                "allow_empty": bool(match.get("allow_empty", False)) if isinstance(match, dict) else False,
                "allow_missing": bool(match.get("allow_missing", False)) if isinstance(match, dict) else False,
            }
        )
    return {
        "variant": schedule.get("variant"),
        "source": schedule.get("source"),
        "default": _weights_report(default_weights if isinstance(default_weights, dict) else {}),
        "group_count": len(groups),
        "groups": groups,
    }


def _weights_report(weights: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_bit": _maybe_int(weights.get("n_bit")),
        "symmetric": _maybe_bool(weights.get("symmetric")),
        "group_size": _group_size(weights.get("granularity")) or _maybe_int(weights.get("group_size")),
    }


def _cross_step_warnings(steps: list[dict[str, Any]], metadata: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    compression_steps = [
        step
        for step in steps
        if step.get("step") in {"obr", "quantize", "sparsify"}
    ]
    for step in compression_steps:
        protected = set(_strings(step.get("protected_module_patterns")))
        excluded = set(_strings(step.get("exclude_module_patterns")))
        if protected and not protected.issubset(excluded):
            missing = sorted(protected - excluded)
            warnings.append(
                f"{step['step']}:{step.get('use')} protects patterns that are not excluded: {missing}"
            )
        if bool(step.get("require_protected_module_match", False)) and not protected:
            warnings.append(
                f"{step['step']}:{step.get('use')} requires protected matches "
                "but defines no protected patterns."
            )

    obr_steps = [step for step in steps if step.get("step") == "obr"]
    quant_steps = [step for step in steps if step.get("step") == "quantize"]
    for obr in obr_steps:
        obr_includes = set(_strings(obr.get("include_module_patterns")))
        for quant in quant_steps:
            quant_excludes = set(_strings(quant.get("exclude_module_patterns")))
            quant_includes = set(_strings(quant.get("include_module_patterns")))
            broad_quant = not quant_includes or any(
                pattern.endswith(".*") for pattern in quant_includes
            )
            if broad_quant and not obr_includes.issubset(quant_excludes):
                missing = sorted(obr_includes - quant_excludes)
                warnings.append(
                    f"obr:{obr.get('use')} and quantize:{quant.get('use')} may overlap; "
                    f"quantize does not exclude OBR patterns: {missing}"
                )
            schedule = quant.get("weight_schedule")
            if (
                schedule
                and not bool(metadata.get("obr_applies_weight_schedule", False))
                and not obr.get("weight_schedule")
                and int((obr.get("weights") or {}).get("module_weight_specs") or 0) == 0
            ):
                warnings.append(
                    f"quantize:{quant.get('use')} has weight_schedule, but obr:{obr.get('use')} "
                    "does not appear schedule-aware."
                )
    return warnings


def _print_report(report: dict[str, Any]) -> None:
    print(f"config: {report['path']}")
    print(f"run: {report.get('run')}")
    for step in report["steps"]:
        kind = step.get("step")
        use = step.get("use")
        if step.get("missing"):
            print(f"  - {kind}:{use} MISSING")
            continue
        if kind == "obr":
            weights = step["weights"]
            sparsity = step["sparsity"]
            schedule = step.get("weight_schedule")
            schedule_text = (
                f" schedule_groups={schedule['group_count']}"
                if schedule
                else " schedule_groups=0"
            )
            print(
                f"  - obr:{use} backend={step.get('backend')} "
                f"W{weights.get('n_bit')} sym={weights.get('symmetric')} "
                f"g{weights.get('group_size')} specs={weights.get('module_weight_specs')} "
                f"prune={sparsity.get('prune_n')}:{sparsity.get('prune_m')} "
                f"score={sparsity.get('score')}{schedule_text}"
            )
            print(
                f"    include={len(step['include_module_patterns'])} "
                f"exclude={len(step['exclude_module_patterns'])} protected={len(step['protected_module_patterns'])}"
            )
        elif kind == "quantize":
            weights = step["weights"]
            schedule = step.get("weight_schedule")
            schedule_text = (
                f" schedule_groups={schedule['group_count']}"
                if schedule
                else " schedule_groups=0"
            )
            print(
                f"  - quantize:{use} {step.get('backend')}/{step.get('method')} "
                f"W{weights.get('n_bit')} sym={weights.get('symmetric')} "
                f"g{weights.get('group_size')}{schedule_text}"
            )
            print(
                f"    include={len(step['include_module_patterns'])} "
                f"extra={len(step['extra_weight_module_patterns'])} "
                f"exclude={len(step['exclude_module_patterns'])} protected={len(step['protected_module_patterns'])}"
            )
        elif kind == "sparsify":
            sparsity = step["sparsity"]
            print(
                f"  - sparsify:{use} {step.get('method')} "
                f"{sparsity.get('n')}:{sparsity.get('m')}"
            )
        else:
            print(f"  - {kind}:{use}")
    if report["warnings"]:
        print("warnings:")
        for warning in report["warnings"]:
            print(f"  - {warning}")
    else:
        print("warnings: none")
    print()


def _strings(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, int, float, bool)):
        return [str(values)]
    if isinstance(values, (list, tuple, set)):
        return [str(value) for value in values]
    return []


def _group_size(granularity: Any) -> int | None:
    if isinstance(granularity, dict) and granularity.get("block_size") is not None:
        return _maybe_int(granularity.get("block_size"))
    return None


def _maybe_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _maybe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


if __name__ == "__main__":
    main()
