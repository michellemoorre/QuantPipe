from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from pipeline.quantization.packed_checkpoint import (
    HYBRID_CHECKPOINT_FORMAT,
    compact_packed_quant_checkpoint_payload,
    load_hybrid_checkpoint,
    save_hybrid_checkpoint,
)
from pipeline.rco.common import (
    checkpoint_breakdown,
    clone_payload,
    module_numel,
    payload_tensor_bytes,
    quantized_module_costs,
    quantized_module_shape,
)


RCO_OPTION_DB_FORMAT = "torsionquant_rco_option_db_v1"
RCO_ASSIGNMENT_FORMAT = "torsionquant_rco_assignment_v1"


def load_option_db_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != RCO_OPTION_DB_FORMAT:
        raise ValueError(f"Not a {RCO_OPTION_DB_FORMAT}: {path}")
    return payload


def build_option_db_manifest(
    *,
    options: dict[str, Path],
    template_option: str,
    template_checkpoint: Path | None,
    target_total_bytes: int | None = None,
    exclude_module_names: set[str] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    if template_option not in options:
        raise ValueError(f"template_option={template_option!r} is not in options.")
    if len(options) < 2:
        raise ValueError("RCO option DB needs at least two options.")

    option_payloads: dict[str, dict[str, Any]] = {}
    for option_name, path in options.items():
        payload = _load_compact_hybrid(path)
        option_payloads[str(option_name)] = payload

    template_path = Path(template_checkpoint) if template_checkpoint is not None else Path(options[template_option])
    template_payload = _load_compact_hybrid(template_path)
    template_modules = _quantized_modules(option_payloads[template_option])
    excluded_modules = set(str(name) for name in (exclude_module_names or set()))
    template_module_names = sorted(
        module_name
        for module_name in template_modules
        if module_name not in excluded_modules
    )

    for option_name, payload in option_payloads.items():
        all_module_names = set(_quantized_modules(payload))
        module_names = sorted(
            module_name
            for module_name in all_module_names
            if module_name not in excluded_modules
        )
        if module_names != template_module_names:
            missing = sorted(set(template_module_names) - set(module_names))[:20]
            extra = sorted(set(module_names) - set(template_module_names))[:20]
            raise ValueError(
                f"Option {option_name!r} module set does not match template option {template_option!r}; "
                f"missing={missing}, extra={extra}"
            )

    modules: list[dict[str, Any]] = []
    for module_name in template_module_names:
        shape = quantized_module_shape(option_payloads[template_option], module_name)
        costs = {
            option_name: quantized_module_costs(payload)[module_name]
            for option_name, payload in option_payloads.items()
        }
        option_meta = {
            option_name: _module_payload_meta(payload, module_name)
            for option_name, payload in option_payloads.items()
        }
        for option_name, payload in option_payloads.items():
            candidate_shape = quantized_module_shape(payload, module_name)
            if candidate_shape != shape:
                raise ValueError(
                    f"Shape mismatch for {module_name}: template={shape}, "
                    f"{option_name}={candidate_shape}"
                )
        modules.append(
            {
                "name": module_name,
                "shape": shape,
                "numel": module_numel(shape),
                "costs": costs,
                "options": option_meta,
            }
        )

    template_breakdown = checkpoint_breakdown(template_payload)
    template_total = payload_tensor_bytes(template_payload)
    template_quantized = sum(
        quantized_module_costs(template_payload)[module_name]
        for module_name in template_module_names
    )
    fixed_bytes = template_total - template_quantized
    if target_total_bytes is None:
        target_total_bytes = template_total

    manifest = {
        "format": RCO_OPTION_DB_FORMAT,
        "template_option": template_option,
        "template_checkpoint": str(template_path),
        "target_total_bytes": int(target_total_bytes),
        "target_variable_bytes": int(target_total_bytes - fixed_bytes),
        "fixed_payload_bytes": int(fixed_bytes),
        "template_payload_tensor_bytes": int(template_total),
        "template_breakdown": template_breakdown,
        "excluded_quantized_modules": sorted(excluded_modules),
        "options": [
            {
                "name": option_name,
                "path": str(path),
                "payload_tensor_bytes": payload_tensor_bytes(option_payloads[option_name]),
                "breakdown": checkpoint_breakdown(option_payloads[option_name]),
            }
            for option_name, path in options.items()
        ],
        "modules": modules,
    }
    manifest["summary"] = _manifest_summary(manifest)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return manifest


def materialize_assignment(
    *,
    option_db: dict[str, Any],
    assignment_payload: dict[str, Any],
    output_path: Path,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    if option_db.get("format") != RCO_OPTION_DB_FORMAT:
        raise ValueError("option_db has an unsupported format.")
    assignments = _resolve_assignments(option_db=option_db, assignment_payload=assignment_payload)
    option_paths = {
        str(entry["name"]): Path(str(entry["path"]))
        for entry in option_db["options"]
    }
    template_payload = _load_compact_hybrid(Path(str(option_db["template_checkpoint"])))
    variable_module_names = {str(module["name"]) for module in option_db["modules"]}
    fixed_quantized_modules = {
        name: clone_payload(payload)
        for name, payload in _quantized_modules(template_payload).items()
        if str(name) not in variable_module_names
    }
    option_payloads: dict[str, dict[str, Any]] = {}

    selected_modules: dict[str, Any] = {}
    for module in option_db["modules"]:
        module_name = str(module["name"])
        option_name = str(assignments[module_name])
        if option_name not in option_paths:
            raise ValueError(f"Assignment for {module_name!r} uses unknown option {option_name!r}.")
        if option_name not in option_payloads:
            option_payloads[option_name] = _load_compact_hybrid(option_paths[option_name])
        selected_modules[module_name] = clone_payload(
            _quantized_modules(option_payloads[option_name])[module_name]
        )
    output_quantized_modules = {
        **fixed_quantized_modules,
        **selected_modules,
    }

    output_payload = {
        "format": HYBRID_CHECKPOINT_FORMAT,
        "model_id": template_payload.get("model_id"),
        "dense_state_dict": clone_payload(template_payload.get("dense_state_dict") or {}),
        "quantized_modules": output_quantized_modules,
        "ple_payloads": clone_payload(template_payload.get("ple_payloads") or {}),
        "metadata": clone_payload(template_payload.get("metadata") or {}),
        "excluded_dense_state_keys": list(template_payload.get("excluded_dense_state_keys") or []),
    }
    output_payload.setdefault("metadata", {})
    output_payload["metadata"]["rco_assignment"] = {
        "format": RCO_ASSIGNMENT_FORMAT,
        "template_checkpoint": str(option_db["template_checkpoint"]),
        "template_option": str(option_db["template_option"]),
        "option_counts": dict(sorted(Counter(assignments.values()).items())),
        "target_total_bytes": int(assignment_payload.get("target_total_bytes", option_db["target_total_bytes"])),
        "target_variable_bytes": int(
            assignment_payload.get("target_variable_bytes", option_db["target_variable_bytes"])
        ),
    }
    save_hybrid_checkpoint(output_path, output_payload)

    summary = {
        "format": RCO_ASSIGNMENT_FORMAT,
        "output": str(output_path),
        "output_file_bytes": int(output_path.stat().st_size),
        "payload_tensor_bytes": payload_tensor_bytes(output_payload),
        "breakdown": checkpoint_breakdown(output_payload),
        "target_total_bytes": int(assignment_payload.get("target_total_bytes", option_db["target_total_bytes"])),
        "target_variable_bytes": int(
            assignment_payload.get("target_variable_bytes", option_db["target_variable_bytes"])
        ),
        "fixed_payload_bytes": int(option_db["fixed_payload_bytes"]),
        "selected_variable_bytes": int(payload_tensor_bytes(selected_modules)),
        "fixed_quantized_module_bytes": int(payload_tensor_bytes(fixed_quantized_modules)),
        "fixed_quantized_module_count": len(fixed_quantized_modules),
        "option_counts": dict(sorted(Counter(assignments.values()).items())),
        "assignments": assignments,
    }
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _load_compact_hybrid(path: Path) -> dict[str, Any]:
    payload = load_hybrid_checkpoint(Path(path))
    if payload.get("format") != HYBRID_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint format in {path}: {payload.get('format')!r}")
    return compact_packed_quant_checkpoint_payload(payload)


def _quantized_modules(payload: dict[str, Any]) -> dict[str, Any]:
    modules = payload.get("quantized_modules") or {}
    if not isinstance(modules, dict):
        raise ValueError("Hybrid checkpoint quantized_modules must be a mapping.")
    return modules


def _module_payload_meta(payload: dict[str, Any], module_name: str) -> dict[str, Any]:
    module_payload = _quantized_modules(payload)[module_name]
    return {
        "format": str(module_payload.get("format") or ""),
        "shape": [int(value) for value in module_payload.get("shape")],
        "n_bit": int(module_payload.get("n_bit")),
        "block_size": int(module_payload.get("block_size")),
        "superblock_size": (
            int(module_payload["superblock_size"])
            if module_payload.get("superblock_size") is not None
            else None
        ),
        "scale_quantization": bool(module_payload.get("scale_quantization", False)),
        "side_q_bits": (
            int(module_payload["side_q_bits"])
            if module_payload.get("side_q_bits") is not None
            else None
        ),
        "symmetric": bool(module_payload.get("symmetric", True)),
        "bytes": payload_tensor_bytes(module_payload),
    }


def _manifest_summary(manifest: dict[str, Any]) -> dict[str, Any]:
    option_names = [str(entry["name"]) for entry in manifest["options"]]
    option_variable_bytes = {
        option: sum(int(module["costs"][option]) for module in manifest["modules"])
        for option in option_names
    }
    option_total_bytes = {
        option: int(manifest["fixed_payload_bytes"]) + int(variable_bytes)
        for option, variable_bytes in option_variable_bytes.items()
    }
    return {
        "module_count": len(manifest["modules"]),
        "option_names": option_names,
        "option_variable_bytes": option_variable_bytes,
        "option_total_bytes": option_total_bytes,
    }


def _resolve_assignments(
    *,
    option_db: dict[str, Any],
    assignment_payload: dict[str, Any],
) -> dict[str, str]:
    raw = assignment_payload.get("assignments", assignment_payload)
    if not isinstance(raw, dict):
        raise ValueError("assignment payload must be a mapping or contain assignments mapping.")
    default_option = assignment_payload.get("default_option")
    assignments: dict[str, str] = {}
    for module in option_db["modules"]:
        module_name = str(module["name"])
        selected = raw.get(module_name, default_option)
        if selected is None:
            raise ValueError(f"Missing RCO assignment for module {module_name!r}.")
        assignments[module_name] = str(selected)
    return assignments
