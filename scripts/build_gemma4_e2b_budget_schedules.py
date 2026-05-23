#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_GROUP_SIZE = 32


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gemma-4 E2B budget weight schedules.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--assignment-json",
        type=Path,
        default=Path("/workspace/misc/assignment.json"),
        help="Colleague bit-assignment JSON. Falls back to configs/generated source copy.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    b_path = args.out_dir / "gemma4_e2b_budget_b_ud_q2_k_xl_w3default_g32.schedule.json"
    c_path = args.out_dir / "gemma4_e2b_budget_c_assignment_w3default_g32.schedule.json"

    _write_json(b_path, _build_ud_q2_k_xl_inspired_schedule())
    _write_json(c_path, _build_colleague_assignment_schedule(_resolve_assignment_path(args.assignment_json)))

    print(f"B schedule: {b_path}")
    print(f"C schedule: {c_path}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _module(layer: int, suffix: str) -> str:
    return f"model.language_model.layers.{layer}.{suffix}"


def _schedule_entry(n_bit: int, *, group_size: int = DEFAULT_GROUP_SIZE) -> dict[str, Any]:
    return {
        "n_bit": int(n_bit),
        "symmetric": False,
        "group_size": int(group_size),
    }


def _build_ud_q2_k_xl_inspired_schedule() -> dict[str, Any]:
    """Approximate the useful part of Unsloth UD-Q2_K_XL as our GPTQ schedule.

    Default is W3/g32. The schedule makes q/gate/up mostly W2, keeps k/v and
    a few down-proj layers at W4, and leaves o/down otherwise at W3. PLE is not
    included here: the main config keeps PLE on robust AQLM.
    """

    modules: dict[str, dict[str, Any]] = {}
    w2_layers = sorted(set(range(35)).difference({3, 13, 14, 15, 23}))
    w4_anchor_layers = [3, 13, 14, 15, 23]

    for layer in w2_layers:
        modules[_module(layer, "self_attn.q_proj")] = _schedule_entry(2)
        modules[_module(layer, "mlp.gate_proj")] = _schedule_entry(2)
        modules[_module(layer, "mlp.up_proj")] = _schedule_entry(2)

    for layer in w4_anchor_layers:
        modules[_module(layer, "mlp.down_proj")] = _schedule_entry(4)

    for layer in range(15):
        modules[_module(layer, "self_attn.k_proj")] = _schedule_entry(4)
        modules[_module(layer, "self_attn.v_proj")] = _schedule_entry(4)

    modules["model.language_model.embed_tokens"] = _schedule_entry(4)

    return {
        "model": "google/gemma-4-E2B-it",
        "schedule_name": "budget_b_ud_q2_k_xl_inspired_w3default_g32",
        "default": _schedule_entry(3),
        "notes": (
            "Default W3/g32. UD-Q2_K_XL-inspired: q/gate/up mostly W2, "
            "k/v W4, selected down W4, token embedding W4. PLE excluded."
        ),
        "modules": modules,
    }


def _resolve_assignment_path(path: Path) -> Path:
    if path.is_file():
        return path
    fallback = Path(__file__).resolve().parents[1] / "configs/generated/gemma4_e2b_colleague_assignment_source.json"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Assignment JSON not found at {path} and fallback is missing: {fallback}"
    )


def _build_colleague_assignment_schedule(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    options = loaded.get("options")
    assignment = loaded.get("assignment")
    if not isinstance(options, list) or not isinstance(assignment, dict):
        raise ValueError(f"Invalid assignment JSON: {path}")

    option_bits = {index: int(option["n_bits"]) for index, option in enumerate(options)}
    modules: dict[str, dict[str, Any]] = {}
    for module_name, option_index in assignment.items():
        modules[str(module_name)] = _schedule_entry(option_bits[int(option_index)])

    return {
        "model": loaded.get("model", "google/gemma-4-E2B-it"),
        "schedule_name": "budget_c_colleague_assignment_w3default_g32",
        "default": _schedule_entry(3),
        "source_assignment": str(path),
        "source_target_total_mb": loaded.get("target_total_mb"),
        "source_achieved_total_mb": loaded.get("achieved_total_mb"),
        "notes": "Colleague module bit assignment converted to our GPTQ/QEP/mseclip stack with g32 groups.",
        "modules": modules,
    }


if __name__ == "__main__":
    main()
