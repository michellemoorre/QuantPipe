#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


OPTION_SPECS: dict[str, tuple[int, int]] = {
    "w2_gs16_sideq4": (2, 16),
    "w3_gs32_sideq4": (3, 32),
    "w3_gs16_sideq4": (3, 16),
    "w4_gs16_sideq4": (4, 16),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an RCO module-option assignment into a normal GPTQ weight schedule."
    )
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--default-option", default="w3_gs32_sideq4")
    parser.add_argument("--schedule-name", default="rco_assignment_requant")
    args = parser.parse_args()

    payload = json.loads(args.assignment.read_text(encoding="utf-8"))
    assignments = payload.get("assignments")
    if not isinstance(assignments, dict):
        raise SystemExit(f"RCO assignment has no assignments mapping: {args.assignment}")
    if args.default_option not in OPTION_SPECS:
        raise SystemExit(f"Unsupported default option {args.default_option!r}; supported={sorted(OPTION_SPECS)}")

    default_bits, default_group_size = OPTION_SPECS[args.default_option]
    modules: dict[str, dict[str, Any]] = {}
    counts = Counter()
    for module_name, option_name in sorted(assignments.items()):
        option_name = str(option_name)
        if option_name not in OPTION_SPECS:
            raise SystemExit(f"Unsupported RCO option {option_name!r} for module {module_name!r}")
        counts[option_name] += 1
        bits, group_size = OPTION_SPECS[option_name]
        if bits == default_bits and group_size == default_group_size:
            continue
        modules[str(module_name)] = _schedule_entry(bits, group_size)

    schedule = {
        "model": "google/gemma-4-E2B-it",
        "schedule_name": str(args.schedule_name),
        "source_assignment": str(args.assignment),
        "source_option_counts": dict(sorted(counts.items())),
        "default": _schedule_entry(default_bits, default_group_size),
        "notes": (
            "RCO assignment converted to a fresh sequential GPTQ/QEP/mseclip run. "
            "This uses the assignment only as a bit/group-size schedule, not as a module-bank transplant."
        ),
        "modules": modules,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(schedule, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "source_counts": dict(sorted(counts.items())),
                "default_option": args.default_option,
                "override_count": len(modules),
                "output": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


def _schedule_entry(n_bit: int, group_size: int) -> dict[str, Any]:
    return {
        "n_bit": int(n_bit),
        "symmetric": False,
        "group_size": int(group_size),
    }


if __name__ == "__main__":
    main()
