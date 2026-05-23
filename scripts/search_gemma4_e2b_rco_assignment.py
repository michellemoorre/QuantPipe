#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.rco.knapsack import solve_assignment_dp
from pipeline.rco.option_db import RCO_ASSIGNMENT_FORMAT, load_option_db_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve an exact-budget RCO module assignment from packed option costs and score priors."
    )
    parser.add_argument("--option-db", type=Path, required=True)
    parser.add_argument("--score-json", type=Path)
    parser.add_argument(
        "--option-loss",
        action="append",
        default=[],
        metavar="NAME=LOSS",
        help="Global option loss prior. Used when --score-json is omitted.",
    )
    parser.add_argument("--target-total-bytes", type=int)
    parser.add_argument("--target-variable-bytes", type=int)
    parser.add_argument(
        "--target-option",
        help="Use this option's exact variable payload bytes as the hard budget.",
    )
    parser.add_argument("--byte-granularity", type=int, default=65536)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    option_db = load_option_db_manifest(args.option_db)
    option_names = [str(entry["name"]) for entry in option_db["options"]]
    modules = list(option_db["modules"])
    target_variable_bytes = _resolve_target_variable_bytes(
        option_db=option_db,
        target_total_bytes=args.target_total_bytes,
        target_variable_bytes=args.target_variable_bytes,
        target_option=args.target_option,
    )
    scores = _load_scores(
        score_json=args.score_json,
        option_losses=args.option_loss,
        modules=modules,
        option_names=option_names,
    )
    solution = solve_assignment_dp(
        modules=modules,
        option_names=option_names,
        scores=scores,
        target_variable_bytes=target_variable_bytes,
        byte_granularity=args.byte_granularity,
    )
    payload = {
        "format": RCO_ASSIGNMENT_FORMAT,
        "option_db": str(args.option_db),
        "target_total_bytes": (
            int(args.target_total_bytes)
            if args.target_total_bytes is not None
            else int(option_db["fixed_payload_bytes"]) + int(target_variable_bytes)
        ),
        "target_variable_bytes": int(target_variable_bytes),
        "score_source": str(args.score_json) if args.score_json is not None else "global_option_loss",
        **solution,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "score",
        "variable_bytes",
        "target_variable_bytes",
        "byte_granularity",
        "option_counts",
    )}, indent=2, sort_keys=True))
    print(f"wrote: {args.output}")


def _resolve_target_variable_bytes(
    *,
    option_db: dict[str, Any],
    target_total_bytes: int | None,
    target_variable_bytes: int | None,
    target_option: str | None,
) -> int:
    specified = [
        target_total_bytes is not None,
        target_variable_bytes is not None,
        target_option is not None,
    ]
    if sum(specified) > 1:
        raise SystemExit("--target-total-bytes, --target-variable-bytes, and --target-option are mutually exclusive")
    if target_variable_bytes is not None:
        return int(target_variable_bytes)
    if target_total_bytes is not None:
        return int(target_total_bytes) - int(option_db["fixed_payload_bytes"])
    if target_option is not None:
        option_variable_bytes = (option_db.get("summary") or {}).get("option_variable_bytes") or {}
        if target_option not in option_variable_bytes:
            raise SystemExit(
                f"--target-option {target_option!r} is not in option DB; "
                f"available={sorted(option_variable_bytes)}"
            )
        return int(option_variable_bytes[target_option])
    return int(option_db["target_variable_bytes"])


def _load_scores(
    *,
    score_json: Path | None,
    option_losses: list[str],
    modules: list[dict[str, Any]],
    option_names: list[str],
) -> dict[str, dict[str, float]]:
    if score_json is not None:
        payload = json.loads(score_json.read_text(encoding="utf-8"))
        raw_scores = payload.get("scores", payload)
        if not isinstance(raw_scores, dict):
            raise SystemExit("--score-json must contain a mapping or a {scores: ...} mapping")
        scores: dict[str, dict[str, float]] = {}
        for module in modules:
            module_name = str(module["name"])
            module_scores = raw_scores.get(module_name)
            if not isinstance(module_scores, dict):
                raise SystemExit(f"Missing score row for module {module_name!r}")
            scores[module_name] = {
                option: float(module_scores[option])
                for option in option_names
            }
        return scores

    losses = _parse_option_losses(option_losses)
    missing = sorted(set(option_names) - set(losses))
    if missing:
        raise SystemExit(
            "Provide --score-json or one --option-loss NAME=LOSS for every option; "
            f"missing={missing}"
        )
    total_numel = sum(int(module["numel"]) for module in modules)
    if total_numel <= 0:
        raise SystemExit("Option DB contains no module parameters.")
    scores = {}
    for module in modules:
        module_weight = int(module["numel"]) / total_numel
        scores[str(module["name"])] = {
            option: float(losses[option]) * module_weight
            for option in option_names
        }
    return scores


def _parse_option_losses(values: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--option-loss must be NAME=LOSS, got {value!r}")
        name, raw_loss = value.split("=", 1)
        parsed[name.strip()] = float(raw_loss)
    return parsed


if __name__ == "__main__":
    main()
