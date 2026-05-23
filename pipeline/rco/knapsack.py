from __future__ import annotations

import math
from collections import Counter
from typing import Any


def solve_assignment_dp(
    *,
    modules: list[dict[str, Any]],
    option_names: list[str],
    scores: dict[str, dict[str, float]],
    target_variable_bytes: int,
    byte_granularity: int = 65536,
) -> dict[str, Any]:
    if byte_granularity <= 0:
        raise ValueError("byte_granularity must be positive")
    if target_variable_bytes < 0:
        raise ValueError("target_variable_bytes must be non-negative")

    target_units = sum(
        max(math.ceil(int(module["costs"][option]) / byte_granularity) for option in option_names)
        for module in modules
    )
    if target_units <= 0:
        raise ValueError(
            f"target_variable_bytes={target_variable_bytes} is too small for granularity={byte_granularity}"
        )

    states: dict[int, tuple[float, tuple[str, ...], int]] = {0: (0.0, (), 0)}
    for module in modules:
        module_name = str(module["name"])
        module_costs = module["costs"]
        module_scores = scores[module_name]
        next_states: dict[int, tuple[float, tuple[str, ...], int]] = {}
        for used_units, (score_so_far, assignment_so_far, bytes_so_far) in states.items():
            for option in option_names:
                cost_bytes = int(module_costs[option])
                cost_units = math.ceil(cost_bytes / byte_granularity)
                total_bytes = bytes_so_far + cost_bytes
                if total_bytes > target_variable_bytes:
                    continue
                total_units = used_units + cost_units
                if total_units > target_units:
                    continue
                total_score = score_so_far + float(module_scores[option])
                previous = next_states.get(total_units)
                if previous is None or (total_score, total_bytes) < (previous[0], previous[2]):
                    next_states[total_units] = (total_score, (*assignment_so_far, option), total_bytes)
        if not next_states:
            raise ValueError(
                f"No feasible assignment after module {module_name!r}; "
                f"target_variable_bytes={target_variable_bytes}, granularity={byte_granularity}"
            )
        states = _prune_dominated_states(next_states)

    best_units, (best_score, best_options, best_bytes) = min(
        states.items(),
        key=lambda item: (item[1][0], -item[0], item[1][2]),
    )
    if len(best_options) != len(modules):
        raise RuntimeError("DP produced an incomplete assignment.")

    assignment = {
        str(module["name"]): option
        for module, option in zip(modules, best_options)
    }
    variable_bytes = sum(
        int(module["costs"][assignment[str(module["name"])]])
        for module in modules
    )
    if variable_bytes != best_bytes:
        raise RuntimeError("DP byte accounting mismatch.")
    counts = Counter(assignment.values())
    return {
        "assignments": assignment,
        "score": float(best_score),
        "variable_bytes": int(variable_bytes),
        "variable_units": int(best_units),
        "target_variable_bytes": int(target_variable_bytes),
        "byte_granularity": int(byte_granularity),
        "option_counts": dict(sorted(counts.items())),
    }


def _prune_dominated_states(
    states: dict[int, tuple[float, tuple[str, ...], int]],
) -> dict[int, tuple[float, tuple[str, ...], int]]:
    # Keep the best score for each used budget. Then remove states that are
    # strictly worse than a cheaper state; they can never win later because all
    # remaining costs are non-negative.
    pruned: dict[int, tuple[float, tuple[str, ...], int]] = {}
    best_score = float("inf")
    best_bytes = 10**30
    for units in sorted(states):
        score, assignment, actual_bytes = states[units]
        if (score, actual_bytes) < (best_score, best_bytes):
            pruned[units] = (score, assignment, actual_bytes)
            best_score = score
            best_bytes = actual_bytes
    return pruned
