#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def main() -> None:
    args = parse_args()
    result_path = Path(args.result_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = load_results(result_path)
    simulations = extract_simulations(payload)
    rows = [simulation_row(item) for item in simulations]
    summary = summarize_rows(rows)
    summary.update(
        {
            "result_path": str(result_path),
            "run_name": args.run_name or infer_run_name(result_path),
            "domain": args.domain,
        }
    )

    json_path = output_dir / f"{summary['run_name']}.json"
    csv_path = output_dir / f"{summary['run_name']}.csv"
    md_path = output_dir / f"{summary['run_name']}.md"
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, sort_keys=True) + "\n")
    write_csv(csv_path, rows)
    write_markdown(md_path, summary, rows)
    print(md_path.read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize tau2-bench results.json files.")
    parser.add_argument("--result-path", required=True, help="Path to tau2 results.json or run directory.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--domain", default="")
    return parser.parse_args()


def load_results(path: Path) -> Any:
    if path.is_dir():
        path = path / "results.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def infer_run_name(path: Path) -> str:
    if path.name == "results.json":
        return path.parent.name
    return path.name


def extract_simulations(payload: Any) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    visit(payload, candidates)

    # Prefer leaf-ish simulation records with reward_info. This makes the parser
    # robust to both monolithic and directory metadata formats.
    out = []
    seen: set[int] = set()
    for item in candidates:
        ident = id(item)
        if ident in seen:
            continue
        seen.add(ident)
        if isinstance(item.get("reward_info"), dict):
            out.append(item)
    return out


def visit(value: Any, out: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        if "reward_info" in value:
            out.append(value)
        for child in value.values():
            visit(child, out)
    elif isinstance(value, list):
        for child in value:
            visit(child, out)


def simulation_row(item: dict[str, Any]) -> dict[str, Any]:
    reward_info = item.get("reward_info") or {}
    reward = first_number(
        reward_info,
        ("reward", "pass", "success", "score"),
        default=None,
    )
    task_id = item.get("task_id") or item.get("task") or nested_get(item, ("task", "id"))
    trial = item.get("trial") or item.get("trial_id") or item.get("seed")
    cost = first_number(item, ("cost", "total_cost", "llm_cost"), default=None)
    if cost is None and isinstance(item.get("cost_info"), dict):
        cost = first_number(item["cost_info"], ("cost", "total_cost", "llm_cost"), default=None)
    return {
        "task_id": "" if task_id is None else str(task_id),
        "trial": "" if trial is None else str(trial),
        "reward": reward,
        "success": as_success(reward),
        "cost": cost,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = [float(row["reward"]) for row in rows if row.get("reward") is not None]
    successes = [float(row["success"]) for row in rows if row.get("success") is not None]
    costs = [float(row["cost"]) for row in rows if row.get("cost") is not None]
    return {
        "num_simulations": len(rows),
        "num_rewards": len(rewards),
        "mean_reward": mean(rewards),
        "pass_1": mean(successes),
        "pass_1_percent": 100.0 * mean(successes) if successes else None,
        "mean_cost": mean(costs),
        "total_cost": sum(costs) if costs else None,
    }


def first_number(payload: dict[str, Any], keys: tuple[str, ...], *, default: float | None) -> float | None:
    for key in keys:
        if key in payload:
            try:
                return float(payload[key])
            except (TypeError, ValueError):
                return default
    return default


def nested_get(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def as_success(reward: float | None) -> float | None:
    if reward is None:
        return None
    return 1.0 if float(reward) >= 1.0 else 0.0


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "# tau2-bench Summary",
        "",
        f"- Run: `{summary['run_name']}`",
        f"- Domain: `{summary.get('domain') or ''}`",
        f"- Result path: `{summary['result_path']}`",
        f"- Simulations: `{summary['num_simulations']}`",
        f"- Mean reward: `{fmt(summary['mean_reward'])}`",
        f"- Pass@1: `{fmt(summary['pass_1_percent'])}%`",
        f"- Mean cost: `{fmt(summary['mean_cost'])}`",
        f"- Total cost: `{fmt(summary['total_cost'])}`",
        "",
        "## Rows",
        "",
        "| task_id | trial | reward | success | cost |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows[:200]:
        lines.append(
            f"| {row['task_id']} | {row['trial']} | {fmt(row['reward'])} | "
            f"{fmt(row['success'])} | {fmt(row['cost'])} |"
        )
    if len(rows) > 200:
        lines.append(f"| ... | ... | ... | ... | ... |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
