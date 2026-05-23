from __future__ import annotations

import sys
import os
from typing import Any


_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"


def _print(*args: Any) -> None:
    print(*args, flush=True)


def header(run_name: str, seed: int, n_steps: int) -> None:
    _print(f"\n{_BOLD}{'─' * 60}{_RESET}")
    _print(f"{_BOLD}  Run:{_RESET}   {run_name}")
    _print(f"{_BOLD}  Seed:{_RESET}  {seed}")
    _print(f"{_BOLD}  Steps:{_RESET} {n_steps}")
    _print(f"{_BOLD}{'─' * 60}{_RESET}\n")


def step_start(index: int, total: int, step_kind: str, step_name: str) -> None:
    _print(f"{_BOLD}{_CYAN}[{index}/{total}] {step_kind.upper()} · {step_name}{_RESET}")


def step_done(metrics: dict[str, Any]) -> None:
    if not metrics:
        return
    for key, value in metrics.items():
        if isinstance(value, float):
            _print(f"    {_DIM}{key}:{_RESET} {value:.4f}")
        elif isinstance(value, dict):
            _print(f"    {_DIM}{key}:{_RESET}")
            for k, v in value.items():
                if isinstance(v, float):
                    _print(f"      {k}: {v:.4g}")
                else:
                    _print(f"      {k}: {v}")
        else:
            _print(f"    {_DIM}{key}:{_RESET} {value}")


def info(msg: str) -> None:
    _print(f"  {_DIM}{msg}{_RESET}")


def run_done(run_name: str, runs_root: str) -> None:
    _print(f"\n{_BOLD}{_GREEN}✓ Done:{_RESET} {runs_root}/{run_name}\n")


def config_summary(steps: list[Any]) -> None:
    _print(f"{_DIM}  Pipeline:{_RESET}")
    for i, step in enumerate(steps, 1):
        label = f"{step.use}" if step.use else "inline"
        _print(f"  {_DIM}{i}. {step.step:<10} {step.name} ({label}){_RESET}")
    _print()


def progress(iterable: Any, desc: str, total: int | None = None) -> Any:
    if os.environ.get("TORSIONQUANT_DISABLE_TQDM", "").lower() in {"1", "true", "yes", "on"}:
        info(f"{desc} ...")
        return iterable
    try:
        from tqdm import tqdm  # type: ignore
        return tqdm(iterable, desc=f"  {desc}", total=total, leave=False,
                    file=sys.stdout, dynamic_ncols=True)
    except ImportError:
        info(f"{desc} ...")
        return iterable
