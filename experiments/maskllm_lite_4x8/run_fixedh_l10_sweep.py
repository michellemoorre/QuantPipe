#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml


BASE_CONFIG = Path("experiments/maskllm_lite_4x8/configs/e2b_maskshift_fixedh_schur_l10_debug.yaml")
OUT_ROOT = Path("/workspace/logs/maskshift_fixedh_l10_sweep")


VARIANTS: list[tuple[str, dict[str, Any]]] = [
    (
        "base_lr006_g008_s60",
        {
            "training": {
                "lr": 0.006,
                "train_steps_per_layer": 60,
                "tau_start": 1.2,
                "tau_end": 0.08,
                "gumbel_noise_start": 0.08,
                "gumbel_noise_end": 0.0,
            },
            "candidate": {"no_op_margin": 0.10},
        },
    ),
    (
        "nog_lr006_s60",
        {
            "training": {
                "lr": 0.006,
                "train_steps_per_layer": 60,
                "tau_start": 1.2,
                "tau_end": 0.08,
                "gumbel_noise_start": 0.0,
                "gumbel_noise_end": 0.0,
            },
            "candidate": {"no_op_margin": 0.10},
        },
    ),
    (
        "nog_lr003_s80",
        {
            "training": {
                "lr": 0.003,
                "train_steps_per_layer": 80,
                "tau_start": 1.2,
                "tau_end": 0.08,
                "gumbel_noise_start": 0.0,
                "gumbel_noise_end": 0.0,
            },
            "candidate": {"no_op_margin": 0.10},
        },
    ),
    (
        "nog_lr0015_s100",
        {
            "training": {
                "lr": 0.0015,
                "train_steps_per_layer": 100,
                "tau_start": 1.2,
                "tau_end": 0.08,
                "gumbel_noise_start": 0.0,
                "gumbel_noise_end": 0.0,
            },
            "candidate": {"no_op_margin": 0.10},
        },
    ),
    (
        "softtau_lr003_s100",
        {
            "training": {
                "lr": 0.003,
                "train_steps_per_layer": 100,
                "tau_start": 1.2,
                "tau_end": 0.20,
                "gumbel_noise_start": 0.0,
                "gumbel_noise_end": 0.0,
            },
            "candidate": {"no_op_margin": 0.10},
        },
    ),
    (
        "margin020_lr003_s80",
        {
            "training": {
                "lr": 0.003,
                "train_steps_per_layer": 80,
                "tau_start": 1.2,
                "tau_end": 0.08,
                "gumbel_noise_start": 0.0,
                "gumbel_noise_end": 0.0,
            },
            "candidate": {"no_op_margin": 0.20},
        },
    ),
]


def main() -> int:
    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    config_root = OUT_ROOT / "configs"
    config_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, overrides in VARIANTS:
        cfg = copy.deepcopy(base)
        cfg["run"]["name"] = f"gemma4_e2b_maskshift_fixedh_l10_{name}"
        deep_update(cfg, overrides)
        cfg["training"]["use_best_checkpoint"] = False
        cfg["eval"]["include_soft_local_eval"] = False
        config_path = config_root / f"{name}.yaml"
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"===== RUN {name} =====", flush=True)
        subprocess.run(
            [
                "/workspace/misc/.venv/bin/python",
                "experiments/maskllm_lite_4x8/run_maskshift_blockwise.py",
                "--config",
                str(config_path),
                "--force",
            ],
            check=True,
        )
        summary.append(collect_summary(name, Path("/workspace/logs") / cfg["run"]["name"]))

    (OUT_ROOT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print("===== SUMMARY =====", flush=True)
    print("name final_val best_val best_step train_final change noop top_prob", flush=True)
    for row in summary:
        print(
            row["name"],
            f"{row['final_val_nmse']:.6f}",
            f"{row['best_val_nmse']:.6f}",
            row["best_val_step"],
            f"{row['final_train_nmse']:.6f}",
            f"{row['final_change']:.4f}",
            f"{row['final_noop_prob']:.4f}",
            f"{row['final_top_prob']:.4f}",
            flush=True,
        )
    return 0


def deep_update(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            deep_update(dst[key], value)
        else:
            dst[key] = value


def collect_summary(name: str, run_dir: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    evals = [row for row in rows if row.get("phase") == "eval"]
    trains = [row for row in rows if row.get("phase") == "train"]
    final_eval = evals[-1]
    best_eval = min(evals, key=lambda row: row.get("val_hard_local_nmse", 1e99))
    final_train = trains[-1]
    return {
        "name": name,
        "final_step": int(final_eval["step"]),
        "final_val_nmse": final_eval.get("val_hard_local_nmse"),
        "best_val_step": int(best_eval["step"]),
        "best_val_nmse": best_eval.get("val_hard_local_nmse"),
        "final_train_nmse": final_train.get("train_local_nmse"),
        "final_change": final_eval.get("mask_change_rate_vs_init"),
        "final_noop_prob": final_eval.get("mean_noop_prob"),
        "final_top_prob": final_eval.get("mean_top_candidate_prob"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
