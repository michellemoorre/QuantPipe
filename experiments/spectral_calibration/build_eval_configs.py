#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


VARIANTS = {
    "B0_A0_consecutive_22x5120": {
        "slug": "b0_a0_consecutive",
        "view_file": "B0_A0_consecutive_22x5120.jsonl",
    },
    "B1_random_candidate_22x5120": {
        "slug": "b1_random_candidate",
        "view_file": "B1_random_candidate_22x5120.jsonl",
    },
    "B2_spectral_greedy_22x5120": {
        "slug": "b2_spectral_greedy",
        "view_file": "B2_spectral_greedy_22x5120.jsonl",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build spectral calibration GPTQ eval configs.")
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path(
            "configs/gemma4_e4b/"
            "it_bf16_gptq_qep_ud_q4_k_xl_q5_q6_to_q4_text_bartowski_v5_calib141x5120_gs64_dist_proxy_standard.yaml"
        ),
    )
    parser.add_argument("--view-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", action="append", default=None)
    parser.add_argument("--eval-profile", default="standard")
    parser.add_argument(
        "--hessian-aggregation",
        default="token",
        help="GPTQ Hessian aggregation: token/uniform, maca, fisher_emp, fisher_true, or fisher_emp_maca.",
    )
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    base = _read_yaml(args.base_config)
    selected = _select(args.variant or ["all"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for variant_id in selected:
        spec = VARIANTS[variant_id]
        cfg = copy.deepcopy(base)
        slug = spec["slug"]
        run_name = f"gemma4_e4b_it_bf16_gptq_qep_q5q6_gs64_spectral_{slug}_{args.hessian_aggregation}_{args.eval_profile}"
        quant_key = f"gptq_qep_q5q6_gs64_spectral_{slug}_{args.hessian_aggregation}"
        eval_key = f"dist_proxy_{args.eval_profile}"
        cfg["run"]["name"] = run_name
        cfg["pipeline"][1]["name"] = quant_key
        cfg["pipeline"][1]["use"] = quant_key
        cfg["pipeline"][2]["use"] = eval_key
        old_quant_key = next(iter(cfg["quantize"]))
        quant_cfg = cfg["quantize"][old_quant_key]
        gptq_cfg = dict(quant_cfg.get("gptq") or {})
        gptq_cfg["hessian_aggregation"] = args.hessian_aggregation
        quant_cfg["gptq"] = gptq_cfg
        quant_cfg["data"] = {
            "dataset": "json",
            "split": "train",
            "data_files": str(args.view_dir / spec["view_file"]),
            "n_samples": None,
            "seq_len": 5120,
            "sample_mode": "row_views",
            "format": "plain",
        }
        cfg["quantize"] = {quant_key: quant_cfg}
        old_eval_key = next(iter(cfg["eval"]))
        eval_cfg = cfg["eval"][old_eval_key]
        eval_cfg["profile"] = args.eval_profile
        cfg["eval"] = {eval_key: eval_cfg}
        metadata = dict(cfg.get("metadata") or {})
        metadata["calibration_view_variant"] = variant_id
        metadata["calibration_view_policy"] = "spectral_edge"
        metadata["gptq_hessian_aggregation"] = args.hessian_aggregation
        cfg["metadata"] = metadata
        path = args.output_dir / f"{run_name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        manifest.append(
            {
                "variant": variant_id,
                "slug": slug,
                "config_path": str(path),
                "run_name": run_name,
                "hessian_aggregation": args.hessian_aggregation,
                "data": quant_cfg["data"],
            }
        )
        print(path)
    manifest_path = args.manifest or (args.output_dir / "manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in {path}")
    return loaded


def _select(raw: list[str]) -> list[str]:
    aliases = {key.lower(): key for key in VARIANTS}
    for key, value in VARIANTS.items():
        aliases[value["slug"].lower()] = key
        aliases[key.split("_", 1)[0].lower()] = key
    selected = []
    for item in raw:
        name = item.lower()
        if name == "all":
            for key in VARIANTS:
                if key not in selected:
                    selected.append(key)
            continue
        selected.append(aliases[name])
    return selected


if __name__ == "__main__":
    raise SystemExit(main())
