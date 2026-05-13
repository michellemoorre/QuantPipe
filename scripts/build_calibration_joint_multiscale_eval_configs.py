#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


VARIANTS: dict[str, dict[str, str]] = {
    "A0_old_bartowski_joint_multiscale": {
        "slug": "a0_old_bartowski_jointms",
        "description": "Old Bartowski raw stream, joint 5120/2048/1024 multiscale windows.",
        "view_file": "A0_old_bartowski_joint_multiscale.jsonl",
    },
    "A1_bartowski_atomic_joint_multiscale": {
        "slug": "a1_bartowski_atomic_jointms",
        "description": "Bartowski atomic samples, joint 5120/2048/1024 packed/sliced multiscale views.",
        "view_file": "A1_bartowski_atomic_joint_multiscale.jsonl",
    },
    "A2_mlx_atomic_joint_multiscale": {
        "slug": "a2_mlx_atomic_jointms",
        "description": "MLX atomic samples, joint 5120/2048/1024 packed/sliced multiscale views.",
        "view_file": "A2_mlx_atomic_joint_multiscale.jsonl",
    },
    "A3_merged_exact_joint_multiscale": {
        "slug": "a3_merged_exact_jointms",
        "description": "Bartowski + MLX exact-dedup atomic samples, joint 5120/2048/1024 packed/sliced multiscale views.",
        "view_file": "A3_merged_exact_joint_multiscale.jsonl",
    },
    "A4_merged_source_balanced_joint_multiscale": {
        "slug": "a4_merged_balanced_jointms",
        "description": "Exact-dedup merged pool packed as source-balanced joint 5120/2048/1024 multiscale views.",
        "view_file": "A4_merged_source_balanced_joint_multiscale.jsonl",
    },
    "A5_merged_exact_all_joint_multiscale": {
        "slug": "a5_merged_exact_all_jointms",
        "description": "All exact-dedup Bartowski + MLX atomic data, uncapped joint 5120/2048/1024 multiscale views.",
        "view_file": "A5_merged_exact_all_joint_multiscale.jsonl",
    },
    "A6_merged_source_balanced_all_joint_multiscale": {
        "slug": "a6_merged_balanced_all_jointms",
        "description": "All exact-dedup merged data, source-balanced uncapped joint 5120/2048/1024 multiscale views.",
        "view_file": "A6_merged_source_balanced_all_joint_multiscale.jsonl",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build GPTQ+QEP distribution-proxy configs for joint multiscale calibration views."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path(
            "configs/gemma4_e4b/"
            "it_bf16_gptq_qep_ud_q4_k_xl_q5_q6_to_q4_text_bartowski_v5_calib141x5120_gs64_dist_proxy_standard.yaml"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--view-dir",
        type=Path,
        default=Path("/workspace/logs/calibration-data/joint_multiscale_views_gptq_qep_q5q6_gs64"),
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Variant id, slug, short A0-A6 name, or all. Can be repeated.",
    )
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--eval-profile", default="standard")
    parser.add_argument(
        "--run-prefix",
        default=None,
    )
    parser.add_argument(
        "--quant-key-prefix",
        default=None,
    )
    parser.add_argument(
        "--hessian-aggregation",
        choices=[
            "uniform",
            "token",
            "maca",
            "sample_mean",
            "length_normalized",
            "fisher",
            "fisher_emp",
            "fisher_true",
            "fisher_true_mc",
            "fisher_emp_maca",
            "predictive_variance_scalar",
        ],
        default="maca",
        help=(
            "GPTQ Hessian aggregation. token is legacy X^T X / total_tokens; "
            "maca/sample_mean/length_normalized is mean_i(X_i^T X_i / L_i); "
            "fisher_emp uses output-gradient norm weights; fisher_true uses "
            "1 - sum(p^2); fisher_true_mc samples from the predictive distribution; "
            "fisher_emp_maca is empirical Fisher times MaCa length weighting."
        ),
    )
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    base_config = _load_yaml(args.base_config)
    selected = _select_variants(args.variant or ["all"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for variant_id in selected:
        variant = VARIANTS[variant_id]
        cfg = _build_config(
            base=base_config,
            variant_id=variant_id,
            variant=variant,
            view_dir=args.view_dir,
            ctx_len=args.ctx_len,
            eval_profile=args.eval_profile,
            run_prefix=args.run_prefix
            or f"gemma4_e4b_it_bf16_gptq_qep_q5q6_gs64_joint_multiscale_{args.hessian_aggregation}",
            quant_key_prefix=args.quant_key_prefix
            or f"gptq_qep_q5q6_gs64_joint_multiscale_{args.hessian_aggregation}",
            hessian_aggregation=args.hessian_aggregation,
        )
        path = args.output_dir / f"{cfg['run']['name']}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        quant_key = next(iter(cfg["quantize"]))
        manifest.append(
            {
                "variant": variant_id,
                "slug": variant["slug"],
                "description": variant["description"],
                "config_path": str(path),
                "run_name": cfg["run"]["name"],
                "quantize_key": quant_key,
                "hessian_aggregation": args.hessian_aggregation,
                "data": cfg["quantize"][quant_key]["data"],
            }
        )
        print(path)

    manifest_path = args.manifest or (args.output_dir / "manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in {path}")
    return loaded


def _select_variants(requested: list[str]) -> list[str]:
    aliases: dict[str, str] = {}
    for variant_id, variant in VARIANTS.items():
        aliases[variant_id.lower()] = variant_id
        aliases[variant["slug"].lower()] = variant_id
        aliases[variant_id.split("_", 1)[0].lower()] = variant_id

    selected: list[str] = []
    for raw_name in requested:
        name = raw_name.strip().lower()
        if name == "all":
            for variant_id in VARIANTS:
                if variant_id not in selected:
                    selected.append(variant_id)
            continue
        if name not in aliases:
            choices = ", ".join(["all", *VARIANTS])
            raise ValueError(f"Unknown variant {raw_name!r}. Choices: {choices}")
        variant_id = aliases[name]
        if variant_id not in selected:
            selected.append(variant_id)
    return selected


def _build_config(
    *,
    base: dict[str, Any],
    variant_id: str,
    variant: dict[str, str],
    view_dir: Path,
    ctx_len: int,
    eval_profile: str,
    run_prefix: str,
    quant_key_prefix: str,
    hessian_aggregation: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    slug = variant["slug"]
    eval_key = f"dist_proxy_{eval_profile}"
    run_name = f"{run_prefix}_calib_{slug}_dist_proxy_{eval_profile}"
    quant_key = f"{quant_key_prefix}_calib_{slug}"

    cfg["run"]["name"] = run_name
    cfg["pipeline"][1]["name"] = quant_key
    cfg["pipeline"][1]["use"] = quant_key
    cfg["pipeline"][2]["use"] = eval_key

    old_quant_key = next(iter(cfg["quantize"]))
    quant_cfg = cfg["quantize"][old_quant_key]
    gptq_cfg = dict(quant_cfg.get("gptq") or {})
    gptq_cfg["hessian_aggregation"] = hessian_aggregation
    quant_cfg["gptq"] = gptq_cfg
    quant_cfg["data"] = {
        "dataset": "json",
        "split": "train",
        "data_files": str(view_dir / variant["view_file"]),
        "n_samples": None,
        "seq_len": ctx_len,
        "sample_mode": "row_views",
        "format": "plain",
    }
    cfg["quantize"] = {quant_key: quant_cfg}

    old_eval_key = next(iter(cfg["eval"]))
    eval_cfg = cfg["eval"][old_eval_key]
    eval_cfg["profile"] = eval_profile
    cfg["eval"] = {eval_key: eval_cfg}

    metadata = dict(cfg.get("metadata") or {})
    metadata["calibration_view_variant"] = variant_id
    metadata["calibration_view_description"] = variant["description"]
    metadata["calibration_view_policy"] = "joint_multiscale"
    metadata["gptq_hessian_aggregation"] = hessian_aggregation
    cfg["metadata"] = metadata
    return cfg


if __name__ == "__main__":
    main()
