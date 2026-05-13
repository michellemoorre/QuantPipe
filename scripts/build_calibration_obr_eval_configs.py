#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml

from build_calibration_joint_multiscale_eval_configs import (
    VARIANTS as JOINT_VARIANTS,
    _select_variants as _select_joint_variants,
)
from build_calibration_view_eval_configs import (
    VARIANTS as SINGLE_VARIANTS,
    _data_config as _single_data_config,
    _select_variants as _select_single_variants,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build OBR+QEP/GPTQ distribution-proxy configs for calibration view variants."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path(
            "configs/gemma4_e4b/"
            "it_bf16_obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_checkpoint_dist_proxy_standard.yaml"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--view-dir",
        type=Path,
        default=Path("/workspace/logs/calibration-data/views_single_scale_all_data"),
    )
    parser.add_argument(
        "--view-family",
        choices=["single_scale", "joint_multiscale"],
        default="single_scale",
        help="Calibration view family used for generated data configs.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Variant id, slug, short A0-A6 name, or all. Can be repeated.",
    )
    parser.add_argument("--n-samples", type=int, default=22)
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--eval-profile", default="standard")
    parser.add_argument(
        "--run-prefix",
        default="gemma4_e4b_it_bf16_obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_single_scale",
    )
    parser.add_argument(
        "--obr-key-prefix",
        default="obr_qep_q4_attention_qsafe_single_scale",
    )
    parser.add_argument(
        "--quant-key-prefix",
        default="gptq_qep_q5_to_q4_gs64_after_obr_single_scale",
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
            "fisher_emp_maca",
        ],
        default="token",
        help="GPTQ Hessian aggregation for the post-OBR GPTQ step.",
    )
    parser.add_argument(
        "--prune-score",
        choices=["wanda", "magnitude", "ria", "no_comp", "schur", "maxdet"],
        default="wanda",
        help="OBR N:M pruning score.",
    )
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    base_config = _load_yaml(args.base_config)
    variants, selected = _select_variants(args.variant or ["all"], args.view_family)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for variant_id in selected:
        variant = variants[variant_id]
        cfg = _build_config(
            base=base_config,
            variant_id=variant_id,
            variant=variant,
            view_dir=args.view_dir,
            view_family=args.view_family,
            n_samples=args.n_samples,
            ctx_len=args.ctx_len,
            eval_profile=args.eval_profile,
            run_prefix=args.run_prefix,
            obr_key_prefix=args.obr_key_prefix,
            quant_key_prefix=args.quant_key_prefix,
            hessian_aggregation=args.hessian_aggregation,
            prune_score=args.prune_score,
        )
        path = args.output_dir / f"{cfg['run']['name']}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        obr_key = next(iter(cfg["obr"]))
        quant_key = next(iter(cfg["quantize"]))
        manifest.append(
            {
                "variant": variant_id,
                "slug": variant["slug"],
                "description": variant["description"],
                "config_path": str(path),
                "run_name": cfg["run"]["name"],
                "obr_key": obr_key,
                "quantize_key": quant_key,
                "hessian_aggregation": args.hessian_aggregation,
                "prune_score": args.prune_score,
                "view_family": args.view_family,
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


def _build_config(
    *,
    base: dict[str, Any],
    variant_id: str,
    variant: dict[str, Any],
    view_dir: Path,
    view_family: str,
    n_samples: int,
    ctx_len: int,
    eval_profile: str,
    run_prefix: str,
    obr_key_prefix: str,
    quant_key_prefix: str,
    hessian_aggregation: str,
    prune_score: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    slug = variant["slug"]
    eval_key = f"dist_proxy_{eval_profile}"
    run_name = (
        f"{run_prefix}_{prune_score}_{hessian_aggregation}_calib_{slug}_dist_proxy_{eval_profile}"
    )
    obr_key = f"{obr_key_prefix}_{prune_score}_{slug}"
    quant_key = f"{quant_key_prefix}_{hessian_aggregation}_{slug}"
    data_cfg = _data_config(
        variant=variant,
        view_dir=view_dir,
        view_family=view_family,
        n_samples=n_samples,
        ctx_len=ctx_len,
    )

    cfg["run"]["name"] = run_name

    obr_step = _find_pipeline_step(cfg, "obr")
    obr_step["name"] = obr_key
    obr_step["use"] = obr_key

    quant_step = _find_pipeline_step(cfg, "quantize")
    quant_step["name"] = quant_key
    quant_step["use"] = quant_key

    eval_step = _find_pipeline_step(cfg, "eval")
    eval_step["use"] = eval_key

    old_obr_key = next(iter(cfg["obr"]))
    obr_cfg = cfg["obr"][old_obr_key]
    obr_cfg["data"] = copy.deepcopy(data_cfg)
    compression_cfg = dict(obr_cfg.get("compression") or {})
    compression_cfg["prune_score"] = prune_score
    obr_cfg["compression"] = compression_cfg
    cfg["obr"] = {obr_key: obr_cfg}

    old_quant_key = next(iter(cfg["quantize"]))
    quant_cfg = cfg["quantize"][old_quant_key]
    gptq_cfg = dict(quant_cfg.get("gptq") or {})
    gptq_cfg["hessian_aggregation"] = hessian_aggregation
    quant_cfg["gptq"] = gptq_cfg
    quant_cfg["data"] = copy.deepcopy(data_cfg)
    cfg["quantize"] = {quant_key: quant_cfg}

    old_eval_key = next(iter(cfg["eval"]))
    eval_cfg = cfg["eval"][old_eval_key]
    eval_cfg["profile"] = eval_profile
    cfg["eval"] = {eval_key: eval_cfg}

    metadata = dict(cfg.get("metadata") or {})
    metadata["calibration_view_variant"] = variant_id
    metadata["calibration_view_description"] = variant["description"]
    metadata["calibration_view_policy"] = view_family
    metadata["obr_family"] = "q4_attention_qsafe"
    metadata["obr_prune_score"] = prune_score
    metadata["post_obr_gptq_hessian_aggregation"] = hessian_aggregation
    cfg["metadata"] = metadata
    return cfg


def _find_pipeline_step(config: dict[str, Any], step_name: str) -> dict[str, Any]:
    for step_cfg in config.get("pipeline") or []:
        if step_cfg.get("step") == step_name:
            return step_cfg
    raise ValueError(f"Base config has no pipeline step {step_name!r}")


def _select_variants(requested: list[str], view_family: str) -> tuple[dict[str, Any], list[str]]:
    if view_family == "single_scale":
        return SINGLE_VARIANTS, _select_single_variants(requested)
    if view_family == "joint_multiscale":
        return JOINT_VARIANTS, _select_joint_variants(requested)
    raise ValueError(f"Unsupported view family: {view_family}")


def _data_config(
    *,
    variant: dict[str, Any],
    view_dir: Path,
    view_family: str,
    n_samples: int,
    ctx_len: int,
) -> dict[str, Any]:
    if view_family == "single_scale":
        return _single_data_config(
            variant=variant,
            view_dir=view_dir,
            n_samples=n_samples,
            ctx_len=ctx_len,
        )
    if view_family == "joint_multiscale":
        return {
            "dataset": "json",
            "split": "train",
            "data_files": str(view_dir / variant["view_file"]),
            "n_samples": None,
            "seq_len": ctx_len,
            "sample_mode": "row_views",
            "format": "plain",
        }
    raise ValueError(f"Unsupported view family: {view_family}")


if __name__ == "__main__":
    main()
