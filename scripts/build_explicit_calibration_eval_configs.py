#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


DEFAULT_GPTQ_BASE = Path(
    "configs/gemma4_e4b/"
    "it_bf16_gptq_ud_q4_k_xl_text_bartowski_v5_calib141x5120_dist_proxy_fast.yaml"
)
DEFAULT_OBR_BASE = Path(
    "configs/gemma4_e4b/"
    "it_bf16_obr_qep_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_checkpoint_dist_proxy_standard.yaml"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build distribution-proxy configs from an explicit calibration view manifest."
    )
    parser.add_argument("--mode", choices=["gptq", "obr"], required=True)
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--view-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, default=None)
    parser.add_argument("--variant", action="append", default=None)
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--eval-profile", default="light")
    parser.add_argument("--run-prefix", default=None)
    parser.add_argument("--quant-key-prefix", default=None)
    parser.add_argument("--obr-key-prefix", default=None)
    parser.add_argument("--hessian-aggregation", default="token")
    parser.add_argument("--prune-score", default="wanda")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    base_config = _load_yaml(args.base_config or _default_base(args.mode))
    variants = _load_variants(args.variant_manifest)
    selected = _select_variants(variants, args.variant or ["all"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for variant in selected:
        cfg = (
            _build_gptq_config(
                base=base_config,
                variant=variant,
                view_dir=args.view_dir,
                ctx_len=args.ctx_len,
                eval_profile=args.eval_profile,
                run_prefix=args.run_prefix or "gemma4_e4b_it_bf16_gptq_explicit",
                quant_key_prefix=args.quant_key_prefix or "gptq_explicit",
                hessian_aggregation=args.hessian_aggregation,
            )
            if args.mode == "gptq"
            else _build_obr_config(
                base=base_config,
                variant=variant,
                view_dir=args.view_dir,
                ctx_len=args.ctx_len,
                eval_profile=args.eval_profile,
                run_prefix=args.run_prefix
                or "gemma4_e4b_it_bf16_obr_q4_attention_qsafe_gptq_qep_q5_to_q4_gs64_explicit",
                obr_key_prefix=args.obr_key_prefix or "obr_q4_attention_qsafe_explicit",
                quant_key_prefix=args.quant_key_prefix or "gptq_qep_q5_to_q4_gs64_after_obr_explicit",
                hessian_aggregation=args.hessian_aggregation,
                prune_score=args.prune_score,
            )
        )
        path = args.output_dir / f"{cfg['run']['name']}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        manifest.append(_manifest_entry(cfg, path=path, variant=variant, mode=args.mode))
        print(path)

    manifest_path = args.manifest or (args.output_dir / "manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _default_base(mode: str) -> Path:
    if mode == "gptq":
        return DEFAULT_GPTQ_BASE
    if mode == "obr":
        return DEFAULT_OBR_BASE
    raise ValueError(f"Unsupported mode: {mode}")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in {path}")
    return loaded


def _load_variants(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if isinstance(loaded, dict):
        loaded = loaded.get("variants")
    if not isinstance(loaded, list):
        raise ValueError(f"Expected a list or {{'variants': [...]}} in {path}")
    variants: list[dict[str, Any]] = []
    for row in loaded:
        if not isinstance(row, dict):
            raise ValueError(f"Invalid variant row: {row!r}")
        variant_id = str(row.get("variant") or row.get("id") or "").strip()
        slug = str(row.get("slug") or variant_id).strip()
        view_file = str(row.get("view_file") or "").strip()
        if not variant_id or not slug or not view_file:
            raise ValueError(f"Variant rows must define variant/id, slug, and view_file: {row!r}")
        variants.append(
            {
                **row,
                "variant": variant_id,
                "slug": slug,
                "view_file": view_file,
                "description": str(row.get("description") or variant_id),
                "n_samples": row.get("n_samples"),
            }
        )
    return variants


def _select_variants(variants: list[dict[str, Any]], requested: list[str]) -> list[dict[str, Any]]:
    aliases: dict[str, dict[str, Any]] = {}
    for variant in variants:
        aliases[str(variant["variant"]).lower()] = variant
        aliases[str(variant["slug"]).lower()] = variant

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_name in requested:
        name = raw_name.strip().lower()
        if name == "all":
            for variant in variants:
                if variant["variant"] not in seen:
                    selected.append(variant)
                    seen.add(str(variant["variant"]))
            continue
        if name not in aliases:
            choices = ", ".join(["all", *sorted(aliases)])
            raise ValueError(f"Unknown variant {raw_name!r}. Choices: {choices}")
        variant = aliases[name]
        if variant["variant"] not in seen:
            selected.append(variant)
            seen.add(str(variant["variant"]))
    return selected


def _build_gptq_config(
    *,
    base: dict[str, Any],
    variant: dict[str, Any],
    view_dir: Path,
    ctx_len: int,
    eval_profile: str,
    run_prefix: str,
    quant_key_prefix: str,
    hessian_aggregation: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    slug = str(variant["slug"])
    eval_key = f"dist_proxy_{eval_profile}"
    run_name = f"{run_prefix}_calib_{slug}_dist_proxy_{eval_profile}"
    quant_key = f"{quant_key_prefix}_{hessian_aggregation}_calib_{slug}"

    cfg["run"]["name"] = run_name
    quant_step = _find_pipeline_step(cfg, "quantize")
    quant_step["name"] = quant_key
    quant_step["use"] = quant_key
    eval_step = _find_pipeline_step(cfg, "eval")
    eval_step["use"] = eval_key

    old_quant_key = next(iter(cfg["quantize"]))
    quant_cfg = cfg["quantize"][old_quant_key]
    gptq_cfg = dict(quant_cfg.get("gptq") or {})
    gptq_cfg["hessian_aggregation"] = hessian_aggregation
    quant_cfg["gptq"] = gptq_cfg
    quant_cfg["data"] = _data_config(variant=variant, view_dir=view_dir, ctx_len=ctx_len)
    cfg["quantize"] = {quant_key: quant_cfg}

    old_eval_key = next(iter(cfg["eval"]))
    eval_cfg = cfg["eval"][old_eval_key]
    eval_cfg["profile"] = eval_profile
    cfg["eval"] = {eval_key: eval_cfg}

    metadata = dict(cfg.get("metadata") or {})
    metadata.update(_variant_metadata(variant))
    metadata["gptq_hessian_aggregation"] = hessian_aggregation
    cfg["metadata"] = metadata
    return cfg


def _build_obr_config(
    *,
    base: dict[str, Any],
    variant: dict[str, Any],
    view_dir: Path,
    ctx_len: int,
    eval_profile: str,
    run_prefix: str,
    obr_key_prefix: str,
    quant_key_prefix: str,
    hessian_aggregation: str,
    prune_score: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    slug = str(variant["slug"])
    eval_key = f"dist_proxy_{eval_profile}"
    run_name = f"{run_prefix}_{prune_score}_{hessian_aggregation}_calib_{slug}_dist_proxy_{eval_profile}"
    obr_key = f"{obr_key_prefix}_{prune_score}_{slug}"
    quant_key = f"{quant_key_prefix}_{hessian_aggregation}_{slug}"
    data_cfg = _data_config(variant=variant, view_dir=view_dir, ctx_len=ctx_len)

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
    metadata.update(_variant_metadata(variant))
    metadata["obr_prune_score"] = prune_score
    metadata["post_obr_gptq_hessian_aggregation"] = hessian_aggregation
    cfg["metadata"] = metadata
    return cfg


def _data_config(*, variant: dict[str, Any], view_dir: Path, ctx_len: int) -> dict[str, Any]:
    return {
        "dataset": "json",
        "split": "train",
        "data_files": str(view_dir / str(variant["view_file"])),
        "n_samples": variant.get("n_samples"),
        "seq_len": ctx_len,
        "sample_mode": "row_views",
        "format": "plain",
    }


def _variant_metadata(variant: dict[str, Any]) -> dict[str, Any]:
    return {
        "calibration_view_variant": variant["variant"],
        "calibration_view_description": variant["description"],
        "calibration_view_policy": variant.get("view_policy", "explicit_row_views"),
        "calibration_view_file": variant["view_file"],
    }


def _find_pipeline_step(config: dict[str, Any], step_name: str) -> dict[str, Any]:
    for step_cfg in config.get("pipeline") or []:
        if step_cfg.get("step") == step_name:
            return step_cfg
    raise ValueError(f"Base config has no pipeline step {step_name!r}")


def _manifest_entry(
    cfg: dict[str, Any],
    *,
    path: Path,
    variant: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    metadata = dict(cfg.get("metadata") or {})
    entry = {
        "variant": variant["variant"],
        "slug": variant["slug"],
        "description": variant["description"],
        "config_path": str(path),
        "run_name": cfg["run"]["name"],
        "mode": mode,
        "hessian_aggregation": metadata.get("gptq_hessian_aggregation")
        or metadata.get("post_obr_gptq_hessian_aggregation"),
        "prune_score": metadata.get("obr_prune_score"),
    }
    if "obr" in cfg:
        obr_key = next(iter(cfg["obr"]))
        entry["obr_key"] = obr_key
        entry["data"] = cfg["obr"][obr_key]["data"]
    if "quantize" in cfg:
        quant_key = next(iter(cfg["quantize"]))
        entry["quantize_key"] = quant_key
        entry["data"] = cfg["quantize"][quant_key]["data"]
    return entry


if __name__ == "__main__":
    main()
