#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.gemma4_modules import (
    PLE_PROTECTED_PATTERNS,
    projection_patterns_for_obr_profile,
)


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
    parser.add_argument("--obr-sparsity-ratio", type=float, default=None)
    parser.add_argument("--obr-prune-n", type=int, default=None)
    parser.add_argument("--obr-prune-m", type=int, default=None)
    parser.add_argument("--obr-backend-name", default=None)
    parser.add_argument(
        "--obr-w-symmetric",
        choices=["true", "false"],
        default=None,
        help="Override OBR compression.w_symmetric before applying any weight schedule.",
    )
    parser.add_argument(
        "--obr-qep-alpha",
        type=float,
        default=None,
        help="Override OBR compression.qep_alpha.",
    )
    parser.add_argument(
        "--obr-apply-weight-schedule",
        action="store_true",
        help=(
            "Deprecated compatibility flag. OBR configs now carry weight_schedule "
            "directly when a schedule is available for the target profile."
        ),
    )
    parser.add_argument(
        "--obr-no-weight-schedule",
        action="store_true",
        help=(
            "Do not attach the schedule override to the OBR step. The schedule is "
            "still applied to post-OBR quantization and relaxed for excluded modules."
        ),
    )
    parser.add_argument(
        "--obr-only",
        action="store_true",
        help="Generate an OBR-only recipe with no post-OBR quantize step.",
    )
    parser.add_argument(
        "--obr-target-profile",
        choices=[
            "base",
            "all_layer_proj_except_embed_ple",
            "all_layer_proj_except_down_embed_ple",
        ],
        default="base",
        help=(
            "OBR target override. all_layer_proj_except_embed_ple prunes every "
            "decoder projection module and leaves token embeddings plus PLE-style "
            "modules for the post-OBR quantization/protection path. "
            "all_layer_proj_except_down_embed_ple is the same, but leaves "
            "mlp.down_proj to the post-OBR quantizer."
        ),
    )
    parser.add_argument("--weight-schedule-json", type=Path, default=None)
    parser.add_argument("--weight-schedule-tag", default=None)
    parser.add_argument(
        "--force-weight-schedule-symmetric",
        action="store_true",
        help=(
            "Preserve schedule bit/group assignments, but force all schedule "
            "weight specs to symmetric quantization."
        ),
    )
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    base_config = _load_yaml(args.base_config or _default_base(args.mode))
    variants = _load_variants(args.variant_manifest)
    selected = _select_variants(variants, args.variant or ["all"])
    schedule_override = (
        _load_weight_schedule_json(
            args.weight_schedule_json,
            tag=args.weight_schedule_tag,
            force_symmetric=bool(args.force_weight_schedule_symmetric),
        )
        if args.weight_schedule_json
        else None
    )
    schedule_tag = (
        _slugify(args.weight_schedule_tag or args.weight_schedule_json.stem)
        if args.weight_schedule_json
        else None
    )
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
                schedule_override=schedule_override,
                schedule_tag=schedule_tag,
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
                obr_sparsity_ratio=args.obr_sparsity_ratio,
                obr_prune_n=args.obr_prune_n,
                obr_prune_m=args.obr_prune_m,
                obr_target_profile=args.obr_target_profile,
                obr_backend_name=args.obr_backend_name,
                obr_w_symmetric=args.obr_w_symmetric,
                obr_qep_alpha=args.obr_qep_alpha,
                obr_apply_weight_schedule=bool(args.obr_apply_weight_schedule),
                obr_no_weight_schedule=bool(args.obr_no_weight_schedule),
                obr_only=bool(args.obr_only),
                schedule_override=schedule_override,
                schedule_tag=schedule_tag,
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
    schedule_override: dict[str, Any] | None,
    schedule_tag: str | None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    slug = str(variant["slug"])
    eval_key = f"dist_proxy_{eval_profile}"
    schedule_part = f"_{schedule_tag}" if schedule_tag else ""
    run_name = f"{run_prefix}{schedule_part}_calib_{slug}_dist_proxy_{eval_profile}"
    quant_key = f"{quant_key_prefix}{schedule_part}_{hessian_aggregation}_calib_{slug}"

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
    if schedule_override is not None:
        quant_cfg["weight_schedule"] = copy.deepcopy(schedule_override)
        _apply_schedule_default_to_weights(quant_cfg, schedule_override)
    quant_cfg["data"] = _data_config(variant=variant, view_dir=view_dir, ctx_len=ctx_len)
    cfg["quantize"] = {quant_key: quant_cfg}

    old_eval_key = next(iter(cfg["eval"]))
    eval_cfg = cfg["eval"][old_eval_key]
    eval_cfg["profile"] = eval_profile
    cfg["eval"] = {eval_key: eval_cfg}

    metadata = dict(cfg.get("metadata") or {})
    metadata.update(_variant_metadata(variant))
    metadata["gptq_hessian_aggregation"] = hessian_aggregation
    if schedule_tag:
        metadata["weight_schedule_tag"] = schedule_tag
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
    obr_sparsity_ratio: float | None,
    obr_prune_n: int | None,
    obr_prune_m: int | None,
    obr_target_profile: str,
    obr_backend_name: str | None,
    obr_w_symmetric: str | None,
    obr_qep_alpha: float | None,
    obr_apply_weight_schedule: bool,
    obr_no_weight_schedule: bool,
    obr_only: bool,
    schedule_override: dict[str, Any] | None,
    schedule_tag: str | None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    if obr_only:
        cfg["pipeline"] = [
            step for step in (cfg.get("pipeline") or []) if step.get("step") != "quantize"
        ]
        cfg.pop("quantize", None)
    slug = str(variant["slug"])
    eval_key = f"dist_proxy_{eval_profile}"
    schedule_part = f"_{schedule_tag}" if schedule_tag else ""
    run_name = f"{run_prefix}{schedule_part}_{prune_score}_{hessian_aggregation}_calib_{slug}_dist_proxy_{eval_profile}"
    obr_key = f"{obr_key_prefix}_{prune_score}_{slug}"
    quant_key = f"{quant_key_prefix}{schedule_part}_{hessian_aggregation}_{slug}"
    data_cfg = _data_config(variant=variant, view_dir=view_dir, ctx_len=ctx_len)

    cfg["run"]["name"] = run_name
    obr_step = _find_pipeline_step(cfg, "obr")
    obr_step["name"] = obr_key
    obr_step["use"] = obr_key
    quant_step = _find_pipeline_step_optional(cfg, "quantize")
    if quant_step is not None:
        quant_step["name"] = quant_key
        quant_step["use"] = quant_key
    eval_step = _find_pipeline_step(cfg, "eval")
    eval_step["use"] = eval_key

    old_obr_key = next(iter(cfg["obr"]))
    obr_cfg = cfg["obr"][old_obr_key]
    obr_cfg["data"] = copy.deepcopy(data_cfg)
    quant_cfg = None
    if isinstance(cfg.get("quantize"), dict) and cfg["quantize"]:
        old_quant_key = next(iter(cfg["quantize"]))
        quant_cfg = cfg["quantize"][old_quant_key]
    compression_cfg = dict(obr_cfg.get("compression") or {})
    compression_cfg["prune_score"] = prune_score
    if obr_sparsity_ratio is not None:
        compression_cfg["sparsity_ratio"] = float(obr_sparsity_ratio)
    if obr_prune_n is not None:
        compression_cfg["prune_n"] = int(obr_prune_n)
    if obr_prune_m is not None:
        compression_cfg["prune_m"] = int(obr_prune_m)
    if obr_w_symmetric is not None:
        compression_cfg["w_symmetric"] = obr_w_symmetric == "true"
    if obr_qep_alpha is not None:
        compression_cfg["qep_alpha"] = float(obr_qep_alpha)
    obr_cfg["compression"] = compression_cfg
    if obr_backend_name:
        backend_cfg = dict(obr_cfg.get("backend") or {})
        backend_cfg["name"] = obr_backend_name
        obr_cfg["backend"] = backend_cfg
    cfg["obr"] = {obr_key: obr_cfg}

    if quant_cfg is not None:
        gptq_cfg = dict(quant_cfg.get("gptq") or {})
        gptq_cfg["hessian_aggregation"] = hessian_aggregation
        quant_cfg["gptq"] = gptq_cfg
        if schedule_override is not None:
            quant_cfg["weight_schedule"] = copy.deepcopy(schedule_override)
            _apply_schedule_default_to_weights(quant_cfg, schedule_override)
        quant_cfg["data"] = copy.deepcopy(data_cfg)
    if obr_target_profile != "base":
        _apply_obr_target_profile(
            profile=obr_target_profile,
            obr_cfg=obr_cfg,
            quant_cfg=quant_cfg,
        )
    schedule_for_obr = schedule_override or (quant_cfg.get("weight_schedule") if quant_cfg is not None else None)
    if (
        not obr_no_weight_schedule
        and isinstance(schedule_for_obr, dict)
        and (obr_target_profile != "base" or obr_apply_weight_schedule)
    ):
        obr_cfg["weight_schedule"] = _relax_weight_schedule_matches(schedule_for_obr)
    elif obr_apply_weight_schedule and not obr_no_weight_schedule:
        raise ValueError(
            "--obr-apply-weight-schedule requires either --weight-schedule-json "
            "or a weight_schedule in the base quantize config"
        )
    if quant_cfg is not None:
        cfg["quantize"] = {quant_key: quant_cfg}

    old_eval_key = next(iter(cfg["eval"]))
    eval_cfg = cfg["eval"][old_eval_key]
    eval_cfg["profile"] = eval_profile
    cfg["eval"] = {eval_key: eval_cfg}

    metadata = dict(cfg.get("metadata") or {})
    metadata.update(_variant_metadata(variant))
    metadata["obr_prune_score"] = prune_score
    if obr_sparsity_ratio is not None:
        metadata["obr_sparsity_ratio"] = float(obr_sparsity_ratio)
    if obr_prune_n is not None:
        metadata["obr_prune_n"] = int(obr_prune_n)
    if obr_prune_m is not None:
        metadata["obr_prune_m"] = int(obr_prune_m)
    metadata["obr_target_profile"] = obr_target_profile
    if obr_backend_name:
        metadata["obr_backend_name"] = obr_backend_name
    if obr_w_symmetric is not None:
        metadata["obr_w_symmetric"] = obr_w_symmetric == "true"
    if obr_qep_alpha is not None:
        metadata["obr_qep_alpha"] = float(obr_qep_alpha)
    if isinstance(obr_cfg.get("weight_schedule"), dict):
        metadata["obr_applies_weight_schedule"] = True
    if obr_no_weight_schedule:
        metadata["obr_weight_schedule_disabled"] = True
    if obr_only:
        metadata["obr_only"] = True
        metadata["obr_hessian_aggregation"] = hessian_aggregation
    else:
        metadata["post_obr_gptq_hessian_aggregation"] = hessian_aggregation
    if schedule_tag:
        metadata["weight_schedule_tag"] = schedule_tag
    cfg["metadata"] = metadata
    return cfg


def _relax_weight_schedule_matches(schedule_cfg: dict[str, Any]) -> dict[str, Any]:
    schedule = copy.deepcopy(schedule_cfg)
    schedule["variant"] = f"{schedule.get('variant', 'schedule')}_obr_subset"
    for group in schedule.get("groups") or []:
        if isinstance(group, dict):
            match = dict(group.get("match") or {})
            match["allow_empty"] = True
            match["allow_missing"] = True
            group["match"] = match
    return schedule


def _apply_schedule_default_to_weights(
    quant_cfg: dict[str, Any],
    schedule_cfg: dict[str, Any],
) -> None:
    default_weights = ((schedule_cfg.get("default") or {}).get("weights") or {})
    if not isinstance(default_weights, dict):
        return
    weights_cfg = dict(quant_cfg.get("weights") or {})
    for key in ("type", "n_bit", "symmetric", "granularity"):
        if key in default_weights:
            weights_cfg[key] = copy.deepcopy(default_weights[key])
    quant_cfg["weights"] = weights_cfg


def _apply_obr_target_profile(
    *,
    profile: str,
    obr_cfg: dict[str, Any],
    quant_cfg: dict[str, Any] | None,
) -> None:
    obr_projection_patterns = list(projection_patterns_for_obr_profile(profile))

    obr_cfg["include_module_patterns"] = list(obr_projection_patterns)
    obr_cfg["exclude_module_patterns"] = list(PLE_PROTECTED_PATTERNS)
    obr_cfg["protected_module_patterns"] = list(PLE_PROTECTED_PATTERNS)
    obr_cfg["require_protected_module_match"] = True
    obr_execution = dict(obr_cfg.get("execution") or {})
    obr_execution["groups"] = [0, 1, 2, 3]
    obr_cfg["execution"] = obr_execution

    if quant_cfg is not None:
        quant_cfg["exclude_module_patterns"] = [
            *obr_projection_patterns,
            *PLE_PROTECTED_PATTERNS,
        ]
        quant_cfg["protected_module_patterns"] = list(PLE_PROTECTED_PATTERNS)
        quant_cfg["require_protected_module_match"] = True

        schedule_cfg = quant_cfg.get("weight_schedule")
        if isinstance(schedule_cfg, dict):
            schedule_cfg = copy.deepcopy(schedule_cfg)
            schedule_cfg["variant"] = f"{schedule_cfg.get('variant', 'schedule')}_{profile}"
            for group in schedule_cfg.get("groups") or []:
                if isinstance(group, dict):
                    match = dict(group.get("match") or {})
                    match["allow_empty"] = True
                    match["allow_missing"] = True
                    group["match"] = match
            quant_cfg["weight_schedule"] = schedule_cfg


def _load_weight_schedule_json(
    path: Path,
    *,
    tag: str | None,
    force_symmetric: bool = False,
) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    modules = loaded.get("modules") if isinstance(loaded, dict) else None
    if not isinstance(modules, dict):
        raise ValueError(f"Expected {{'modules': {{...}}}} in {path}")

    default_symmetric = True if force_symmetric else False
    grouped: dict[tuple[int, bool, int], list[str]] = {}
    for module_name, spec in modules.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid schedule entry for {module_name}: {spec!r}")
        n_bit = int(spec["n_bit"])
        symmetric = True if force_symmetric else bool(spec.get("symmetric", False))
        group_size = int(spec.get("group_size", 64))
        grouped.setdefault((n_bit, symmetric, group_size), []).append(str(module_name))

    groups: list[dict[str, Any]] = []
    for (n_bit, symmetric, group_size), module_names in sorted(grouped.items()):
        if n_bit == 4 and symmetric == default_symmetric and group_size == 64:
            continue
        groups.append(
            {
                "name": f"{_slugify(tag or path.stem)}_w{n_bit}_g{group_size}",
                "weights": {
                    "n_bit": n_bit,
                    "symmetric": symmetric,
                    "granularity": {
                        "type": "block",
                        "axis": 0,
                        "block_size": group_size,
                    },
                },
                "match": {
                    "patterns": sorted(module_names),
                },
            }
        )

    return {
        "source": "json",
        "file": str(path),
        "variant": _slugify(tag or path.stem),
        "default": {
            "weights": {
                "n_bit": 4,
                "symmetric": default_symmetric,
                "granularity": {
                    "type": "block",
                    "axis": 0,
                    "block_size": 64,
                },
            }
        },
        "groups": groups,
    }


def _slugify(value: str) -> str:
    result = []
    for char in value.lower():
        if char.isalnum():
            result.append(char)
        elif result and result[-1] != "_":
            result.append("_")
    return "".join(result).strip("_")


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


def _find_pipeline_step_optional(config: dict[str, Any], step_name: str) -> dict[str, Any] | None:
    for step_cfg in config.get("pipeline") or []:
        if step_cfg.get("step") == step_name:
            return step_cfg
    return None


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
        or metadata.get("post_obr_gptq_hessian_aggregation")
        or metadata.get("obr_hessian_aggregation"),
        "prune_score": metadata.get("obr_prune_score"),
        "obr_sparsity_ratio": metadata.get("obr_sparsity_ratio"),
        "obr_prune_n": metadata.get("obr_prune_n"),
        "obr_prune_m": metadata.get("obr_prune_m"),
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
