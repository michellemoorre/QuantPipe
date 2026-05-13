from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


BARTOWSKI_V5_URL = (
    "https://gist.githubusercontent.com/bartowski1182/"
    "82ae9b520227f57d79ba04add13d0d0d/raw/calibration_datav5.txt"
)


VARIANTS: dict[str, dict[str, Any]] = {
    "A0_old_bartowski": {
        "slug": "a0_old_bartowski22",
        "description": "Old production Bartowski loader, capped to 22 joined chunks.",
        "data": {
            "dataset": "text",
            "split": "train",
            "data_files": [BARTOWSKI_V5_URL],
            "n_samples": 22,
            "seq_len": 5120,
            "sample_mode": "joined_chunks",
            "format": "plain",
        },
    },
    "A1_bartowski_atomic_5120": {
        "slug": "a1_bartowski_atomic22",
        "description": "Bartowski atomic samples packed into 5120-token views.",
        "view_file": "A1_bartowski_atomic_5120.jsonl",
    },
    "A2_mlx_atomic_5120": {
        "slug": "a2_mlx_atomic22",
        "description": "MLX atomic samples packed into 5120-token views.",
        "view_file": "A2_mlx_atomic_5120.jsonl",
    },
    "A3_merged_exact_5120": {
        "slug": "a3_merged_exact22",
        "description": "Bartowski + MLX exact-dedup merged pool packed into 5120-token views.",
        "view_file": "A3_merged_exact_5120.jsonl",
    },
    "A4_merged_source_balanced_5120": {
        "slug": "a4_merged_balanced22",
        "description": "Exact-dedup merged pool packed as source-balanced 5120-token views.",
        "view_file": "A4_merged_source_balanced_5120.jsonl",
    },
    "A5_merged_exact_all_5120": {
        "slug": "a5_merged_exact_all",
        "description": "All exact-dedup Bartowski + MLX atomic data packed into 5120-token views.",
        "view_file": "A5_merged_exact_all_5120.jsonl",
        "n_samples": None,
    },
    "A6_merged_source_balanced_all_5120": {
        "slug": "a6_merged_balanced_all",
        "description": "All exact-dedup merged data packed separately by source into 5120-token views.",
        "view_file": "A6_merged_source_balanced_all_5120.jsonl",
        "n_samples": None,
    },
    "T0_gpt55_ifeval_prompt_only_5120": {
        "slug": "t0_gpt55_ifeval_prompt22",
        "description": "GPT-5.5 generated IFEval-like prompt-only traces rendered with the Gemma4 chat template.",
        "view_file": "T0_gpt55_ifeval_prompt_only_5120.jsonl",
    },
    "T1_a4_plus_gpt55_ifeval_prompt_only_5120": {
        "slug": "t1_a4_plus_gpt55_ifeval_prompt22",
        "description": "Mixed A4 calibration prior plus GPT-5.5 generated IFEval-like prompt-only traces.",
        "view_file": "T1_a4_plus_gpt55_ifeval_prompt_only_5120.jsonl",
    },
    "M0_gpt55_gemma4_multiturn_trace_only_5120": {
        "slug": "m0_gpt55_gemma4_multiturn_trace_only",
        "description": "Selected GPT-5.5 user-simulator / Gemma4 assistant short multi-turn traces.",
        "view_file": "M0_gpt55_gemma4_multiturn_trace_only_5120.jsonl",
        "n_samples": None,
    },
    "M1_a4_plus_gpt55_gemma4_multiturn_5120": {
        "slug": "m1_a4_plus_gpt55_gemma4_multiturn22",
        "description": "A4 calibration prior filled after selected Gemma4 short multi-turn trace windows.",
        "view_file": "M1_a4_plus_gpt55_gemma4_multiturn_5120.jsonl",
    },
    "M1_a4_plus_gpt55_gemma4_multiturn_multiscale_budget112640": {
        "slug": "m1_a4_plus_gpt55_gemma4_multiturn_ms112640",
        "description": (
            "A4 calibration prior plus selected Gemma4 short multi-turn traces, "
            "packed as 512/1024/2048/5120 multiscale views with a 112640-token budget."
        ),
        "view_file": "M1_a4_plus_gpt55_gemma4_multiturn_multiscale_budget112640.jsonl",
        "n_samples": None,
        "view_policy": "multiscale_budget112640",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build GPTQ distribution-proxy configs for calibration view variants."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path(
            "configs/gemma4_e4b/"
            "it_bf16_gptq_qep_ud_q4_k_xl_q5_to_q4_text_bartowski_v5_calib141x5120_gs64_dist_proxy_standard.yaml"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--view-dir",
        type=Path,
        default=Path("/workspace/logs/calibration-data/views_smoke"),
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Variant id, slug, short A0-A6 name, or all. Can be repeated.",
    )
    parser.add_argument("--n-samples", type=int, default=22)
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--eval-profile", default="ultrafast")
    parser.add_argument(
        "--run-prefix",
        default="gemma4_e4b_it_bf16_gptq_ud_q4_k_xl",
        help="Prefix for generated run names before _calib_<variant>.",
    )
    parser.add_argument(
        "--quant-key-prefix",
        default="gptq_ud_q4_k_xl",
        help="Prefix for generated quantize keys before _calib_<variant>.",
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
        default=None,
        help=(
            "Optional GPTQ Hessian aggregation override: token/uniform, maca, "
            "fisher_emp, fisher_true, fisher_true_mc, or fisher_emp_maca."
        ),
    )
    parser.add_argument("--fisher-clip-quantile", type=float)
    parser.add_argument("--fisher-mix-with-token", type=float)
    parser.add_argument("--fisher-mc-samples", type=int)
    parser.add_argument("--fisher-seed", type=int)
    parser.add_argument("--fisher-pareto-diagnostics", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional JSON manifest path. Defaults to output-dir/manifest.json.",
    )
    args = parser.parse_args()

    base_config = _load_yaml(args.base_config)
    selected = _select_variants(args.variant or ["all"])
    output_dir = args.output_dir or Path(
        f"/workspace/logs/calibration-data/eval_configs/gptq_{args.eval_profile}22"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    for variant_id in selected:
        variant = VARIANTS[variant_id]
        cfg = _build_config(
            base=base_config,
            variant_id=variant_id,
            variant=variant,
            view_dir=args.view_dir,
            n_samples=args.n_samples,
            ctx_len=args.ctx_len,
            eval_profile=args.eval_profile,
            run_prefix=args.run_prefix,
            quant_key_prefix=args.quant_key_prefix,
            hessian_aggregation=args.hessian_aggregation,
            fisher_clip_quantile=args.fisher_clip_quantile,
            fisher_mix_with_token=args.fisher_mix_with_token,
            fisher_mc_samples=args.fisher_mc_samples,
            fisher_seed=args.fisher_seed,
            fisher_pareto_diagnostics=args.fisher_pareto_diagnostics,
        )
        path = output_dir / f"{cfg['run']['name']}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        metadata = cfg.get("metadata") or {}
        manifest.append(
            {
                "variant": variant_id,
                "slug": variant["slug"],
                "description": variant["description"],
                "config_path": str(path),
                "run_name": cfg["run"]["name"],
                "hessian_aggregation": args.hessian_aggregation,
                "hessian_slug": metadata.get("gptq_hessian_slug"),
                "calibration_view_policy": metadata.get("calibration_view_policy"),
                "fisher": cfg["quantize"][next(iter(cfg["quantize"]))].get("gptq", {}).get("fisher"),
                "data": cfg["quantize"][next(iter(cfg["quantize"]))]["data"],
            }
        )
        print(path)

    manifest_path = args.manifest or (output_dir / "manifest.json")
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
        aliases.setdefault(variant_id.split("_", 1)[0].lower(), variant_id)
    aliases["m1_ms"] = "M1_a4_plus_gpt55_gemma4_multiturn_multiscale_budget112640"
    aliases["m1_multiscale"] = "M1_a4_plus_gpt55_gemma4_multiturn_multiscale_budget112640"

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
    variant: dict[str, Any],
    view_dir: Path,
    n_samples: int,
    ctx_len: int,
    eval_profile: str,
    run_prefix: str,
    quant_key_prefix: str,
    hessian_aggregation: str | None,
    fisher_clip_quantile: float | None,
    fisher_mix_with_token: float | None,
    fisher_mc_samples: int | None,
    fisher_seed: int | None,
    fisher_pareto_diagnostics: bool,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    slug = variant["slug"]
    eval_key = f"dist_proxy_{eval_profile}"
    hessian_slug = _hessian_slug(
        hessian_aggregation,
        fisher_clip_quantile=fisher_clip_quantile,
        fisher_mix_with_token=fisher_mix_with_token,
    )
    suffix = "" if hessian_slug is None else f"_{hessian_slug}"
    run_name = f"{run_prefix}_calib_{slug}{suffix}_dist_proxy_{eval_profile}"
    quant_key = f"{quant_key_prefix}_calib_{slug}{suffix}"

    cfg["run"]["name"] = run_name
    cfg["pipeline"][1]["name"] = quant_key
    cfg["pipeline"][1]["use"] = quant_key
    cfg["pipeline"][2]["use"] = eval_key

    old_quant_key = next(iter(cfg["quantize"]))
    quant_cfg = cfg["quantize"][old_quant_key]
    if hessian_aggregation is not None:
        gptq_cfg = dict(quant_cfg.get("gptq") or {})
        gptq_cfg["hessian_aggregation"] = hessian_aggregation
        fisher_cfg = _fisher_config(
            hessian_aggregation,
            clip_quantile=fisher_clip_quantile,
            mix_with_token=fisher_mix_with_token,
            mc_samples=fisher_mc_samples,
            seed=fisher_seed,
            pareto_diagnostics=fisher_pareto_diagnostics,
        )
        if fisher_cfg:
            gptq_cfg["fisher"] = fisher_cfg
        quant_cfg["gptq"] = gptq_cfg
    quant_cfg["data"] = _data_config(
        variant=variant,
        view_dir=view_dir,
        n_samples=n_samples,
        ctx_len=ctx_len,
    )
    cfg["quantize"] = {quant_key: quant_cfg}

    old_eval_key = next(iter(cfg["eval"]))
    eval_cfg = cfg["eval"][old_eval_key]
    eval_cfg["profile"] = eval_profile
    cfg["eval"] = {eval_key: eval_cfg}

    metadata = dict(cfg.get("metadata") or {})
    metadata["calibration_view_variant"] = variant_id
    metadata["calibration_view_description"] = variant["description"]
    metadata["calibration_view_policy"] = variant.get("view_policy", "fixed5120")
    if hessian_aggregation is not None:
        metadata["gptq_hessian_aggregation"] = hessian_aggregation
        metadata["gptq_hessian_slug"] = hessian_slug
    cfg["metadata"] = metadata
    return cfg


def _data_config(
    *,
    variant: dict[str, Any],
    view_dir: Path,
    n_samples: int,
    ctx_len: int,
) -> dict[str, Any]:
    if "data" in variant:
        data = copy.deepcopy(variant["data"])
        data["n_samples"] = n_samples
        data["seq_len"] = ctx_len
        return data

    return {
        "dataset": "json",
        "split": "train",
        "data_files": str(view_dir / variant["view_file"]),
        "n_samples": variant.get("n_samples", n_samples),
        "seq_len": ctx_len,
        "sample_mode": "row_views",
        "format": "plain",
    }


def _hessian_slug(
    hessian_aggregation: str | None,
    *,
    fisher_clip_quantile: float | None,
    fisher_mix_with_token: float | None,
) -> str | None:
    if hessian_aggregation is None:
        return None
    value = hessian_aggregation.lower().replace("-", "_")
    aliases = {
        "uniform": "token",
        "sample_mean": "maca",
        "length_normalized": "maca",
        "predictive_variance_scalar": "predvar_scalar",
        "fisher_true": "predvar_scalar",
        "fisher_true_mc": "true_mc",
        "fisher_emp": "emp",
        "fisher_emp_maca": "emp_maca",
    }
    slug = aliases.get(value, value)
    if value in {"fisher_true_mc", "fisher_emp", "fisher_emp_maca"}:
        if fisher_clip_quantile is not None:
            slug += f"_clip{_compact_number(fisher_clip_quantile)}"
        if fisher_mix_with_token is not None:
            slug += f"_mix{_compact_number(fisher_mix_with_token)}"
    return slug


def _fisher_config(
    hessian_aggregation: str | None,
    *,
    clip_quantile: float | None,
    mix_with_token: float | None,
    mc_samples: int | None,
    seed: int | None,
    pareto_diagnostics: bool,
) -> dict[str, Any]:
    if hessian_aggregation is None:
        return {}
    value = hessian_aggregation.lower().replace("-", "_")
    if value not in {"fisher_emp", "fisher_true_mc", "fisher_emp_maca"}:
        return {}
    cfg: dict[str, Any] = {"diagnostics": True}
    if clip_quantile is not None:
        cfg["clip_quantile"] = clip_quantile
    if mix_with_token is not None:
        cfg["mix_with_token"] = mix_with_token
    if mc_samples is not None:
        cfg["mc_samples"] = mc_samples
    if seed is not None:
        cfg["seed"] = seed
    if pareto_diagnostics:
        cfg["pareto_diagnostics"] = True
    return cfg


def _compact_number(value: float) -> str:
    text = f"{value:g}"
    if "." not in text:
        return text
    return text.replace(".", "p")


if __name__ == "__main__":
    main()
