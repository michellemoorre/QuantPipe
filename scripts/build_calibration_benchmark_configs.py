#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


DIST_PROXY_SUFFIXES = (
    "_dist_proxy_ultrafast",
    "_dist_proxy_fast",
    "_dist_proxy_standard",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build fixed IFEval + MMLU-Pro benchmark configs from existing "
            "calibration KL configs, preserving their quantization/data setup."
        )
    )
    parser.add_argument(
        "--source-config",
        action="append",
        type=Path,
        required=True,
        help="Existing distribution-proxy config to convert. Can be repeated.",
    )
    parser.add_argument(
        "--template-config",
        type=Path,
        default=Path(
            "configs/gemma4_e4b/"
            "it_bf16_gptq_qep_ud_q4_k_xl_q5_to_q4_text_bartowski_v5_"
            "calib141x5120_gs64_ifeval_mmlu_pro_lm_eval_full_fixed.yaml"
        ),
        help="Config whose eval pipeline/eval blocks define the benchmark protocol.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--run-suffix",
        default="ifeval_mmlu_pro_lm_eval_full_fixed",
        help="Suffix appended to the source run name after dropping dist_proxy suffix.",
    )
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    template = _load_yaml(args.template_config)
    eval_steps = [
        copy.deepcopy(step)
        for step in template.get("pipeline", [])
        if isinstance(step, dict) and step.get("step") == "eval"
    ]
    if not eval_steps:
        raise ValueError(f"Template {args.template_config} has no eval pipeline steps")
    template_eval = copy.deepcopy(template.get("eval") or {})
    if not template_eval:
        raise ValueError(f"Template {args.template_config} has no eval config")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for source_path in args.source_config:
        source = _load_yaml(source_path)
        cfg = _build_benchmark_config(
            source=source,
            source_path=source_path,
            eval_steps=eval_steps,
            template_eval=template_eval,
            run_suffix=args.run_suffix,
        )
        output_path = args.output_dir / f"{cfg['run']['name']}.yaml"
        output_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        quant_key = next(iter(cfg.get("quantize") or {}), None)
        quant_cfg = cfg.get("quantize", {}).get(quant_key, {}) if quant_key else {}
        gptq_cfg = quant_cfg.get("gptq") or {}
        metadata = cfg.get("metadata") or {}
        manifest.append(
            {
                "config_path": str(output_path),
                "run_name": cfg["run"]["name"],
                "source_config_path": str(source_path),
                "source_run_name": source.get("run", {}).get("name"),
                "calibration_view_variant": metadata.get("calibration_view_variant"),
                "calibration_view_policy": metadata.get("calibration_view_policy"),
                "hessian_aggregation": metadata.get("gptq_hessian_aggregation")
                or gptq_cfg.get("hessian_aggregation"),
                "data": quant_cfg.get("data"),
            }
        )
        print(output_path)

    manifest_path = args.manifest or (args.output_dir / "manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in {path}")
    return loaded


def _build_benchmark_config(
    *,
    source: dict[str, Any],
    source_path: Path,
    eval_steps: list[dict[str, Any]],
    template_eval: dict[str, Any],
    run_suffix: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(source)
    source_run_name = str(source.get("run", {}).get("name") or source_path.stem)
    cfg.setdefault("run", {})["name"] = f"{_drop_dist_proxy_suffix(source_run_name)}_{run_suffix}"

    non_eval_steps = [
        copy.deepcopy(step)
        for step in cfg.get("pipeline", [])
        if not (isinstance(step, dict) and step.get("step") == "eval")
    ]
    if not non_eval_steps:
        raise ValueError(f"Source {source_path} has no non-eval pipeline steps")
    cfg["pipeline"] = non_eval_steps + copy.deepcopy(eval_steps)
    cfg["eval"] = copy.deepcopy(template_eval)

    metadata = dict(cfg.get("metadata") or {})
    metadata["benchmark_protocol"] = run_suffix
    metadata["benchmark_source_config"] = str(source_path)
    metadata["benchmark_source_run"] = source_run_name
    cfg["metadata"] = metadata
    return cfg


def _drop_dist_proxy_suffix(run_name: str) -> str:
    for suffix in DIST_PROXY_SUFFIXES:
        if run_name.endswith(suffix):
            return run_name[: -len(suffix)]
    return run_name


if __name__ == "__main__":
    main()
