#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Write top-level manifest for Gemma4 E2B data v2.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--tokenizer-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    views_dir = args.output_root / "views"
    dist_proxy_dir = args.output_root / "dist_proxy"
    train_dir = args.output_root / "train"
    sources_dir = args.output_root / "sources"
    payload: dict[str, Any] = {
        "schema": "gemma4_e2b_data_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "tokenizer_model_id": args.tokenizer_id,
        "seed": args.seed,
        "policy": {
            "multiscale": False,
            "wikitext_in_default": False,
            "self_calibration": True,
            "random_real_token_chimera": True,
            "dist_proxy_baked_for": args.model_id,
        },
        "dist_proxy": _path_map(
            dist_proxy_dir,
            {
                "smoke": "smoke.jsonl",
                "smoke_meta": "smoke.meta.json",
                "standard": "standard.jsonl",
                "standard_meta": "standard.meta.json",
                "prod": "prod.jsonl",
                "prod_meta": "prod.meta.json",
            },
        ),
        "calibration": _path_map(
            views_dir,
            {
                "C_random256_5120": "C_random256_5120.jsonl",
                "C_random512_5120": "C_random512_5120.jsonl",
                "C_logdet256_5120": "C_logdet256_5120.jsonl",
                "pool": "U_pool_all_5120.jsonl",
                "report_json": "calibration_view_report.json",
                "report_md": "calibration_view_report.md",
            },
        ),
        "sources": {
            "bos_self_calib": _path_map(
                sources_dir / "bos_self_calib",
                {
                    "views": "B0_gemma_bos_self_calib_5120.jsonl",
                    "atoms": "gemma_bos_self_calib_atoms.jsonl",
                    "report_json": "bos_self_calibration_report.json",
                    "report_md": "bos_self_calibration_report.md",
                },
            ),
            "gpt55_multiturn": _path_map(
                sources_dir / "gpt55_multiturn",
                {
                    "cards": "cards/gemma4_multiturn_trace_cards.jsonl",
                    "candidates": "candidates/gemma4_multiturn_trace_candidates.jsonl",
                    "selection_report": "selected/gemma4_multiturn_trace_selection_report.json",
                    "views": "views/M0_gpt55_gemma4_multiturn_trace_only_5120.jsonl",
                    "report_json": "views/gemma4_multiturn_trace_calibration_view_report.json",
                    "report_md": "views/gemma4_multiturn_trace_calibration_view_report.md",
                },
            ),
        },
        "train": _path_map(
            train_dir,
            {
                "T_train4096_2048": "T_train4096_2048.jsonl",
                "T_val512_2048": "T_val512_2048.jsonl",
                "T_train1024_5120": "T_train1024_5120.jsonl",
                "T_val128_5120": "T_val128_5120.jsonl",
                "manifest": "train_view_manifest.json",
            },
        ),
    }
    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path)}, indent=2))
    return 0


def _path_map(root: Path, mapping: dict[str, str]) -> dict[str, str]:
    return {key: str(root / filename) for key, filename in mapping.items()}


if __name__ == "__main__":
    raise SystemExit(main())
