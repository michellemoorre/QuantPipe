#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.data.views import CalibrationView, build_unpacked_calibration_views  # noqa: E402
from scripts.build_calibration_packed_per_scale_views import _load_token_codec, _parse_scales  # noqa: E402


DEFAULT_SCALES = "5120:22,2048:55,1024:110"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build un-packed atomic calibration views for unpacked per-scale diagnostics."
    )
    parser.add_argument("--atomic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--scales", default=DEFAULT_SCALES)
    parser.add_argument(
        "--selection-policy",
        choices=["even_spread", "source_order", "longest"],
        default="even_spread",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = _load_token_codec(args.tokenizer)
    scales = _parse_scales(args.scales)
    atoms_by_variant = {
        "A1_bartowski_atomic_unpacked": _read_jsonl(args.atomic_dir / "bartowski_atomic.jsonl"),
        "A2_mlx_atomic_unpacked": _read_jsonl(args.atomic_dir / "mlx_atomic.jsonl"),
    }

    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": args.tokenizer,
        "view_policy": "unpacked_atomic_or_slice",
        "selection_policy": args.selection_policy,
        "scales": {},
    }
    for ctx_len, max_windows in scales:
        scale_dir = args.output_dir / f"ctx{ctx_len}"
        scale_dir.mkdir(parents=True, exist_ok=True)
        scale_summary: dict[str, Any] = {
            "ctx_len": ctx_len,
            "max_windows": max_windows,
            "variants": {},
        }
        for base_id, atoms in atoms_by_variant.items():
            variant_id = f"{base_id}_{ctx_len}"
            result = build_unpacked_calibration_views(
                atoms,
                view_prefix=variant_id,
                ctx_len=ctx_len,
                token_counter=codec.count,
                token_slicer=codec.slice_text,
                max_windows=max_windows,
                selection_policy=args.selection_policy,
            )
            path = scale_dir / f"{variant_id}.jsonl"
            _write_views(path, result.views)
            scale_summary["variants"][variant_id] = {
                "artifact": str(path),
                **result.summary,
            }
        summary["scales"][str(ctx_len)] = scale_summary

    (args.output_dir / "unpacked_per_scale_view_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "unpacked_per_scale_view_report.md").write_text(
        _render_report(summary),
        encoding="utf-8",
    )
    print(json.dumps(summary["scales"], ensure_ascii=False, indent=2))
    return 0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_views(path: Path, views: list[CalibrationView]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for view in views:
            handle.write(json.dumps(view.to_json_dict(), ensure_ascii=False) + "\n")


def _render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Unpacked Per-Scale Calibration View Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Tokenizer: `{summary['tokenizer']}`",
        f"- View policy: `{summary['view_policy']}`",
        f"- Selection policy: `{summary['selection_policy']}`",
        "",
        "| ctx | variant | views | candidates | atomic refs | token p50 | token p90 | token max | fill p50 | fill <0.85 | artifact |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ctx_len, scale in summary["scales"].items():
        for variant_id, payload in scale["variants"].items():
            lines.append(
                f"| {ctx_len} | {variant_id} | {payload['view_count']} | "
                f"{payload['candidate_views']} | {payload['atomic_refs']} | "
                f"{payload['token_p50']} | {payload['token_p90']} | {payload['token_max']} | "
                f"{payload['fill_p50']} | {payload['fill_below_0_85']} | "
                f"`{payload['artifact']}` |"
            )
    lines.append("")
    lines.append("Each view is one atomic sample or one prefix/middle/suffix slice of a long atomic sample.")
    lines.append("There is no packing and no synthetic cross-sample separator in this view layer.")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
