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

from pipeline.data.views import (  # noqa: E402
    CalibrationView,
    ViewBuildResult,
    build_calibration_views,
    build_source_balanced_views,
)


BARTOWSKI_V5_URL = (
    "https://gist.githubusercontent.com/bartowski1182/"
    "82ae9b520227f57d79ba04add13d0d0d/raw/"
    "calibration_datav5.txt"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build packed/sliced calibration view JSONL files from atomic JSONL."
    )
    parser.add_argument("--atomic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--max-windows", type=int, default=22)
    parser.add_argument(
        "--include-all-data",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also build uncapped merged exact/source-separated views over all available atomic data.",
    )
    parser.add_argument("--separator", default="\n\n")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = _load_token_codec(args.tokenizer)

    bartowski = _read_jsonl(args.atomic_dir / "bartowski_atomic.jsonl")
    mlx = _read_jsonl(args.atomic_dir / "mlx_atomic.jsonl")
    merged = _read_jsonl(args.atomic_dir / "merged_dedup_atomic.jsonl")

    variants: list[tuple[str, Path, ViewBuildResult]] = []
    variant_specs = [
        ("A1_bartowski_atomic_5120", bartowski),
        ("A2_mlx_atomic_5120", mlx),
        ("A3_merged_exact_5120", merged),
    ]
    for variant_id, atoms in variant_specs:
        result = build_calibration_views(
            atoms,
            view_prefix=variant_id,
            ctx_len=args.ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=args.separator,
            max_windows=args.max_windows,
        )
        path = args.output_dir / f"{variant_id}.jsonl"
        _write_views(path, result.views)
        variants.append((variant_id, path, result))

    balanced_id = "A4_merged_source_balanced_5120"
    balanced = build_source_balanced_views(
        merged,
        view_prefix=balanced_id,
        ctx_len=args.ctx_len,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        separator=args.separator,
        max_windows=args.max_windows,
    )
    balanced_path = args.output_dir / f"{balanced_id}.jsonl"
    _write_views(balanced_path, balanced.views)
    variants.append((balanced_id, balanced_path, balanced))

    if args.include_all_data:
        all_exact_id = "A5_merged_exact_all_5120"
        all_exact = build_calibration_views(
            merged,
            view_prefix=all_exact_id,
            ctx_len=args.ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=args.separator,
            max_windows=None,
        )
        all_exact_path = args.output_dir / f"{all_exact_id}.jsonl"
        _write_views(all_exact_path, all_exact.views)
        variants.append((all_exact_id, all_exact_path, all_exact))

        all_balanced_id = "A6_merged_source_balanced_all_5120"
        all_balanced = build_source_balanced_views(
            merged,
            view_prefix=all_balanced_id,
            ctx_len=args.ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=args.separator,
            max_windows=None,
        )
        all_balanced_path = args.output_dir / f"{all_balanced_id}.jsonl"
        _write_views(all_balanced_path, all_balanced.views)
        variants.append((all_balanced_id, all_balanced_path, all_balanced))

    a0_path = args.output_dir / "A0_old_bartowski_5120_data_config.json"
    a0_payload = _old_bartowski_data_config(
        ctx_len=args.ctx_len,
        max_windows=args.max_windows,
    )
    a0_path.write_text(
        json.dumps(a0_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": args.tokenizer,
        "ctx_len": args.ctx_len,
        "max_windows": args.max_windows,
        "separator_repr": repr(args.separator),
        "variants": {
            "A0_old_bartowski": {
                "artifact": str(a0_path),
                "type": "production_loader_baseline",
                **a0_payload,
            },
            **{
                variant_id: {
                    "artifact": str(path),
                    **result.summary,
                }
                for variant_id, path, result in variants
            },
        },
    }
    report_json = args.output_dir / "calibration_view_report.json"
    report_md = args.output_dir / "calibration_view_report.md"
    report_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_md.write_text(_render_report(summary), encoding="utf-8")

    print(json.dumps(summary["variants"], ensure_ascii=False, indent=2))
    return 0


class _TokenCodec:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def count(self, text: str) -> int:
        encoded = self.tokenizer(text, add_special_tokens=False)
        return len(encoded["input_ids"])

    def slice_text(self, text: str, start: int, end: int) -> str:
        encoded = self.tokenizer(text, add_special_tokens=False)
        input_ids = encoded["input_ids"][start:end]
        return self.tokenizer.decode(input_ids, skip_special_tokens=False)


def _load_token_codec(tokenizer_id: str) -> _TokenCodec:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    tokenizer = _load_hf_auto_tokenizer(tokenizer_id, token=token)
    if tokenizer is None:
        tokenizer = _load_tokenizer_json(tokenizer_id, token=token)
    return _TokenCodec(tokenizer)


def _load_hf_auto_tokenizer(tokenizer_id: str, *, token: str | None) -> object | None:
    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = None
    try:
        processor = AutoProcessor.from_pretrained(tokenizer_id, token=token)
        tokenizer = getattr(processor, "tokenizer", None)
    except Exception:
        tokenizer = None
    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token)
        except Exception as exc:
            if "PyPreTokenizerTypeWrapper" not in str(exc):
                return None
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_id,
                    token=token,
                    use_fast=False,
                )
            except Exception:
                return None
    return tokenizer


def _load_tokenizer_json(tokenizer_id: str, *, token: str | None) -> object:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer_path = hf_hub_download(
        repo_id=tokenizer_id,
        filename="tokenizer.json",
        token=token,
    )
    tokenizer = Tokenizer.from_file(tokenizer_path)
    return _TokenizerJsonAdapter(tokenizer)


class _TokenizerJsonAdapter:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {
            "input_ids": self.tokenizer.encode(
                text,
                add_special_tokens=add_special_tokens,
            ).ids
        }

    def decode(self, input_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(
            input_ids,
            skip_special_tokens=skip_special_tokens,
        )


def _old_bartowski_data_config(*, ctx_len: int, max_windows: int) -> dict[str, object]:
    return {
        "data": {
            "dataset": "text",
            "split": "train",
            "data_files": [BARTOWSKI_V5_URL],
            "n_samples": max_windows,
            "seq_len": ctx_len,
            "sample_mode": "joined_chunks",
            "format": "plain",
        },
        "notes": [
            "A0 intentionally preserves the old production loader path.",
            "n_samples is capped for smoke parity with A1-A4.",
        ],
    }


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
        "# Calibration View Smoke Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Tokenizer: `{summary['tokenizer']}`",
        f"- Context length: `{summary['ctx_len']}`",
        f"- Max windows per smoke variant: `{summary['max_windows']}`",
        f"- Separator: `{summary['separator_repr']}`",
        "",
        "## Variants",
        "",
        "| variant | views | token p50 | token p90 | token max | fill p50 | fill <0.85 | source counts | artifact |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for variant_id, payload in summary["variants"].items():
        if variant_id == "A0_old_bartowski":
            lines.append(
                "| A0_old_bartowski |  |  |  |  |  |  | "
                "`production joined_chunks` | "
                f"`{payload['artifact']}` |"
            )
            continue
        lines.append(
            f"| {variant_id} | {payload['view_count']} | "
            f"{payload['token_p50']} | {payload['token_p90']} | {payload['token_max']} | "
            f"{payload['fill_p50']} | {payload['fill_below_0_85']} | "
            f"`{json.dumps(payload['source_counts'], ensure_ascii=False)}` | "
            f"`{payload['artifact']}` |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
