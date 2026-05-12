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

from pipeline.data.views import CalibrationView, build_calibration_views  # noqa: E402


DEFAULT_SCALES = "5120:22,2048:55,1024:110"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build packed A1/A2 calibration views at several context lengths."
    )
    parser.add_argument("--atomic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--scales", default=DEFAULT_SCALES)
    parser.add_argument("--separator", default="\n\n")
    parser.add_argument(
        "--selection-policy",
        choices=["highest_fill", "packed_order"],
        default="highest_fill",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = _load_token_codec(args.tokenizer)
    scales = _parse_scales(args.scales)
    atoms_by_variant = {
        "A1_bartowski_atomic_packed": _read_jsonl(args.atomic_dir / "bartowski_atomic.jsonl"),
        "A2_mlx_atomic_packed": _read_jsonl(args.atomic_dir / "mlx_atomic.jsonl"),
    }

    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": args.tokenizer,
        "separator_repr": repr(args.separator),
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
            result = build_calibration_views(
                atoms,
                view_prefix=variant_id,
                ctx_len=ctx_len,
                token_counter=codec.count,
                token_slicer=codec.slice_text,
                separator=args.separator,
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

    (args.output_dir / "packed_per_scale_view_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "packed_per_scale_view_report.md").write_text(
        _render_report(summary),
        encoding="utf-8",
    )
    print(json.dumps(summary["scales"], ensure_ascii=False, indent=2))
    return 0


def _parse_scales(raw: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        ctx_text, count_text = item.split(":", 1)
        ctx_len = int(ctx_text)
        max_windows = int(count_text)
        if ctx_len <= 0 or max_windows <= 0:
            raise ValueError(f"Invalid scale spec: {item!r}")
        out.append((ctx_len, max_windows))
    if not out:
        raise ValueError("At least one scale is required.")
    return out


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
        "# Packed Per-Scale Calibration View Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Tokenizer: `{summary['tokenizer']}`",
        f"- Selection policy: `{summary['selection_policy']}`",
        f"- Separator: `{summary['separator_repr']}`",
        "",
        "| ctx | variant | views | token p50 | token p90 | token max | fill p50 | fill <0.85 | artifact |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ctx_len, scale in summary["scales"].items():
        for variant_id, payload in scale["variants"].items():
            lines.append(
                f"| {ctx_len} | {variant_id} | {payload['view_count']} | "
                f"{payload['token_p50']} | {payload['token_p90']} | {payload['token_max']} | "
                f"{payload['fill_p50']} | {payload['fill_below_0_85']} | "
                f"`{payload['artifact']}` |"
            )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
