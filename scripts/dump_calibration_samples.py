#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.datasets import load_token_batches  # noqa: E402


BARTOWSKI_V5_URL = (
    "https://gist.githubusercontent.com/bartowski1182/"
    "82ae9b520227f57d79ba04add13d0d0d/raw/calibration_datav5.txt"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dump the exact decoded calibration batches produced by the pipeline loader."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--view-dir", type=Path, default=Path("/workspace/logs/calibration-data/views_smoke"))
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--n-samples", type=int, default=22)
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, processor = _load_tokenizer_and_processor(args.tokenizer)
    variants = _variant_data_configs(
        view_dir=args.view_dir,
        n_samples=args.n_samples,
        ctx_len=args.ctx_len,
    )

    manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": args.tokenizer,
        "ctx_len": args.ctx_len,
        "n_samples": args.n_samples,
        "variants": {},
    }
    for variant_name, data_cfg in variants.items():
        batches, snapshot = load_token_batches(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            processor=processor,
            seed=args.seed,
        )
        dump_path = args.output_dir / f"{variant_name}.txt"
        jsonl_path = args.output_dir / f"{variant_name}.jsonl"
        rows = _dump_variant(
            dump_path=dump_path,
            jsonl_path=jsonl_path,
            variant_name=variant_name,
            batches=batches,
            snapshot=snapshot,
            tokenizer=tokenizer,
        )
        manifest["variants"][variant_name] = {
            "txt": str(dump_path),
            "jsonl": str(jsonl_path),
            "data": data_cfg,
            "snapshot": snapshot,
            "sample_count": len(rows),
            "token_min": min((row["token_len"] for row in rows), default=0),
            "token_max": max((row["token_len"] for row in rows), default=0),
        }
        print(f"{variant_name}: {dump_path}")

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "README.md").write_text(_render_readme(manifest), encoding="utf-8")
    return 0


def _variant_data_configs(*, view_dir: Path, n_samples: int, ctx_len: int) -> dict[str, dict[str, Any]]:
    return {
        "A0_old_bartowski": {
            "dataset": "text",
            "split": "train",
            "data_files": [BARTOWSKI_V5_URL],
            "n_samples": n_samples,
            "seq_len": ctx_len,
            "sample_mode": "joined_chunks",
            "format": "plain",
        },
        "A1_bartowski_atomic_5120": _row_view_data(
            view_dir / "A1_bartowski_atomic_5120.jsonl",
            n_samples=n_samples,
            ctx_len=ctx_len,
        ),
        "A2_mlx_atomic_5120": _row_view_data(
            view_dir / "A2_mlx_atomic_5120.jsonl",
            n_samples=n_samples,
            ctx_len=ctx_len,
        ),
    }


def _row_view_data(path: Path, *, n_samples: int, ctx_len: int) -> dict[str, Any]:
    return {
        "dataset": "json",
        "split": "train",
        "data_files": str(path),
        "n_samples": n_samples,
        "seq_len": ctx_len,
        "sample_mode": "row_views",
        "format": "plain",
    }


def _dump_variant(
    *,
    dump_path: Path,
    jsonl_path: Path,
    variant_name: str,
    batches: list[dict[str, Any]],
    snapshot: dict[str, Any],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sample_meta = _sample_meta(snapshot)
    with dump_path.open("w", encoding="utf-8") as text_handle, jsonl_path.open("w", encoding="utf-8") as jsonl_handle:
        for index, batch in enumerate(batches):
            input_ids = batch["input_ids"][0].detach().cpu().tolist()
            decoded = tokenizer.decode(input_ids, skip_special_tokens=False)
            row = {
                "variant": variant_name,
                "sample_index": index,
                "token_len": len(input_ids),
                "token_sha1": hashlib.sha1(
                    ",".join(str(item) for item in input_ids).encode("utf-8")
                ).hexdigest(),
                "text_sha1": hashlib.sha1(decoded.encode("utf-8")).hexdigest(),
                "meta": sample_meta[index] if index < len(sample_meta) else {},
                "text": decoded,
            }
            rows.append(row)
            jsonl_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            _write_text_sample(text_handle, row)
    return rows


def _sample_meta(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("chunks", "views", "windows", "blocks", "rows"):
        value = snapshot.get(key)
        if isinstance(value, list):
            return [dict(item) for item in value if isinstance(item, dict)]
    return []


def _write_text_sample(handle: Any, row: dict[str, Any]) -> None:
    handle.write("=" * 96 + "\n")
    handle.write(f"variant: {row['variant']}\n")
    handle.write(f"sample_index: {row['sample_index']:03d}\n")
    handle.write(f"token_len: {row['token_len']}\n")
    handle.write(f"token_sha1: {row['token_sha1']}\n")
    handle.write(f"text_sha1: {row['text_sha1']}\n")
    handle.write(f"meta: {json.dumps(row['meta'], ensure_ascii=False, sort_keys=True)}\n")
    handle.write("-" * 96 + "\n")
    handle.write(row["text"])
    if not row["text"].endswith("\n"):
        handle.write("\n")
    handle.write("\n")


def _render_readme(manifest: dict[str, Any]) -> str:
    lines = [
        "# Calibration Sample Dumps",
        "",
        f"- Generated: `{manifest['generated_at']}`",
        f"- Tokenizer: `{manifest['tokenizer']}`",
        f"- Context length: `{manifest['ctx_len']}`",
        f"- Requested samples: `{manifest['n_samples']}`",
        "",
        "| variant | samples | token min | token max | txt | jsonl |",
        "|---|---:|---:|---:|---|---|",
    ]
    for variant_name, payload in manifest["variants"].items():
        lines.append(
            f"| {variant_name} | {payload['sample_count']} | "
            f"{payload['token_min']} | {payload['token_max']} | "
            f"`{payload['txt']}` | `{payload['jsonl']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _load_tokenizer_and_processor(tokenizer_id: str) -> tuple[Any, Any | None]:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    processor = None
    tokenizer = None
    from transformers import AutoProcessor, AutoTokenizer

    try:
        processor = AutoProcessor.from_pretrained(tokenizer_id, token=token)
        tokenizer = getattr(processor, "tokenizer", None)
    except Exception:
        processor = None

    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token)
        except Exception as exc:
            if "PyPreTokenizerTypeWrapper" not in str(exc):
                raise
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token, use_fast=False)
    return tokenizer, processor


if __name__ == "__main__":
    raise SystemExit(main())
