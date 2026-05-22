#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Build E2B train/val row-view splits from calibration views.")
    parser.add_argument("--input-view", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="google/gemma-4-E2B-it")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-5120", type=int, default=1024)
    parser.add_argument("--val-5120", type=int, default=128)
    parser.add_argument("--train-2048", type=int, default=4096)
    parser.add_argument("--val-2048", type=int, default=512)
    args = parser.parse_args()

    rows = _read_jsonl(args.input_view)
    if not rows:
        raise ValueError(f"No views in {args.input_view}")

    tokenizer = _load_tokenizer(args.tokenizer)
    rng = random.Random(args.seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_5120, val_5120 = _split_cycle(
        shuffled,
        train_count=args.train_5120,
        val_count=args.val_5120,
        view_prefix="T5120",
        ctx_len=5120,
        tokenizer=tokenizer,
        seed=args.seed,
    )
    train_2048, val_2048 = _split_cycle(
        shuffled,
        train_count=args.train_2048,
        val_count=args.val_2048,
        view_prefix="T2048",
        ctx_len=2048,
        tokenizer=tokenizer,
        seed=args.seed + 2048,
    )

    outputs = {
        "T_train1024_5120.jsonl": train_5120,
        "T_val128_5120.jsonl": val_5120,
        "T_train4096_2048.jsonl": train_2048,
        "T_val512_2048.jsonl": val_2048,
    }
    for filename, payload in outputs.items():
        _write_jsonl(args.output_dir / filename, payload)

    manifest = {
        "generated_at": _utc_now(),
        "input_view": str(args.input_view),
        "tokenizer": args.tokenizer,
        "seed": args.seed,
        "outputs": {
            filename: {
                "file": filename,
                "count": len(payload),
                "ctx_len_counts": dict(sorted(Counter(str(row.get("ctx_len")) for row in payload).items())),
                "source_counts": _source_counts(payload),
            }
            for filename, payload in outputs.items()
        },
    }
    _write_json(args.output_dir / "train_view_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _load_tokenizer(tokenizer_id: str) -> Any:
    from transformers import AutoProcessor, AutoTokenizer

    processor = None
    try:
        processor = AutoProcessor.from_pretrained(tokenizer_id)
    except Exception:
        processor = None
    tokenizer = getattr(processor, "tokenizer", None) if processor is not None else None
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    return tokenizer


def _split_cycle(
    rows: list[dict[str, Any]],
    *,
    train_count: int,
    val_count: int,
    view_prefix: str,
    ctx_len: int,
    tokenizer: Any,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    total = train_count + val_count
    expanded: list[dict[str, Any]] = []
    rng = random.Random(seed)
    while len(expanded) < total:
        batch = list(rows)
        rng.shuffle(batch)
        expanded.extend(batch)
    views = [
        _view_from_row(row, view_id=f"{view_prefix}_{index:06d}", ctx_len=ctx_len, tokenizer=tokenizer)
        for index, row in enumerate(expanded[:total])
    ]
    return views[:train_count], views[train_count:]


def _view_from_row(row: dict[str, Any], *, view_id: str, ctx_len: int, tokenizer: Any) -> dict[str, Any]:
    text = str(row.get("text") or "")
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    token_ids = [int(token) for token in token_ids[:ctx_len]]
    if not token_ids:
        token_ids = [int(getattr(tokenizer, "eos_token_id", 0) or 0)]
    sliced_text = str(tokenizer.decode(token_ids, skip_special_tokens=False))
    metadata = dict(row.get("metadata") or {})
    metadata.update(
        {
            "train_view_v2": True,
            "source_view_id": row.get("view_id"),
            "source_ctx_len": row.get("ctx_len"),
            "source_token_len": row.get("token_len"),
        }
    )
    return {
        "view_id": view_id,
        "text": sliced_text,
        "ctx_len": ctx_len,
        "token_len": len(token_ids),
        "text_hash": _sha256_text(sliced_text),
        "source_counts": row.get("source_counts") or {},
        "atomic_ids": row.get("atomic_ids") or [str(row.get("view_id") or view_id)],
        "metadata": metadata,
    }


def _source_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        source_counts = row.get("source_counts") or {}
        if isinstance(source_counts, dict) and source_counts:
            source = max(source_counts.items(), key=lambda item: item[1])[0]
        else:
            source = str((row.get("metadata") or {}).get("selected_source_group") or "unknown")
        counts[str(source)] += 1
    return dict(sorted(counts.items()))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
