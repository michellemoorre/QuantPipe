#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_calibration_joint_multiscale_views import BARTOWSKI_V5_URL  # noqa: E402
from scripts.build_calibration_packed_per_scale_views import _load_token_codec  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build spectral calibration candidate rows.")
    parser.add_argument("--atomic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bartowski-raw",
        type=Path,
        default=Path("/workspace/misc/calibration-data/raw/bartowski_calibration_datav5.txt"),
    )
    parser.add_argument("--bartowski-url", default=BARTOWSKI_V5_URL)
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--row-len", type=int, default=5120)
    parser.add_argument("--candidate-rows", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = _load_token_codec(args.tokenizer)
    blocks_per_row = args.row_len // args.block_size
    if args.row_len % args.block_size:
        raise ValueError("row_len must be divisible by block_size.")

    raw_text = _read_or_download(args.bartowski_raw, args.bartowski_url)
    blocks = _build_blocks(
        raw_text=raw_text,
        atomic_dir=args.atomic_dir,
        codec=codec,
        block_size=args.block_size,
    )
    rows = _build_candidate_rows(
        blocks=blocks,
        codec=codec,
        row_len=args.row_len,
        block_size=args.block_size,
        blocks_per_row=blocks_per_row,
        target_count=args.candidate_rows,
        seed=args.seed,
    )

    _write_jsonl(args.output_dir / "blocks.jsonl", [_strip_token_ids(block) for block in blocks])
    _write_jsonl(args.output_dir / "candidate_rows.jsonl", rows)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": args.tokenizer,
        "block_size": args.block_size,
        "row_len": args.row_len,
        "blocks_per_row": blocks_per_row,
        "candidate_rows": len(rows),
        "block_count": len(blocks),
        "block_sources": dict(Counter(block["source"] for block in blocks)),
        "row_generators": dict(Counter(row["generator"] for row in rows)),
        "candidate_rows_path": str(args.output_dir / "candidate_rows.jsonl"),
    }
    (args.output_dir / "candidate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "candidate_report.md").write_text(_render_report(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _build_blocks(*, raw_text: str, atomic_dir: Path, codec: Any, block_size: int) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    raw_ids = list(codec.tokenizer(raw_text, add_special_tokens=False)["input_ids"])
    blocks.extend(
        _split_ids_to_blocks(
            raw_ids,
            source="bartowski_v5_raw",
            document_id="bartowski_v5_raw",
            atom_id="bartowski_v5_raw",
            codec=codec,
            block_size=block_size,
            start_index=len(blocks),
        )
    )
    for filename, source in (
        ("bartowski_atomic.jsonl", "bartowski_v5_atomic"),
        ("mlx_atomic.jsonl", "mlx_v5_atomic"),
        ("merged_dedup_atomic.jsonl", "merged_exact_atomic"),
    ):
        path = atomic_dir / filename
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            text = str(row.get("text") or "")
            if not text.strip():
                continue
            token_ids = list(codec.tokenizer(text, add_special_tokens=False)["input_ids"])
            blocks.extend(
                _split_ids_to_blocks(
                    token_ids,
                    source=source,
                    document_id=str(row.get("id") or row.get("hash") or source),
                    atom_id=str(row.get("id") or source),
                    codec=codec,
                    block_size=block_size,
                    start_index=len(blocks),
                )
            )
    if len(blocks) < 20:
        raise ValueError(f"Need at least 20 blocks, got {len(blocks)}.")
    return blocks


def _split_ids_to_blocks(
    token_ids: list[int],
    *,
    source: str,
    document_id: str,
    atom_id: str,
    codec: Any,
    block_size: int,
    start_index: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    full_blocks = len(token_ids) // block_size
    for local_index in range(full_blocks):
        ids = token_ids[local_index * block_size : (local_index + 1) * block_size]
        text = codec.tokenizer.decode(ids, skip_special_tokens=False)
        out.append(
            {
                "block_id": f"blk_{start_index + len(out):08d}",
                "source": source,
                "document_id": document_id,
                "atom_id": atom_id,
                "local_block_index": local_index,
                "token_len": len(ids),
                "token_ids": ids,
                "text_hash": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                "text": text,
            }
        )
    return out


def _build_candidate_rows(
    *,
    blocks: list[dict[str, Any]],
    codec: Any,
    row_len: int,
    block_size: int,
    blocks_per_row: int,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    raw_blocks = [block for block in blocks if block["source"] == "bartowski_v5_raw"]
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for block in blocks:
        by_doc[str(block["document_id"])].append(block)

    def add_row(generator: str, selected: list[dict[str, Any]], metadata: dict[str, Any] | None = None) -> None:
        if len(selected) != blocks_per_row:
            return
        token_ids = [token for block in selected for token in block["token_ids"]]
        if len(token_ids) != row_len:
            return
        text = codec.tokenizer.decode(token_ids, skip_special_tokens=False)
        source_counts = dict(Counter(str(block["source"]) for block in selected))
        rows.append(
            {
                "view_id": f"spectral_candidate_{len(rows):06d}",
                "generator": generator,
                "view_type": "synthetic_block_row",
                "ctx_len": row_len,
                "block_size": block_size,
                "block_ids": [str(block["block_id"]) for block in selected],
                "source_counts": source_counts,
                "token_len": row_len,
                "char_len": len(text),
                "text_hash": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                "metadata": metadata or {},
                "text": text,
            }
        )

    for start in range(0, max(0, len(raw_blocks) - blocks_per_row + 1), blocks_per_row):
        add_row("G0_a0_consecutive", raw_blocks[start : start + blocks_per_row])
        if len(rows) >= min(target_count, 32):
            break

    doc_candidates = [items for items in by_doc.values() if len(items) >= blocks_per_row]
    g0_rows = [row for row in rows if row["generator"] == "G0_a0_consecutive"]
    attempts = 0
    while len(rows) < target_count and attempts < target_count * 50:
        attempts += 1
        mode = rng.choice(["G1_random_unrelated", "G2_same_doc_shuffle", "G3_two_doc_mix", "G4_a0_replacements"])
        if mode == "G1_random_unrelated":
            add_row(mode, rng.sample(blocks, blocks_per_row))
        elif mode == "G2_same_doc_shuffle" and doc_candidates:
            selected = rng.sample(rng.choice(doc_candidates), blocks_per_row)
            rng.shuffle(selected)
            add_row(mode, selected)
        elif mode == "G3_two_doc_mix" and len(doc_candidates) >= 2:
            left, right = rng.sample(doc_candidates, 2)
            add_row(mode, rng.sample(left, blocks_per_row // 2) + rng.sample(right, blocks_per_row // 2))
        elif mode == "G4_a0_replacements" and g0_rows:
            base = rng.choice(g0_rows)
            base_blocks = {block["block_id"]: block for block in blocks}
            selected = [base_blocks[block_id] for block_id in base["block_ids"]]
            replacements = rng.choice([2, 4, 8])
            for index in rng.sample(range(blocks_per_row), replacements):
                selected[index] = rng.choice(blocks)
            add_row(mode, selected, {"replacement_blocks": replacements})

    if len(rows) < target_count:
        raise ValueError(f"Only generated {len(rows)} candidate rows out of {target_count}.")
    return rows[:target_count]


def _strip_token_ids(block: dict[str, Any]) -> dict[str, Any]:
    out = dict(block)
    out.pop("token_ids", None)
    return out


def _read_or_download(path: Path, url: str) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_text(response.read().decode("utf-8"), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _render_report(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Spectral Calibration Candidates",
            "",
            f"- Generated: `{report['generated_at']}`",
            f"- Block size: `{report['block_size']}`",
            f"- Row length: `{report['row_len']}`",
            f"- Candidate rows: `{report['candidate_rows']}`",
            f"- Blocks: `{report['block_count']}`",
            f"- Block sources: `{report['block_sources']}`",
            f"- Row generators: `{report['row_generators']}`",
            "",
        ]
    )


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
