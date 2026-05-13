#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_gemma4_trace_prompt_batch import (
    BUCKETS,
    LENGTH_TARGETS,
    TOPICS,
    choose_response_format,
    weighted_choice,
)


SCHEMA_VERSION = "gemma4_multiturn_trace_cards_v0"
SOURCE_NAME = "gpt55_gemma4_multiturn_v0"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic trace cards for Gemma4 short multi-turn calibration traces."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-candidates", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinking-per-bucket", type=int, default=2)
    parser.add_argument("--candidates-per-bucket", type=int, default=6)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cards = build_multiturn_trace_cards(
        n_candidates=args.n_candidates,
        seed=args.seed,
        candidates_per_bucket=args.candidates_per_bucket,
        thinking_per_bucket=args.thinking_per_bucket,
    )
    cards_path = args.output_dir / "gemma4_multiturn_trace_cards.jsonl"
    manifest_path = args.output_dir / "gemma4_multiturn_trace_cards_manifest.json"
    write_jsonl(cards_path, cards)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": SOURCE_NAME,
        "generated_at": utc_now(),
        "seed": args.seed,
        "n_candidates": len(cards),
        "candidates_per_bucket": args.candidates_per_bucket,
        "thinking_per_bucket": args.thinking_per_bucket,
        "bucket_counts": dict(sorted(Counter(card["primary_bucket"] for card in cards).items())),
        "thinking_counts": dict(sorted(Counter(str(card["thinking"]).lower() for card in cards).items())),
        "cards_path": str(cards_path),
        "cards_sha256": sha256_file(cards_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def build_multiturn_trace_cards(
    *,
    n_candidates: int,
    seed: int,
    candidates_per_bucket: int = 6,
    thinking_per_bucket: int = 2,
) -> list[dict[str, Any]]:
    if n_candidates <= 0:
        raise ValueError("n_candidates must be positive.")
    if candidates_per_bucket <= 0:
        raise ValueError("candidates_per_bucket must be positive.")
    if thinking_per_bucket < 0 or thinking_per_bucket > candidates_per_bucket:
        raise ValueError("thinking_per_bucket must be in [0, candidates_per_bucket].")
    if n_candidates % len(BUCKETS) != 0:
        raise ValueError(f"n_candidates must be divisible by {len(BUCKETS)} buckets.")
    if n_candidates // len(BUCKETS) != candidates_per_bucket:
        raise ValueError("n_candidates must equal len(BUCKETS) * candidates_per_bucket.")

    rng = random.Random(seed)
    topic_pool = list(TOPICS)
    cards: list[dict[str, Any]] = []
    for bucket_index, bucket in enumerate(BUCKETS):
        rng.shuffle(topic_pool)
        thinking_slots = set(
            rng.sample(range(candidates_per_bucket), k=thinking_per_bucket)
            if thinking_per_bucket
            else []
        )
        for slot in range(candidates_per_bucket):
            index = bucket_index * candidates_per_bucket + slot
            difficulty = weighted_choice(rng, [("easy", 2), ("medium", 5), ("hard", 3)])
            constraints_count = {
                "easy": rng.choice([2, 3]),
                "medium": rng.choice([3, 4]),
                "hard": rng.choice([4, 5]),
            }[difficulty]
            response_format = choose_response_format(rng, bucket)
            cards.append(
                {
                    "trace_id": f"mt_trace_{index:06d}",
                    "source": SOURCE_NAME,
                    "primary_bucket": bucket,
                    "constraints_count": constraints_count,
                    "topic": topic_pool[slot % len(topic_pool)],
                    "difficulty": difficulty,
                    "length_target": rng.choice(LENGTH_TARGETS),
                    "response_format": response_format,
                    "thinking": slot in thinking_slots,
                    "turn_count": 2,
                    "followup_intent": rng.choice(
                        [
                            "tighten one constraint after seeing the answer",
                            "ask for a format-preserving revision",
                            "request a concise compliance check and correction",
                            "add one new explicit constraint without changing the topic",
                        ]
                    ),
                }
            )
    return cards


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
