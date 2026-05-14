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

RICH_BUCKETS = [
    "length",
    "keywords",
    "forbidden_words",
    "json",
    "markdown",
    "numbered_format",
    "punctuation_casing",
    "multilingual_structural",
    "nested_schema",
    "table_markdown",
    "code_config",
    "revision_memory",
]

RICH_LENGTH_TARGETS = ["medium", "long", "xlong"]

RICH_COMPLEXITY_TAGS = [
    "exact_counts",
    "required_phrase_positions",
    "forbidden_surface_forms",
    "schema_key_order",
    "line_level_constraints",
    "unicode_or_multilingual_fragment",
    "markdown_table_or_fence",
    "revision_preserves_prior_constraints",
    "self_check_without_explanation",
    "code_like_delimiters",
]

RICH_TOPICS = [
    "API migration note with compatibility warnings",
    "incident postmortem with action owners",
    "multilingual product launch checklist",
    "JSON contract for a small internal tool",
    "clinical appointment preparation summary",
    "warehouse exception report with SKU codes",
    "release note for a risky infrastructure change",
    "legal-style policy rewrite for non-lawyers",
    "teaching rubric with grading thresholds",
    "technical support escalation handoff",
    "security review summary with severity labels",
    "data-cleaning plan for messy CSV columns",
    "travel disruption update with alternate routes",
    "finance memo with caveats and exact labels",
    "lab notebook reconstruction from terse notes",
    "code review response with patch checklist",
    "formal email rewrite with forbidden phrases",
    "markdown changelog with strict ordering",
    "YAML configuration explanation",
    "SQL report request with edge cases",
    "customer-support macro with tone constraints",
    "scientific abstract rewrite with term bans",
    "operations runbook excerpt",
    "grant application scoring rationale",
    "mixed-language public signage",
    "meeting recap with decisions and risks",
    "math explanation with exact notation rules",
    "log-analysis summary with timestamps",
    "table normalization instructions",
    "safety refusal boundary rewrite",
    "prompt-injection triage note",
    "localized app-store release text",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic trace cards for Gemma4 short multi-turn calibration traces."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-candidates", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinking-per-bucket", type=int, default=2)
    parser.add_argument("--candidates-per-bucket", type=int, default=6)
    parser.add_argument(
        "--profile",
        choices=["base", "rich"],
        default="base",
        help="base keeps the original short trace cards; rich emits longer, higher-complexity cards.",
    )
    parser.add_argument("--trace-id-prefix", default="mt_trace")
    parser.add_argument("--conversation-turns", type=int, default=2)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cards = build_multiturn_trace_cards(
        n_candidates=args.n_candidates,
        seed=args.seed,
        candidates_per_bucket=args.candidates_per_bucket,
        thinking_per_bucket=args.thinking_per_bucket,
        profile=args.profile,
        trace_id_prefix=args.trace_id_prefix,
        conversation_turns=args.conversation_turns,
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
        "profile": args.profile,
        "trace_id_prefix": args.trace_id_prefix,
        "conversation_turns": args.conversation_turns,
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
    profile: str = "base",
    trace_id_prefix: str = "mt_trace",
    conversation_turns: int = 2,
) -> list[dict[str, Any]]:
    if n_candidates <= 0:
        raise ValueError("n_candidates must be positive.")
    if candidates_per_bucket <= 0:
        raise ValueError("candidates_per_bucket must be positive.")
    if thinking_per_bucket < 0 or thinking_per_bucket > candidates_per_bucket:
        raise ValueError("thinking_per_bucket must be in [0, candidates_per_bucket].")
    if conversation_turns < 2:
        raise ValueError("conversation_turns must be at least 2.")
    if profile not in {"base", "rich"}:
        raise ValueError(f"Unsupported profile: {profile!r}")

    buckets = BUCKETS if profile == "base" else RICH_BUCKETS
    if n_candidates % len(buckets) != 0:
        raise ValueError(f"n_candidates must be divisible by {len(buckets)} buckets.")
    if n_candidates // len(buckets) != candidates_per_bucket:
        raise ValueError("n_candidates must equal len(buckets) * candidates_per_bucket.")

    rng = random.Random(seed)
    topic_pool = list(TOPICS if profile == "base" else RICH_TOPICS)
    cards: list[dict[str, Any]] = []
    for bucket_index, bucket in enumerate(buckets):
        rng.shuffle(topic_pool)
        thinking_slots = set(
            rng.sample(range(candidates_per_bucket), k=thinking_per_bucket)
            if thinking_per_bucket
            else []
        )
        for slot in range(candidates_per_bucket):
            index = bucket_index * candidates_per_bucket + slot
            cards.append(
                build_card(
                    rng=rng,
                    index=index,
                    trace_id_prefix=trace_id_prefix,
                    bucket=bucket,
                    topic=topic_pool[slot % len(topic_pool)],
                    thinking=slot in thinking_slots,
                    profile=profile,
                    conversation_turns=conversation_turns,
                )
            )
    return cards


def build_card(
    *,
    rng: random.Random,
    index: int,
    trace_id_prefix: str,
    bucket: str,
    topic: str,
    thinking: bool,
    profile: str,
    conversation_turns: int,
) -> dict[str, Any]:
    if profile == "base":
        difficulty = weighted_choice(rng, [("easy", 2), ("medium", 5), ("hard", 3)])
        constraints_count = {
            "easy": rng.choice([2, 3]),
            "medium": rng.choice([3, 4]),
            "hard": rng.choice([4, 5]),
        }[difficulty]
        return {
            "trace_id": f"{trace_id_prefix}_{index:06d}",
            "source": SOURCE_NAME,
            "primary_bucket": bucket,
            "constraints_count": constraints_count,
            "topic": topic,
            "difficulty": difficulty,
            "length_target": rng.choice(LENGTH_TARGETS),
            "response_format": choose_response_format(rng, bucket),
            "thinking": thinking,
            "turn_count": conversation_turns,
            "followup_intent": rng.choice(
                [
                    "tighten one constraint after seeing the answer",
                    "ask for a format-preserving revision",
                    "request a concise compliance check and correction",
                    "add one new explicit constraint without changing the topic",
                ]
            ),
        }

    difficulty = weighted_choice(rng, [("medium", 2), ("hard", 5), ("extreme", 3)])
    constraints_count = {
        "medium": rng.choice([4, 5]),
        "hard": rng.choice([6, 7]),
        "extreme": rng.choice([8, 9]),
    }[difficulty]
    length_target = rng.choice(RICH_LENGTH_TARGETS)
    complexity_tags = rng.sample(RICH_COMPLEXITY_TAGS, k=rng.choice([4, 5, 6]))
    response_format = choose_rich_response_format(rng, bucket)
    target_words = {
        "medium": (120, 180),
        "long": (180, 280),
        "xlong": (260, 420),
    }[length_target]
    return {
        "trace_id": f"{trace_id_prefix}_{index:06d}",
        "source": SOURCE_NAME,
        "profile": "rich_v2",
        "primary_bucket": bucket,
        "constraints_count": constraints_count,
        "topic": topic,
        "difficulty": difficulty,
        "length_target": length_target,
        "response_format": response_format,
        "thinking": thinking,
        "turn_count": conversation_turns,
        "target_user_words": rng.choice([(90, 140), (120, 180), (160, 240)]),
        "target_assistant_words": target_words,
        "complexity_tags": complexity_tags,
        "followup_intent": rng.choice(
            [
                "tighten two constraints while preserving the original format",
                "request a format-preserving revision with an added edge case",
                "ask for a compact compliance check followed by a corrected answer",
                "add a new explicit constraint that interacts with a prior constraint",
                "ask to convert the answer to another strict structure without losing content",
            ]
        ),
    }


def choose_rich_response_format(rng: random.Random, bucket: str) -> str:
    if bucket in {"json", "nested_schema"}:
        return "json"
    if bucket in {"markdown", "table_markdown"}:
        return rng.choice(["table", "bullets", "numbered"])
    if bucket in {"code_config"}:
        return rng.choice(["code", "json"])
    if bucket == "numbered_format":
        return "numbered"
    return rng.choice(["prose", "bullets", "numbered", "json", "table", "code"])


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
