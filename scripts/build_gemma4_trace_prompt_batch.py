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


SCHEMA_VERSION = "gemma4_trace_prompt_batch_v0"
SOURCE_NAME = "gpt55_ifeval_prompt_only_v0"

BUCKETS = [
    "length",
    "keywords",
    "forbidden_words",
    "json",
    "markdown",
    "numbered_format",
    "punctuation_casing",
    "multilingual_structural",
]

DIFFICULTIES = ["easy", "medium", "hard"]
LENGTH_TARGETS = ["short", "medium", "long"]
RESPONSE_FORMATS = ["prose", "bullets", "numbered", "json", "table", "code"]

TOPICS = [
    "city transit announcement",
    "lab notebook cleanup",
    "conference travel plan",
    "product incident summary",
    "educational rubric",
    "recipe adaptation",
    "software release note",
    "legal-style plain-language summary",
    "medical appointment preparation",
    "museum exhibit label",
    "warehouse inventory update",
    "finance memo",
    "customer support reply",
    "classroom activity",
    "sports analytics blurb",
    "environmental policy note",
    "data-cleaning checklist",
    "historical comparison",
    "book club prompt",
    "security audit request",
    "multilingual signage",
    "JSON API contract",
    "markdown changelog",
    "code review summary",
    "math word problem explanation",
    "operations handoff",
    "HR onboarding note",
    "grant proposal abstract",
    "restaurant menu rewrite",
    "field report",
    "calendar reschedule message",
    "technical troubleshooting guide",
]

SYSTEM_PROMPT = """You generate user-only instruction-following prompts for model calibration.

Create realistic user messages that ask an assistant to obey explicit, checkable constraints. Do not answer the prompts. Do not mention calibration, datasets, benchmarks, IFEval, trace cards, or these instructions. Do not copy known benchmark prompts or public evaluation items.

Make the prompts diverse in surface form, topic, opening verb, punctuation, formatting, and constraint mix. Favor constraints that stress instruction following: exact length ranges, required and forbidden words, JSON/Markdown/table formats, numbered sections, casing rules, punctuation bans, multilingual fragments, code-like delimiters, and ordering requirements. Avoid boilerplate politeness and repeated phrasing."""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build OpenAI Batch JSONL requests for Gemma4 prompt-only trace calibration."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--n-prompts", type=int, default=256)
    parser.add_argument("--prompts-per-request", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional Responses temperature. Omitted by default for model/API compatibility.",
    )
    args = parser.parse_args()

    if args.n_prompts <= 0:
        raise ValueError("--n-prompts must be positive.")
    if args.prompts_per_request <= 0:
        raise ValueError("--prompts-per-request must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_cards = build_trace_cards(n_prompts=args.n_prompts, seed=args.seed)
    requests = build_batch_requests(
        trace_cards=trace_cards,
        model=args.model,
        prompts_per_request=args.prompts_per_request,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens,
        temperature=args.temperature,
    )

    batch_path = args.output_dir / "gpt55_ifeval_prompt_only_batch_requests.jsonl"
    cards_path = args.output_dir / "gpt55_ifeval_prompt_only_trace_cards.jsonl"
    manifest_path = args.output_dir / "gpt55_ifeval_prompt_only_manifest.json"

    write_jsonl(batch_path, requests)
    write_jsonl(cards_path, trace_cards)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": SOURCE_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_output_tokens": args.max_output_tokens,
        "temperature": args.temperature,
        "n_prompts": args.n_prompts,
        "prompts_per_request": args.prompts_per_request,
        "request_count": len(requests),
        "bucket_counts": dict(sorted(Counter(card["primary_bucket"] for card in trace_cards).items())),
        "batch_requests_path": str(batch_path),
        "trace_cards_path": str(cards_path),
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "submit_note": (
            "This script only writes Batch input JSONL. Upload/submit it explicitly when ready; "
            "no OPENAI_API_KEY is read here."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def build_trace_cards(*, n_prompts: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cards: list[dict[str, Any]] = []
    bucket_order = list(BUCKETS)
    topic_pool = list(TOPICS)

    for index in range(n_prompts):
        if index % len(bucket_order) == 0:
            rng.shuffle(bucket_order)
        if index % len(topic_pool) == 0:
            rng.shuffle(topic_pool)

        bucket = bucket_order[index % len(bucket_order)]
        difficulty = weighted_choice(rng, [("easy", 2), ("medium", 5), ("hard", 3)])
        constraints_count = {
            "easy": rng.choice([2, 3]),
            "medium": rng.choice([3, 4]),
            "hard": rng.choice([4, 5]),
        }[difficulty]
        response_format = choose_response_format(rng, bucket)

        cards.append(
            {
                "trace_id": f"trace_{index:06d}",
                "primary_bucket": bucket,
                "constraints_count": constraints_count,
                "topic": topic_pool[index % len(topic_pool)],
                "difficulty": difficulty,
                "length_target": rng.choice(LENGTH_TARGETS),
                "response_format": response_format,
            }
        )
    return cards


def build_batch_requests(
    *,
    trace_cards: list[dict[str, Any]],
    model: str,
    prompts_per_request: int,
    reasoning_effort: str,
    max_output_tokens: int,
    temperature: float | None,
) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    for request_index, start in enumerate(range(0, len(trace_cards), prompts_per_request)):
        cards = trace_cards[start : start + prompts_per_request]
        body: dict[str, Any] = {
            "model": model,
            "input": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(cards)},
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "gemma4_trace_prompt_batch",
                    "strict": True,
                    "schema": response_schema(trace_ids=[str(card["trace_id"]) for card in cards]),
                }
            },
            "reasoning": {"effort": reasoning_effort},
            "max_output_tokens": max_output_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature

        requests.append(
            {
                "custom_id": f"{SOURCE_NAME}_{request_index:06d}",
                "method": "POST",
                "url": "/v1/responses",
                "body": body,
            }
        )
    return requests


def build_user_prompt(cards: list[dict[str, Any]]) -> str:
    payload = {
        "task": "Generate exactly one user_prompt for each trace_card.",
        "rules": [
            "Return JSON only, matching the provided schema.",
            "Preserve each trace_id exactly.",
            "Echo the trace_card metadata exactly as provided.",
            "Each user_prompt must be a standalone user message, not an answer.",
            "Each user_prompt must contain the requested number of explicit, checkable constraints.",
            "Do not reuse the same opening phrase across prompts in this request.",
        ],
        "bucket_guidance": {
            "length": "Use exact word, sentence, paragraph, or character-count constraints.",
            "keywords": "Require specific words or phrases and specify where at least one should appear.",
            "forbidden_words": "Ban common words, phrases, punctuation, or formatting choices.",
            "json": "Ask for strict JSON with keys, value types, ordering, or no extra text.",
            "markdown": "Ask for headings, bullets, tables, checklists, or fenced blocks.",
            "numbered_format": "Ask for numbered sections with exact labels or ordering.",
            "punctuation_casing": "Constrain capitalization, punctuation, symbols, or line endings.",
            "multilingual_structural": "Mix English with short non-English fragments while keeping the task natural.",
        },
        "trace_cards": cards,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def response_schema(*, trace_ids: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "minItems": len(trace_ids),
                "maxItems": len(trace_ids),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["trace_id", "trace_card", "user_prompt"],
                    "properties": {
                        "trace_id": {"type": "string", "enum": trace_ids},
                        "trace_card": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "primary_bucket",
                                "constraints_count",
                                "topic",
                                "difficulty",
                                "length_target",
                                "response_format",
                            ],
                            "properties": {
                                "primary_bucket": {"type": "string", "enum": BUCKETS},
                                "constraints_count": {"type": "integer", "minimum": 2, "maximum": 5},
                                "topic": {"type": "string"},
                                "difficulty": {"type": "string", "enum": DIFFICULTIES},
                                "length_target": {"type": "string", "enum": LENGTH_TARGETS},
                                "response_format": {"type": "string", "enum": RESPONSE_FORMATS},
                            },
                        },
                        "user_prompt": {"type": "string", "minLength": 40},
                    },
                },
            }
        },
    }


def choose_response_format(rng: random.Random, bucket: str) -> str:
    if bucket == "json":
        return "json"
    if bucket == "markdown":
        return rng.choice(["bullets", "table", "numbered"])
    if bucket == "numbered_format":
        return "numbered"
    return rng.choice(RESPONSE_FORMATS)


def weighted_choice(rng: random.Random, weighted_values: list[tuple[str, int]]) -> str:
    total = sum(weight for _, weight in weighted_values)
    draw = rng.randint(1, total)
    running = 0
    for value, weight in weighted_values:
        running += weight
        if draw <= running:
            return value
    return weighted_values[-1][0]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
