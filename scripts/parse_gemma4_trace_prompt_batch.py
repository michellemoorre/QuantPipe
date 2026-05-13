#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "gemma4_trace_prompt_atomic_v0"
SOURCE_NAME = "gpt55_ifeval_prompt_only_v0"
BUCKETS = {
    "length",
    "keywords",
    "forbidden_words",
    "json",
    "markdown",
    "numbered_format",
    "punctuation_casing",
    "multilingual_structural",
}
DIFFICULTIES = {"easy", "medium", "hard"}
LENGTH_TARGETS = {"short", "medium", "long"}
RESPONSE_FORMATS = {"prose", "bullets", "numbered", "json", "table", "code"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse OpenAI Batch output into atomic prompt-only trace JSONL."
    )
    parser.add_argument("--batch-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--trace-cards",
        type=Path,
        help="Optional trace card JSONL from build_gemma4_trace_prompt_batch.py for strict metadata checks.",
    )
    parser.add_argument(
        "--allow-errors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write valid rows even if some batch lines failed validation.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    expected_cards = read_expected_trace_cards(args.trace_cards) if args.trace_cards else None
    atoms, report = parse_batch_output(
        args.batch_output,
        allow_errors=args.allow_errors,
        expected_cards=expected_cards,
    )

    atomic_path = args.output_dir / "gpt55_ifeval_prompt_only_atomic.jsonl"
    report_json_path = args.output_dir / "gpt55_ifeval_prompt_only_parse_report.json"
    report_md_path = args.output_dir / "gpt55_ifeval_prompt_only_parse_report.md"

    write_jsonl(atomic_path, atoms)
    report = {
        **report,
        "schema_version": SCHEMA_VERSION,
        "source": SOURCE_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "batch_output": str(args.batch_output),
        "atomic_path": str(atomic_path),
    }
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md_path.write_text(render_report(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def parse_batch_output(
    path: Path,
    *,
    allow_errors: bool,
    expected_cards: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    seen_trace_ids: set[str] = set()
    errors: list[dict[str, Any]] = []
    duplicate_prompts = 0
    usage_totals: Counter[str] = Counter()
    line_count = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            line_count += 1
            try:
                batch_row = json.loads(line)
                body = extract_response_body(batch_row)
                usage_totals.update(flatten_usage(body.get("usage") or {}))
                parsed = json.loads(extract_response_text(body))
                items = parsed.get("items")
                if not isinstance(items, list):
                    raise ValueError("Response JSON does not contain an items list.")
                for item_index, item in enumerate(items):
                    trace_id = str(item.get("trace_id") or "")
                    if not trace_id:
                        raise ValueError("Missing trace_id.")
                    if trace_id in seen_trace_ids:
                        raise ValueError(f"Duplicate trace_id in batch output: {trace_id}")
                    seen_trace_ids.add(trace_id)
                    normalized_prompt = normalize_prompt(str(item.get("user_prompt") or ""))
                    if not normalized_prompt:
                        raise ValueError("Empty user_prompt.")
                    if normalized_prompt in seen_prompts:
                        duplicate_prompts += 1
                        continue
                    seen_prompts.add(normalized_prompt)
                    atoms.append(
                        atom_from_item(
                            item,
                            atom_index=len(atoms),
                            batch_custom_id=str(batch_row.get("custom_id") or ""),
                            batch_line=line_number,
                            item_index=item_index,
                            response_model=str(body.get("model") or ""),
                            expected_cards=expected_cards,
                        )
                    )
            except Exception as exc:
                errors.append({"line": line_number, "error": str(exc)})
                if not allow_errors:
                    raise

    missing_expected_trace_ids = sorted(set(expected_cards or {}) - seen_trace_ids)
    if missing_expected_trace_ids and not allow_errors:
        raise ValueError(
            "Batch output did not contain all expected trace_ids. Missing first entries: "
            f"{missing_expected_trace_ids[:10]}"
        )

    report = {
        "batch_line_count": line_count,
        "valid_atomic_count": len(atoms),
        "seen_trace_id_count": len(seen_trace_ids),
        "expected_trace_id_count": len(expected_cards) if expected_cards is not None else None,
        "missing_expected_trace_id_count": len(missing_expected_trace_ids),
        "missing_expected_trace_ids": missing_expected_trace_ids[:50],
        "duplicate_prompt_count": duplicate_prompts,
        "bucket_counts": dict(sorted(Counter(atom["trace_card"]["primary_bucket"] for atom in atoms).items())),
        "usage_totals": dict(sorted(usage_totals.items())),
        "error_count": len(errors),
        "errors": errors[:50],
    }
    return atoms, report


def atom_from_item(
    item: dict[str, Any],
    *,
    atom_index: int,
    batch_custom_id: str,
    batch_line: int,
    item_index: int,
    response_model: str,
    expected_cards: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    trace_id = str(item.get("trace_id") or "")
    trace_card = item.get("trace_card")
    user_prompt = str(item.get("user_prompt") or "").strip()
    if not trace_id:
        raise ValueError("Missing trace_id.")
    if not isinstance(trace_card, dict):
        raise ValueError(f"{trace_id}: missing trace_card object.")
    validate_trace_card(trace_id, trace_card)
    if expected_cards is not None:
        expected_card = expected_cards.get(trace_id)
        if expected_card is None:
            raise ValueError(f"{trace_id}: trace_id was not present in expected trace cards.")
        if normalize_trace_card(trace_card) != normalize_trace_card(expected_card):
            raise ValueError(
                f"{trace_id}: returned trace_card does not match expected trace card."
            )
        trace_card = expected_card
    if len(user_prompt) < 40:
        raise ValueError(f"{trace_id}: user_prompt is too short.")

    text_hash = hashlib.sha1(user_prompt.encode("utf-8")).hexdigest()
    return {
        "id": f"{SOURCE_NAME}_{atom_index:06d}",
        "source": SOURCE_NAME,
        "region": "full",
        "text": user_prompt,
        "trace_id": trace_id,
        "trace_card": {
            "primary_bucket": trace_card["primary_bucket"],
            "constraints_count": int(trace_card["constraints_count"]),
            "topic": str(trace_card["topic"]),
            "difficulty": trace_card["difficulty"],
            "length_target": trace_card["length_target"],
            "response_format": trace_card["response_format"],
        },
        "batch_custom_id": batch_custom_id,
        "batch_line": batch_line,
        "batch_item_index": item_index,
        "response_model": response_model,
        "text_hash": text_hash,
    }


def read_expected_trace_cards(path: Path) -> dict[str, dict[str, Any]]:
    cards: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            card = json.loads(line)
            trace_id = str(card.get("trace_id") or "")
            if not trace_id:
                raise ValueError(f"{path}:{line_number}: missing trace_id.")
            if trace_id in cards:
                raise ValueError(f"{path}:{line_number}: duplicate trace_id {trace_id}.")
            validate_trace_card(trace_id, card)
            cards[trace_id] = normalize_trace_card(card)
    if not cards:
        raise ValueError(f"{path} contained no expected trace cards.")
    return cards


def normalize_trace_card(trace_card: dict[str, Any]) -> dict[str, Any]:
    return {
        "primary_bucket": str(trace_card["primary_bucket"]),
        "constraints_count": int(trace_card["constraints_count"]),
        "topic": str(trace_card["topic"]),
        "difficulty": str(trace_card["difficulty"]),
        "length_target": str(trace_card["length_target"]),
        "response_format": str(trace_card["response_format"]),
    }


def validate_trace_card(trace_id: str, trace_card: dict[str, Any]) -> None:
    bucket = trace_card.get("primary_bucket")
    difficulty = trace_card.get("difficulty")
    length_target = trace_card.get("length_target")
    response_format = trace_card.get("response_format")
    constraints_count = trace_card.get("constraints_count")
    topic = trace_card.get("topic")
    if bucket not in BUCKETS:
        raise ValueError(f"{trace_id}: unsupported primary_bucket {bucket!r}.")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"{trace_id}: unsupported difficulty {difficulty!r}.")
    if length_target not in LENGTH_TARGETS:
        raise ValueError(f"{trace_id}: unsupported length_target {length_target!r}.")
    if response_format not in RESPONSE_FORMATS:
        raise ValueError(f"{trace_id}: unsupported response_format {response_format!r}.")
    if not isinstance(constraints_count, int) or not 2 <= constraints_count <= 5:
        raise ValueError(f"{trace_id}: constraints_count must be an integer from 2 to 5.")
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError(f"{trace_id}: topic must be a non-empty string.")


def extract_response_body(batch_row: dict[str, Any]) -> dict[str, Any]:
    if batch_row.get("error"):
        raise ValueError(f"Batch row error: {batch_row['error']}")
    response = batch_row.get("response")
    if isinstance(response, dict):
        status_code = int(response.get("status_code") or 0)
        if status_code and status_code >= 400:
            raise ValueError(f"Batch response status_code={status_code}")
        body = response.get("body")
        if isinstance(body, dict):
            return body
    body = batch_row.get("body")
    if isinstance(body, dict):
        return body
    raise ValueError("Could not find response.body in batch row.")


def extract_response_text(body: dict[str, Any]) -> str:
    output_text = body.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    texts: list[str] = []
    for output_item in body.get("output") or []:
        if not isinstance(output_item, dict):
            continue
        for content in output_item.get("content") or []:
            if isinstance(content, dict):
                if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                    texts.append(content["text"])
            elif isinstance(content, str):
                texts.append(content)
    joined = "".join(texts).strip()
    if not joined:
        raise ValueError("Could not extract assistant output text from response body.")
    return joined


def flatten_usage(usage: dict[str, Any]) -> dict[str, int]:
    flattened: dict[str, int] = {}
    for key, value in usage.items():
        if isinstance(value, int):
            flattened[key] = value
        elif isinstance(value, dict):
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, int):
                    flattened[f"{key}.{nested_key}"] = nested_value
    return flattened


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def render_report(report: dict[str, Any]) -> str:
    lines = [
        "# GPT-5.5 IFEval-Like Prompt Parse Report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Batch lines: `{report['batch_line_count']}`",
        f"- Valid atomic prompts: `{report['valid_atomic_count']}`",
        f"- Duplicate prompts skipped: `{report['duplicate_prompt_count']}`",
        f"- Errors: `{report['error_count']}`",
        "",
        "## Buckets",
        "",
        "| bucket | prompts |",
        "|---|---:|",
    ]
    for bucket, count in report["bucket_counts"].items():
        lines.append(f"| {bucket} | {count} |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
