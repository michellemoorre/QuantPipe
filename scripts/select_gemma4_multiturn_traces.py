#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "gemma4_multiturn_trace_selection_v0"
SOURCE_NAME = "gpt55_gemma4_multiturn_v0"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select a small balanced set of Gemma4 short multi-turn calibration traces."
    )
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-bucket", type=int, default=4)
    parser.add_argument("--thinking-per-bucket", type=int, default=1)
    parser.add_argument("--min-trace-chars", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidates = read_jsonl(args.candidates)
    selected, rejected, report = select_traces(
        candidates,
        per_bucket=args.per_bucket,
        thinking_per_bucket=args.thinking_per_bucket,
        min_trace_chars=args.min_trace_chars,
    )

    selected_path = args.output_dir / f"gemma4_multiturn_trace_selected{len(selected)}.jsonl"
    rejected_path = args.output_dir / "gemma4_multiturn_trace_rejected.jsonl"
    report_json = args.output_dir / "gemma4_multiturn_trace_selection_report.json"
    report_md = args.output_dir / "gemma4_multiturn_trace_selection_report.md"

    write_jsonl(selected_path, selected)
    write_jsonl(rejected_path, rejected)
    report = {
        **report,
        "schema_version": SCHEMA_VERSION,
        "source": SOURCE_NAME,
        "generated_at": utc_now(),
        "candidates": str(args.candidates),
        "selected_path": str(selected_path),
        "selected_sha256": sha256_file(selected_path),
        "rejected_path": str(rejected_path),
    }
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(render_report(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def select_traces(
    candidates: list[dict[str, Any]],
    *,
    per_bucket: int,
    thinking_per_bucket: int,
    min_trace_chars: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if per_bucket <= 0:
        raise ValueError("per_bucket must be positive.")
    if thinking_per_bucket < 0 or thinking_per_bucket > per_bucket:
        raise ValueError("thinking_per_bucket must be in [0, per_bucket].")

    valid: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for trace in candidates:
        reasons = rejection_reasons(trace, min_trace_chars=min_trace_chars)
        text_hash = trace.get("text_hash") or transcript_hash(trace)
        if text_hash in seen_hashes:
            reasons.append("duplicate_transcript")
        if reasons:
            rejected.append(rejection_row(trace, reasons))
            continue
        seen_hashes.add(str(text_hash))
        payload = dict(trace)
        payload["selection_score"] = selection_score(trace)
        valid.append(payload)

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trace in valid:
        by_bucket[str(trace["trace_card"]["primary_bucket"])].append(trace)

    selected: list[dict[str, Any]] = []
    shortfalls: list[dict[str, Any]] = []
    for bucket in sorted(by_bucket):
        bucket_traces = sorted(
            by_bucket[bucket],
            key=lambda trace: (-float(trace["selection_score"]), str(trace["trace_id"])),
        )
        want_thinking = thinking_per_bucket
        want_nonthinking = per_bucket - thinking_per_bucket
        thinking = [trace for trace in bucket_traces if bool(trace.get("thinking"))]
        nonthinking = [trace for trace in bucket_traces if not bool(trace.get("thinking"))]
        chosen = [*thinking[:want_thinking], *nonthinking[:want_nonthinking]]
        if len(thinking) < want_thinking or len(nonthinking) < want_nonthinking:
            shortfalls.append(
                {
                    "bucket": bucket,
                    "thinking_available": len(thinking),
                    "thinking_required": want_thinking,
                    "nonthinking_available": len(nonthinking),
                    "nonthinking_required": want_nonthinking,
                }
            )
        selected.extend(sorted(chosen, key=lambda trace: str(trace["trace_id"])))

    for trace in valid:
        if trace not in selected:
            rejected.append(rejection_row(trace, ["not_selected"]))

    if shortfalls:
        raise ValueError(f"Could not satisfy per-bucket selection quotas: {shortfalls}")

    report = {
        "candidate_count": len(candidates),
        "valid_candidate_count": len(valid),
        "selected_count": len(selected),
        "rejected_count": len(rejected),
        "per_bucket": per_bucket,
        "thinking_per_bucket": thinking_per_bucket,
        "min_trace_chars": min_trace_chars,
        "bucket_counts": dict(sorted(Counter(trace["trace_card"]["primary_bucket"] for trace in selected).items())),
        "thinking_counts": dict(sorted(Counter(str(trace.get("thinking")).lower() for trace in selected).items())),
        "response_format_counts": dict(
            sorted(Counter(trace["trace_card"].get("response_format") for trace in selected).items())
        ),
        "quality": quality_summary(selected),
    }
    return selected, rejected, report


def rejection_reasons(trace: dict[str, Any], *, min_trace_chars: int = 0) -> list[str]:
    reasons: list[str] = []
    if not trace.get("trace_id"):
        reasons.append("missing_trace_id")
    card = trace.get("trace_card")
    if not isinstance(card, dict) or not card.get("primary_bucket"):
        reasons.append("missing_trace_card")
    messages = trace.get("messages")
    if not isinstance(messages, list) or len(messages) < 4 or len(messages) % 2 != 0:
        reasons.append("expected_even_multiturn_messages")
        return reasons
    for index, row in enumerate(messages, start=1):
        role = "user" if index % 2 == 1 else "assistant"
        if row.get("role") != role:
            reasons.append(f"bad_role_{index}")
        content = str(row.get("content") or "").strip()
        if not content:
            reasons.append(f"empty_message_{index}")
        if role == "user" and len(content) < 40:
            reasons.append(f"short_user_{index}")
        if role == "assistant" and len(content) < 40:
            reasons.append(f"short_assistant_{index}")
        generation = row.get("generation") or {}
        if role == "assistant" and generation.get("truncated"):
            reasons.append(f"truncated_assistant_{index}")
    if min_trace_chars > 0 and len(render_plain_transcript(trace)) < min_trace_chars:
        reasons.append("short_trace")
    quality = trace.get("quality") or {}
    for reason in quality.get("reasons") or []:
        if reason not in reasons:
            reasons.append(str(reason))
    return reasons


def selection_score(trace: dict[str, Any]) -> float:
    messages = trace.get("messages") or []
    char_lengths = [len(str(row.get("content") or "")) for row in messages]
    length_score = min(sum(char_lengths) / 1600.0, 1.0)
    structure_score = structured_character_score("\n".join(str(row.get("content") or "") for row in messages))
    non_ascii = non_ascii_ratio("\n".join(str(row.get("content") or "") for row in messages))
    non_ascii_score = min(non_ascii * 20.0, 0.25)
    return length_score + structure_score + non_ascii_score


def structured_character_score(text: str) -> float:
    markers = ["{", "}", "[", "]", "`", "|", "#", "\n-", "\n1", ":", ";"]
    return min(sum(1 for marker in markers if marker in text) * 0.08, 0.8)


def quality_summary(traces: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = sorted(len(render_plain_transcript(trace)) for trace in traces)
    if not lengths:
        return {"char_min": None, "char_p50": None, "char_max": None}
    text = "\n".join(render_plain_transcript(trace) for trace in traces)
    openings = Counter(normalize_opening(first_user_message(trace)) for trace in traces)
    return {
        "char_min": lengths[0],
        "char_p50": lengths[len(lengths) // 2],
        "char_max": lengths[-1],
        "non_ascii_ratio": non_ascii_ratio(text),
        "common_first_user_openings": openings.most_common(10),
    }


def rejection_row(trace: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    return {
        "trace_id": trace.get("trace_id") or trace.get("id"),
        "reasons": reasons,
        "primary_bucket": (trace.get("trace_card") or {}).get("primary_bucket"),
        "thinking": trace.get("thinking"),
    }


def transcript_hash(trace: dict[str, Any]) -> str:
    return hashlib.sha1(render_plain_transcript(trace).encode("utf-8")).hexdigest()


def render_plain_transcript(trace: dict[str, Any]) -> str:
    return "\n".join(
        f"{row.get('role')}: {row.get('content')}"
        for row in trace.get("messages") or []
    )


def first_user_message(trace: dict[str, Any]) -> str:
    for row in trace.get("messages") or []:
        if row.get("role") == "user":
            return str(row.get("content") or "")
    return ""


def normalize_opening(text: str, *, words: int = 4) -> str:
    return " ".join(str(text).lower().split()[:words])


def non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(1 for char in text if ord(char) > 127) / len(text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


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


def render_report(report: dict[str, Any]) -> str:
    lines = [
        "# Gemma4 Multi-Turn Trace Selection Report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Candidates: `{report['candidate_count']}`",
        f"- Selected: `{report['selected_count']}`",
        f"- Rejected: `{report['rejected_count']}`",
        "",
        "## Selected Buckets",
        "",
        "| bucket | traces |",
        "|---|---:|",
    ]
    for bucket, count in report["bucket_counts"].items():
        lines.append(f"| {bucket} | {count} |")
    lines.extend(
        [
            "",
            "## Thinking",
            "",
            "| thinking | traces |",
            "|---|---:|",
        ]
    )
    for key, count in report["thinking_counts"].items():
        lines.append(f"| {key} | {count} |")
    lines.append("")
    return "\n".join(lines)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
