#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.data.atomic import (  # noqa: E402
    AtomicSample,
    build_bartowski_atomic_samples,
    build_mlx_atomic_samples,
    canonical_text,
    canonical_tokens,
)


CHAR_BINS = [60, 120, 256, 512, 1024, 2048, 4096, 8192, 12000]
WORD_BINS = [10, 25, 50, 100, 200, 400, 800, 1600]
TOKEN_BINS = [64, 128, 256, 512, 1024, 2048, 5120, 8192, 12000]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build atomic calibration JSONL files from raw text blobs."
    )
    parser.add_argument("--bartowski-raw", type=Path, required=True)
    parser.add_argument("--mlx-raw", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--near-threshold", type=float, default=92.0)
    parser.add_argument("--bartowski-head-end-line", type=int, default=2480)
    parser.add_argument("--bartowski-tail-start-line", type=int, default=2482)
    parser.add_argument("--top-longest-count", type=int, default=20)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    token_counter = _load_token_counter(args.tokenizer) if args.tokenizer else None

    bartowski_text = args.bartowski_raw.read_text(encoding="utf-8")
    mlx_text = args.mlx_raw.read_text(encoding="utf-8")

    bartowski = build_bartowski_atomic_samples(
        bartowski_text,
        token_counter=token_counter,
        head_end_line=args.bartowski_head_end_line,
        tail_start_line=args.bartowski_tail_start_line,
    )
    mlx = build_mlx_atomic_samples(mlx_text, token_counter=token_counter)

    bartowski_path = args.output_dir / "bartowski_atomic.jsonl"
    mlx_path = args.output_dir / "mlx_atomic.jsonl"
    merged_path = args.output_dir / "merged_dedup_atomic.jsonl"
    near_path = args.output_dir / "overlap_near_duplicates.jsonl"
    report_path = args.output_dir / "atomization_report.md"
    json_report_path = args.output_dir / "overlap_report.json"
    top_longest_path = args.output_dir / "top20_longest_by_gemma_tokens.txt"

    _write_jsonl(bartowski_path, bartowski.samples)
    _write_jsonl(mlx_path, mlx.samples)
    merged = _merge_exact_dedup([bartowski.samples, mlx.samples])
    _write_jsonl(merged_path, merged)

    exact = _exact_overlap(bartowski.samples, mlx.samples)
    near_pairs, near_backend = _near_duplicates(
        bartowski.samples,
        mlx.samples,
        threshold=args.near_threshold,
        exact_hashes=set(exact["hashes"]),
    )
    _write_near_pairs(near_path, near_pairs)
    _write_top_longest(
        top_longest_path,
        [*bartowski.samples, *mlx.samples],
        limit=args.top_longest_count,
    )

    summary = _build_summary(
        bartowski=bartowski.samples,
        mlx=mlx.samples,
        merged=merged,
        bartowski_dropped=bartowski.dropped,
        mlx_dropped=mlx.dropped,
        bartowski_repaired=bartowski.repaired,
        mlx_repaired=mlx.repaired,
        bartowski_raw_span_count=bartowski.raw_span_count,
        mlx_raw_span_count=mlx.raw_span_count,
        exact=exact,
        near_pairs=near_pairs,
        near_backend=near_backend,
        tokenizer=args.tokenizer,
        generated_at=datetime.now(timezone.utc).isoformat(),
        head_end_line=args.bartowski_head_end_line,
        tail_start_line=args.bartowski_tail_start_line,
        near_threshold=args.near_threshold,
        output_files={
            "bartowski_atomic": str(bartowski_path),
            "mlx_atomic": str(mlx_path),
            "merged_dedup_atomic": str(merged_path),
            "near_duplicates": str(near_path),
            "report": str(report_path),
            "json_report": str(json_report_path),
            "top_longest": str(top_longest_path),
        },
    )

    json_report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(_render_markdown(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "counts": summary["counts"],
                "length_summary": summary["length_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _load_token_counter(tokenizer_id: str) -> Callable[[str], int]:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    tokenizer = _load_hf_auto_tokenizer(tokenizer_id, token=token)
    if tokenizer is None:
        return _load_tokenizer_json_counter(tokenizer_id, token=token)

    def count_tokens(text: str) -> int:
        encoded = tokenizer(text, add_special_tokens=False)
        return len(encoded["input_ids"])

    return count_tokens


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


def _load_tokenizer_json_counter(
    tokenizer_id: str,
    *,
    token: str | None,
) -> Callable[[str], int]:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer_path = hf_hub_download(
        repo_id=tokenizer_id,
        filename="tokenizer.json",
        token=token,
    )
    tokenizer = Tokenizer.from_file(tokenizer_path)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count_tokens


def _write_jsonl(path: Path, samples: list[AtomicSample]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_json_dict(), ensure_ascii=False) + "\n")


def _write_near_pairs(path: Path, pairs: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")


def _write_top_longest(
    path: Path,
    samples: list[AtomicSample],
    *,
    limit: int,
) -> None:
    if limit <= 0:
        path.write_text("", encoding="utf-8")
        return

    have_tokens = all(sample.token_len is not None for sample in samples)
    sort_key = (
        (lambda sample: sample.token_len or 0)
        if have_tokens
        else (lambda sample: sample.char_len)
    )
    order_label = "Gemma tokens" if have_tokens else "chars"
    lines = [
        f"# Top {limit} Longest Atomic Samples By {order_label}",
        "",
    ]
    for rank, sample in enumerate(
        sorted(samples, key=sort_key, reverse=True)[:limit],
        start=1,
    ):
        lines.extend(
            [
                (
                    f"===== #{rank} {sample.id} "
                    f"source={sample.source} region={sample.region} "
                    f"lines={sample.line_start}-{sample.line_end} "
                    f"chars={sample.char_len} words={sample.word_len} "
                    f"tokens={sample.token_len} hash={sample.hash} ====="
                ),
                sample.text.rstrip(),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _merge_exact_dedup(sample_groups: list[list[AtomicSample]]) -> list[AtomicSample]:
    merged: list[AtomicSample] = []
    seen: set[str] = set()
    for samples in sample_groups:
        for sample in samples:
            if sample.hash in seen:
                continue
            seen.add(sample.hash)
            merged.append(sample)
    return merged


def _exact_overlap(
    bartowski: list[AtomicSample],
    mlx: list[AtomicSample],
) -> dict[str, object]:
    b_by_hash = {sample.hash: sample.id for sample in bartowski}
    m_by_hash = {sample.hash: sample.id for sample in mlx}
    hashes = sorted(set(b_by_hash) & set(m_by_hash))
    return {
        "hashes": hashes,
        "count": len(hashes),
        "bartowski_ids": [b_by_hash[text_hash] for text_hash in hashes],
        "mlx_ids": [m_by_hash[text_hash] for text_hash in hashes],
    }


def _near_duplicates(
    bartowski: list[AtomicSample],
    mlx: list[AtomicSample],
    *,
    threshold: float,
    exact_hashes: set[str],
) -> tuple[list[dict[str, object]], str]:
    scorer, backend = _load_near_scorer()
    mlx_canon = [canonical_text(sample.text) for sample in mlx]
    mlx_tokens = [set(canonical_tokens(sample.text)) for sample in mlx]
    token_frequency: Counter[str] = Counter()
    for tokens in mlx_tokens:
        token_frequency.update(token for token in tokens if len(token) >= 4)

    token_index: dict[str, list[int]] = defaultdict(list)
    for index, tokens in enumerate(mlx_tokens):
        for token in tokens:
            if len(token) >= 4:
                token_index[token].append(index)

    pairs: list[dict[str, object]] = []
    for b_sample in bartowski:
        if b_sample.hash in exact_hashes:
            continue
        b_tokens = set(canonical_tokens(b_sample.text))
        rare_tokens = sorted(
            (token for token in b_tokens if token_frequency.get(token, 0) > 0),
            key=lambda token: token_frequency[token],
        )[:8]
        candidate_ids: set[int] = set()
        for token in rare_tokens:
            candidate_ids.update(token_index[token])
        if not candidate_ids:
            continue

        b_canon = canonical_text(b_sample.text)
        best_score = 0.0
        best_m: AtomicSample | None = None
        for m_index in candidate_ids:
            m_sample = mlx[m_index]
            if m_sample.hash in exact_hashes:
                continue
            ratio = _length_ratio(b_sample.char_len, m_sample.char_len)
            if ratio < 0.35 or ratio > 2.85:
                continue
            score = scorer(b_canon, mlx_canon[m_index])
            if score > best_score:
                best_score = score
                best_m = m_sample

        if best_m is None or best_score <= threshold:
            continue
        pairs.append(
            {
                "bartowski_id": b_sample.id,
                "mlx_id": best_m.id,
                "score": round(best_score, 3),
                "bartowski_hash": b_sample.hash,
                "mlx_hash": best_m.hash,
                "bartowski_char_len": b_sample.char_len,
                "mlx_char_len": best_m.char_len,
                "bartowski_preview": _preview(b_sample.text),
                "mlx_preview": _preview(best_m.text),
            }
        )
    return pairs, backend


def _load_near_scorer() -> tuple[Callable[[str, str], float], str]:
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return _stdlib_token_set_ratio, "stdlib_token_set_ratio"

    def score(left: str, right: str) -> float:
        return float(fuzz.token_set_ratio(left, right))

    return score, "rapidfuzz.token_set_ratio"


def _stdlib_token_set_ratio(left: str, right: str) -> float:
    left_tokens = set(canonical_tokens(left))
    right_tokens = set(canonical_tokens(right))
    if not left_tokens or not right_tokens:
        return 0.0

    intersection = " ".join(sorted(left_tokens & right_tokens))
    left_remainder = " ".join(sorted(left_tokens - right_tokens))
    right_remainder = " ".join(sorted(right_tokens - left_tokens))
    left_combined = " ".join(part for part in [intersection, left_remainder] if part)
    right_combined = " ".join(part for part in [intersection, right_remainder] if part)
    return 100.0 * max(
        SequenceMatcher(None, intersection, left_combined).ratio(),
        SequenceMatcher(None, intersection, right_combined).ratio(),
        SequenceMatcher(None, left_combined, right_combined).ratio(),
    )


def _length_ratio(left: int, right: int) -> float:
    shorter = max(1, min(left, right))
    longer = max(left, right)
    return longer / shorter


def _preview(text: str) -> str:
    return " ".join(text.split())[:180]


def _build_summary(
    *,
    bartowski: list[AtomicSample],
    mlx: list[AtomicSample],
    merged: list[AtomicSample],
    bartowski_dropped: dict[str, int],
    mlx_dropped: dict[str, int],
    bartowski_repaired: dict[str, int],
    mlx_repaired: dict[str, int],
    bartowski_raw_span_count: int,
    mlx_raw_span_count: int,
    exact: dict[str, object],
    near_pairs: list[dict[str, object]],
    near_backend: str,
    tokenizer: str | None,
    generated_at: str,
    head_end_line: int,
    tail_start_line: int,
    near_threshold: float,
    output_files: dict[str, str],
) -> dict[str, object]:
    exact_b_ids = set(exact["bartowski_ids"])
    exact_m_ids = set(exact["mlx_ids"])
    near_b_ids = {str(pair["bartowski_id"]) for pair in near_pairs}
    near_m_ids = {str(pair["mlx_id"]) for pair in near_pairs}
    overlap_b_ids = exact_b_ids | near_b_ids
    overlap_m_ids = exact_m_ids | near_m_ids

    counts = {
        "bartowski_atomic_count": len(bartowski),
        "bartowski_head_count": sum(1 for sample in bartowski if sample.region == "head"),
        "bartowski_tail_count": sum(1 for sample in bartowski if sample.region == "tail"),
        "mlx_atomic_count": len(mlx),
        "exact_cross_source_duplicates": exact["count"],
        "near_cross_source_duplicates": len(near_pairs),
        "bartowski_unique_after_exact_and_near": len(bartowski) - len(overlap_b_ids),
        "mlx_unique_after_exact_and_near": len(mlx) - len(overlap_m_ids),
        "overlap_kept_from_bartowski": len(overlap_b_ids),
        "merged_exact_dedup_count": len(merged),
    }
    return {
        "generated_at": generated_at,
        "tokenizer": tokenizer,
        "bartowski_boundary": {
            "head_end_line_0_based_inclusive": head_end_line,
            "tail_start_line_0_based_inclusive": tail_start_line,
        },
        "near_duplicate_backend": near_backend,
        "near_duplicate_threshold": near_threshold,
        "counts": counts,
        "filters": {
            "bartowski_raw_span_count": bartowski_raw_span_count,
            "bartowski_dropped": bartowski_dropped,
            "bartowski_repaired": bartowski_repaired,
            "mlx_raw_span_count": mlx_raw_span_count,
            "mlx_dropped": mlx_dropped,
            "mlx_repaired": mlx_repaired,
        },
        "exact_overlap": exact,
        "near_overlap": {
            "count": len(near_pairs),
            "pairs_path": output_files["near_duplicates"],
        },
        "histograms": {
            "chars": {
                "bartowski": _histogram([sample.char_len for sample in bartowski], CHAR_BINS),
                "mlx": _histogram([sample.char_len for sample in mlx], CHAR_BINS),
                "merged_exact_dedup": _histogram([sample.char_len for sample in merged], CHAR_BINS),
            },
            "words": {
                "bartowski": _histogram([sample.word_len for sample in bartowski], WORD_BINS),
                "mlx": _histogram([sample.word_len for sample in mlx], WORD_BINS),
                "merged_exact_dedup": _histogram([sample.word_len for sample in merged], WORD_BINS),
            },
            "tokens": _token_histograms(bartowski=bartowski, mlx=mlx, merged=merged),
        },
        "length_summary": {
            "bartowski_head": _length_summary(
                [sample for sample in bartowski if sample.region == "head"]
            ),
            "bartowski_tail": _length_summary(
                [sample for sample in bartowski if sample.region == "tail"]
            ),
            "mlx": _length_summary(mlx),
            "merged": _length_summary(merged),
        },
        "output_files": output_files,
    }


def _histogram(values: list[int], bins: list[int]) -> dict[str, int]:
    labels = [f"<{bins[0]}"]
    labels.extend(f"{bins[index - 1]}-{bins[index] - 1}" for index in range(1, len(bins)))
    labels.append(f">={bins[-1]}")
    counts = dict.fromkeys(labels, 0)
    for value in values:
        placed = False
        for index, upper in enumerate(bins):
            if value < upper:
                counts[labels[index]] += 1
                placed = True
                break
        if not placed:
            counts[labels[-1]] += 1
    return counts


def _token_histograms(
    *,
    bartowski: list[AtomicSample],
    mlx: list[AtomicSample],
    merged: list[AtomicSample],
) -> dict[str, object]:
    if any(sample.token_len is None for sample in [*bartowski, *mlx]):
        return {
            "available": False,
            "reason": "tokenizer was not provided; token_len fields are null",
        }
    return {
        "available": True,
        "bartowski": _histogram([sample.token_len or 0 for sample in bartowski], TOKEN_BINS),
        "mlx": _histogram([sample.token_len or 0 for sample in mlx], TOKEN_BINS),
        "merged_exact_dedup": _histogram([sample.token_len or 0 for sample in merged], TOKEN_BINS),
    }


def _length_summary(samples: list[AtomicSample]) -> dict[str, int | None]:
    token_values = [
        sample.token_len for sample in samples if sample.token_len is not None
    ]
    token_stats = _value_stats(token_values) if token_values else None
    return {
        "count": len(samples),
        **{
            f"char_{key}": value
            for key, value in _value_stats([sample.char_len for sample in samples]).items()
        },
        **{
            f"word_{key}": value
            for key, value in _value_stats([sample.word_len for sample in samples]).items()
        },
        "token_p50": token_stats["p50"] if token_stats else None,
        "token_p90": token_stats["p90"] if token_stats else None,
        "token_p99": token_stats["p99"] if token_stats else None,
        "token_max": token_stats["max"] if token_stats else None,
    }


def _value_stats(values: list[int]) -> dict[str, int]:
    if not values:
        return {"p50": 0, "p90": 0, "p99": 0, "max": 0}
    sorted_values = sorted(values)
    return {
        "p50": _nearest_rank(sorted_values, 50),
        "p90": _nearest_rank(sorted_values, 90),
        "p99": _nearest_rank(sorted_values, 99),
        "max": sorted_values[-1],
    }


def _nearest_rank(sorted_values: list[int], percentile: int) -> int:
    rank = max(1, math.ceil((percentile / 100.0) * len(sorted_values)))
    return sorted_values[rank - 1]


def _render_markdown(summary: dict[str, object]) -> str:
    counts = summary["counts"]
    filters = summary["filters"]
    histograms = summary["histograms"]
    length_summary = summary["length_summary"]
    output_files = summary["output_files"]
    lines = [
        "# Calibration Atomic Data Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Tokenizer: `{summary['tokenizer'] or 'not used'}`",
        f"- Near duplicate backend: `{summary['near_duplicate_backend']}`",
        f"- Near duplicate threshold: `{summary['near_duplicate_threshold']}`",
        "- Merge policy: `merged_dedup_atomic.jsonl` removes exact normalized "
        "cross-source duplicates only; near duplicates are report-only.",
        "- Bartowski boundary is 0-based inclusive: "
        f"head ends at `{summary['bartowski_boundary']['head_end_line_0_based_inclusive']}`, "
        f"tail starts at `{summary['bartowski_boundary']['tail_start_line_0_based_inclusive']}`.",
        "",
        "## Counts",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key, value in counts.items():
        lines.append(f"| `{key}` | {value} |")

    lines.extend(
        [
            "",
            "## Filter Drops",
            "",
            "| source | raw spans | dropped |",
            "|---|---:|---|",
            "| bartowski_v5 | "
            f"{filters['bartowski_raw_span_count']} | "
            f"`{json.dumps(filters['bartowski_dropped'], ensure_ascii=False)}` |",
            "| mlx_v5 | "
            f"{filters['mlx_raw_span_count']} | "
            f"`{json.dumps(filters['mlx_dropped'], ensure_ascii=False)}` |",
            "",
            "## Repairs",
            "",
            "| source | repairs |",
            "|---|---|",
            "| bartowski_v5 | "
            f"`{json.dumps(filters['bartowski_repaired'], ensure_ascii=False)}` |",
            "| mlx_v5 | "
            f"`{json.dumps(filters['mlx_repaired'], ensure_ascii=False)}` |",
            "",
            "## Length Summary",
            "",
            _render_length_summary_table(length_summary),
            "",
            "## Character Histogram",
            "",
            _render_histogram_table(histograms["chars"]),
            "",
            "## Word Histogram",
            "",
            _render_histogram_table(histograms["words"]),
            "",
            "## Token Histogram",
            "",
        ]
    )
    token_hist = histograms["tokens"]
    if not token_hist.get("available"):
        lines.append(str(token_hist["reason"]))
    else:
        lines.append(
            _render_histogram_table(
                {
                    key: value
                    for key, value in token_hist.items()
                    if key != "available"
                }
            )
        )

    lines.extend(["", "## Files", "", "| artifact | path |", "|---|---|"])
    for name, path in output_files.items():
        lines.append(f"| `{name}` | `{path}` |")
    lines.append("")
    return "\n".join(lines)


def _render_length_summary_table(
    length_summary: dict[str, dict[str, int | None]],
) -> str:
    columns = [
        "count",
        "char_p50",
        "char_p90",
        "char_p99",
        "char_max",
        "word_p50",
        "word_p90",
        "word_p99",
        "word_max",
        "token_p50",
        "token_p90",
        "token_p99",
        "token_max",
    ]
    lines = [
        "| source/region | " + " | ".join(columns) + " |",
        "|---|" + "|".join("---:" for _ in columns) + "|",
    ]
    for name, stats in length_summary.items():
        values = [
            "" if stats[column] is None else str(stats[column])
            for column in columns
        ]
        lines.append("| " + name + " | " + " | ".join(values) + " |")
    return "\n".join(lines)


def _render_histogram_table(histogram_group: dict[str, dict[str, int]]) -> str:
    sources = list(histogram_group)
    bins = list(histogram_group[sources[0]])
    lines = [
        "| bin | " + " | ".join(sources) + " |",
        "|---|" + "|".join("---:" for _ in sources) + "|",
    ]
    for label in bins:
        values = [str(histogram_group[source][label]) for source in sources]
        lines.append("| " + label + " | " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
