#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_GROUP_RATIOS = {
    "instruction_chat": 0.35,
    "synthetic_hq": 0.15,
    "math_science": 0.15,
    "code": 0.12,
    "tool_function": 0.08,
    "self_calibration": 0.08,
    "multilingual_general": 0.05,
    "safety": 0.02,
}

SOURCE_GROUPS = {
    "ultrachat": "instruction_chat",
    "openhermes": "instruction_chat",
    "tulu3": "instruction_chat",
    "gpt55_gemma4_multiturn": "instruction_chat",
    "magpie": "synthetic_hq",
    "synthetic_domain_mix": "synthetic_hq",
    "sciq": "math_science",
    "mmlu_pro": "math_science",
    "gsm8k": "math_science",
    "math": "math_science",
    "arc": "math_science",
    "openbookqa": "math_science",
    "apps": "code",
    "taco": "code",
    "code": "code",
    "xlam": "tool_function",
    "toolbench": "tool_function",
    "tool": "tool_function",
    "gemma_bos_self_calib": "self_calibration",
    "bos_self_calib": "self_calibration",
    "base_prior": "multilingual_general",
    "wikipedia": "multilingual_general",
    "mc4": "multilingual_general",
    "wildjailbreak": "safety",
}

DEFAULT_EXCLUDED_SOURCES = {"random_real_token_chimera"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build natural train/val row-view datasets for E2B KLFT/RCO/GSQ."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="google/gemma-4-E2B-it")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--source-atom", action="append", default=[])
    parser.add_argument(
        "--hf-source",
        action="append",
        default=[],
        help="source=dataset[:config],split,limit. Example: ultrachat=HuggingFaceH4/ultrachat_200k,train_sft,20000",
    )
    parser.add_argument("--allow-source-failures", action="store_true", default=True)
    parser.add_argument("--exclude-source", action="append", default=[])
    parser.add_argument("--group-ratio", action="append", default=[])
    parser.add_argument(
        "--split-spec",
        action="append",
        default=[],
        help="ctx_len:train_count:val_count. Default builds 512, 2048, and 5120 splits.",
    )
    parser.add_argument("--min-token-ratio-long", type=float, default=0.40)
    parser.add_argument("--max-raw-chars", type=int, default=120_000)
    parser.add_argument("--hf-shuffle-buffer", type=int, default=10_000)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    codec = load_text_codec(args.tokenizer)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    excluded_sources = set(DEFAULT_EXCLUDED_SOURCES)
    excluded_sources.update(str(item) for item in args.exclude_source)
    group_ratios = {**DEFAULT_GROUP_RATIOS, **parse_float_map(args.group_ratio)}
    split_specs = parse_split_specs(args.split_spec)

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for atom_path in args.source_atom:
        try:
            rows.extend(load_existing_atoms(Path(atom_path), codec=codec, max_chars=int(args.max_raw_chars)))
        except Exception as exc:
            failures.append({"source": "source_atom", "path": str(atom_path), "error": str(exc)})
            if not args.allow_source_failures:
                raise

    for spec in args.hf_source:
        source, dataset, config, split, limit = parse_hf_source(spec)
        try:
            rows.extend(
                load_hf_rows(
                    source=source,
                    dataset=dataset,
                    config=config,
                    split=split,
                    limit=limit,
                    seed=args.seed,
                    codec=codec,
                    max_chars=int(args.max_raw_chars),
                    shuffle_buffer=int(args.hf_shuffle_buffer),
                )
            )
        except Exception as exc:
            failures.append({"source": source, "dataset": dataset, "split": split, "error": str(exc)})
            if not args.allow_source_failures:
                raise

    rows = normalize_and_dedupe_rows(rows, codec=codec, excluded_sources=excluded_sources)
    if not rows:
        raise RuntimeError("No train rows survived filtering.")
    rng.shuffle(rows)

    atom_path = args.output_dir / "train_atoms.jsonl"
    write_jsonl(atom_path, rows)

    outputs: dict[str, list[dict[str, Any]]] = {}
    split_summaries: dict[str, Any] = {}
    for ctx_len, train_count, val_count in split_specs:
        train_rows, val_rows = build_split(
            rows,
            ctx_len=ctx_len,
            train_count=train_count,
            val_count=val_count,
            group_ratios=group_ratios,
            seed=args.seed + ctx_len,
            codec=codec,
            min_token_ratio_long=float(args.min_token_ratio_long),
        )
        train_name = f"T_chat_train{train_count}_{ctx_len}.jsonl"
        val_name = f"T_chat_val{val_count}_{ctx_len}.jsonl"
        outputs[train_name] = train_rows
        outputs[val_name] = val_rows
        split_summaries[f"train_{ctx_len}"] = summarize_rows(train_rows)
        split_summaries[f"val_{ctx_len}"] = summarize_rows(val_rows)

    for filename, payload in outputs.items():
        write_jsonl(args.output_dir / filename, payload)

    manifest = {
        "schema": "gemma4_e2b_train_v3",
        "generated_at": utc_now(),
        "tokenizer": args.tokenizer,
        "seed": args.seed,
        "excluded_sources": sorted(excluded_sources),
        "source_atoms": [str(path) for path in args.source_atom],
        "hf_sources": args.hf_source,
        "failures": failures,
        "row_count": len(rows),
        "source_counts": dict(sorted(Counter(str(row["source"]) for row in rows).items())),
        "source_group_counts": dict(sorted(Counter(str(row["source_group"]) for row in rows).items())),
        "group_ratios": group_ratios,
        "split_specs": [
            {"ctx_len": ctx_len, "train_count": train_count, "val_count": val_count}
            for ctx_len, train_count, val_count in split_specs
        ],
        "outputs": {
            filename: {
                "file": filename,
                "count": len(payload),
                **summarize_rows(payload),
            }
            for filename, payload in outputs.items()
        },
        "split_summaries": split_summaries,
    }
    write_json(args.output_dir / "train_v3_manifest.json", manifest)
    write_report(args.output_dir / "train_v3_report.md", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


class TextCodec:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def encode(self, text: str) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=False)
        return [int(token_id) for token_id in encoded["input_ids"]]

    def decode(self, input_ids: list[int]) -> str:
        return str(self.tokenizer.decode(input_ids, skip_special_tokens=False))

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def truncate(self, text: str, ctx_len: int) -> tuple[str, int]:
        token_ids = self.encode(text)
        if len(token_ids) <= ctx_len:
            return text, len(token_ids)
        clipped = self.decode(token_ids[:ctx_len])
        return clipped, ctx_len


def load_text_codec(tokenizer_id: str) -> TextCodec:
    from transformers import AutoProcessor, AutoTokenizer

    token = hf_token()
    tokenizer = None
    try:
        processor = AutoProcessor.from_pretrained(tokenizer_id, token=token)
        tokenizer = getattr(processor, "tokenizer", None)
    except Exception:
        tokenizer = None
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token)
    return TextCodec(tokenizer)


def hf_token() -> str | None:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )


def load_existing_atoms(path: Path, *, codec: TextCodec, max_chars: int) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        source = str(row.get("source") or infer_source_from_row(row) or "existing")
        out.append(
            make_row(
                row_id=str(row.get("id") or row.get("view_id") or f"{source}_{index:06d}"),
                source=source,
                text=text[:max_chars],
                codec=codec,
                metadata={
                    "loaded_from": str(path),
                    "source_metadata": row.get("metadata"),
                    "source_counts": row.get("source_counts"),
                },
            )
        )
    return out


def load_hf_rows(
    *,
    source: str,
    dataset: str,
    config: str | None,
    split: str,
    limit: int,
    seed: int,
    codec: TextCodec,
    max_chars: int,
    shuffle_buffer: int,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    token = hf_token()
    if token:
        kwargs["token"] = token
    if config:
        ds = load_dataset(dataset, config, **kwargs)
    else:
        ds = load_dataset(dataset, **kwargs)
    try:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    except Exception:
        pass

    out: list[dict[str, Any]] = []
    for row in ds:
        text = render_source_row(row)
        if not text or len(text) < 32:
            continue
        out.append(
            make_row(
                row_id=f"{source}_{len(out):08d}",
                source=source,
                text=text[:max_chars],
                codec=codec,
                metadata={"hf_dataset": dataset, "hf_config": config, "hf_split": split},
            )
        )
        if len(out) >= limit:
            break
    return out


def render_source_row(row: Any) -> str:
    if not isinstance(row, dict):
        return str(row).strip()

    messages = row.get("messages") or row.get("conversations")
    rendered_messages = render_messages(messages)
    if rendered_messages:
        return rendered_messages

    prompt = first_text(row, ["prompt", "instruction", "question", "query", "problem"])
    response = first_text(row, ["response", "answer", "completion", "output", "solution", "chosen"])
    if prompt and response:
        return f"user: {prompt}\nassistant: {response}"
    if prompt:
        return f"user: {prompt}"

    text = first_text(row, ["text", "content"])
    if text:
        return text

    extracted = extract_strings(row)
    unique: list[str] = []
    seen: set[str] = set()
    for value in sorted(extracted, key=len, reverse=True):
        clean = " ".join(value.split())
        if len(clean) < 32 or clean in seen:
            continue
        unique.append(value.strip())
        seen.add(clean)
        if len(unique) >= 4:
            break
    return "\n\n".join(unique)


def render_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or message.get("from") or "user").lower()
        role = {"human": "user", "gpt": "assistant", "model": "assistant"}.get(role, role)
        if role not in {"system", "user", "assistant"}:
            role = "user" if not parts else "assistant"
        content = message.get("content")
        if content is None:
            content = message.get("value")
        text = render_content(content).strip()
        if text:
            parts.append(f"{role}: {text}")
    return "\n".join(parts)


def render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    pieces.append(text)
            elif isinstance(item, str):
                pieces.append(item)
        return "\n".join(pieces)
    if content is None:
        return ""
    return str(content)


def first_text(row: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def extract_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        out: list[str] = []
        for child in value.values():
            out.extend(extract_strings(child))
        return out
    if isinstance(value, list):
        out: list[str] = []
        for child in value[:32]:
            out.extend(extract_strings(child))
        return out
    return []


def make_row(
    *,
    row_id: str,
    source: str,
    text: str,
    codec: TextCodec,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    token_len = codec.count(text)
    source_group = source_to_group(source)
    return {
        "id": row_id,
        "source": source,
        "source_group": source_group,
        "text": text,
        "token_len": token_len,
        "text_hash": sha256_text(text),
        "metadata": metadata or {},
    }


def normalize_and_dedupe_rows(
    rows: list[dict[str, Any]],
    *,
    codec: TextCodec,
    excluded_sources: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        source = str(row.get("source") or "unknown")
        if source in excluded_sources:
            continue
        text = str(row.get("text") or "").strip()
        if len(text) < 32:
            continue
        digest = sha256_text(" ".join(text.split()))
        if digest in seen:
            continue
        seen.add(digest)
        normalized = dict(row)
        normalized["text"] = text
        normalized["text_hash"] = sha256_text(text)
        normalized["token_len"] = int(row.get("token_len") or codec.count(text))
        normalized["source"] = source
        normalized["source_group"] = str(row.get("source_group") or source_to_group(source))
        out.append(normalized)
    return out


def build_split(
    rows: list[dict[str, Any]],
    *,
    ctx_len: int,
    train_count: int,
    val_count: int,
    group_ratios: dict[str, float],
    seed: int,
    codec: TextCodec,
    min_token_ratio_long: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    candidates = list(rows)
    if ctx_len >= 2048:
        threshold = max(256, int(ctx_len * min_token_ratio_long))
        long_candidates = [row for row in candidates if int(row.get("token_len") or 0) >= threshold]
        if len(long_candidates) >= max(64, min(train_count + val_count, len(candidates)) // 4):
            candidates = long_candidates
    rng.shuffle(candidates)
    val_pool, train_pool = split_val_pool(candidates, val_fraction=0.10)
    train_selected = select_balanced(
        train_pool,
        count=train_count,
        group_ratios=group_ratios,
        seed=seed + 1,
    )
    val_selected = select_balanced(
        val_pool or candidates,
        count=val_count,
        group_ratios=group_ratios,
        seed=seed + 2,
    )
    train_views = materialize_views(train_selected, ctx_len=ctx_len, split="train", codec=codec)
    val_views = materialize_views(val_selected, ctx_len=ctx_len, split="val", codec=codec)
    return train_views, val_views


def split_val_pool(rows: list[dict[str, Any]], *, val_fraction: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[str(row.get("source_group") or "unknown")].append(row)
    val: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    for group_rows in by_group.values():
        cut = max(1, int(len(group_rows) * val_fraction)) if len(group_rows) >= 10 else 0
        val.extend(group_rows[:cut])
        train.extend(group_rows[cut:])
    return val, train


def select_balanced(
    rows: list[dict[str, Any]],
    *,
    count: int,
    group_ratios: dict[str, float],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[str(row.get("source_group") or "unknown")].append(row)
    for group_rows in by_group.values():
        rng.shuffle(group_rows)
    targets = source_targets({group: len(group_rows) for group, group_rows in by_group.items()}, count, group_ratios)
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for group, target in sorted(targets.items()):
        group_rows = by_group.get(group, [])
        for row in cycle_rows(group_rows, target):
            selected.append(row)
            used_ids.add(str(row.get("id")))
    if len(selected) < count:
        remainder = [row for row in rows if str(row.get("id")) not in used_ids]
        rng.shuffle(remainder)
        selected.extend(cycle_rows(remainder or rows, count - len(selected)))
    rng.shuffle(selected)
    return selected[:count]


def cycle_rows(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0 or not rows:
        return []
    out: list[dict[str, Any]] = []
    while len(out) < count:
        out.extend(rows[: count - len(out)])
    return out


def source_targets(available: dict[str, int], count: int, ratios: dict[str, float]) -> dict[str, int]:
    if not available or count <= 0:
        return {}
    weights = {
        source: max(float(ratios.get(source, ratios.get("other", 1.0))), 0.0)
        for source in available
    }
    total = sum(weights.values()) or float(len(weights))
    raw = {source: count * weights[source] / total for source in available}
    targets = {source: int(raw[source]) for source in available}
    remaining = count - sum(targets.values())
    order = sorted(available, key=lambda source: (-(raw[source] - int(raw[source])), source))
    while remaining > 0 and order:
        for source in order:
            targets[source] += 1
            remaining -= 1
            if remaining <= 0:
                break
    return targets


def materialize_views(
    rows: list[dict[str, Any]],
    *,
    ctx_len: int,
    split: str,
    codec: TextCodec,
) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        text, token_len = codec.truncate(str(row["text"]), ctx_len)
        view_id = f"Tchat{ctx_len}_{split}_{index:08d}"
        views.append(
            {
                "view_id": view_id,
                "text": text,
                "ctx_len": ctx_len,
                "token_len": token_len,
                "text_hash": sha256_text(text),
                "source": row["source"],
                "source_group": row["source_group"],
                "source_counts": {str(row["source"]): 1},
                "atomic_ids": [str(row["id"])],
                "metadata": {
                    "train_v3": True,
                    "split": split,
                    "source_token_len": int(row.get("token_len") or token_len),
                    "source_group": row["source_group"],
                    "source_metadata": row.get("metadata") or {},
                },
            }
        )
    return views


def infer_source_from_row(row: dict[str, Any]) -> str | None:
    metadata = row.get("metadata") or {}
    if metadata.get("ultimate_source_group"):
        return str(metadata["ultimate_source_group"])
    source_counts = row.get("source_counts") or metadata.get("source_counts")
    if isinstance(source_counts, dict) and source_counts:
        return str(max(source_counts.items(), key=lambda item: item[1])[0])
    return None


def source_to_group(source: str) -> str:
    if source in SOURCE_GROUPS:
        return SOURCE_GROUPS[source]
    lowered = source.lower()
    for key, group in SOURCE_GROUPS.items():
        if key in lowered:
            return group
    return "instruction_chat"


def parse_hf_source(spec: str) -> tuple[str, str, str | None, str, int]:
    if "=" not in spec:
        raise ValueError(f"Expected source=dataset[:config],split,limit, got {spec!r}")
    source, rhs = spec.split("=", 1)
    parts = [part.strip() for part in rhs.split(",")]
    if not source.strip() or not parts or not parts[0]:
        raise ValueError(f"Invalid HF source spec: {spec!r}")
    dataset_part = parts[0]
    if ":" in dataset_part:
        dataset, config = dataset_part.split(":", 1)
    else:
        dataset, config = dataset_part, None
    split = parts[1] if len(parts) > 1 and parts[1] else "train"
    limit = int(parts[2]) if len(parts) > 2 and parts[2] else 4096
    return source.strip(), dataset, config, split, limit


def parse_split_specs(items: list[str]) -> list[tuple[int, int, int]]:
    raw_items = items or ["512:32768:4096", "2048:16384:2048", "5120:4096:512"]
    specs: list[tuple[int, int, int]] = []
    for item in raw_items:
        ctx_len, train_count, val_count = [int(part.strip()) for part in item.split(":")]
        specs.append((ctx_len, train_count, val_count))
    return specs


def parse_float_map(items: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for item in items:
        key, value = item.split("=", 1)
        parsed[key.strip()] = float(value)
    return parsed


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    token_lens = sorted(int(row.get("token_len") or 0) for row in rows)
    return {
        "source_counts": dict(sorted(Counter(str(row.get("source")) for row in rows).items())),
        "source_group_counts": dict(sorted(Counter(str(row.get("source_group")) for row in rows).items())),
        "token_p50": percentile(token_lens, 0.50),
        "token_p90": percentile(token_lens, 0.90),
        "token_p99": percentile(token_lens, 0.99),
        "token_max": token_lens[-1] if token_lens else 0,
    }


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    index = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
    return int(values[index])


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_report(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# Gemma4 E2B Train v3",
        "",
        f"- Generated: `{manifest['generated_at']}`",
        f"- Rows: `{manifest['row_count']}`",
        f"- Excluded sources: `{', '.join(manifest['excluded_sources'])}`",
        "",
        "## Source Groups",
        "",
        "| group | rows |",
        "|---|---:|",
    ]
    for group, count in manifest["source_group_counts"].items():
        lines.append(f"| `{group}` | {count} |")
    lines.extend(["", "## Outputs", "", "| file | rows | p50 | p90 | p99 | max |", "|---|---:|---:|---:|---:|---:|"])
    for filename, info in manifest["outputs"].items():
        lines.append(
            f"| `{filename}` | {info['count']} | {info['token_p50']} | "
            f"{info['token_p90']} | {info['token_p99']} | {info['token_max']} |"
        )
    lines.append("")
    if manifest["failures"]:
        lines.extend(["## Source Failures", ""])
        for failure in manifest["failures"]:
            lines.append(f"- `{failure}`")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
