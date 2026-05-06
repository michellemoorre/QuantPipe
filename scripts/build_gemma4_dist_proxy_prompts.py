#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any


MODEL_ID = "google/gemma-4-E4B-it"
SLICE_QUOTAS = {
    "ifeval": {"ultrafast": 4, "fast": 16, "standard": 64},
    "synthetic": {"ultrafast": 4, "fast": 16, "standard": 64},
    "mcq": {"ultrafast": 4, "fast": 16, "standard": 64},
    "code": {"ultrafast": 2, "fast": 8, "standard": 32},
    "general": {"ultrafast": 2, "fast": 8, "standard": 32},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed Gemma4 distribution proxy prompt sets.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    rng = random.Random(args.seed)
    records = []
    records.extend(_ifeval_records(load_dataset, rng))
    records.extend(_synthetic_records())
    records.extend(_mcq_records(load_dataset, rng))
    records.extend(_code_records())
    records.extend(_general_records())
    records = _with_token_ids(records, tokenizer)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    standard_records = _select_records(records, "standard")
    fast_records = _select_records(records, "fast")
    ultrafast_records = _select_records(records, "ultrafast")
    _write_jsonl(args.output_dir / "standard.jsonl", standard_records)
    _write_jsonl(args.output_dir / "fast.jsonl", fast_records)
    _write_jsonl(args.output_dir / "ultrafast.jsonl", ultrafast_records)
    common_meta = {
        "bf16_model_id": args.model_id,
        "tokenizer_revision": args.revision,
        "tokenizer_chat_template_sha256": hashlib.sha256(
            str(getattr(tokenizer, "chat_template", "")).encode("utf-8")
        ).hexdigest(),
        "tokenizer_chat_template": getattr(tokenizer, "chat_template", None),
        "seed": args.seed,
        "source_datasets": {
            "ifeval": {"path": "google/IFEval", "split": "train"},
            "mcq": {"path": "TIGER-Lab/MMLU-Pro", "split": "validation"},
        },
        "slice_quotas": SLICE_QUOTAS,
    }
    _write_json(
        args.output_dir / "standard.meta.json",
        {**common_meta, "size": "standard", "n": len(standard_records)},
    )
    _write_json(args.output_dir / "fast.meta.json", {**common_meta, "size": "fast", "n": len(fast_records)})
    _write_json(
        args.output_dir / "ultrafast.meta.json",
        {**common_meta, "size": "ultrafast", "n": len(ultrafast_records)},
    )
    print(
        "Wrote "
        f"{len(ultrafast_records)} ultrafast prompts, "
        f"{len(fast_records)} fast prompts, "
        f"and {len(standard_records)} standard prompts to {args.output_dir}"
    )


def _ifeval_records(load_dataset: Any, rng: random.Random) -> list[dict[str, Any]]:
    dataset = list(load_dataset("google/IFEval", split="train"))
    rng.shuffle(dataset)
    records = []
    for index, row in enumerate(dataset[: SLICE_QUOTAS["ifeval"]["standard"]]):
        records.append(
            _record(
                slice_name="ifeval",
                source="google/IFEval",
                source_id=str(row.get("key", index)),
                prompt=str(row["prompt"]),
                ordinal=index,
            )
        )
    return records


def _mcq_records(load_dataset: Any, rng: random.Random) -> list[dict[str, Any]]:
    dataset = list(load_dataset("TIGER-Lab/MMLU-Pro", split="validation"))
    rng.shuffle(dataset)
    records = []
    for index, row in enumerate(dataset[: SLICE_QUOTAS["mcq"]["standard"]]):
        options = list(row["options"])
        prompt = _format_mcq_prompt(str(row["question"]), options)
        records.append(
            {
                **_record(
                    slice_name="mcq",
                    source="TIGER-Lab/MMLU-Pro",
                    source_id=str(row.get("question_id", index)),
                    prompt=prompt,
                    ordinal=index,
                ),
                "choices": options,
                "answer_index": int(row["answer_index"]) if row.get("answer_index") is not None else None,
            }
        )
    return records


def _synthetic_records() -> list[dict[str, Any]]:
    topics = [
        "a solar-powered train station",
        "a library migration plan",
        "a weekly study routine",
        "a small bakery inventory issue",
        "an email cleanup workflow",
        "a city bike-share policy",
        "a research experiment checklist",
        "a remote team onboarding note",
    ]
    templates = [
        "Return JSON only with keys summary, risks, and next_steps about {topic}.",
        "Answer in exactly three bullet points about {topic}.",
        "Include the exact word 'anchor' twice while explaining {topic}.",
        "Explain {topic} without using the word 'important'.",
        "Answer in lowercase only: what should be done about {topic}?",
        "Answer in one sentence about {topic}.",
        "Do not use markdown. Describe {topic} plainly.",
        "Answer in Spanish in two short sentences about {topic}.",
    ]
    prompts = [template.format(topic=topic) for topic in topics for template in templates]
    return [
        _record("synthetic", "in_repo_synthetic", f"synthetic-{index:03d}", prompt, index)
        for index, prompt in enumerate(prompts[: SLICE_QUOTAS["synthetic"]["standard"]])
    ]


def _code_records() -> list[dict[str, Any]]:
    prompts = [
        "Write a Python function that returns the first duplicate item in a list, or None.",
        "Explain why this loop is O(n): for x in values: total += x.",
        "Complete a TypeScript function signature for parsing a JSON config safely.",
        "Find the bug: def f(xs): return [x * 2 for x in xs if xs]",
        "Write a SQL query that counts users created per day.",
        "Explain how to debounce a search input in React.",
        "Write pseudocode for binary search over a sorted array.",
        "Convert a list of strings to a frequency dictionary in Python.",
        "Explain the difference between shallow copy and deep copy.",
        "Write a bash snippet that exits when a required file is missing.",
        "Complete a Rust function that returns the larger of two i32 values.",
        "Explain why mutable default arguments can be dangerous in Python.",
        "Write a unit test for a function that clamps a number to a range.",
        "Describe how to avoid SQL injection in a login form.",
        "Write a small regex that matches ISO dates like 2026-05-05.",
        "Explain what an HTTP 429 response means.",
        "Write a JavaScript function that chunks an array into size n.",
        "Find the bug in: if status == 'ok' or 'ready': start().",
        "Explain tail recursion in one paragraph.",
        "Write a Python context manager sketch for timing a block.",
        "Describe how to retry an API call with exponential backoff.",
        "Complete a dataclass for a user record with id and email fields.",
        "Explain why comparing floats with == can be fragile.",
        "Write a command to list files modified in the last day.",
        "Implement a small LRU cache outline in plain English.",
        "Explain the purpose of a database index.",
        "Write a function that normalizes whitespace in a string.",
        "Describe how to stream a large file line by line in Python.",
        "Explain what a race condition is in concurrent code.",
        "Write a minimal Dockerfile for a Python CLI.",
        "Explain how to validate user input before saving it.",
        "Write a Python function that merges two sorted lists.",
    ]
    return [
        _record("code", "in_repo_code", f"code-{index:03d}", prompt, index)
        for index, prompt in enumerate(prompts)
    ]


def _general_records() -> list[dict[str, Any]]:
    prompts = [
        "Give practical advice for preparing for a rainy hiking day.",
        "Explain why sleep schedules affect concentration.",
        "Suggest a simple dinner plan using rice, eggs, and vegetables.",
        "Summarize the tradeoffs of renting versus buying a small apartment.",
        "Describe how to plan a focused two-hour work session.",
        "Give a concise checklist for packing a carry-on bag.",
        "Explain how to compare two job offers.",
        "Suggest a polite reply to postpone a meeting by one day.",
        "Describe a simple way to organize research notes.",
        "Explain why clear naming matters in collaborative work.",
        "Give advice for starting a beginner running habit.",
        "Summarize the benefits and drawbacks of electric bicycles.",
        "Explain how to prepare a small budget for a weekend trip.",
        "Suggest questions to ask before adopting a new tool at work.",
        "Describe a calm way to handle conflicting feedback.",
        "Explain how to choose a book for a long train ride.",
        "Give a short plan for cleaning a cluttered desk.",
        "Explain why backups matter for personal files.",
        "Suggest a morning routine for a busy weekday.",
        "Describe how to learn the basics of a new language.",
        "Explain the difference between urgent and important tasks.",
        "Give a simple plan for reducing phone distractions.",
        "Suggest how to prepare for a first mentoring session.",
        "Describe how to write a concise project update.",
        "Explain what makes a good meeting agenda.",
        "Give tips for reading a technical paper efficiently.",
        "Suggest a plan for cooking meals for three days.",
        "Describe how to choose a comfortable desk chair.",
        "Explain how to give constructive peer feedback.",
        "Give a short guide to planning a small workshop.",
        "Suggest ways to recover focus after an interruption.",
        "Describe how to decide whether to automate a repetitive task.",
    ]
    return [
        _record("general", "in_repo_general", f"general-{index:03d}", prompt, index)
        for index, prompt in enumerate(prompts)
    ]


def _record(slice_name: str, source: str, source_id: str, prompt: str, ordinal: int) -> dict[str, Any]:
    return {
        "id": f"{slice_name}-{ordinal:03d}",
        "slice": slice_name,
        "source": source,
        "source_id": source_id,
        "prompt": prompt,
        "messages": [{"role": "user", "content": prompt}],
    }


def _format_mcq_prompt(question: str, options: list[str]) -> str:
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    choices = "\n".join(f"{labels[index]}. {choice}" for index, choice in enumerate(options))
    return f"Question:\n{question}\n\nChoices:\n{choices}\n\nAnswer with the letter only."


def _with_token_ids(records: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    encoded_records = []
    for record in records:
        input_ids = tokenizer.apply_chat_template(
            record["messages"],
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(input_ids, Mapping):
            input_ids = input_ids.get("input_ids")
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        encoded_records.append({**record, "input_ids": [int(token) for token in input_ids]})
    return encoded_records


def _select_records(records: list[dict[str, Any]], size: str) -> list[dict[str, Any]]:
    selected = []
    counts = {slice_name: 0 for slice_name in SLICE_QUOTAS}
    for record in records:
        slice_name = record["slice"]
        quota = SLICE_QUOTAS[slice_name][size]
        if counts[slice_name] < quota:
            selected.append(record)
            counts[slice_name] += 1
    missing = {
        slice_name: SLICE_QUOTAS[slice_name][size] - counts[slice_name]
        for slice_name in SLICE_QUOTAS
        if counts[slice_name] < SLICE_QUOTAS[slice_name][size]
    }
    if missing:
        raise RuntimeError(f"Not enough prompts for {size}: {missing}")
    return selected


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)


if __name__ == "__main__":
    main()
