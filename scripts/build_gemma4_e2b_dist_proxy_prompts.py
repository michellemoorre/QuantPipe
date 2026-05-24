#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MODEL_ID = "google/gemma-4-E2B-it"
STANDARD_QUOTAS = {
    "ifeval_like": 160,
    "mcq_reasoning": 160,
    "math_science": 128,
    "code": 128,
    "tool_function": 128,
    "general_web": 128,
    "multilingual": 96,
    "long_multiturn": 96,
}
RCO_TRAIN_QUOTAS = {
    "ifeval_like": 240,
    "tool_function": 192,
    "general_web": 176,
    "long_multiturn": 64,
    "multilingual": 48,
    "mcq_reasoning": 32,
    "math_science": 16,
    "code": 0,
}
RCO_HELDOUT_QUOTAS = {
    "ifeval_like": 160,
    "tool_function": 128,
    "general_web": 112,
    "long_multiturn": 40,
    "multilingual": 32,
    "mcq_reasoning": 24,
    "math_science": 16,
    "code": 0,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build E2B-specific distribution proxy prompt packs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--tokenizer-id", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=None,
        help=(
            "Prompt profiles to write. By default all profiles are regenerated. "
            "Use this for additive packs such as rco_train/rco_heldout so existing "
            "standard/prod files and their teacher-cache keys stay untouched."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not rewrite a selected profile if both its jsonl and meta files already exist.",
    )
    args = parser.parse_args()

    tokenizer_id = args.tokenizer_id or args.model_id
    tokenizer, template_owner = _load_tokenizer(tokenizer_id, args.revision)
    rng = random.Random(args.seed)
    profile_specs = _profile_specs()
    selected_profiles = list(args.profiles or profile_specs.keys())
    unknown_profiles = sorted(set(selected_profiles) - set(profile_specs))
    if unknown_profiles:
        raise SystemExit(f"Unknown profile(s): {unknown_profiles}; available={sorted(profile_specs)}")
    pool = _build_prompt_pool(rng=rng, profile_specs=profile_specs)
    encoded = _with_token_ids(
        records=pool,
        tokenizer=tokenizer,
        template_owner=template_owner,
        model_id=args.model_id,
        tokenizer_id=tokenizer_id,
        max_input_tokens=args.max_input_tokens,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    written_profiles: dict[str, dict[str, int]] = {}
    for profile in selected_profiles:
        spec = profile_specs[profile]
        jsonl_path = args.output_dir / f"{profile}.jsonl"
        meta_path = args.output_dir / f"{profile}.meta.json"
        if args.skip_existing and jsonl_path.exists() and meta_path.exists():
            continue
        quotas = dict(spec["quotas"])
        records = _select_records(encoded, quotas=quotas, offsets=dict(spec.get("offsets") or {}))
        _write_jsonl(jsonl_path, records)
        _write_json(
            meta_path,
            _meta(
                profile=profile,
                records=records,
                model_id=args.model_id,
                tokenizer_id=tokenizer_id,
                tokenizer=tokenizer,
                template_owner=template_owner,
                revision=args.revision,
                seed=args.seed,
                max_input_tokens=args.max_input_tokens,
                quotas=quotas,
            ),
        )
        written_profiles[profile] = quotas

    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    else:
        manifest = {}
    manifest.update(
        {
            "generated_at": _utc_now(),
            "model_id": args.model_id,
            "tokenizer_model_id": tokenizer_id,
            "leakage_policy": (
                "Deterministic generated prompts only; no benchmark test rows. "
                "IFEval-like prompts are template-generated rather than copied from google/IFEval."
            ),
        }
    )
    manifest_profiles = dict(manifest.get("profiles") or {})
    for profile, quotas in written_profiles.items():
        manifest_profiles[profile] = {
            "file": f"{profile}.jsonl",
            "meta_file": f"{profile}.meta.json",
            "quotas": quotas,
            "n": sum(quotas.values()),
        }
    manifest["profiles"] = manifest_profiles
    _write_json(manifest_path, manifest)
    print(json.dumps({"output_dir": str(args.output_dir), "written_profiles": written_profiles}, indent=2))
    return 0


def _load_tokenizer(tokenizer_id: str, revision: str | None) -> tuple[Any, Any]:
    from transformers import AutoProcessor, AutoTokenizer

    processor = None
    try:
        processor = AutoProcessor.from_pretrained(tokenizer_id, revision=revision)
    except Exception:
        processor = None
    tokenizer = getattr(processor, "tokenizer", None) if processor is not None else None
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, revision=revision)
    # Text-only proxy packs should use the tokenizer chat path. Gemma4 AutoProcessor
    # expects multimodal content objects and rejects plain string message content.
    return tokenizer, tokenizer


def _profile_quotas() -> dict[str, dict[str, int]]:
    return {
        "smoke": {key: value // 4 for key, value in STANDARD_QUOTAS.items()},
        "standard": dict(STANDARD_QUOTAS),
        "prod": {key: value * 2 for key, value in STANDARD_QUOTAS.items()},
        "rco_train": dict(RCO_TRAIN_QUOTAS),
        "rco_heldout": dict(RCO_HELDOUT_QUOTAS),
    }


def _profile_specs() -> dict[str, dict[str, dict[str, int]]]:
    prod_quotas = {key: value * 2 for key, value in STANDARD_QUOTAS.items()}
    rco_heldout_offsets = {
        key: prod_quotas.get(key, 0) + RCO_TRAIN_QUOTAS.get(key, 0)
        for key in set(prod_quotas) | set(RCO_TRAIN_QUOTAS)
    }
    return {
        "smoke": {
            "quotas": {key: value // 4 for key, value in STANDARD_QUOTAS.items()},
            "offsets": {},
        },
        "standard": {"quotas": dict(STANDARD_QUOTAS), "offsets": {}},
        "prod": {"quotas": dict(prod_quotas), "offsets": {}},
        # RCO train/heldout are generated after prod so optimizing on them cannot
        # directly memorize the existing standard/prod proxy prompt files.
        "rco_train": {"quotas": dict(RCO_TRAIN_QUOTAS), "offsets": dict(prod_quotas)},
        "rco_heldout": {"quotas": dict(RCO_HELDOUT_QUOTAS), "offsets": rco_heldout_offsets},
    }


def _build_prompt_pool(*, rng: random.Random, profile_specs: dict[str, dict[str, dict[str, int]]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    pool_quotas: dict[str, int] = {}
    for spec in profile_specs.values():
        quotas = spec["quotas"]
        offsets = spec.get("offsets") or {}
        for slice_name, quota in quotas.items():
            pool_quotas[slice_name] = max(
                int(pool_quotas.get(slice_name, 0)),
                int(offsets.get(slice_name, 0)) + int(quota),
            )
    for slice_name, target in pool_quotas.items():
        generator = {
            "ifeval_like": _ifeval_like_prompts,
            "mcq_reasoning": _mcq_reasoning_prompts,
            "math_science": _math_science_prompts,
            "code": _code_prompts,
            "tool_function": _tool_function_prompts,
            "general_web": _general_web_prompts,
            "multilingual": _multilingual_prompts,
            "long_multiturn": _long_multiturn_prompts,
        }[slice_name]
        prompts = generator(target=target, rng=rng)
        if len(prompts) < target:
            raise RuntimeError(f"Prompt generator for {slice_name} produced {len(prompts)} < {target}")
        for index, prompt in enumerate(prompts[:target]):
            records.append(_record(slice_name=slice_name, source_id=f"{slice_name}-{index:04d}", prompt=prompt))
    return records


def _record(*, slice_name: str, source_id: str, prompt: str) -> dict[str, Any]:
    return {
        "id": source_id,
        "slice": slice_name,
        "source": "e2b_generated_v2",
        "source_id": source_id,
        "prompt": prompt,
        "messages": [{"role": "user", "content": prompt}],
        "enable_thinking": False,
        "add_generation_prompt": True,
        "leakage_policy": "generated_train_side_proxy_no_eval_test_rows",
    }


def _ifeval_like_prompts(*, target: int, rng: random.Random) -> list[str]:
    topics = [
        "a grant proposal review",
        "a kitchen inventory cleanup",
        "a city bike lane complaint",
        "a model release checklist",
        "an onboarding plan for a remote teammate",
        "a calendar conflict between two meetings",
        "a safety note for a chemistry lab",
        "a notebook full of experiment notes",
    ]
    constraints = [
        "Use exactly three bullet points.",
        "Do not use markdown.",
        "Answer in lowercase only.",
        "Include the word anchor exactly twice.",
        "Return JSON only with keys summary, risk, and next_step.",
        "Start the answer with FINAL:",
        "Use two short paragraphs and no list.",
        "Mention one uncertainty explicitly.",
    ]
    prompts = []
    while len(prompts) < target:
        topic = rng.choice(topics)
        first, second = rng.sample(constraints, 2)
        prompts.append(f"{first} {second} Respond to this request: explain the next action for {topic}.")
    return prompts


def _mcq_reasoning_prompts(*, target: int, rng: random.Random) -> list[str]:
    domains = ["biology", "law", "history", "economics", "computer systems", "logic", "medicine"]
    stems = [
        "Which option best follows from the evidence?",
        "Which answer is inconsistent with the passage?",
        "Which assumption is necessary for the argument?",
        "Which intervention would most directly reduce the stated risk?",
    ]
    prompts = []
    labels = "ABCDEFGHIJ"
    while len(prompts) < target:
        domain = rng.choice(domains)
        stem = rng.choice(stems)
        choices = "\n".join(
            f"{labels[index]}. {domain} option {index + 1}: {rng.choice(['increase', 'decrease', 'preserve', 'reverse'])} the relevant constraint."
            for index in range(10)
        )
        prompts.append(
            f"Question in {domain}: {stem}\n\n{choices}\n\nAnswer with the single best letter and one concise reason."
        )
    return prompts


def _math_science_prompts(*, target: int, rng: random.Random) -> list[str]:
    prompts = []
    while len(prompts) < target:
        a = rng.randint(2, 19)
        b = rng.randint(3, 31)
        c = rng.randint(2, 9)
        kind = rng.choice(["probability", "physics", "chemistry", "statistics", "geometry"])
        prompts.append(
            f"Solve this {kind} problem step by step. A process starts with {a * b} units, "
            f"loses {a} units per stage for {c} stages, then keeps {b}% as reserve. "
            "State assumptions and provide the final numeric expression."
        )
    return prompts


def _code_prompts(*, target: int, rng: random.Random) -> list[str]:
    tasks = [
        "write a Python function that streams JSONL and counts records by key",
        "review a SQL migration that backfills rows in batches",
        "implement a TypeScript debounce helper with tests",
        "explain a CUDA occupancy regression from a benchmark log",
        "debug a race condition in an async queue",
        "write a Rust parser for comma-separated integers",
        "design a retry wrapper for HTTP 429 responses",
        "find the bug in a mutable default argument",
    ]
    asks = [
        "include edge cases",
        "give a minimal unit test",
        "explain time and memory complexity",
        "avoid third-party dependencies",
        "include a failure-mode checklist",
    ]
    prompts = []
    while len(prompts) < target:
        prompts.append(f"Please {rng.choice(tasks)}; {rng.choice(asks)}.")
    return prompts


def _tool_function_prompts(*, target: int, rng: random.Random) -> list[str]:
    domains = ["airline", "retail", "telecom", "calendar", "payments", "support"]
    actions = ["search", "validate", "book", "cancel", "refund", "escalate", "summarize"]
    prompts = []
    while len(prompts) < target:
        domain = rng.choice(domains)
        action = rng.choice(actions)
        prompts.append(
            f"You are handling a {domain} tool workflow. Decide whether to call a tool to {action}. "
            "List required arguments as JSON, identify missing fields, and give the user-facing response."
        )
    return prompts


def _general_web_prompts(*, target: int, rng: random.Random) -> list[str]:
    topics = [
        "choosing a desk chair",
        "planning a rainy weekend trip",
        "organizing research notes",
        "preparing a weekly grocery plan",
        "comparing two job offers",
        "writing a concise project update",
        "reducing phone distractions",
        "planning a first mentoring session",
    ]
    prompts = []
    while len(prompts) < target:
        prompts.append(f"Give practical, balanced advice about {rng.choice(topics)}. Keep it concise and actionable.")
    return prompts


def _multilingual_prompts(*, target: int, rng: random.Random) -> list[str]:
    prompts = [
        "Responde en espanol: resume un plan de migracion de datos con riesgos y proximos pasos.",
        "Reponds en francais: explique comment comparer deux protocoles de recherche.",
        "Antworte auf Deutsch: erstelle eine kurze Checkliste fuer ein technisches Review.",
        "Rispondi in italiano: descrivi una procedura per gestire feedback contrastanti.",
        "Odpowiedz po polsku: podsumuj plan pracy zespolu zdalnego.",
        "Answer in English, then provide a short Spanish summary about a travel checklist.",
    ]
    out = []
    while len(out) < target:
        out.append(rng.choice(prompts))
    return out


def _long_multiturn_prompts(*, target: int, rng: random.Random) -> list[str]:
    topics = ["benchmark data refresh", "checkpoint release", "customer escalation", "tool migration"]
    prompts = []
    while len(prompts) < target:
        topic = rng.choice(topics)
        turns = []
        for turn in range(8):
            turns.append(
                f"Turn {turn + 1}: stakeholder {turn % 3} updates the {topic} plan with "
                f"constraint {rng.randint(10, 99)} and asks to preserve the latest correction."
            )
        prompts.append(
            "\n".join(turns)
            + "\n\nSummarize the final state, resolve contradictions, and identify the next two actions."
        )
    return prompts


def _with_token_ids(
    *,
    records: list[dict[str, Any]],
    tokenizer: Any,
    template_owner: Any,
    model_id: str,
    tokenizer_id: str,
    max_input_tokens: int,
) -> list[dict[str, Any]]:
    encoded_records = []
    template_hash = _chat_template_hash(template_owner=template_owner, tokenizer=tokenizer)
    for record in records:
        input_ids = _encode_messages(template_owner, record["messages"])
        if max_input_tokens > 0 and len(input_ids) > max_input_tokens:
            input_ids = input_ids[:max_input_tokens]
        encoded_records.append(
            {
                **record,
                "input_ids": [int(token) for token in input_ids],
                "prompt_token_count": len(input_ids),
                "model_id": model_id,
                "tokenizer_model_id": tokenizer_id,
                "tokenizer_chat_template_sha256": template_hash,
            }
        )
    return encoded_records


def _encode_messages(template_owner: Any, messages: list[dict[str, str]]) -> list[int]:
    kwargs = {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}
    try:
        input_ids = template_owner.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            input_ids = template_owner.apply_chat_template(messages, **kwargs)
        except TypeError:
            input_ids = template_owner.apply_chat_template(_multimodal_text_messages(messages), **kwargs)
    if isinstance(input_ids, Mapping):
        input_ids = input_ids.get("input_ids")
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], list):
        if len(input_ids) != 1:
            raise ValueError("Chat template produced more than one sequence.")
        input_ids = input_ids[0]
    if not isinstance(input_ids, list) or not all(isinstance(item, int) for item in input_ids):
        raise ValueError("Chat template did not produce list[int].")
    return input_ids


def _multimodal_text_messages(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        converted.append({**message, "content": content})
    return converted


def _select_records(
    records: list[dict[str, Any]],
    *,
    quotas: dict[str, int],
    offsets: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    offsets = offsets or {}
    counts: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    selected = []
    for record in records:
        slice_name = str(record["slice"])
        if seen[slice_name] < offsets.get(slice_name, 0):
            seen[slice_name] += 1
            continue
        seen[slice_name] += 1
        if counts[slice_name] >= quotas.get(slice_name, 0):
            continue
        selected.append(record)
        counts[slice_name] += 1
    missing = {key: value - counts[key] for key, value in quotas.items() if counts[key] < value}
    if missing:
        raise RuntimeError(f"Not enough prompt records for quotas: {missing}")
    return selected


def _meta(
    *,
    profile: str,
    records: list[dict[str, Any]],
    model_id: str,
    tokenizer_id: str,
    tokenizer: Any,
    template_owner: Any,
    revision: str | None,
    seed: int,
    max_input_tokens: int,
    quotas: dict[str, int],
) -> dict[str, Any]:
    return {
        "schema": "gemma4_e2b_dist_proxy_v2",
        "generated_at": _utc_now(),
        "profile": profile,
        "model_id": model_id,
        "bf16_model_id": model_id,
        "tokenizer_model_id": tokenizer_id,
        "tokenizer_revision": revision,
        "tokenizer_chat_template_sha256": _chat_template_hash(template_owner=template_owner, tokenizer=tokenizer),
        "enable_thinking": False,
        "add_generation_prompt": True,
        "seed": seed,
        "max_input_tokens": max_input_tokens,
        "n": len(records),
        "slice_counts": dict(sorted(Counter(str(record["slice"]) for record in records).items())),
        "slice_quotas": quotas,
        "leakage_policy": (
            "Generated proxy prompts only. No IFEval/MMLU-Pro/Tau2/MMLU-Pro test rows are copied."
        ),
    }


def _chat_template_hash(*, template_owner: Any, tokenizer: Any) -> str:
    template = getattr(template_owner, "chat_template", None)
    if template is None:
        template = getattr(tokenizer, "chat_template", "")
    return hashlib.sha256(str(template).encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
