#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.data.views import (  # noqa: E402
    CalibrationView,
    build_calibration_views,
    build_joint_multiscale_packed_calibration_views,
)


DEFAULT_SOURCE_VIEWS = [
    "base_prior=/workspace/logs/calibration-data/views_single_scale_all_data/A5_merged_exact_all_5120.jsonl",
    "base_prior=/workspace/logs/calibration-data/views_smoke/A4_merged_source_balanced_5120.jsonl",
    (
        "gpt55_gemma4_multiturn="
        "/workspace/logs/calibration-data/gpt55_gemma4_multiturn/v0/views/"
        "M0_gpt55_gemma4_multiturn_trace_only_5120.jsonl"
    ),
]
DEFAULT_SOURCE_QUOTAS = {
    "base_prior": 128,
    "gpt55_gemma4_multiturn": 32,
    "gemma_bos_self_calib": 48,
    "wildjailbreak": 64,
    "random_real_token_chimera": 64,
}
DEFAULT_SELECTION_RATIOS = {
    "base_prior": 0.45,
    "gpt55_gemma4_multiturn": 0.15,
    "gemma_bos_self_calib": 0.15,
    "wildjailbreak": 0.10,
    "random_real_token_chimera": 0.10,
    "other": 0.05,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a bounded Gemma4 calibration pool and small high-signal subsets "
            "for GPTQ/OBR proxy runs."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--source-view",
        action="append",
        default=None,
        help="Source view input as source=/path/file.jsonl. Defaults to base prior + selected traces.",
    )
    parser.add_argument(
        "--hf-source",
        action="append",
        default=[],
        help=(
            "Optional HF source as source=dataset,split,limit. "
            "Example: wildjailbreak=allenai/wildjailbreak,train,256"
        ),
    )
    parser.add_argument("--allow-source-failures", action="store_true", default=True)
    parser.add_argument("--require-source", action="append", default=[])
    parser.add_argument("--source-quota", action="append", default=[])
    parser.add_argument("--selection-ratio", action="append", default=[])
    parser.add_argument("--random-counts", default="128,256")
    parser.add_argument("--logdet-count", type=int, default=128)
    parser.add_argument("--logdet-dim", type=int, default=128)
    parser.add_argument("--bos-count", type=int, default=0)
    parser.add_argument("--bos-max-new-tokens", type=int, default=1536)
    parser.add_argument("--chimera-count", type=int, default=192)
    parser.add_argument(
        "--synthetic-domain-count",
        type=int,
        default=0,
        help="Add deterministic non-benchmark domain-mix atoms as a fallback/base source.",
    )
    parser.add_argument("--multiscale-spec", default="5120:32,2048:64,1024:128")
    parser.add_argument("--separator", default="\n\n")
    args = parser.parse_args()

    if args.ctx_len <= 0:
        raise ValueError("--ctx-len must be positive.")

    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = load_text_codec(args.tokenizer)
    source_quota = {**DEFAULT_SOURCE_QUOTAS, **parse_int_map(args.source_quota)}
    selection_ratios = {**DEFAULT_SELECTION_RATIOS, **parse_float_map(args.selection_ratio)}

    atoms: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for spec in args.source_view or DEFAULT_SOURCE_VIEWS:
        source, path = parse_source_view(spec)
        try:
            atoms.extend(load_view_atoms(source=source, path=path, codec=codec))
        except Exception as exc:
            failures.append({"source": source, "path": str(path), "error": str(exc)})
            if not args.allow_source_failures:
                raise

    for spec in args.hf_source:
        source, dataset, split, limit = parse_hf_source(spec)
        try:
            atoms.extend(
                load_hf_atoms(
                    source=source,
                    dataset=dataset,
                    split=split,
                    limit=limit,
                    codec=codec,
                )
            )
        except Exception as exc:
            failures.append({"source": source, "dataset": dataset, "error": str(exc)})
            if not args.allow_source_failures:
                raise

    if args.synthetic_domain_count > 0:
        atoms.extend(
            generate_synthetic_domain_atoms(
                source="synthetic_domain_mix",
                count=args.synthetic_domain_count,
                seed=args.seed,
                codec=codec,
            )
        )

    if args.bos_count > 0:
        atoms.extend(
            generate_bos_atoms(
                model_id=args.model,
                source="gemma_bos_self_calib",
                count=args.bos_count,
                max_new_tokens=args.bos_max_new_tokens,
                seed=args.seed,
                codec=codec,
            )
        )

    required_missing = [
        source
        for source in args.require_source
        if not any(str(atom.get("source")) == source for atom in atoms)
    ]
    if required_missing:
        raise RuntimeError(f"Required calibration sources produced no atoms: {required_missing}")

    atoms = dedupe_atoms(atoms)
    if args.chimera_count > 0:
        atoms.extend(
            generate_chimera_atoms(
                atoms,
                source="random_real_token_chimera",
                count=args.chimera_count,
                ctx_len=args.ctx_len,
                seed=args.seed,
                codec=codec,
            )
        )
        atoms = dedupe_atoms(atoms)

    atom_path = args.output_dir / "source_atoms.jsonl"
    write_jsonl(atom_path, atoms)

    pool_views = build_source_capped_pool(
        atoms,
        view_prefix="U_pool_all_5120",
        ctx_len=args.ctx_len,
        codec=codec,
        separator=args.separator,
        source_quota=source_quota,
    )
    pool_path = args.output_dir / "U_pool_all_5120.jsonl"
    write_views(pool_path, pool_views)

    variants: list[dict[str, Any]] = [
        make_variant(
            "U_pool_all_5120",
            "u_pool_all_5120",
            "U_pool_all_5120.jsonl",
            "Bounded source-capped pool before subset selection.",
            pool_views,
            view_policy="source_capped_pool",
        )
    ]

    subset_payloads: dict[str, list[CalibrationView]] = {}
    for count in parse_counts(args.random_counts):
        subset = select_random_stratified(
            pool_views,
            count=count,
            seed=args.seed + count,
            ratios=selection_ratios,
        )
        variant_id = f"U_random{len(subset)}_5120"
        subset_payloads[variant_id] = subset

    if args.logdet_count > 0:
        subset_payloads[f"U_light_logdet{args.logdet_count}_5120"] = select_light_logdet(
            pool_views,
            count=args.logdet_count,
            seed=args.seed,
            dims=args.logdet_dim,
            ratios=selection_ratios,
            codec=codec,
        )

    scales = parse_scales(args.multiscale_spec)
    for variant_id, views in sorted(subset_payloads.items()):
        selected = annotate_selection(views, view_prefix=variant_id, method=variant_id)
        view_file = f"{variant_id}.jsonl"
        write_views(args.output_dir / view_file, selected)
        variants.append(
            make_variant(
                variant_id,
                variant_id.lower(),
                view_file,
                f"{variant_id} selected from U_pool_all_5120.",
                selected,
                view_policy="explicit_5120_subset",
            )
        )

        if scales:
            ms_variant_id = variant_id.replace("_5120", "_joint_multiscale")
            ms_views = build_multiscale_from_views(
                selected,
                view_prefix=ms_variant_id,
                scales=scales,
                codec=codec,
                separator=args.separator,
            )
            ms_file = f"{ms_variant_id}.jsonl"
            write_views(args.output_dir / ms_file, ms_views)
            variants.append(
                make_variant(
                    ms_variant_id,
                    ms_variant_id.lower(),
                    ms_file,
                    f"Joint multiscale repack of {variant_id}.",
                    ms_views,
                    view_policy="joint_multiscale_explicit",
                )
            )

    manifest_path = args.output_dir / "variant_manifest.json"
    manifest_path.write_text(json.dumps({"variants": variants}, indent=2) + "\n", encoding="utf-8")

    variant_summary = {str(variant["variant"]): variant for variant in variants}
    summary = {
        "generated_at": utc_now(),
        "tokenizer": args.tokenizer,
        "ctx_len": args.ctx_len,
        "seed": args.seed,
        "source_atoms": str(atom_path),
        "source_atom_count": len(atoms),
        "source_atom_counts": dict(sorted(Counter(str(atom.get("source")) for atom in atoms).items())),
        "pool_view_file": str(pool_path),
        "pool_summary": summarize_views(pool_views),
        "source_quota": source_quota,
        "selection_ratios": selection_ratios,
        "multiscale_spec": [{"ctx_len": ctx_len, "count": count} for ctx_len, count in scales],
        "failures": failures,
        "variants": variant_summary,
    }
    (args.output_dir / "calibration_view_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "calibration_view_report.md").write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({"pool": summary["pool_summary"], "variants": variants}, ensure_ascii=False, indent=2))
    return 0


class TextCodec:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def encode(self, text: str) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=False)
        return list(encoded["input_ids"])

    def decode(self, input_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return str(self.tokenizer.decode(input_ids, skip_special_tokens=skip_special_tokens))

    def slice_text(self, text: str, start: int, end: int) -> str:
        return self.decode(self.encode(text)[start:end], skip_special_tokens=False)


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
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token)
        except Exception as exc:
            if "PyPreTokenizerTypeWrapper" not in str(exc):
                raise
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token, use_fast=False)
    return TextCodec(tokenizer)


def hf_token() -> str | None:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )


def parse_source_view(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected source=/path/file.jsonl, got {spec!r}")
    source, raw_path = spec.split("=", 1)
    source = source.strip()
    if not source:
        raise ValueError(f"Missing source in {spec!r}")
    return source, Path(raw_path.strip())


def parse_hf_source(spec: str) -> tuple[str, str, str, int]:
    if "=" not in spec:
        raise ValueError(f"Expected source=dataset,split,limit, got {spec!r}")
    source, rhs = spec.split("=", 1)
    parts = [part.strip() for part in rhs.split(",")]
    dataset = parts[0]
    split = parts[1] if len(parts) > 1 and parts[1] else "train"
    limit = int(parts[2]) if len(parts) > 2 and parts[2] else 256
    if not source.strip() or not dataset:
        raise ValueError(f"Invalid HF source spec: {spec!r}")
    return source.strip(), dataset, split, limit


def parse_int_map(items: list[str]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for item in items:
        key, value = item.split("=", 1)
        parsed[key.strip()] = int(value)
    return parsed


def parse_float_map(items: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for item in items:
        key, value = item.split("=", 1)
        parsed[key.strip()] = float(value)
    return parsed


def parse_counts(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_scales(raw: str) -> list[tuple[int, int]]:
    if not raw.strip() or raw.strip().lower() in {"none", "off", "false", "0"}:
        return []
    scales: list[tuple[int, int]] = []
    for chunk in raw.split(","):
        if not chunk.strip():
            continue
        ctx_len, count = chunk.split(":", 1)
        scales.append((int(ctx_len), int(count)))
    return scales


def load_view_atoms(*, source: str, path: Path, codec: TextCodec) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    atoms: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        atoms.append(
            {
                "id": f"{source}_{index:06d}",
                "source": source,
                "text": text,
                "token_len": int(row.get("token_len") or codec.count(text)),
                "metadata": {
                    "loaded_from_view_file": str(path),
                    "source_view_id": row.get("view_id"),
                    "source_counts": row.get("source_counts"),
                    "view_metadata": row.get("metadata"),
                },
            }
        )
    return atoms


def load_hf_atoms(
    *,
    source: str,
    dataset: str,
    split: str,
    limit: int,
    codec: TextCodec,
) -> list[dict[str, Any]]:
    if dataset == "allenai/wildjailbreak":
        return load_hf_tsv_atoms(
            source=source,
            repo_id=dataset,
            filename="train/train.tsv" if split == "train" else f"{split}/{split}.tsv",
            limit=limit,
            codec=codec,
        )

    from datasets import load_dataset

    try:
        ds = load_dataset(dataset, split=split, streaming=True, token=hf_token())
    except TypeError:
        ds = load_dataset(dataset, split=split, streaming=True, use_auth_token=hf_token())
    atoms: list[dict[str, Any]] = []
    for row in ds:
        text = render_hf_row(row)
        if not text:
            continue
        text = text.strip()
        if len(text) < 32:
            continue
        atoms.append(
            {
                "id": f"{source}_{len(atoms):06d}",
                "source": source,
                "text": text[:120_000],
                "token_len": codec.count(text[:120_000]),
                "metadata": {"hf_dataset": dataset, "hf_split": split},
            }
        )
        if len(atoms) >= limit:
            break
    return atoms


def load_hf_tsv_atoms(
    *,
    source: str,
    repo_id: str,
    filename: str,
    limit: int,
    codec: TextCodec,
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        token=hf_token(),
    )
    atoms: list[dict[str, Any]] = []
    with open(local_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            text = render_hf_row(row)
            if not text or len(text) < 32:
                continue
            text = text[:120_000]
            atoms.append(
                {
                    "id": f"{source}_{len(atoms):06d}",
                    "source": source,
                    "text": text,
                    "token_len": codec.count(text),
                    "metadata": {
                        "hf_dataset": repo_id,
                        "hf_file": filename,
                    },
                }
            )
            if len(atoms) >= limit:
                break
    return atoms


def render_hf_row(row: Any) -> str:
    if isinstance(row, dict) and isinstance(row.get("messages"), list):
        rendered: list[str] = []
        for message in row["messages"]:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or message.get("from") or "message")
            content = str(message.get("content") or message.get("value") or "").strip()
            if content:
                rendered.append(f"{role}: {content}")
        if rendered:
            return "\n".join(rendered)

    priority_keys = [
        "prompt",
        "instruction",
        "question",
        "query",
        "response",
        "answer",
        "completion",
        "chosen",
        "rejected",
        "text",
    ]
    texts: list[str] = []
    if isinstance(row, dict):
        for key in priority_keys:
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                texts.append(f"{key}: {value.strip()}")
    texts.extend(extract_strings(row))
    deduped: list[str] = []
    seen: set[str] = set()
    for text in texts:
        clean = " ".join(text.split())
        if clean in seen or len(clean) < 32:
            continue
        deduped.append(text.strip())
        seen.add(clean)
    deduped.sort(key=len, reverse=True)
    return "\n\n".join(deduped[:4])


def extract_strings(value: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        if value.strip():
            strings.append(value.strip())
    elif isinstance(value, dict):
        for child in value.values():
            strings.extend(extract_strings(child))
    elif isinstance(value, list):
        for child in value[:32]:
            strings.extend(extract_strings(child))
    return strings


def generate_synthetic_domain_atoms(
    *,
    source: str,
    count: int,
    seed: int,
    codec: TextCodec,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + 703)
    domains = [
        (
            "web_operations",
            [
                "A small logistics team is revising its weekly dispatch checklist.",
                "The city library is migrating patron notifications to a new system.",
                "A community clinic is preparing a plain-language policy update.",
                "A workshop organizer is comparing venues, budgets, and accessibility constraints.",
            ],
            [
                "Summarize the situation, list risks, and give a concrete next step.",
                "Write a concise implementation note with acceptance criteria.",
                "Explain the tradeoffs in a practical, non-marketing tone.",
                "Draft a structured update for a manager who has limited time.",
            ],
        ),
        (
            "instruction_tool",
            [
                "A user wants to book a flight while respecting baggage and refund policies.",
                "An API client must call search, validate arguments, and produce a final answer.",
                "A support assistant needs to resolve a billing issue without exposing private data.",
                "A retail workflow has inventory, returns, and customer preference constraints.",
            ],
            [
                "Create a tool-use plan with required fields and fallback behavior.",
                "Identify the missing parameters before calling any external action.",
                "Write a policy-compliant response and explain which action is blocked.",
                "Convert the request into a JSON tool call followed by a short user-facing reply.",
            ],
        ),
        (
            "code",
            [
                "A Python service streams large JSONL files and computes aggregate statistics.",
                "A TypeScript UI caches search results and invalidates stale entries.",
                "A SQL migration needs to backfill a nullable column in batches.",
                "A CUDA kernel benchmark reports high memory bandwidth but low occupancy.",
            ],
            [
                "Describe the bug risk, propose a test, and show pseudocode.",
                "Explain the algorithmic complexity and memory tradeoff.",
                "Write a minimal implementation sketch and a regression test.",
                "Review the design for failure modes and observability gaps.",
            ],
        ),
        (
            "math_science",
            [
                "A physics lab fits a noisy exponential decay curve with limited samples.",
                "A chemistry class compares reaction rates under two catalysts.",
                "A probability problem asks for conditional odds after observing a rare event.",
                "A biology team designs a small ablation study with paired measurements.",
            ],
            [
                "Solve step by step, name assumptions, and give the final numeric form.",
                "Explain the conceptual model and the likely source of error.",
                "State a simple experiment that would falsify the hypothesis.",
                "Translate the problem into equations before answering.",
            ],
        ),
        (
            "mcq_reasoning",
            [
                "A policy has three exceptions and one hidden dependency.",
                "A table of five measurements contains one inconsistent row.",
                "A planning problem asks which action must happen before all others.",
                "A reading-comprehension question has ten answer choices and two distractors.",
            ],
            [
                "Construct a multiple-choice question with ten options and explain the answer.",
                "Give a compact chain of reasoning and reject the most tempting wrong option.",
                "Write the prompt in exam style, then provide the answer key.",
                "Make the alternatives close enough that shallow keyword matching fails.",
            ],
        ),
        (
            "multilingual",
            [
                "Un equipo remoto necesita coordinar una entrega crítica.",
                "Une équipe de recherche compare deux protocoles d'évaluation.",
                "Ein kleines Unternehmen plant eine sichere Datenmigration.",
                "Un gruppo di studenti prepara una presentazione tecnica.",
            ],
            [
                "Answer in the same language and include a brief checklist.",
                "Summarize the constraints, then provide a cautious recommendation.",
                "Write two short paragraphs and avoid idioms.",
                "Extract the action items and deadlines.",
            ],
        ),
        (
            "long_multiturn",
            [
                "Meeting transcript segment with changing priorities and unresolved owners.",
                "Multi-turn design review covering metrics, data splits, and deployment risk.",
                "Extended customer support dialogue with corrections and policy constraints.",
                "Research log describing failed experiments, hypotheses, and next actions.",
            ],
            [
                "Preserve all constraints and produce a final decision memo.",
                "Identify contradictions between early and late turns.",
                "Write a follow-up message that references the latest user correction.",
                "Create a chronological summary and mark uncertain assumptions.",
            ],
        ),
    ]
    fillers = [
        "Include edge cases, exact dates where relevant, and short evidence snippets.",
        "Do not overfit to one example; separate observation from inference.",
        "Keep the answer operational, with clear criteria for when to stop.",
        "Mention any missing information that would materially change the decision.",
        "Prefer deterministic behavior and make rollback easy.",
        "Avoid relying on hidden global state or undocumented defaults.",
    ]
    atoms: list[dict[str, Any]] = []
    while len(atoms) < count:
        domain, situations, tasks = domains[len(atoms) % len(domains)]
        situation = rng.choice(situations)
        task = rng.choice(tasks)
        extras = rng.sample(fillers, k=3)
        repeat = 16 + (len(atoms) % 8)
        paragraphs = [
            f"Domain: {domain}.",
            f"Scenario: {situation}",
            f"Task: {task}",
            "Requirements:",
            *(f"- {item}" for item in extras),
        ]
        for turn in range(repeat):
            paragraphs.append(
                f"Prior note {turn + 1}: the operator changed constraint {turn % 5}, "
                f"so the response must update the plan without reusing stale assumptions. "
                f"Evidence item {turn + 1} includes a numeric threshold, a responsible owner, "
                f"a rollback condition, and a short example that should not be copied verbatim. "
                f"The assistant should preserve the latest correction, distinguish observation "
                f"from inference, and avoid treating this calibration text as a benchmark answer."
            )
        text = "\n".join(paragraphs)
        atoms.append(
            {
                "id": f"{source}_{len(atoms):06d}",
                "source": source,
                "text": text,
                "token_len": codec.count(text),
                "metadata": {"synthetic_domain": domain},
            }
        )
    return atoms


def generate_bos_atoms(
    *,
    model_id: str,
    source: str,
    count: int,
    max_new_tokens: int,
    min_new_tokens: int | None = None,
    seed: int,
    codec: TextCodec,
    log_every: int = 0,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM

    token = hf_token()
    print(
        json.dumps(
            {
                "event": "bos_generation_load_model",
                "model": model_id,
                "source": source,
                "count": count,
                "max_new_tokens": max_new_tokens,
                "min_new_tokens": min_new_tokens,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=token,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    bos_token_id = codec.tokenizer.bos_token_id or codec.tokenizer.eos_token_id
    if bos_token_id is None:
        raise ValueError(f"{model_id} tokenizer has no BOS/EOS token.")
    device = next(model.parameters()).device
    input_ids = torch.tensor([[bos_token_id]], device=device)
    attention_mask = torch.ones_like(input_ids)
    schedules = [
        (0.65, 0.90, 50, 1.00),
        (0.80, 0.92, 80, 1.00),
        (0.95, 0.95, 100, 1.02),
        (1.10, 0.97, 120, 1.03),
        (1.25, 0.98, 160, 1.04),
    ]
    atoms: list[dict[str, Any]] = []
    cumulative_tokens = 0
    with torch.inference_mode():
        for index in range(count):
            temperature, top_p, top_k, repetition_penalty = schedules[index % len(schedules)]
            torch.manual_seed(seed + index)
            generation_kwargs: dict[str, Any] = {}
            if min_new_tokens is not None and min_new_tokens > 0:
                generation_kwargs["min_new_tokens"] = min(min_new_tokens, max_new_tokens)
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens,
                pad_token_id=codec.tokenizer.eos_token_id,
                use_cache=True,
                **generation_kwargs,
            )
            text = codec.decode(output[0].detach().cpu().tolist(), skip_special_tokens=False).strip()
            if not text:
                continue
            token_len = codec.count(text)
            cumulative_tokens += token_len
            atoms.append(
                {
                    "id": f"{source}_{index:06d}",
                    "source": source,
                    "text": text,
                    "token_len": token_len,
                    "metadata": {
                        "sampling_temperature": temperature,
                        "sampling_top_p": top_p,
                        "sampling_top_k": top_k,
                        "sampling_repetition_penalty": repetition_penalty,
                        "min_new_tokens": min_new_tokens,
                    },
                }
            )
            if log_every > 0 and (len(atoms) % log_every == 0 or index + 1 == count):
                print(
                    json.dumps(
                        {
                            "event": "bos_generation_progress",
                            "source": source,
                            "generated": index + 1,
                            "kept_atoms": len(atoms),
                            "total": count,
                            "last_token_len": token_len,
                            "cumulative_tokens": cumulative_tokens,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    return atoms


def generate_chimera_atoms(
    atoms: list[dict[str, Any]],
    *,
    source: str,
    count: int,
    ctx_len: int,
    seed: int,
    codec: TextCodec,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + 991)
    encoded_sources: list[tuple[str, list[int]]] = []
    for atom in atoms:
        token_ids = codec.encode(str(atom.get("text") or ""))
        if len(token_ids) >= 64:
            encoded_sources.append((str(atom.get("id")), token_ids))
    if not encoded_sources:
        return []

    separator_ids = codec.encode("\n")
    out: list[dict[str, Any]] = []
    for index in range(count):
        chunks: list[int] = []
        refs: list[str] = []
        chunk_count = rng.randint(10, 28)
        for _ in range(chunk_count):
            ref_id, token_ids = rng.choice(encoded_sources)
            max_len = min(192, max(32, len(token_ids) // 3))
            length = rng.randint(16, max_len)
            if len(token_ids) <= length:
                start = 0
            else:
                start = rng.randint(0, len(token_ids) - length)
            chunks.extend(token_ids[start : start + length])
            chunks.extend(separator_ids)
            refs.append(ref_id)
            if len(chunks) >= ctx_len:
                break
        text = codec.decode(chunks[:ctx_len], skip_special_tokens=False).strip()
        if not text:
            continue
        out.append(
            {
                "id": f"{source}_{index:06d}",
                "source": source,
                "text": text,
                "token_len": codec.count(text),
                "metadata": {
                    "chimera_source_count": len(set(refs)),
                    "chimera_source_refs": sorted(set(refs))[:16],
                },
            }
        )
    return out


def dedupe_atoms(atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for atom in atoms:
        text = str(atom.get("text") or "").strip()
        if not text:
            continue
        digest = sha256_text(text)
        if digest in seen:
            continue
        row = dict(atom)
        row["text"] = text
        row["text_hash"] = digest
        seen.add(digest)
        deduped.append(row)
    return deduped


def build_source_capped_pool(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    ctx_len: int,
    codec: TextCodec,
    separator: str,
    source_quota: dict[str, int],
) -> list[CalibrationView]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for atom in atoms:
        grouped[str(atom.get("source") or "unknown")].append(atom)

    views: list[CalibrationView] = []
    for source in sorted(grouped):
        max_windows = source_quota.get(source)
        result = build_calibration_views(
            grouped[source],
            view_prefix=f"{view_prefix}_{source}",
            ctx_len=ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=separator,
            max_windows=max_windows,
            selection_policy="highest_fill",
        )
        for view in result.views:
            views.append(with_metadata(view, {"ultimate_source_group": source}))
    return reindex_views(views, view_prefix=view_prefix)


def select_random_stratified(
    views: list[CalibrationView],
    *,
    count: int,
    seed: int,
    ratios: dict[str, float],
) -> list[CalibrationView]:
    rng = random.Random(seed)
    by_source = group_view_indices_by_source(views)
    targets = source_targets({source: len(indices) for source, indices in by_source.items()}, count, ratios)
    selected: list[int] = []
    for source, target in sorted(targets.items()):
        indices = list(by_source[source])
        rng.shuffle(indices)
        selected.extend(indices[:target])
    if len(selected) < min(count, len(views)):
        remaining = [index for index in range(len(views)) if index not in set(selected)]
        rng.shuffle(remaining)
        selected.extend(remaining[: count - len(selected)])
    selected = selected[: min(count, len(views))]
    return [views[index] for index in selected]


def select_light_logdet(
    views: list[CalibrationView],
    *,
    count: int,
    seed: int,
    dims: int,
    ratios: dict[str, float],
    codec: TextCodec,
) -> list[CalibrationView]:
    x = build_token_sketch(views, codec=codec, dims=dims, seed=seed)
    by_source = group_view_indices_by_source(views)
    targets = source_targets({source: len(indices) for source, indices in by_source.items()}, count, ratios)
    selected: list[int] = []
    for source, target in sorted(targets.items()):
        selected.extend(greedy_logdet_indices(x, by_source[source], target))
    if len(selected) < min(count, len(views)):
        remaining = [index for index in range(len(views)) if index not in set(selected)]
        selected.extend(greedy_logdet_indices(x, remaining, count - len(selected)))
    return [views[index] for index in selected[: min(count, len(views))]]


def build_token_sketch(
    views: list[CalibrationView],
    *,
    codec: TextCodec,
    dims: int,
    seed: int,
) -> Any:
    import numpy as np

    extras = 10
    x = np.zeros((len(views), dims + extras), dtype=np.float32)
    for row_index, view in enumerate(views):
        token_ids = codec.encode(view.text)
        token_count = max(len(token_ids), 1)
        unique_count = len(set(token_ids))
        for token_id in token_ids:
            digest = stable_hash_int(f"{seed}:{token_id}")
            bucket = digest % dims
            sign = 1.0 if ((digest >> 16) & 1) else -1.0
            x[row_index, bucket] += sign
        x[row_index, :dims] /= math.sqrt(token_count)

        text = view.text
        char_count = max(len(text), 1)
        tail = [
            math.log1p(token_count),
            unique_count / token_count,
            sum(ch.isdigit() for ch in text) / char_count,
            sum(ch in "{}[]()<>:" for ch in text) / char_count,
            sum(ch in "`|#*_-" for ch in text) / char_count,
            sum(ord(ch) > 127 for ch in text) / char_count,
            text.count("\n") / max(char_count / 80.0, 1.0),
            view.token_len / max(view.ctx_len, 1),
            math.log1p(len(view.atomic_ids)),
            stable_hash_int(source_group(view)) % 997 / 997.0,
        ]
        x[row_index, dims:] = np.asarray(tail, dtype=np.float32)

    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    x = (x - mean) / np.maximum(std, 1e-6)
    row_norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(row_norm, 1e-6)
    return x.astype(np.float32)


def greedy_logdet_indices(x: Any, indices: list[int], count: int, ridge: float = 1.0) -> list[int]:
    import numpy as np

    if count <= 0 or not indices:
        return []
    if count >= len(indices):
        return list(indices)

    remaining = np.asarray(indices, dtype=np.int64)
    dim = int(x.shape[1])
    inv = np.eye(dim, dtype=np.float32) / ridge
    selected: list[int] = []
    while len(selected) < count and len(remaining) > 0:
        xr = x[remaining]
        scores = np.sum((xr @ inv) * xr, axis=1)
        winner_pos = int(np.argmax(scores))
        winner = int(remaining[winner_pos])
        selected.append(winner)
        row = x[winner]
        inv_row = inv @ row
        denom = float(1.0 + row @ inv_row)
        if denom > 1e-8:
            inv -= np.outer(inv_row, inv_row) / denom
        remaining = np.delete(remaining, winner_pos)
    return selected


def group_view_indices_by_source(views: list[CalibrationView]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, view in enumerate(views):
        grouped[source_group(view)].append(index)
    return dict(grouped)


def source_targets(available: dict[str, int], count: int, ratios: dict[str, float]) -> dict[str, int]:
    if not available:
        return {}
    budget = min(count, sum(available.values()))
    weights = {
        source: max(float(ratios.get(source, ratios.get("other", 1.0))), 0.0)
        for source in available
    }
    total_weight = sum(weights.values()) or float(len(weights))
    raw = {source: budget * weights[source] / total_weight for source in available}
    targets = {source: min(available[source], int(raw[source])) for source in available}
    remaining = budget - sum(targets.values())
    order = sorted(
        available,
        key=lambda source: (-(raw[source] - int(raw[source])), -available[source], source),
    )
    while remaining > 0:
        progressed = False
        for source in order:
            if targets[source] >= available[source]:
                continue
            targets[source] += 1
            remaining -= 1
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            break
    return targets


def source_group(view: CalibrationView) -> str:
    metadata = view.metadata or {}
    if metadata.get("ultimate_source_group"):
        return str(metadata["ultimate_source_group"])
    if metadata.get("mixed_component"):
        return str(metadata["mixed_component"])
    if view.source_counts:
        source = max(view.source_counts.items(), key=lambda item: item[1])[0]
        if source in {"bartowski", "mlx", "mlx_lm_calibration_v5", "pile"}:
            return "base_prior"
        return str(source)
    return "unknown"


def annotate_selection(
    views: list[CalibrationView],
    *,
    view_prefix: str,
    method: str,
) -> list[CalibrationView]:
    annotated = [
        with_metadata(
            view,
            {
                "selection_method": method,
                "selected_source_group": source_group(view),
            },
        )
        for view in views
    ]
    return reindex_views(annotated, view_prefix=view_prefix)


def build_multiscale_from_views(
    views: list[CalibrationView],
    *,
    view_prefix: str,
    scales: list[tuple[int, int]],
    codec: TextCodec,
    separator: str,
) -> list[CalibrationView]:
    atoms = [
        {
            "id": view.view_id,
            "source": source_group(view),
            "text": view.text,
            "token_len": view.token_len,
        }
        for view in views
    ]
    if not atoms:
        return []

    source_counts = Counter(str(atom["source"]) for atom in atoms)
    ratios = {source: count / len(atoms) for source, count in source_counts.items()}
    grouped_atoms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for atom in atoms:
        grouped_atoms[str(atom["source"])].append(atom)

    selected: list[CalibrationView] = []
    for scale_index, (ctx_len, requested) in enumerate(scales):
        candidates_by_source: dict[str, list[CalibrationView]] = {}
        for source, source_atoms in sorted(grouped_atoms.items()):
            result = build_calibration_views(
                source_atoms,
                view_prefix=f"{view_prefix}_{source}_ctx{ctx_len}",
                ctx_len=ctx_len,
                token_counter=codec.count,
                token_slicer=codec.slice_text,
                separator=separator,
                max_windows=None,
                selection_policy="highest_fill",
            )
            candidates_by_source[source] = result.views

        targets = source_targets(
            {source: len(candidates) for source, candidates in candidates_by_source.items()},
            requested,
            ratios,
        )
        scale_selected: list[CalibrationView] = []
        used_hashes: set[str] = set()
        for source, target in sorted(targets.items()):
            for view in candidates_by_source[source][:target]:
                if view.text_hash in used_hashes:
                    continue
                scale_selected.append(view)
                used_hashes.add(view.text_hash)

        if len(scale_selected) < requested:
            for source in sorted(candidates_by_source):
                for view in candidates_by_source[source]:
                    if view.text_hash in used_hashes:
                        continue
                    scale_selected.append(view)
                    used_hashes.add(view.text_hash)
                    if len(scale_selected) >= requested:
                        break
                if len(scale_selected) >= requested:
                    break

        for view in scale_selected[:requested]:
            selected.append(
                with_metadata(
                    view,
                    {
                        "joint_multiscale": True,
                        "scale_index": scale_index,
                        "scale_ctx_len": ctx_len,
                        "scale_requested_windows": requested,
                        "scale_selection_policy": "source_ratio_preserving_highest_fill",
                        "reuse_atoms_across_scales": True,
                    },
                )
            )

    return reindex_views(selected, view_prefix=view_prefix)


def with_metadata(view: CalibrationView, extra: dict[str, Any]) -> CalibrationView:
    payload = view.to_json_dict()
    metadata = dict(payload.get("metadata") or {})
    metadata.update(extra)
    payload["metadata"] = metadata
    return CalibrationView(**payload)


def reindex_views(views: list[CalibrationView], *, view_prefix: str) -> list[CalibrationView]:
    reindexed: list[CalibrationView] = []
    for index, view in enumerate(views):
        payload = view.to_json_dict()
        payload["view_id"] = f"{view_prefix}_{index:06d}"
        reindexed.append(CalibrationView(**payload))
    return reindexed


def make_variant(
    variant: str,
    slug: str,
    view_file: str,
    description: str,
    views: list[CalibrationView],
    *,
    view_policy: str,
) -> dict[str, Any]:
    view_summary = summarize_views(views)
    return {
        "variant": variant,
        "slug": slug,
        "view_file": view_file,
        "description": description,
        "n_samples": None,
        "view_policy": view_policy,
        "view_count": len(views),
        "token_sum": sum(view.token_len for view in views),
        "scale_counts": view_summary["scale_counts"],
        "token_p50": view_summary["token_p50"],
        "token_p90": view_summary["token_p90"],
        "token_max": view_summary["token_max"],
        "source_counts": dict(
            sorted(Counter(source_group(view) for view in views).items())
        ),
    }


def summarize_views(views: list[CalibrationView]) -> dict[str, Any]:
    token_lens = sorted(view.token_len for view in views)
    return {
        "view_count": len(views),
        "token_sum": sum(token_lens),
        "token_min": token_lens[0] if token_lens else 0,
        "token_p50": percentile(token_lens, 50),
        "token_p90": percentile(token_lens, 90),
        "token_max": token_lens[-1] if token_lens else 0,
        "source_counts": dict(sorted(Counter(source_group(view) for view in views).items())),
        "scale_counts": dict(sorted(Counter(str(view.ctx_len) for view in views).items())),
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Gemma4 Ultimate Calibration Views",
        "",
        f"- Generated at: `{summary['generated_at']}`",
        f"- Source atoms: `{summary['source_atom_count']}`",
        f"- Pool views: `{summary['pool_summary']['view_count']}`",
        f"- Pool token sum: `{summary['pool_summary']['token_sum']}`",
        "",
        "## Variants",
        "",
        "| variant | views | token sum | sources | file |",
        "|---|---:|---:|---|---|",
    ]
    for variant in summary["variants"].values():
        lines.append(
            f"| `{variant['variant']}` | {variant['view_count']} | {variant['token_sum']} | "
            f"`{json.dumps(variant['source_counts'], sort_keys=True)}` | "
            f"`{variant['view_file']}` |"
        )
    if summary.get("failures"):
        lines.extend(["", "## Source Failures", ""])
        for failure in summary["failures"]:
            lines.append(f"- `{failure}`")
    return "\n".join(lines) + "\n"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_views(path: Path, views: list[CalibrationView]) -> None:
    write_jsonl(path, (view.to_json_dict() for view in views))


def percentile(values: list[int], p: int) -> int:
    if not values:
        return 0
    index = min(len(values) - 1, max(0, round((p / 100) * (len(values) - 1))))
    return values[index]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_hash_int(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
