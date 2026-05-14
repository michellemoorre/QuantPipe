#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manage_openai_batch import OpenAIBatchClient, resolve_api_key  # noqa: E402
from scripts.parse_gemma4_trace_prompt_batch import extract_response_text, flatten_usage  # noqa: E402


SCHEMA_VERSION = "gemma4_multiturn_trace_candidates_v0"
SOURCE_NAME = "gpt55_gemma4_multiturn_v0"
DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_ENV_FILE = Path(".agents/.env")

USER_SIMULATOR_SYSTEM_PROMPT = """You are a user simulator for instruction-following calibration traces.

Generate realistic user messages only. Do not answer the task. Do not mention calibration, benchmarks, datasets, trace cards, or these instructions.

The user messages must be diverse, constraint-heavy, and natural. They should stress exact checkable constraints such as length, required/forbidden words, ordering, JSON/Markdown/table format, casing, punctuation, multilingual fragments, and revisions that preserve prior constraints."""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate multi-turn Gemma4 calibration traces with GPT-5.5 as user simulator."
    )
    parser.add_argument("--trace-cards", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--openai-model", default="gpt-5.5")
    parser.add_argument("--openai-reasoning-effort", default="none")
    parser.add_argument("--openai-max-output-tokens", type=int, default=1024)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--gemma-model", default="google/gemma-4-E4B-it")
    parser.add_argument("--gemma-dtype", default="bfloat16")
    parser.add_argument("--gemma-device", default="cuda")
    parser.add_argument("--gemma-max-new-tokens", type=int, default=512)
    parser.add_argument("--gemma-temperature", type=float, default=1.0)
    parser.add_argument("--gemma-top-p", type=float, default=0.95)
    parser.add_argument("--gemma-top-k", type=int, default=64)
    parser.add_argument("--gemma-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--conversation-turns", type=int, default=None)
    parser.add_argument("--min-trace-chars", type=int, default=0)
    parser.add_argument("--min-user-chars", type=int, default=40)
    parser.add_argument(
        "--stop-on-openai-quota",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop the run on insufficient_quota instead of marking every remaining trace rejected.",
    )
    parser.add_argument("--max-traces", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Default: write a plan only. Use --no-dry-run to call OpenAI and load Gemma4.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cards = read_jsonl(args.trace_cards)
    if args.max_traces is not None:
        if args.max_traces <= 0:
            raise ValueError("--max-traces must be positive when provided.")
        cards = cards[: args.max_traces]
    output_path = args.output_dir / "gemma4_multiturn_trace_candidates.jsonl"
    report_path = args.output_dir / "gemma4_multiturn_trace_candidates_report.json"
    report_md_path = args.output_dir / "gemma4_multiturn_trace_candidates_report.md"

    if args.dry_run:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "source": SOURCE_NAME,
            "generated_at": utc_now(),
            "dry_run": True,
            "trace_cards": str(args.trace_cards),
            "planned_trace_count": len(cards),
            "openai_model": args.openai_model,
            "gemma_model": args.gemma_model,
            "output_path": str(output_path),
            "next_step": "Rerun with --no-dry-run to generate traces.",
        }
        report_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    openai_client = OpenAIBatchClient(api_base=args.api_base, api_key=resolve_api_key(args.env_file))
    gemma = GemmaGenerator(
        model_id=args.gemma_model,
        dtype_name=args.gemma_dtype,
        device=args.gemma_device,
        max_new_tokens=args.gemma_max_new_tokens,
        temperature=args.gemma_temperature,
        top_p=args.gemma_top_p,
        top_k=args.gemma_top_k,
        repetition_penalty=args.gemma_repetition_penalty,
    )
    existing_ids = read_existing_trace_ids(output_path) if args.resume else set()
    generated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    usage_totals: Counter[str] = Counter()

    with output_path.open("a" if args.resume else "w", encoding="utf-8") as handle:
        for card_index, card in enumerate(cards, start=1):
            trace_id = str(card["trace_id"])
            if trace_id in existing_ids:
                print_progress(
                    event="trace_skip_existing",
                    trace_id=trace_id,
                    index=card_index,
                    total=len(cards),
                    valid=len(generated),
                    rejected=len(rejected),
                )
                continue
            try:
                trace, usage = generate_trace(
                    card=card,
                    openai_client=openai_client,
                    openai_model=args.openai_model,
                    openai_reasoning_effort=args.openai_reasoning_effort,
                    openai_max_output_tokens=args.openai_max_output_tokens,
                    gemma=gemma,
                    conversation_turns=args.conversation_turns,
                    min_trace_chars=args.min_trace_chars,
                    min_user_chars=args.min_user_chars,
                )
                usage_totals.update(usage)
                quality = trace["quality"]
                if not quality["valid"]:
                    rejected.append({"trace_id": trace_id, "reasons": quality["reasons"]})
                    print_progress(
                        event="trace_rejected",
                        trace_id=trace_id,
                        index=card_index,
                        total=len(cards),
                        valid=len(generated),
                        rejected=len(rejected),
                        reasons=quality["reasons"],
                    )
                    continue
                handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
                handle.flush()
                generated.append(trace)
                print_progress(
                    event="trace_valid",
                    trace_id=trace_id,
                    index=card_index,
                    total=len(cards),
                    valid=len(generated),
                    rejected=len(rejected),
                    trace_chars=len(render_plain_transcript(trace)),
                )
            except Exception as exc:
                error = str(exc)
                rejected.append({"trace_id": trace_id, "error": error})
                print_progress(
                    event="trace_error",
                    trace_id=trace_id,
                    index=card_index,
                    total=len(cards),
                    valid=len(generated),
                    rejected=len(rejected),
                    error=redact_error(error),
                )
                if args.stop_on_openai_quota and is_openai_quota_error(exc):
                    print_progress(
                        event="stop_openai_quota",
                        trace_id=trace_id,
                        index=card_index,
                        total=len(cards),
                        valid=len(generated),
                        rejected=len(rejected),
                    )
                    break

    report = build_report(
        traces=[*read_jsonl(output_path)],
        generated_this_run=generated,
        rejected=rejected,
        usage_totals=dict(sorted(usage_totals.items())),
        trace_cards_path=args.trace_cards,
        output_path=output_path,
        args=vars(args),
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md_path.write_text(render_report(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def generate_trace(
    *,
    card: dict[str, Any],
    openai_client: OpenAIBatchClient,
    openai_model: str,
    openai_reasoning_effort: str,
    openai_max_output_tokens: int,
    gemma: "GemmaGenerator",
    conversation_turns: int | None,
    min_trace_chars: int,
    min_user_chars: int,
) -> tuple[dict[str, Any], Counter[str]]:
    usage_totals: Counter[str] = Counter()
    turns = int(conversation_turns or card.get("turn_count") or 2)
    if turns < 2:
        raise ValueError("conversation_turns must be at least 2.")

    messages: list[dict[str, Any]] = []
    for turn in range(1, turns + 1):
        user_body = call_user_simulator(
            client=openai_client,
            model=openai_model,
            reasoning_effort=openai_reasoning_effort,
            max_output_tokens=openai_max_output_tokens,
            prompt=build_user_prompt(card=card, turn=turn, prior_messages=messages),
        )
        usage_totals.update(flatten_usage(user_body.get("usage") or {}))
        user_payload = parse_user_simulator_json(user_body)
        user_text = normalize_text(str(user_payload["user_message"]))
        messages.append(message("user", user_text, turn, "gpt_user_simulator"))

        assistant_payload = gemma.generate(messages=messages, enable_thinking=bool(card["thinking"]))
        assistant_text = normalize_text(assistant_payload["text"])
        messages.append(message("assistant", assistant_text, turn, "gemma4_bf16", assistant_payload))

    trace = {
        "schema_version": SCHEMA_VERSION,
        "id": str(card["trace_id"]),
        "source": SOURCE_NAME,
        "trace_id": str(card["trace_id"]),
        "trace_card": dict(card),
        "thinking": bool(card["thinking"]),
        "messages": messages,
        "generation": {
            "openai_model_requested": openai_model,
            "openai_model": openai_model,
            "openai_reasoning_effort": openai_reasoning_effort,
            "gemma_model": gemma.model_id,
            "gemma_sampling": gemma.sampling_config(),
            "conversation_turns": turns,
        },
    }
    trace["quality"] = score_trace_quality(
        trace,
        expected_turns=turns,
        min_trace_chars=min_trace_chars,
        min_user_chars=min_user_chars,
    )
    trace["text_hash"] = hashlib.sha1(render_plain_transcript(trace).encode("utf-8")).hexdigest()
    return trace, usage_totals


def call_user_simulator(
    *,
    client: OpenAIBatchClient,
    model: str,
    reasoning_effort: str,
    max_output_tokens: int,
    prompt: str,
) -> dict[str, Any]:
    body = {
        "model": model,
        "input": [
            {"role": "system", "content": USER_SIMULATOR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "gemma4_multiturn_user_turn",
                "strict": True,
                "schema": user_turn_schema(),
            }
        },
        "reasoning": {"effort": reasoning_effort},
        "max_output_tokens": max_output_tokens,
    }
    return client.request_json(
        "POST",
        "/responses",
        body=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )


def user_turn_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["user_message", "intended_checks"],
        "properties": {
            "user_message": {"type": "string"},
            "intended_checks": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    }


def parse_user_simulator_json(body: dict[str, Any]) -> dict[str, Any]:
    parsed = json.loads(extract_response_text(body))
    if not isinstance(parsed, dict):
        raise TypeError("OpenAI user simulator returned a non-object JSON payload.")
    message_text = parsed.get("user_message")
    if not isinstance(message_text, str) or not message_text.strip():
        raise ValueError("OpenAI user simulator returned an empty user_message.")
    checks = parsed.get("intended_checks")
    if not isinstance(checks, list):
        raise ValueError("OpenAI user simulator returned missing intended_checks.")
    return parsed


def is_openai_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "insufficient_quota" in text or "exceeded your current quota" in text


def redact_error(error: str, *, max_chars: int = 500) -> str:
    return error[:max_chars]


def print_progress(**payload: Any) -> None:
    print(json.dumps({"event": "gpt55_multiturn_trace_farm", **payload}, ensure_ascii=False), flush=True)


def build_user_prompt(
    *,
    card: dict[str, Any],
    turn: int,
    prior_messages: list[dict[str, Any]],
) -> str:
    target_user_words = format_range(card.get("target_user_words"), default="80-160")
    target_assistant_words = format_range(card.get("target_assistant_words"), default="140-260")
    rules = [
        "Write only the user's next message, not an answer.",
        "Make the request natural, specific, and constraint-heavy.",
        f"Aim for roughly {target_user_words} words in this user message.",
        f"Ask the assistant for an answer around {target_assistant_words} words unless the trace card format makes a shorter exact answer necessary.",
        "Use the trace card as the target style and keep the topic coherent.",
        "Include explicit, checkable constraints matching constraints_count.",
        "Prefer constraints that affect visible formatting, token choices, ordering, casing, punctuation, multilingual fragments, or schema validity.",
        "Avoid generic thanks, praise, filler, and repeated opening phrases.",
    ]
    if turn == 1:
        task = "Generate the first user message for a multi-turn assistant conversation."
        rules.append("The request should make sense before any assistant response exists.")
    else:
        task = f"Generate user follow-up message {turn} for the same conversation."
        rules.extend(
            [
                "Reference or revise the assistant's prior answer.",
                "Preserve most prior constraints while adding or tightening at least one explicit constraint.",
                "Make the follow-up interact with a previous constraint rather than starting a new task.",
            ]
        )

    payload = {
        "task": task,
        "rules": rules,
        "bucket_guidance": bucket_guidance(str(card.get("primary_bucket") or "")),
        "trace_card": card,
        "prior_messages": compact_prior_messages(prior_messages),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def format_range(value: Any, *, default: str) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f"{int(value[0])}-{int(value[1])}"
    return default


def compact_prior_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    compact: list[dict[str, str]] = []
    for row in messages[-4:]:
        content = normalize_text(str(row.get("content") or ""))
        compact.append(
            {
                "role": str(row.get("role") or ""),
                "content": content[:4000],
            }
        )
    return compact


def bucket_guidance(bucket: str) -> str:
    guidance = {
        "length": "Use exact word, sentence, paragraph, or character-count constraints.",
        "keywords": "Require phrases in specific positions and combine with at least one formatting constraint.",
        "forbidden_words": "Ban common words, phrases, punctuation, or formatting choices.",
        "json": "Ask for strict JSON with key ordering, value types, and no extra text.",
        "markdown": "Ask for headings, bullets, tables, fenced blocks, or checklists.",
        "numbered_format": "Ask for exact numbering, labels, ordering, or section counts.",
        "punctuation_casing": "Constrain capitalization, punctuation, symbols, or line endings.",
        "multilingual_structural": "Mix English with short non-English fragments while keeping the task natural.",
        "nested_schema": "Use nested JSON or YAML-like structure with required keys and forbidden extra keys.",
        "table_markdown": "Use Markdown tables with exact columns, row counts, and cell-level rules.",
        "code_config": "Use code, SQL, YAML, TOML, CLI flags, or regex-like delimiters.",
        "revision_memory": "Make later turns preserve earlier constraints while changing structure or adding edge cases.",
    }
    return guidance.get(bucket, "Combine format, length, lexical, and ordering constraints.")


class GemmaGenerator:
    def __init__(
        self,
        *,
        model_id: str,
        dtype_name: str,
        device: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.tokenizer, self.template_owner, self.model = self._load(
            model_id=model_id,
            dtype_name=dtype_name,
            device=device,
        )

    def _load(self, *, model_id: str, dtype_name: str, device: str) -> tuple[Any, Any, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        dtype = getattr(torch, dtype_name)
        processor = None
        tokenizer = None
        try:
            processor = AutoProcessor.from_pretrained(model_id, token=token)
            tokenizer = getattr(processor, "tokenizer", None)
        except Exception:
            processor = None
        if tokenizer is None:
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
            except Exception as exc:
                if "PyPreTokenizerTypeWrapper" not in str(exc):
                    raise
                tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, token=token)
        model.eval()
        model.to(device)
        template_owner = processor if processor is not None and hasattr(processor, "apply_chat_template") else tokenizer
        return tokenizer, template_owner, model

    def generate(self, *, messages: list[dict[str, Any]], enable_thinking: bool) -> dict[str, Any]:
        import torch

        rendered = render_messages(
            template_owner=self.template_owner,
            messages=messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        input_len = int(encoded["input_ids"].shape[-1])
        with torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self._pad_token_id(),
                eos_token_id=getattr(self.model.generation_config, "eos_token_id", None),
            )
        new_ids = output[0, input_len:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        generated_tokens = int(new_ids.shape[-1])
        return {
            "text": text,
            "input_tokens": input_len,
            "generated_tokens": generated_tokens,
            "truncated": generated_tokens >= self.max_new_tokens,
            "finish_reason": "max_new_tokens" if generated_tokens >= self.max_new_tokens else "eos_or_stop",
        }

    def _pad_token_id(self) -> int | None:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is not None:
            return int(pad_id)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        return int(eos_id) if eos_id is not None else None

    def sampling_config(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": True,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
        }


def render_messages(
    *,
    template_owner: Any,
    messages: list[dict[str, Any]],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    template_messages = [
        {
            "role": row["role"],
            "content": [{"type": "text", "text": row["content"]}],
        }
        for row in messages
    ]
    apply_chat_template = getattr(template_owner, "apply_chat_template")
    try:
        rendered = apply_chat_template(
            template_messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        rendered = apply_chat_template(
            template_messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    if isinstance(rendered, list):
        if len(rendered) != 1:
            raise ValueError("Chat template returned multiple rendered conversations.")
        rendered = rendered[0]
    if not isinstance(rendered, str):
        raise TypeError(f"Chat template returned {type(rendered).__name__}, expected str.")
    return rendered


def message(
    role: str,
    content: str,
    turn: int,
    generator: str,
    generation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "role": role,
        "turn": turn,
        "content": content,
        "generator": generator,
        "char_len": len(content),
        "text_hash": hashlib.sha1(content.encode("utf-8")).hexdigest(),
    }
    if generation:
        payload["generation"] = {
            key: value
            for key, value in generation.items()
            if key != "text"
        }
    return payload


def score_trace_quality(
    trace: dict[str, Any],
    *,
    expected_turns: int | None = None,
    min_trace_chars: int = 0,
    min_user_chars: int = 40,
) -> dict[str, Any]:
    reasons: list[str] = []
    messages = trace.get("messages") or []
    if expected_turns is not None and len(messages) != expected_turns * 2:
        reasons.append(f"expected_{expected_turns * 2}_messages")
    if len(messages) < 4 or len(messages) % 2 != 0:
        reasons.append("expected_even_multiturn_messages")
    for index, row in enumerate(messages, start=1):
        content = str(row.get("content") or "").strip()
        if not content:
            reasons.append(f"empty_{row.get('role')}_{row.get('turn')}")
        expected_role = "user" if index % 2 == 1 else "assistant"
        if row.get("role") != expected_role:
            reasons.append(f"bad_role_{index}")
        if row.get("role") == "user" and len(content) < min_user_chars:
            reasons.append(f"short_user_{row.get('turn')}")
        if row.get("role") == "assistant" and len(content) < 40:
            reasons.append(f"short_assistant_{row.get('turn')}")
        generation = row.get("generation") or {}
        if generation.get("truncated"):
            reasons.append(f"truncated_assistant_{row.get('turn')}")
    rendered = render_plain_transcript(trace)
    if min_trace_chars > 0 and len(rendered) < min_trace_chars:
        reasons.append("short_trace")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "message_char_lengths": [len(str(row.get("content") or "")) for row in messages],
        "non_ascii_ratio": non_ascii_ratio(rendered),
    }


def build_report(
    *,
    traces: list[dict[str, Any]],
    generated_this_run: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    usage_totals: dict[str, int],
    trace_cards_path: Path,
    output_path: Path,
    args: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "source": SOURCE_NAME,
        "generated_at": utc_now(),
        "trace_cards": str(trace_cards_path),
        "output_path": str(output_path),
        "total_trace_count": len(traces),
        "generated_this_run_count": len(generated_this_run),
        "rejected_this_run_count": len(rejected),
        "rejected": rejected[:50],
        "bucket_counts": dict(sorted(Counter(trace["trace_card"]["primary_bucket"] for trace in traces).items())),
        "thinking_counts": dict(sorted(Counter(str(trace.get("thinking")).lower() for trace in traces).items())),
        "usage_totals": usage_totals,
        "quality": summarize_quality(traces),
        "args": redact_args(args),
    }


def summarize_quality(traces: list[dict[str, Any]]) -> dict[str, Any]:
    char_lens = [len(render_plain_transcript(trace)) for trace in traces]
    if not char_lens:
        return {"trace_char_min": None, "trace_char_p50": None, "trace_char_max": None}
    sorted_lens = sorted(char_lens)
    openings = Counter(
        normalize_opening(next_user_message(trace))
        for trace in traces
        if next_user_message(trace)
    )
    return {
        "trace_char_min": sorted_lens[0],
        "trace_char_p50": sorted_lens[len(sorted_lens) // 2],
        "trace_char_max": sorted_lens[-1],
        "non_ascii_ratio": non_ascii_ratio("\n".join(render_plain_transcript(trace) for trace in traces)),
        "common_user_openings": openings.most_common(10),
    }


def render_plain_transcript(trace: dict[str, Any]) -> str:
    return "\n".join(
        f"{row.get('role')}: {row.get('content')}"
        for row in trace.get("messages") or []
    )


def next_user_message(trace: dict[str, Any]) -> str:
    for row in trace.get("messages") or []:
        if row.get("role") == "user":
            return str(row.get("content") or "")
    return ""


def normalize_opening(text: str, *, words: int = 4) -> str:
    return " ".join(normalize_text(text).lower().split()[:words])


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().split())


def non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(1 for char in text if ord(char) > 127) / len(text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def read_existing_trace_ids(path: Path) -> set[str]:
    return {str(row.get("trace_id") or row.get("id")) for row in read_jsonl(path)}


def redact_args(args: dict[str, Any]) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in args.items()
        if "key" not in key.lower()
    }


def render_report(report: dict[str, Any]) -> str:
    lines = [
        "# Gemma4 Multi-Turn Trace Candidate Report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Total traces: `{report['total_trace_count']}`",
        f"- Generated this run: `{report['generated_this_run_count']}`",
        f"- Rejected this run: `{report['rejected_this_run_count']}`",
        f"- Output: `{report['output_path']}`",
        "",
        "## Buckets",
        "",
        "| bucket | traces |",
        "|---|---:|",
    ]
    for bucket, count in report["bucket_counts"].items():
        lines.append(f"| {bucket} | {count} |")
    lines.extend(
        [
            "",
            "## Quality",
            "",
            f"- Non-ASCII ratio: `{report['quality'].get('non_ascii_ratio')}`",
            f"- Char length p50: `{report['quality'].get('trace_char_p50')}`",
        ]
    )
    return "\n".join(lines) + "\n"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
