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

from pipeline.data.views import CalibrationView, build_calibration_views  # noqa: E402


SOURCE_NAME = "gpt55_ifeval_prompt_only_v0"
T0_VARIANT = "T0_gpt55_ifeval_prompt_only_5120"
T1_VARIANT = "T1_a4_plus_gpt55_ifeval_prompt_only_5120"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render GPT-5.5 prompt-only traces with Gemma4 chat template and pack calibration views."
    )
    parser.add_argument("--atomic-traces", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--base-view-file",
        type=Path,
        default=Path("/workspace/logs/calibration-data/views_smoke/A4_merged_source_balanced_5120.jsonl"),
        help="Existing prior/base view file used for the mixed T1 variant.",
    )
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--trace-only-windows", type=int, default=22)
    parser.add_argument("--mixed-total-windows", type=int, default=22)
    parser.add_argument("--mixed-trace-windows", type=int, default=6)
    parser.add_argument("--separator", default="\n\n")
    args = parser.parse_args()

    if args.ctx_len <= 0:
        raise ValueError("--ctx-len must be positive.")
    if args.trace_only_windows < 0 or args.mixed_total_windows < 0 or args.mixed_trace_windows < 0:
        raise ValueError("Window counts must be non-negative.")
    if args.mixed_trace_windows > args.mixed_total_windows:
        raise ValueError("--mixed-trace-windows cannot exceed --mixed-total-windows.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = load_chat_codec(args.tokenizer)
    raw_atoms = read_jsonl(args.atomic_traces)
    rendered_atoms = [
        render_trace_atom(atom, codec=codec)
        for atom in raw_atoms
        if str(atom.get("text") or "").strip()
    ]
    if not rendered_atoms:
        raise ValueError(f"{args.atomic_traces} did not contain any usable trace atoms.")
    atoms_by_id = {str(atom["id"]): atom for atom in rendered_atoms}

    t0_result = build_calibration_views(
        rendered_atoms,
        view_prefix=T0_VARIANT,
        ctx_len=args.ctx_len,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        separator=args.separator,
        max_windows=args.trace_only_windows,
    )
    t0_views = annotate_trace_views(t0_result.views, atoms_by_id=atoms_by_id)
    t0_path = args.output_dir / f"{T0_VARIANT}.jsonl"
    write_views(t0_path, t0_views)

    mixed_trace_result = build_calibration_views(
        rendered_atoms,
        view_prefix=f"{T1_VARIANT}_trace",
        ctx_len=args.ctx_len,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        separator=args.separator,
        max_windows=args.mixed_trace_windows,
    )
    mixed_trace_views = [
        with_component_metadata(view, component="gpt55_trace_prompt_only", atoms_by_id=atoms_by_id)
        for view in mixed_trace_result.views
    ]
    base_views = load_base_views(args.base_view_file)
    base_needed = max(args.mixed_total_windows - len(mixed_trace_views), 0)
    selected_base_views = [
        with_component_metadata(view, component="base_prior", atoms_by_id={})
        for view in base_views[:base_needed]
    ]
    t1_views = reindex_views(
        interleave_views(mixed_trace_views, selected_base_views),
        view_prefix=T1_VARIANT,
    )
    t1_path = args.output_dir / f"{T1_VARIANT}.jsonl"
    write_views(t1_path, t1_views)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": SOURCE_NAME,
        "tokenizer": args.tokenizer,
        "ctx_len": args.ctx_len,
        "atomic_traces": str(args.atomic_traces),
        "base_view_file": str(args.base_view_file),
        "rendered_atom_count": len(rendered_atoms),
        "rendered_text_sha256": sha256_text("\n".join(str(atom["text"]) for atom in rendered_atoms)),
        "variants": {
            T0_VARIANT: {
                "artifact": str(t0_path),
                **summarize_views(t0_views),
                "build_summary": t0_result.summary,
            },
            T1_VARIANT: {
                "artifact": str(t1_path),
                **summarize_views(t1_views),
                "requested_total_windows": args.mixed_total_windows,
                "requested_trace_windows": args.mixed_trace_windows,
                "actual_trace_windows": len(mixed_trace_views),
                "actual_base_windows": len(selected_base_views),
                "base_available_windows": len(base_views),
                "trace_build_summary": mixed_trace_result.summary,
            },
        },
    }
    report_json = args.output_dir / "gemma4_trace_calibration_view_report.json"
    report_md = args.output_dir / "gemma4_trace_calibration_view_report.md"
    report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(render_report(summary), encoding="utf-8")

    print(json.dumps(summary["variants"], ensure_ascii=False, indent=2))
    return 0


class ChatCodec:
    def __init__(self, tokenizer: Any, template_owner: Any) -> None:
        self.tokenizer = tokenizer
        self.template_owner = template_owner

    def count(self, text: str) -> int:
        encoded = self.tokenizer(text, add_special_tokens=False)
        return len(encoded["input_ids"])

    def slice_text(self, text: str, start: int, end: int) -> str:
        encoded = self.tokenizer(text, add_special_tokens=False)
        input_ids = encoded["input_ids"][start:end]
        return self.tokenizer.decode(input_ids, skip_special_tokens=False)

    def render_user_prompt(self, prompt: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]
        apply_chat_template = getattr(self.template_owner, "apply_chat_template")
        try:
            rendered = apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        if isinstance(rendered, list):
            if len(rendered) != 1:
                raise ValueError("Chat template returned multiple rendered prompts for one trace.")
            rendered = rendered[0]
        if not isinstance(rendered, str):
            raise TypeError(f"Chat template returned {type(rendered).__name__}, expected str.")
        return rendered


def load_chat_codec(tokenizer_id: str) -> ChatCodec:
    from transformers import AutoProcessor, AutoTokenizer

    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    processor = None
    tokenizer = None
    try:
        processor = AutoProcessor.from_pretrained(tokenizer_id, token=token)
        tokenizer = getattr(processor, "tokenizer", None)
    except Exception:
        processor = None
    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token)
        except Exception as exc:
            if "PyPreTokenizerTypeWrapper" not in str(exc):
                raise
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token, use_fast=False)

    template_owner = processor if processor is not None and hasattr(processor, "apply_chat_template") else tokenizer
    if not hasattr(template_owner, "apply_chat_template"):
        raise ValueError(f"{tokenizer_id} does not expose apply_chat_template.")
    return ChatCodec(tokenizer=tokenizer, template_owner=template_owner)


def render_trace_atom(atom: dict[str, Any], *, codec: ChatCodec) -> dict[str, Any]:
    prompt = str(atom["text"]).strip()
    rendered = codec.render_user_prompt(prompt)
    trace_card = dict(atom.get("trace_card") or {})
    return {
        "id": str(atom["id"]),
        "source": str(atom.get("source") or SOURCE_NAME),
        "region": str(atom.get("region") or "full"),
        "text": rendered,
        "token_len": codec.count(rendered),
        "raw_user_prompt": prompt,
        "trace_id": atom.get("trace_id"),
        "trace_card": trace_card,
        "raw_text_hash": hashlib.sha1(prompt.encode("utf-8")).hexdigest(),
        "rendered_text_hash": hashlib.sha1(rendered.encode("utf-8")).hexdigest(),
    }


def annotate_trace_views(
    views: list[CalibrationView],
    *,
    atoms_by_id: dict[str, dict[str, Any]],
) -> list[CalibrationView]:
    return [
        with_component_metadata(view, component="gpt55_trace_prompt_only", atoms_by_id=atoms_by_id)
        for view in views
    ]


def with_component_metadata(
    view: CalibrationView,
    *,
    component: str,
    atoms_by_id: dict[str, dict[str, Any]],
) -> CalibrationView:
    payload = view.to_json_dict()
    metadata = dict(payload.get("metadata") or {})
    metadata["mixed_component"] = component
    metadata["original_view_id"] = payload.get("view_id")
    if atoms_by_id:
        cards = [
            atoms_by_id[atomic_id].get("trace_card") or {}
            for atomic_id in payload.get("atomic_ids") or []
            if atomic_id in atoms_by_id
        ]
        metadata["trace_bucket_counts"] = dict(
            sorted(Counter(str(card.get("primary_bucket")) for card in cards).items())
        )
        metadata["trace_difficulty_counts"] = dict(
            sorted(Counter(str(card.get("difficulty")) for card in cards).items())
        )
        metadata["trace_response_format_counts"] = dict(
            sorted(Counter(str(card.get("response_format")) for card in cards).items())
        )
    payload["metadata"] = metadata
    return CalibrationView(**payload)


def load_base_views(path: Path) -> list[CalibrationView]:
    views: list[CalibrationView] = []
    for row in read_jsonl(path):
        views.append(CalibrationView(**row))
    return views


def interleave_views(trace_views: list[CalibrationView], base_views: list[CalibrationView]) -> list[CalibrationView]:
    mixed: list[CalibrationView] = []
    max_len = max(len(trace_views), len(base_views))
    for index in range(max_len):
        if index < len(trace_views):
            mixed.append(trace_views[index])
        if index < len(base_views):
            mixed.append(base_views[index])
    return mixed


def reindex_views(views: list[CalibrationView], *, view_prefix: str) -> list[CalibrationView]:
    reindexed: list[CalibrationView] = []
    for index, view in enumerate(views):
        payload = view.to_json_dict()
        payload["view_id"] = f"{view_prefix}_{index:06d}"
        reindexed.append(CalibrationView(**payload))
    return reindexed


def summarize_views(views: list[CalibrationView]) -> dict[str, Any]:
    if not views:
        return {
            "view_count": 0,
            "token_min": None,
            "token_p50": None,
            "token_max": None,
            "source_counts": {},
            "component_counts": {},
        }
    token_lens = sorted(view.token_len for view in views)
    source_counts: Counter[str] = Counter()
    component_counts: Counter[str] = Counter()
    for view in views:
        source_counts.update(view.source_counts)
        component_counts[str((view.metadata or {}).get("mixed_component") or "unknown")] += 1
    return {
        "view_count": len(views),
        "token_min": token_lens[0],
        "token_p50": token_lens[len(token_lens) // 2],
        "token_max": token_lens[-1],
        "source_counts": dict(sorted(source_counts.items())),
        "component_counts": dict(sorted(component_counts.items())),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_views(path: Path, views: list[CalibrationView]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for view in views:
            handle.write(json.dumps(view.to_json_dict(), ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Gemma4 GPT-5.5 Trace Calibration View Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Tokenizer: `{summary['tokenizer']}`",
        f"- Context length: `{summary['ctx_len']}`",
        f"- Atomic traces: `{summary['rendered_atom_count']}`",
        "",
        "## Variants",
        "",
        "| variant | views | token p50 | token max | components | source counts | artifact |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for variant_id, payload in summary["variants"].items():
        lines.append(
            f"| {variant_id} | {payload['view_count']} | {payload['token_p50']} | "
            f"{payload['token_max']} | `{json.dumps(payload['component_counts'], ensure_ascii=False)}` | "
            f"`{json.dumps(payload['source_counts'], ensure_ascii=False)}` | `{payload['artifact']}` |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
