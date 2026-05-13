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
from scripts.run_gemma4_multiturn_trace_farm import render_messages  # noqa: E402


SOURCE_NAME = "gpt55_gemma4_multiturn_v0"
M0_VARIANT = "M0_gpt55_gemma4_multiturn_trace_only_5120"
M1_VARIANT = "M1_a4_plus_gpt55_gemma4_multiturn_5120"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render selected Gemma4 multi-turn traces and pack calibration view JSONL files."
    )
    parser.add_argument("--selected-traces", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--base-view-file",
        type=Path,
        default=Path("/workspace/logs/calibration-data/views_smoke/A4_merged_source_balanced_5120.jsonl"),
    )
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--trace-only-max-windows", type=int, default=None)
    parser.add_argument("--mixed-total-windows", type=int, default=22)
    parser.add_argument("--separator", default="\n\n")
    args = parser.parse_args()

    if args.ctx_len <= 0:
        raise ValueError("--ctx-len must be positive.")
    if args.mixed_total_windows <= 0:
        raise ValueError("--mixed-total-windows must be positive.")
    if args.trace_only_max_windows is not None and args.trace_only_max_windows < 0:
        raise ValueError("--trace-only-max-windows must be non-negative.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = load_chat_codec(args.tokenizer)
    traces = read_jsonl(args.selected_traces)
    rendered_atoms = [render_multiturn_trace(trace, codec=codec) for trace in traces]
    if not rendered_atoms:
        raise ValueError(f"{args.selected_traces} did not contain any selected traces.")
    atoms_by_id = {str(atom["id"]): atom for atom in rendered_atoms}

    m0_result = build_calibration_views(
        rendered_atoms,
        view_prefix=M0_VARIANT,
        ctx_len=args.ctx_len,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        separator=args.separator,
        max_windows=args.trace_only_max_windows,
    )
    m0_views = annotate_views(m0_result.views, component="gpt55_gemma4_multiturn", atoms_by_id=atoms_by_id)
    m0_path = args.output_dir / f"{M0_VARIANT}.jsonl"
    write_views(m0_path, m0_views)

    trace_result = build_calibration_views(
        rendered_atoms,
        view_prefix=f"{M1_VARIANT}_trace",
        ctx_len=args.ctx_len,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        separator=args.separator,
        max_windows=args.mixed_total_windows,
    )
    trace_views = annotate_views(
        trace_result.views,
        component="gpt55_gemma4_multiturn",
        atoms_by_id=atoms_by_id,
    )
    base_views = load_base_views(args.base_view_file)
    base_needed = max(args.mixed_total_windows - len(trace_views), 0)
    selected_base_views = [
        with_component_metadata(view, component="base_prior", atoms_by_id={})
        for view in base_views[:base_needed]
    ]
    m1_views = reindex_views([*trace_views, *selected_base_views], view_prefix=M1_VARIANT)
    m1_path = args.output_dir / f"{M1_VARIANT}.jsonl"
    write_views(m1_path, m1_views)

    summary = {
        "generated_at": utc_now(),
        "source": SOURCE_NAME,
        "tokenizer": args.tokenizer,
        "ctx_len": args.ctx_len,
        "selected_traces": str(args.selected_traces),
        "selected_trace_count": len(traces),
        "rendered_atom_count": len(rendered_atoms),
        "rendered_text_sha256": sha256_text("\n".join(str(atom["text"]) for atom in rendered_atoms)),
        "base_view_file": str(args.base_view_file),
        "variants": {
            M0_VARIANT: {
                "artifact": str(m0_path),
                **summarize_views(m0_views),
                "build_summary": m0_result.summary,
            },
            M1_VARIANT: {
                "artifact": str(m1_path),
                **summarize_views(m1_views),
                "requested_total_windows": args.mixed_total_windows,
                "actual_trace_windows": len(trace_views),
                "actual_base_windows": len(selected_base_views),
                "base_available_windows": len(base_views),
                "trace_build_summary": trace_result.summary,
            },
        },
    }
    report_json = args.output_dir / "gemma4_multiturn_trace_calibration_view_report.json"
    report_md = args.output_dir / "gemma4_multiturn_trace_calibration_view_report.md"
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

    def render_trace_messages(self, messages: list[dict[str, Any]], *, enable_thinking: bool) -> str:
        return render_messages(
            template_owner=self.template_owner,
            messages=messages,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )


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


def render_multiturn_trace(trace: dict[str, Any], *, codec: ChatCodec) -> dict[str, Any]:
    messages = trace.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{trace.get('trace_id')}: missing messages.")
    rendered = codec.render_trace_messages(messages, enable_thinking=bool(trace.get("thinking")))
    trace_card = dict(trace.get("trace_card") or {})
    trace_id = str(trace.get("trace_id") or trace.get("id"))
    return {
        "id": trace_id,
        "source": SOURCE_NAME,
        "region": "full",
        "text": rendered,
        "token_len": codec.count(rendered),
        "trace_id": trace_id,
        "trace_card": trace_card,
        "thinking": bool(trace.get("thinking")),
        "message_count": len(messages),
        "raw_transcript_hash": hashlib.sha1(
            "\n".join(str(row.get("content") or "") for row in messages).encode("utf-8")
        ).hexdigest(),
        "rendered_text_hash": hashlib.sha1(rendered.encode("utf-8")).hexdigest(),
    }


def annotate_views(
    views: list[CalibrationView],
    *,
    component: str,
    atoms_by_id: dict[str, dict[str, Any]],
) -> list[CalibrationView]:
    return [
        with_component_metadata(view, component=component, atoms_by_id=atoms_by_id)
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
        atoms = [
            atoms_by_id[atomic_id]
            for atomic_id in payload.get("atomic_ids") or []
            if atomic_id in atoms_by_id
        ]
        metadata["trace_bucket_counts"] = dict(
            sorted(Counter(str(atom.get("trace_card", {}).get("primary_bucket")) for atom in atoms).items())
        )
        metadata["trace_thinking_counts"] = dict(
            sorted(Counter(str(bool(atom.get("thinking"))).lower() for atom in atoms).items())
        )
        metadata["trace_response_format_counts"] = dict(
            sorted(Counter(str(atom.get("trace_card", {}).get("response_format")) for atom in atoms).items())
        )
    payload["metadata"] = metadata
    return CalibrationView(**payload)


def load_base_views(path: Path) -> list[CalibrationView]:
    return [CalibrationView(**row) for row in read_jsonl(path)]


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
    thinking_counts: Counter[str] = Counter()
    for view in views:
        source_counts.update(view.source_counts)
        component_counts[str((view.metadata or {}).get("mixed_component") or "unknown")] += 1
        thinking_counts.update((view.metadata or {}).get("trace_thinking_counts") or {})
    return {
        "view_count": len(views),
        "token_min": token_lens[0],
        "token_p50": token_lens[len(token_lens) // 2],
        "token_max": token_lens[-1],
        "source_counts": dict(sorted(source_counts.items())),
        "component_counts": dict(sorted(component_counts.items())),
        "trace_thinking_counts": dict(sorted(thinking_counts.items())),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def write_views(path: Path, views: list[CalibrationView]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for view in views:
            handle.write(json.dumps(view.to_json_dict(), ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Gemma4 Multi-Turn Trace Calibration View Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Tokenizer: `{summary['tokenizer']}`",
        f"- Context length: `{summary['ctx_len']}`",
        f"- Selected traces: `{summary['selected_trace_count']}`",
        "",
        "## Variants",
        "",
        "| variant | views | token p50 | token max | components | thinking | artifact |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for variant_id, payload in summary["variants"].items():
        lines.append(
            f"| {variant_id} | {payload['view_count']} | {payload['token_p50']} | "
            f"{payload['token_max']} | `{json.dumps(payload['component_counts'], ensure_ascii=False)}` | "
            f"`{json.dumps(payload['trace_thinking_counts'], ensure_ascii=False)}` | `{payload['artifact']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
