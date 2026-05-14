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

from pipeline.data.views import (  # noqa: E402
    CalibrationView,
    build_calibration_views,
    build_unpacked_calibration_views,
)
from scripts.run_gemma4_multiturn_trace_farm import render_messages  # noqa: E402


SOURCE_NAME = "gpt55_gemma4_multiturn_v0"
M0_VARIANT = "M0_gpt55_gemma4_multiturn_trace_only_5120"
M1_VARIANT = "M1_a4_plus_gpt55_gemma4_multiturn_5120"
M1_MULTISCALE_VARIANT = "M1_a4_plus_gpt55_gemma4_multiturn_multiscale_budget112640"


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
    parser.add_argument(
        "--trace-packing-policy",
        choices=["packed", "unpacked"],
        default="packed",
        help="Use unpacked to keep each rendered trace as its own calibration view when possible.",
    )
    parser.add_argument(
        "--multiscale-spec",
        default=None,
        help=(
            "Optional comma-separated ctx:count list for a mixed multiscale M1 view, "
            "for example 512:14,1024:12,2048:13,5120:13."
        ),
    )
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

    m0_result = build_trace_views(
        rendered_atoms,
        view_prefix=M0_VARIANT,
        ctx_len=args.ctx_len,
        codec=codec,
        separator=args.separator,
        max_windows=args.trace_only_max_windows,
        trace_packing_policy=args.trace_packing_policy,
    )
    m0_views = annotate_views(m0_result.views, component="gpt55_gemma4_multiturn", atoms_by_id=atoms_by_id)
    m0_path = args.output_dir / f"{M0_VARIANT}.jsonl"
    write_views(m0_path, m0_views)

    trace_result = build_trace_views(
        rendered_atoms,
        view_prefix=f"{M1_VARIANT}_trace",
        ctx_len=args.ctx_len,
        codec=codec,
        separator=args.separator,
        max_windows=args.mixed_total_windows,
        trace_packing_policy=args.trace_packing_policy,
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

    variants: dict[str, dict[str, Any]] = {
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
    }

    if args.multiscale_spec:
        scales = parse_multiscale_spec(args.multiscale_spec)
        multiscale_views, multiscale_summary = build_trace_first_multiscale_views(
            trace_atoms=rendered_atoms,
            base_atoms=base_views_as_atoms(base_views, component="base_prior"),
            view_prefix=M1_MULTISCALE_VARIANT,
            scales=scales,
            codec=codec,
            separator=args.separator,
            trace_packing_policy=args.trace_packing_policy,
        )
        multiscale_path = args.output_dir / f"{M1_MULTISCALE_VARIANT}.jsonl"
        write_views(multiscale_path, multiscale_views)
        variants[M1_MULTISCALE_VARIANT] = {
            "artifact": str(multiscale_path),
            **summarize_views(multiscale_views),
            "requested_scales": [{"ctx_len": ctx_len, "count": count} for ctx_len, count in scales],
            "token_budget": sum(ctx_len * (count or 0) for ctx_len, count in scales),
            "build_summary": multiscale_summary,
        }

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
        "variants": variants,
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
        "component": "gpt55_gemma4_multiturn",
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


def build_trace_views(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    ctx_len: int,
    codec: ChatCodec,
    separator: str,
    max_windows: int | None,
    trace_packing_policy: str,
):
    if trace_packing_policy == "packed":
        return build_calibration_views(
            atoms,
            view_prefix=view_prefix,
            ctx_len=ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=separator,
            max_windows=max_windows,
        )
    if trace_packing_policy == "unpacked":
        return build_unpacked_calibration_views(
            atoms,
            view_prefix=view_prefix,
            ctx_len=ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            max_windows=max_windows,
            selection_policy="longest",
        )
    raise ValueError(f"Unsupported trace_packing_policy: {trace_packing_policy!r}")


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


def annotate_multiscale_views(
    views: list[CalibrationView],
    *,
    atoms_by_id: dict[str, dict[str, Any]],
) -> list[CalibrationView]:
    annotated: list[CalibrationView] = []
    for view in views:
        payload = view.to_json_dict()
        metadata = dict(payload.get("metadata") or {})
        metadata["original_view_id"] = payload.get("view_id")
        atoms = [
            atoms_by_id[atomic_id]
            for atomic_id in payload.get("atomic_ids") or []
            if atomic_id in atoms_by_id
        ]
        component_counts = Counter(str(atom.get("component") or atom.get("source") or "unknown") for atom in atoms)
        metadata["component_counts"] = dict(sorted(component_counts.items()))
        trace_atoms = [atom for atom in atoms if atom.get("component") == "gpt55_gemma4_multiturn"]
        if trace_atoms:
            metadata["trace_bucket_counts"] = dict(
                sorted(Counter(str(atom.get("trace_card", {}).get("primary_bucket")) for atom in trace_atoms).items())
            )
            metadata["trace_thinking_counts"] = dict(
                sorted(Counter(str(bool(atom.get("thinking"))).lower() for atom in trace_atoms).items())
            )
            metadata["trace_response_format_counts"] = dict(
                sorted(Counter(str(atom.get("trace_card", {}).get("response_format")) for atom in trace_atoms).items())
            )
        payload["metadata"] = metadata
        annotated.append(CalibrationView(**payload))
    return annotated


def build_trace_first_multiscale_views(
    *,
    trace_atoms: list[dict[str, Any]],
    base_atoms: list[dict[str, Any]],
    view_prefix: str,
    scales: list[tuple[int, int | None]],
    codec: ChatCodec,
    separator: str,
    trace_packing_policy: str,
) -> tuple[list[CalibrationView], dict[str, Any]]:
    views: list[CalibrationView] = []
    scale_summaries: dict[str, Any] = {}
    scale_counts: dict[str, int] = {}
    trace_atoms_by_id = {str(atom["id"]): atom for atom in trace_atoms}
    for scale_index, (ctx_len, requested) in enumerate(scales):
        trace_result = build_trace_views(
            trace_atoms,
            view_prefix=f"{view_prefix}_trace_ctx{ctx_len}",
            ctx_len=ctx_len,
            codec=codec,
            separator=separator,
            max_windows=requested,
            trace_packing_policy=trace_packing_policy,
        )
        trace_views = [
            with_scale_metadata(
                with_component_metadata(
                    view,
                    component="gpt55_gemma4_multiturn",
                    atoms_by_id=trace_atoms_by_id,
                ),
                scale_index=scale_index,
                ctx_len=ctx_len,
                requested=requested,
                component="gpt55_gemma4_multiturn",
            )
            for view in trace_result.views
        ]
        base_needed = None if requested is None else max(requested - len(trace_views), 0)
        base_result = build_calibration_views(
            base_atoms,
            view_prefix=f"{view_prefix}_base_ctx{ctx_len}",
            ctx_len=ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=separator,
            max_windows=base_needed,
            selection_policy="highest_fill",
        )
        base_views = [
            with_scale_metadata(
                with_component_metadata(view, component="base_prior", atoms_by_id={}),
                scale_index=scale_index,
                ctx_len=ctx_len,
                requested=requested,
                component="base_prior",
            )
            for view in base_result.views
        ]
        selected = [*trace_views, *base_views]
        views.extend(selected)
        scale_counts[str(ctx_len)] = len(selected)
        scale_summaries[str(ctx_len)] = {
            "requested_windows": requested,
            "trace_windows": len(trace_views),
            "base_windows": len(base_views),
            "trace_packing_policy": trace_packing_policy,
            "trace_summary": trace_result.summary,
            "base_summary": base_result.summary,
        }

    reindexed = reindex_views(views, view_prefix=view_prefix)
    token_lens = sorted(view.token_len for view in reindexed)
    summary = {
        "view_count": len(reindexed),
        "max_ctx_len": max((ctx_len for ctx_len, _count in scales), default=None),
        "scales_requested": {str(ctx_len): count for ctx_len, count in scales},
        "scale_counts": scale_counts,
        "token_min": token_lens[0] if token_lens else None,
        "token_p50": token_lens[len(token_lens) // 2] if token_lens else None,
        "token_p90": token_lens[min(len(token_lens) - 1, int(0.9 * (len(token_lens) - 1)))] if token_lens else None,
        "token_max": token_lens[-1] if token_lens else None,
        "joint_multiscale": True,
        "packed": True,
        "trace_packing_policy": trace_packing_policy,
        "selection_policy": "trace_first_then_base_highest_fill",
        "reuse_atoms_across_scales": True,
        "scales": scale_summaries,
    }
    return reindexed, summary


def with_scale_metadata(
    view: CalibrationView,
    *,
    scale_index: int,
    ctx_len: int,
    requested: int | None,
    component: str,
) -> CalibrationView:
    payload = view.to_json_dict()
    metadata = dict(payload.get("metadata") or {})
    component_counts = dict(metadata.get("component_counts") or {})
    component_counts[component] = int(component_counts.get(component, 0)) + 1
    metadata.update(
        {
            "joint_multiscale": True,
            "scale_index": scale_index,
            "scale_ctx_len": ctx_len,
            "scale_requested_windows": requested,
            "scale_selection_policy": "trace_first_then_base_highest_fill",
            "component_counts": component_counts,
        }
    )
    payload["metadata"] = metadata
    return CalibrationView(**payload)


def base_views_as_atoms(views: list[CalibrationView], *, component: str) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    for index, view in enumerate(views):
        atoms.append(
            {
                "id": f"{component}_{index:06d}_{view.view_id}",
                "source": component,
                "component": component,
                "region": "full",
                "text": view.text,
                "token_len": view.token_len,
                "view_id": view.view_id,
                "source_counts": view.source_counts,
            }
        )
    return atoms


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
        metadata = view.metadata or {}
        view_component_counts = metadata.get("component_counts")
        if isinstance(view_component_counts, dict):
            component_counts.update({str(key): int(value) for key, value in view_component_counts.items()})
        else:
            component_counts[str(metadata.get("mixed_component") or "unknown")] += 1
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


def parse_multiscale_spec(raw: str) -> list[tuple[int, int | None]]:
    scales: list[tuple[int, int | None]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid multiscale item {item!r}; expected ctx:count.")
        ctx_raw, count_raw = item.split(":", 1)
        ctx_len = int(ctx_raw)
        count = None if count_raw.strip().lower() in {"", "all", "none"} else int(count_raw)
        if ctx_len <= 0 or (count is not None and count < 0):
            raise ValueError(f"Invalid multiscale item {item!r}.")
        scales.append((ctx_len, count))
    if not scales:
        raise ValueError("--multiscale-spec did not contain any scales.")
    return scales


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
