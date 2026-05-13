#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.data.views import (  # noqa: E402
    CalibrationView,
    ViewBuildResult,
    build_joint_multiscale_packed_calibration_views,
    build_joint_multiscale_unpacked_calibration_views,
    build_source_balanced_views,
)
from scripts.build_calibration_packed_per_scale_views import _load_token_codec, _parse_scales  # noqa: E402


BARTOWSKI_V5_URL = (
    "https://gist.githubusercontent.com/bartowski1182/"
    "82ae9b520227f57d79ba04add13d0d0d/raw/calibration_datav5.txt"
)
DEFAULT_SCALES = "5120:22,2048:55,1024:110"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build real joint multiscale A0-A6 calibration view JSONL files."
    )
    parser.add_argument("--atomic-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bartowski-raw",
        type=Path,
        default=Path("/workspace/misc/calibration-data/raw/bartowski_calibration_datav5.txt"),
    )
    parser.add_argument("--bartowski-url", default=BARTOWSKI_V5_URL)
    parser.add_argument("--tokenizer", default="google/gemma-4-E4B-it")
    parser.add_argument("--scales", default=DEFAULT_SCALES)
    parser.add_argument("--separator", default="\n\n")
    parser.add_argument(
        "--selection-policy",
        choices=["highest_fill", "packed_order"],
        default="highest_fill",
    )
    parser.add_argument(
        "--atomic-view-policy",
        choices=["packed", "unpacked"],
        default="packed",
    )
    parser.add_argument(
        "--reuse-atoms-across-scales",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For packed atomic views, build each requested scale from the full atomic pool. "
            "This keeps the joint view counts comparable when a source has too few tokens "
            "for disjoint 5120/2048/1024 packing."
        ),
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    codec = _load_token_codec(args.tokenizer)
    scales = _parse_scales(args.scales)

    variants: dict[str, tuple[Path, ViewBuildResult]] = {}
    a0_raw = _read_or_download(args.bartowski_raw, args.bartowski_url)
    a0_result = _build_a0_joined_stream_views(
        raw_text=a0_raw,
        view_prefix="A0_old_bartowski_joint_multiscale",
        scales=scales,
        codec=codec,
        source="bartowski_v5",
    )
    a0_path = args.output_dir / "A0_old_bartowski_joint_multiscale.jsonl"
    _write_views(a0_path, a0_result.views)
    variants["A0_old_bartowski_joint_multiscale"] = (a0_path, a0_result)

    atom_variants = {
        "A1_bartowski_atomic_joint_multiscale": args.atomic_dir / "bartowski_atomic.jsonl",
        "A2_mlx_atomic_joint_multiscale": args.atomic_dir / "mlx_atomic.jsonl",
        "A3_merged_exact_joint_multiscale": args.atomic_dir / "merged_dedup_atomic.jsonl",
    }
    for variant_id, atom_path in atom_variants.items():
        atoms = _read_jsonl(atom_path)
        if args.atomic_view_policy == "packed":
            result = build_joint_multiscale_packed_calibration_views(
                atoms,
                view_prefix=variant_id,
                scales=scales,
                token_counter=codec.count,
                token_slicer=codec.slice_text,
                separator=args.separator,
                selection_policy=args.selection_policy,
                reuse_atoms_across_scales=args.reuse_atoms_across_scales,
            )
        else:
            result = build_joint_multiscale_unpacked_calibration_views(
                atoms,
                view_prefix=variant_id,
                scales=scales,
                token_counter=codec.count,
                token_slicer=codec.slice_text,
                selection_policy="even_spread",
                dedupe_atomic_ids=True,
                dedupe_text_hash=True,
            )
        path = args.output_dir / f"{variant_id}.jsonl"
        _write_views(path, result.views)
        variants[variant_id] = (path, result)

    merged_atoms = _read_jsonl(args.atomic_dir / "merged_dedup_atomic.jsonl")
    balanced_id = "A4_merged_source_balanced_joint_multiscale"
    balanced_result = _build_joint_multiscale_source_balanced_views(
        merged_atoms,
        view_prefix=balanced_id,
        scales=scales,
        codec=codec,
        separator=args.separator,
    )
    balanced_path = args.output_dir / f"{balanced_id}.jsonl"
    _write_views(balanced_path, balanced_result.views)
    variants[balanced_id] = (balanced_path, balanced_result)

    all_data_scales = [(ctx_len, None) for ctx_len, _count in scales]
    exact_all_id = "A5_merged_exact_all_joint_multiscale"
    if args.atomic_view_policy == "packed":
        exact_all_result = build_joint_multiscale_packed_calibration_views(
            merged_atoms,
            view_prefix=exact_all_id,
            scales=all_data_scales,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=args.separator,
            selection_policy=args.selection_policy,
            reuse_atoms_across_scales=args.reuse_atoms_across_scales,
        )
    else:
        exact_all_result = build_joint_multiscale_unpacked_calibration_views(
            merged_atoms,
            view_prefix=exact_all_id,
            scales=all_data_scales,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            selection_policy="even_spread",
            dedupe_atomic_ids=True,
            dedupe_text_hash=True,
        )
    exact_all_path = args.output_dir / f"{exact_all_id}.jsonl"
    _write_views(exact_all_path, exact_all_result.views)
    variants[exact_all_id] = (exact_all_path, exact_all_result)

    balanced_all_id = "A6_merged_source_balanced_all_joint_multiscale"
    balanced_all_result = _build_joint_multiscale_source_balanced_views(
        merged_atoms,
        view_prefix=balanced_all_id,
        scales=all_data_scales,
        codec=codec,
        separator=args.separator,
    )
    balanced_all_path = args.output_dir / f"{balanced_all_id}.jsonl"
    _write_views(balanced_all_path, balanced_all_result.views)
    variants[balanced_all_id] = (balanced_all_path, balanced_all_result)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": args.tokenizer,
        "scales": {str(ctx_len): count for ctx_len, count in scales},
        "view_policy": f"joint_multiscale_{args.atomic_view_policy}",
        "selection_policy": args.selection_policy,
        "atomic_view_policy": args.atomic_view_policy,
        "reuse_atoms_across_scales": (
            args.reuse_atoms_across_scales if args.atomic_view_policy == "packed" else None
        ),
        "separator_repr": repr(args.separator),
        "bartowski_raw": str(args.bartowski_raw),
        "variants": {
            variant_id: {
                "artifact": str(path),
                **result.summary,
            }
            for variant_id, (path, result) in variants.items()
        },
    }
    (args.output_dir / "joint_multiscale_view_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "joint_multiscale_view_report.md").write_text(
        _render_report(summary),
        encoding="utf-8",
    )
    print(json.dumps(summary["variants"], ensure_ascii=False, indent=2))
    return 0


def _read_or_download(path: Path, url: str) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read().decode("utf-8")
        path.write_text(payload, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def _build_a0_joined_stream_views(
    *,
    raw_text: str,
    view_prefix: str,
    scales: list[tuple[int, int]],
    codec: Any,
    source: str,
) -> ViewBuildResult:
    encoded = codec.tokenizer(raw_text, add_special_tokens=False)
    input_ids = list(encoded["input_ids"])
    if not input_ids:
        raise ValueError("A0 raw Bartowski text produced no tokens.")

    views: list[CalibrationView] = []
    per_scale: dict[str, Any] = {}
    total_requested_tokens = sum(ctx_len * count for ctx_len, count in scales)
    use_nonoverlap = total_requested_tokens <= len(input_ids)
    cursor = 0
    for scale_index, (ctx_len, count) in enumerate(scales):
        starts: list[int] = []
        if use_nonoverlap:
            for _ in range(count):
                starts.append(cursor)
                cursor += ctx_len
        else:
            starts = _even_spread_starts(total_tokens=len(input_ids), ctx_len=ctx_len, count=count)
        scale_views: list[CalibrationView] = []
        for window_index, start in enumerate(starts):
            end = min(start + ctx_len, len(input_ids))
            text, token_len = _decode_window(codec, input_ids[start:end], ctx_len=ctx_len)
            if not text:
                continue
            view = CalibrationView(
                view_id=f"{view_prefix}_{len(views):06d}",
                view_type="joined_window",
                ctx_len=ctx_len,
                atomic_ids=[f"a0_raw_ctx{ctx_len}_{window_index:06d}"],
                source_counts={source: 1},
                token_len=token_len,
                char_len=len(text),
                text_hash=hashlib.sha1(text.encode("utf-8")).hexdigest(),
                text=text,
                metadata={
                    "joint_multiscale": True,
                    "scale_index": scale_index,
                    "scale_ctx_len": ctx_len,
                    "scale_requested_windows": count,
                    "token_start": start,
                    "token_end": end,
                    "source_token_count": len(input_ids),
                    "window_policy": (
                        "sequential_nonoverlap_joined_stream"
                        if use_nonoverlap
                        else "even_spread_joined_stream"
                    ),
                    "overlap_possible": not use_nonoverlap,
                    "fill_ratio": round(token_len / ctx_len, 6),
                    "atomic_count": 1,
                    "region_counts": {"full": 1},
                },
            )
            views.append(view)
            scale_views.append(view)
        per_scale[str(ctx_len)] = _summarize_a0_scale(
            views=scale_views,
            ctx_len=ctx_len,
            requested=count,
            total_tokens=len(input_ids),
        )

    return ViewBuildResult(
        views=views,
        total_atoms=len(input_ids),
        packed_atoms=0,
        sliced_atoms=0,
        omitted_windows=0,
        summary={
            **_summarize_variant(views, scales=scales, total_atoms=len(input_ids)),
            "joint_multiscale": True,
            "source_token_count": len(input_ids),
            "requested_token_count": total_requested_tokens,
            "window_policy": (
                "sequential_nonoverlap_joined_stream"
                if use_nonoverlap
                else "even_spread_joined_stream"
            ),
            "scales": per_scale,
        },
    )


def _decode_window(codec: Any, input_ids: list[int], *, ctx_len: int) -> tuple[str, int]:
    text = codec.tokenizer.decode(input_ids[:ctx_len], skip_special_tokens=False).strip()
    encoded = codec.tokenizer(text, add_special_tokens=False)
    token_ids = list(encoded["input_ids"])
    if len(token_ids) > ctx_len:
        text = codec.tokenizer.decode(token_ids[:ctx_len], skip_special_tokens=False).strip()
        token_ids = list(codec.tokenizer(text, add_special_tokens=False)["input_ids"])
    return text, min(len(token_ids), ctx_len)


def _even_spread_starts(*, total_tokens: int, ctx_len: int, count: int) -> list[int]:
    if ctx_len <= 0 or count < 0:
        raise ValueError(f"Invalid window spec: ctx_len={ctx_len}, count={count}")
    if count == 0:
        return []
    max_start = max(0, total_tokens - ctx_len)
    if count == 1:
        return [max_start // 2]
    return [round(slot * max_start / (count - 1)) for slot in range(count)]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _build_joint_multiscale_source_balanced_views(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    scales: list[tuple[int, int | None]],
    codec: Any,
    separator: str,
) -> ViewBuildResult:
    views: list[CalibrationView] = []
    scale_summaries: dict[str, Any] = {}
    omitted_windows = 0
    packed_atoms = 0
    sliced_atoms = 0
    for scale_index, (ctx_len, max_windows) in enumerate(scales):
        result = build_source_balanced_views(
            atoms,
            view_prefix=f"{view_prefix}_ctx{ctx_len}",
            ctx_len=ctx_len,
            token_counter=codec.count,
            token_slicer=codec.slice_text,
            separator=separator,
            max_windows=max_windows,
        )
        omitted_windows += result.omitted_windows
        packed_atoms += result.packed_atoms
        sliced_atoms += result.sliced_atoms
        scale_summaries[str(ctx_len)] = result.summary
        for view in result.views:
            views.append(
                replace(
                    view,
                    metadata={
                        **view.metadata,
                        "joint_multiscale": True,
                        "scale_index": scale_index,
                        "scale_ctx_len": ctx_len,
                        "scale_requested_windows": max_windows,
                        "source_balanced_joint_multiscale": True,
                    },
                )
            )

    views = [
        replace(view, view_id=f"{view_prefix}_{index:06d}")
        for index, view in enumerate(views)
    ]
    return ViewBuildResult(
        views=views,
        total_atoms=len(atoms),
        packed_atoms=packed_atoms,
        sliced_atoms=sliced_atoms,
        omitted_windows=omitted_windows,
        summary={
            **_summarize_variant(views, scales=scales, total_atoms=len(atoms)),
            "joint_multiscale": True,
            "source_balanced": True,
            "separator": separator,
            "scales": scale_summaries,
        },
    )


def _write_views(path: Path, views: list[CalibrationView]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for view in views:
            handle.write(json.dumps(view.to_json_dict(), ensure_ascii=False) + "\n")


def _summarize_variant(
    views: list[CalibrationView],
    *,
    scales: list[tuple[int, int | None]],
    total_atoms: int,
) -> dict[str, Any]:
    token_lens = sorted(view.token_len for view in views)
    fill_ratios = [view.token_len / max(view.ctx_len, 1) for view in views]
    scale_counts: Counter[str] = Counter(str(view.ctx_len) for view in views)
    return {
        "view_count": len(views),
        "max_ctx_len": max(ctx_len for ctx_len, _ in scales),
        "scales_requested": {str(ctx_len): count for ctx_len, count in scales},
        "scale_counts": dict(sorted(scale_counts.items(), key=lambda item: int(item[0]))),
        "total_atoms": total_atoms,
        "packed_atoms": 0,
        "sliced_atoms": sum(1 for view in views if view.view_type != "joined_window"),
        "omitted_windows": 0,
        "atomic_refs": sum(len(view.atomic_ids) for view in views),
        "source_counts": dict(sum((Counter(view.source_counts) for view in views), Counter())),
        "token_min": token_lens[0] if token_lens else 0,
        "token_p50": _percentile(token_lens, 50),
        "token_p90": _percentile(token_lens, 90),
        "token_max": token_lens[-1] if token_lens else 0,
        "fill_min": round(min(fill_ratios), 6) if fill_ratios else 0,
        "fill_p50": round(_percentile_float(fill_ratios, 50), 6),
        "fill_p90": round(_percentile_float(fill_ratios, 90), 6),
        "fill_below_0_85": sum(1 for ratio in fill_ratios if ratio < 0.85),
    }


def _summarize_a0_scale(
    *,
    views: list[CalibrationView],
    ctx_len: int,
    requested: int,
    total_tokens: int,
) -> dict[str, Any]:
    summary = _summarize_variant(views, scales=[(ctx_len, requested)], total_atoms=total_tokens)
    summary["candidate_views"] = requested
    summary["available_after_dedupe"] = requested
    return summary


def _percentile(values: list[int], percentile: int) -> int:
    if not values:
        return 0
    index = min(len(values) - 1, max(0, round((percentile / 100) * (len(values) - 1))))
    return values[index]


def _percentile_float(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = min(
        len(sorted_values) - 1,
        max(0, round((percentile / 100) * (len(sorted_values) - 1))),
    )
    return sorted_values[index]


def _render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Joint Multiscale Calibration View Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Tokenizer: `{summary['tokenizer']}`",
        f"- View policy: `{summary['view_policy']}`",
        f"- Selection policy: `{summary['selection_policy']}`",
        f"- Reuse atoms across scales: `{summary['reuse_atoms_across_scales']}`",
        f"- Scales: `{summary['scales']}`",
        "",
        "Each artifact is one mixed calibration dataset. It contains all requested scales in a single JSONL, so GPTQ receives one joint list of variable-length calibration batches.",
        "",
        "| variant | views | 1024 | 2048 | 5120 | token p50 | token p90 | token max | fill p50 | fill <0.85 | artifact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for variant_id, payload in summary["variants"].items():
        scale_counts = payload.get("scale_counts") or {}
        lines.append(
            f"| {variant_id} | {payload['view_count']} | "
            f"{scale_counts.get('1024', 0)} | {scale_counts.get('2048', 0)} | {scale_counts.get('5120', 0)} | "
            f"{payload['token_p50']} | {payload['token_p90']} | {payload['token_max']} | "
            f"{payload['fill_p50']} | {payload['fill_below_0_85']} | "
            f"`{payload['artifact']}` |"
        )
    lines.extend(
        [
            "",
            "A0 is generated from the old joined Bartowski token stream with non-overlapping windows when enough tokens are available. A1/A2 default to packed/sliced atomic views. A5/A6 are all-data merged views: each scale is uncapped, so every available packed/sliced window is kept. With `reuse_atoms_across_scales=True`, each scale is packed from the full atomic pool so small sources such as MLX still produce the requested 5120/2048/1024 mix; this intentionally reuses source atoms across scales but does not duplicate short atoms across packed bins within one scale.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
