#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.data.views import CalibrationView, build_calibration_views  # noqa: E402
from scripts.build_gemma4_ultimate_calibration_views import (  # noqa: E402
    generate_bos_atoms,
    load_text_codec,
    sha256_text,
    summarize_views,
    utc_now,
    write_jsonl,
    write_views,
)


SOURCE_NAME = "gemma_bos_self_calib"
VARIANT_ID = "B0_gemma_bos_self_calib_5120"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Gemma BOS/self-calibration text and pack it as a standalone "
            "single-scale calibration view source."
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--target-windows", type=int, default=64)
    parser.add_argument("--min-windows", type=int, default=48)
    parser.add_argument("--generation-count", type=int, default=112)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--min-new-tokens", type=int, default=3072)
    parser.add_argument("--log-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--separator", default="\n\n")
    args = parser.parse_args()

    if args.ctx_len <= 0:
        raise ValueError("--ctx-len must be positive.")
    if args.target_windows <= 0:
        raise ValueError("--target-windows must be positive.")
    if args.min_windows < 0:
        raise ValueError("--min-windows must be non-negative.")
    if args.min_windows > args.target_windows:
        raise ValueError("--min-windows cannot exceed --target-windows.")
    if args.generation_count <= 0:
        raise ValueError("--generation-count must be positive.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive.")
    if args.min_new_tokens < 0:
        raise ValueError("--min-new-tokens must be non-negative.")
    if args.min_new_tokens > args.max_new_tokens:
        raise ValueError("--min-new-tokens cannot exceed --max-new-tokens.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_id = args.tokenizer or args.model
    log_event(
        "bos_builder_start",
        output_dir=str(args.output_dir),
        model=args.model,
        tokenizer=tokenizer_id,
        ctx_len=args.ctx_len,
        target_windows=args.target_windows,
        min_windows=args.min_windows,
        generation_count=args.generation_count,
        min_new_tokens=args.min_new_tokens,
        max_new_tokens=args.max_new_tokens,
    )
    codec = load_text_codec(tokenizer_id)
    atoms = generate_bos_atoms(
        model_id=args.model,
        source=SOURCE_NAME,
        count=args.generation_count,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        seed=args.seed,
        codec=codec,
        log_every=args.log_every,
    )
    atoms = normalize_atoms(atoms, codec=codec)
    log_event("bos_atoms_ready", atom_count=len(atoms), token_summary=token_summary(atoms))
    result = build_calibration_views(
        atoms,
        view_prefix=VARIANT_ID,
        ctx_len=args.ctx_len,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        separator=args.separator,
        max_windows=args.target_windows,
        selection_policy="highest_fill",
    )
    views = annotate_views(result.views)
    log_event(
        "bos_views_ready",
        view_count=len(views),
        target_windows=args.target_windows,
        min_windows=args.min_windows,
        build_summary=result.summary,
    )

    atom_path = args.output_dir / f"{SOURCE_NAME}_atoms.jsonl"
    view_path = args.output_dir / f"{VARIANT_ID}.jsonl"
    report_json = args.output_dir / "bos_self_calibration_report.json"
    report_md = args.output_dir / "bos_self_calibration_report.md"
    write_jsonl(atom_path, atoms)
    write_views(view_path, views)

    summary = {
        "generated_at": utc_now(),
        "source": SOURCE_NAME,
        "variant": VARIANT_ID,
        "model": args.model,
        "tokenizer": tokenizer_id,
        "ctx_len": args.ctx_len,
        "target_windows": args.target_windows,
        "min_windows": args.min_windows,
        "generation_count": args.generation_count,
        "max_new_tokens": args.max_new_tokens,
        "min_new_tokens": args.min_new_tokens,
        "seed": args.seed,
        "atom_file": str(atom_path),
        "view_file": str(view_path),
        "atom_count": len(atoms),
        "atom_token_summary": token_summary(atoms),
        "build_summary": result.summary,
        "view_summary": summarize_views(views),
        "status": "ok" if len(views) >= args.min_windows else "below_min_windows",
        "text_sha256": sha256_text("\n".join(str(atom.get("text") or "") for atom in atoms)),
    }
    report_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(render_report(summary), encoding="utf-8")
    if len(views) < args.min_windows:
        log_event(
            "bos_builder_below_min_windows",
            view_count=len(views),
            min_windows=args.min_windows,
            report_json=str(report_json),
            view_file=str(view_path),
        )
        raise RuntimeError(
            f"BOS/self-calibration source produced only {len(views)} windows; "
            f"minimum required is {args.min_windows}. Increase --generation-count "
            "or --min-new-tokens/--max-new-tokens."
        )
    log_event("bos_builder_done", view_file=str(view_path), windows=len(views), report_json=str(report_json))
    print(json.dumps({"view_file": str(view_path), "windows": len(views)}, ensure_ascii=False, indent=2))
    return 0


def log_event(event: str, **payload: Any) -> None:
    print(
        json.dumps(
            {
                "event": event,
                "ts": datetime.now(timezone.utc).isoformat(),
                **payload,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def normalize_atoms(atoms: list[dict[str, Any]], *, codec: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for atom in atoms:
        text = str(atom.get("text") or "").strip()
        if not text:
            continue
        digest = sha256_text(text)
        if digest in seen:
            continue
        seen.add(digest)
        row = dict(atom)
        row["id"] = f"{SOURCE_NAME}_{len(normalized):06d}"
        row["source"] = SOURCE_NAME
        row["text"] = text
        row["token_len"] = int(row.get("token_len") or codec.count(text))
        metadata = dict(row.get("metadata") or {})
        metadata.update(
            {
                "self_calibration_kind": "bos_generation",
                "source_group": SOURCE_NAME,
            }
        )
        row["metadata"] = metadata
        normalized.append(row)
    return normalized


def annotate_views(views: list[CalibrationView]) -> list[CalibrationView]:
    annotated: list[CalibrationView] = []
    for view in views:
        payload = view.to_json_dict()
        metadata = dict(payload.get("metadata") or {})
        metadata.update(
            {
                "ultimate_source_group": SOURCE_NAME,
                "self_calibration_kind": "bos_generation",
            }
        )
        payload["metadata"] = metadata
        annotated.append(CalibrationView(**payload))
    return annotated


def token_summary(atoms: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = sorted(int(atom.get("token_len") or 0) for atom in atoms)
    if not lengths:
        return {"count": 0}
    def percentile(p: float) -> int:
        index = min(len(lengths) - 1, max(0, round((len(lengths) - 1) * p)))
        return lengths[index]

    return {
        "count": len(lengths),
        "total": sum(lengths),
        "min": lengths[0],
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p99": percentile(0.99),
        "max": lengths[-1],
        "source_counts": dict(Counter(str(atom.get("source") or "unknown") for atom in atoms)),
    }


def render_report(summary: dict[str, Any]) -> str:
    view_summary = summary["view_summary"]
    build_summary = summary["build_summary"]
    atom_summary = summary["atom_token_summary"]
    view_count = int(view_summary.get("view_count", 0) or 0)
    mean_fill = 0.0
    if view_count > 0:
        mean_fill = float(view_summary.get("token_sum", 0) or 0) / float(view_count * summary["ctx_len"])
    return "\n".join(
        [
            "# Gemma BOS Self-Calibration Views",
            "",
            f"- Model: `{summary['model']}`",
            f"- Tokenizer: `{summary['tokenizer']}`",
            f"- Variant: `{summary['variant']}`",
            f"- View file: `{summary['view_file']}`",
            f"- Atom file: `{summary['atom_file']}`",
            f"- Generation count: `{summary['generation_count']}`",
            f"- Min new tokens: `{summary['min_new_tokens']}`",
            f"- Max new tokens: `{summary['max_new_tokens']}`",
            f"- Atom tokens total: `{atom_summary.get('total', 0)}`",
            f"- Packed windows: `{view_count}`",
            f"- Requested windows: `{summary['target_windows']}`",
            f"- Omitted windows: `{build_summary.get('omitted_windows', 0)}`",
            f"- Mean fill: `{mean_fill:.4f}`",
            "",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
