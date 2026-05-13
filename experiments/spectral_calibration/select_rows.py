#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Select spectral calibration rows.")
    parser.add_argument("--candidate-rows", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--select-rows", type=int, default=22)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps", type=float, default=1.0e-4)
    args = parser.parse_args()

    import torch

    candidates = _read_jsonl(args.candidate_rows)
    payload = torch.load(args.scores, map_location="cpu", weights_only=False)
    score_rows = payload["rows"]
    row_index_by_id = {row["view_id"]: index for index, row in enumerate(candidates)}
    target_layers = _normalize_layer_keys(payload["target_layers"])
    heldout_layers = _normalize_layer_keys(payload["heldout_layers"])
    score_by_id = {row["row_id"]: row["scores"] for row in score_rows}

    b0 = [row for row in candidates if row.get("generator") == "G0_a0_consecutive"][: args.select_rows]
    rng = random.Random(args.seed)
    b1 = [candidates[index] for index in rng.sample(range(len(score_rows)), args.select_rows)]
    selected_ids = _greedy_select(
        score_rows=score_rows,
        target_layers=target_layers,
        count=args.select_rows,
        eps=args.eps,
    )
    b2 = [candidates[row_index_by_id[row_id]] for row_id in selected_ids]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    variants = {
        "B0_A0_consecutive_22x5120": b0,
        "B1_random_candidate_22x5120": b1,
        "B2_spectral_greedy_22x5120": b2,
    }
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scores": str(args.scores),
        "candidate_rows": str(args.candidate_rows),
        "target_layers": target_layers,
        "heldout_layers": heldout_layers,
        "select_rows": args.select_rows,
        "variants": {},
    }
    for variant_id, rows in variants.items():
        path = args.output_dir / f"{variant_id}.jsonl"
        _write_views(path, variant_id=variant_id, rows=rows)
        summary["variants"][variant_id] = {
            "artifact": str(path),
            "count": len(rows),
            "generators": dict(Counter(str(row.get("generator")) for row in rows)),
            "source_counts": dict(sum((Counter(row.get("source_counts") or {}) for row in rows), Counter())),
            "target_logdet": _subset_logdet(rows, score_by_id, target_layers, args.eps),
            "heldout_logdet": _subset_logdet(rows, score_by_id, heldout_layers, args.eps),
        }
    (args.output_dir / "selection_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "selection_report.md").write_text(_render_report(summary), encoding="utf-8")
    print(json.dumps(summary["variants"], ensure_ascii=False, indent=2))
    return 0


def _greedy_select(*, score_rows: list[dict[str, Any]], target_layers: list[str], count: int, eps: float) -> list[str]:
    import torch

    if not score_rows:
        return []
    first_scores = score_rows[0]["scores"]
    q = int(next(iter(first_scores.values())).shape[0])
    current = {layer: torch.eye(q) * eps for layer in target_layers}
    selected: list[str] = []
    remaining = {str(row["row_id"]) for row in score_rows}
    by_id = {str(row["row_id"]): row for row in score_rows}
    for _ in range(count):
        best_id = None
        best_gain = None
        base = sum(float(torch.linalg.slogdet(mat)[1].item()) for mat in current.values())
        for row_id in sorted(remaining):
            scores = by_id[row_id]["scores"]
            gain = 0.0
            for layer in target_layers:
                gain += float(torch.linalg.slogdet(current[layer] + scores[layer])[1].item())
            gain -= base
            if best_gain is None or gain > best_gain:
                best_id = row_id
                best_gain = gain
        if best_id is None:
            break
        selected.append(best_id)
        remaining.remove(best_id)
        for layer in target_layers:
            current[layer] = current[layer] + by_id[best_id]["scores"][layer]
    return selected


def _normalize_layer_keys(raw_layers: list[Any]) -> list[str]:
    return [_normalize_layer_key(layer) for layer in raw_layers]


def _normalize_layer_key(raw_layer: Any) -> str:
    if isinstance(raw_layer, str):
        layer = raw_layer.strip()
        if layer.startswith("layers."):
            return layer
        try:
            parsed = ast.literal_eval(layer)
        except (SyntaxError, ValueError):
            parsed = None
        if (
            isinstance(parsed, tuple)
            and len(parsed) == 2
            and isinstance(parsed[0], int)
            and isinstance(parsed[1], str)
        ):
            return f"layers.{parsed[0]}.{parsed[1]}"
        if ":" in layer:
            index, site = layer.split(":", 1)
            return f"layers.{int(index)}.{site}"
    if isinstance(raw_layer, (tuple, list)) and len(raw_layer) == 2:
        return f"layers.{int(raw_layer[0])}.{str(raw_layer[1])}"
    raise ValueError(f"Unsupported layer key format: {raw_layer!r}")


def _subset_logdet(rows: list[dict[str, Any]], score_by_id: dict[str, Any], layers: list[str], eps: float) -> float:
    import torch

    if not rows or not layers:
        return 0.0
    q = int(next(iter(score_by_id[rows[0]["view_id"]].values())).shape[0])
    total = 0.0
    for layer in layers:
        mat = torch.eye(q) * eps
        for row in rows:
            mat = mat + score_by_id[row["view_id"]][layer]
        total += float(torch.linalg.slogdet(mat)[1].item())
    return total


def _write_views(path: Path, *, variant_id: str, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            view = {
                "view_id": f"{variant_id}_{index:06d}",
                "view_type": row.get("view_type", "synthetic_block_row"),
                "ctx_len": row.get("ctx_len", 5120),
                "atomic_ids": row.get("block_ids", []),
                "source_counts": row.get("source_counts", {}),
                "token_len": row.get("token_len", 5120),
                "char_len": row.get("char_len", len(str(row.get("text") or ""))),
                "text_hash": row.get("text_hash"),
                "text": row.get("text", ""),
                "metadata": {
                    **dict(row.get("metadata") or {}),
                    "spectral_candidate_id": row.get("view_id"),
                    "spectral_generator": row.get("generator"),
                    "block_size": row.get("block_size"),
                },
            }
            handle.write(json.dumps(view, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Spectral Calibration Selection",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Target layers: `{summary['target_layers']}`",
        f"- Heldout layers: `{summary['heldout_layers']}`",
        "",
        "| variant | rows | target logdet | heldout logdet | generators | artifact |",
        "|---|---:|---:|---:|---|---|",
    ]
    for variant_id, row in summary["variants"].items():
        lines.append(
            f"| {variant_id} | {row['count']} | {row['target_logdet']:.4f} | "
            f"{row['heldout_logdet']:.4f} | `{row['generators']}` | `{row['artifact']}` |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
