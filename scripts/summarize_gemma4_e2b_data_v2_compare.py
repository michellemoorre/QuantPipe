#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Gemma4 E2B data-v2 final dist-proxy compare.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("/workspace/logs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--title", default="Gemma4 E2B Data v2 Quant Init Compare")
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    args = parser.parse_args()

    manifest = _read_json(args.manifest)
    if not isinstance(manifest, list):
        raise ValueError(f"Expected list manifest in {args.manifest}")
    rows = [
        _collect_row(item, runs_root=args.runs_root, bootstrap_iters=args.bootstrap_iters)
        for item in manifest
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "gemma4_e2b_data_v2_compare.csv"
    md_path = args.output_dir / "gemma4_e2b_data_v2_compare.md"
    _write_csv(csv_path, rows)
    md_path.write_text(
        _render_markdown(title=args.title, manifest=args.manifest, rows=rows),
        encoding="utf-8",
    )
    print(json.dumps({"csv": str(csv_path), "markdown": str(md_path), "rows": rows}, indent=2))
    return 0


def _collect_row(item: dict[str, Any], *, runs_root: Path, bootstrap_iters: int) -> dict[str, Any]:
    run_name = str(item["run_name"])
    run_dir = runs_root / run_name
    result_path = run_dir / "steps" / "eval_dist_proxy" / "dist_proxy_results.json"
    per_prompt_path = run_dir / "steps" / "eval_dist_proxy" / "per_prompt_summary.jsonl"
    row: dict[str, Any] = {
        "kind": item.get("kind"),
        "tag": item.get("tag"),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "config_path": item.get("config_path"),
        "checkpoint_path": item.get("checkpoint_path"),
        "checkpoint_mib": _file_mib(item.get("checkpoint_path")),
        "status": "missing",
    }
    if not result_path.exists():
        row["missing"] = str(result_path)
        return row
    results = _read_json(result_path)
    overall = dict(results.get("overall") or {})
    by_slice = dict(results.get("by_slice") or {})
    row.update(
        {
            "status": "ok",
            "kl_mean": overall.get("kl_mean"),
            "kl_p95": overall.get("kl_p95"),
            "top1_agree": overall.get("top1_agree"),
            "ear_mean": overall.get("ear_mean"),
            "confident_flip_rate": overall.get("confident_flip_rate"),
            "bf16_path_nll_gap": overall.get("bf16_path_nll_gap"),
            "lcp_mean": overall.get("lcp_mean"),
        }
    )
    if per_prompt_path.exists():
        prompt_rows = _read_jsonl(per_prompt_path)
        ci = _bootstrap_prompt_ci(prompt_rows, metric="kl_mean", iters=bootstrap_iters)
        row.update({f"kl_prompt_{key}": value for key, value in ci.items()})
    for slice_name, metrics in sorted(by_slice.items()):
        safe = str(slice_name).replace("-", "_").replace("/", "_")
        row[f"{safe}_kl"] = (metrics or {}).get("kl_mean")
        row[f"{safe}_top1"] = (metrics or {}).get("top1_agree")
    return row


def _bootstrap_prompt_ci(rows: list[dict[str, Any]], *, metric: str, iters: int) -> dict[str, float | None]:
    values = [float(row[metric]) for row in rows if isinstance(row.get(metric), (int, float))]
    if not values:
        return {"mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(0)
    means = []
    n = len(values)
    for _ in range(max(iters, 1)):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "mean": sum(values) / n,
        "ci_low": means[int(0.025 * (len(means) - 1))],
        "ci_high": means[int(0.975 * (len(means) - 1))],
    }


def _file_mib(path: Any) -> float | None:
    if not path:
        return None
    expanded = os.path.expandvars(str(path))
    path_obj = Path(expanded)
    if not path_obj.exists():
        return None
    return path_obj.stat().st_size / (1024 * 1024)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in keys})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _render_markdown(*, title: str, manifest: Path, rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Generated at: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Manifest: `{manifest}`",
        "- Metric: `distribution_proxy` E2B data v2; KL CIs are prompt-level bootstrap CIs.",
        "",
        "| kind | tag | status | checkpoint MiB | KL mean | KL p95 | KL prompt 95% CI | top1 | confident flips | run |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        ci = _fmt_ci(row.get("kl_prompt_ci_low"), row.get("kl_prompt_ci_high"))
        lines.append(
            "| "
            f"{row.get('kind') or ''} | "
            f"`{row.get('tag') or ''}` | "
            f"{row.get('status') or ''} | "
            f"{_fmt(row.get('checkpoint_mib'))} | "
            f"{_fmt(row.get('kl_mean'))} | "
            f"{_fmt(row.get('kl_p95'))} | "
            f"{ci} | "
            f"{_fmt(row.get('top1_agree'))} | "
            f"{_fmt(row.get('confident_flip_rate'))} | "
            f"`{row.get('run_name')}` |"
        )
    lines.extend(["", "## By Slice", ""])
    slice_keys = sorted(
        key
        for row in rows
        for key in row
        if key.endswith("_kl") and key not in {"kl_mean", "kl_p95"}
    )
    if slice_keys:
        lines.append("| tag | " + " | ".join(f"`{key}`" for key in slice_keys) + " |")
        lines.append("|---" + "|---:" * len(slice_keys) + "|")
        for row in rows:
            lines.append(
                "| "
                f"`{row.get('tag') or ''}` | "
                + " | ".join(_fmt(row.get(key)) for key in slice_keys)
                + " |"
            )
    return "\n".join(lines) + "\n"


def _fmt(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.4f}"
    return ""


def _fmt_ci(low: Any, high: Any) -> str:
    if isinstance(low, (int, float)) and isinstance(high, (int, float)):
        return f"[{low:.4f}, {high:.4f}]"
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
