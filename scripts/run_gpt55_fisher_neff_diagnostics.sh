#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
MISC_ROOT="${MISC_ROOT:-${WORKSPACE_ROOT}/misc}"
WORKSPACE_ENV_PATH="${WORKSPACE_ENV_PATH:-${MISC_ROOT}/.local/.env}"
WORKSPACE_VENV="${WORKSPACE_VENV:-${MISC_ROOT}/.venv}"
DEFAULT_RUNS_ROOT="${WORKSPACE_ROOT}/logs"

if [ -d /mount/mikhail ] || [ -w /mount/mikhail ]; then
  DEFAULT_RUNS_ROOT="/mount/mikhail/logs"
fi

if [ -z "${REPO_ROOT}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

if [ -f /etc/profile.d/torsionquant_workspace.sh ]; then
  # shellcheck disable=SC1091
  . /etc/profile.d/torsionquant_workspace.sh
elif [ -f "${WORKSPACE_ENV_PATH}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${WORKSPACE_ENV_PATH}"
  set +a
fi

export TORSIONQUANT_RUNS_ROOT="${TORSIONQUANT_RUNS_ROOT:-${DEFAULT_RUNS_ROOT}}"
export WORKSPACE_VENV="${WORKSPACE_VENV}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${MISC_ROOT}/cache/uv}"

if [ ! -x "${WORKSPACE_VENV}/bin/python" ]; then
  echo "Missing ${WORKSPACE_VENV}/bin/python"
  echo "Run bash scripts/setup_thestage_container.sh once on this container first."
  exit 1
fi

cd "${REPO_ROOT}"

PYTHON="${WORKSPACE_VENV}/bin/python"
EXP_DIR="${EXP_DIR:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/gpt55_gemma4_multiturn/v0}"
BASE_CONFIG="${BASE_CONFIG:-configs/gemma4_e4b/it_bf16_gptq_ud_q4_k_xl_text_bartowski_v5_calib141x5120_dist_proxy_fast.yaml}"
VIEW_FILE="${VIEW_FILE:-${TORSIONQUANT_RUNS_ROOT}/calibration-data/views_single_scale_all_data/A5_merged_exact_all_5120.jsonl}"
CONFIG_DIR="${CONFIG_DIR:-${EXP_DIR}/eval_configs/fisher_neff_diag}"
SUMMARY_DIR="${SUMMARY_DIR:-${EXP_DIR}/summaries/fisher_neff_diag}"
SAMPLE_COUNTS="${SAMPLE_COUNTS:-22,44,95}"
CTX_LEN="${CTX_LEN:-5120}"
RUN_PREFIX="${RUN_PREFIX:-gemma4_e4b_it_bf16_gptq_fisher_neff_a5_merged_all}"
QUANT_PREFIX="${QUANT_PREFIX:-gptq_fisher_neff_a5_merged_all}"
RUN_CONFIGS="${RUN_CONFIGS:-1}"

mkdir -p "${CONFIG_DIR}" "${SUMMARY_DIR}"

"${PYTHON}" - \
  --base-config "${BASE_CONFIG}" \
  --view-file "${VIEW_FILE}" \
  --config-dir "${CONFIG_DIR}" \
  --sample-counts "${SAMPLE_COUNTS}" \
  --ctx-len "${CTX_LEN}" \
  --run-prefix "${RUN_PREFIX}" \
  --quant-prefix "${QUANT_PREFIX}" <<'PY'
import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--view-file", required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--sample-counts", required=True)
    parser.add_argument("--ctx-len", type=int, required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--quant-prefix", required=True)
    args = parser.parse_args()

    base = yaml.safe_load(args.base_config.read_text())
    counts = [int(item.strip()) for item in args.sample_counts.split(",") if item.strip()]
    config_paths: list[str] = []
    for count in counts:
        cfg = yaml.safe_load(yaml.safe_dump(base, sort_keys=False))
        run_name = f"{args.run_prefix}_n{count}_true_mc_diag"
        quant_key = f"{args.quant_prefix}_n{count}_true_mc_diag"

        cfg["run"]["name"] = run_name
        cfg["pipeline"] = [
            cfg["pipeline"][0],
            {"step": "quantize", "name": quant_key, "use": quant_key},
        ]
        cfg.pop("eval", None)

        old_quant_key = next(iter(cfg["quantize"]))
        quant_cfg = cfg["quantize"][old_quant_key]
        gptq_cfg = dict(quant_cfg.get("gptq") or {})
        gptq_cfg["hessian_aggregation"] = "fisher_true_mc"
        gptq_cfg["diagnostics_only"] = True
        gptq_cfg["fisher"] = {
            "mc_samples": 1,
            "seed": 42,
            "clip_quantile": 0.999,
            "mix_with_token": 0.10,
            "diagnostics": True,
            "pareto_diagnostics": False,
            "store_module_summaries": True,
        }
        quant_cfg["gptq"] = gptq_cfg
        quant_cfg["data"] = {
            "dataset": "json",
            "split": "train",
            "data_files": str(args.view_file),
            "n_samples": count,
            "seq_len": args.ctx_len,
            "sample_mode": "row_views",
            "format": "plain",
        }
        cfg["quantize"] = {quant_key: quant_cfg}
        cfg["metadata"] = {
            **dict(cfg.get("metadata") or {}),
            "diagnostic": "fisher_neff",
            "calibration_view": str(args.view_file),
            "sample_count": count,
            "token_budget": count * args.ctx_len,
        }

        path = args.config_dir / f"{run_name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        config_paths.append(str(path))

    manifest_path = args.config_dir / "manifest.txt"
    manifest_path.write_text("\n".join(config_paths) + "\n", encoding="utf-8")
    print(manifest_path)


if __name__ == "__main__":
    main()
PY

MANIFEST="${CONFIG_DIR}/manifest.txt"

if [ "${RUN_CONFIGS}" = "1" ]; then
  while IFS= read -r config_path; do
    [ -n "${config_path}" ] || continue
    echo "Running ${config_path}"
    bash scripts/run_thestage_pipeline.sh "${config_path}" "$@"
  done < "${MANIFEST}"
fi

"${PYTHON}" - \
  --manifest "${MANIFEST}" \
  --runs-root "${TORSIONQUANT_RUNS_ROOT}" \
  --output-dir "${SUMMARY_DIR}" <<'PY'
import argparse
import csv
import json
from pathlib import Path

import yaml


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def collect_rows(manifest: Path, runs_root: Path) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    worst_rows: list[dict] = []
    for config_path_raw in manifest.read_text().splitlines():
        if not config_path_raw.strip():
            continue
        config_path = Path(config_path_raw)
        cfg = yaml.safe_load(config_path.read_text())
        run_name = cfg["run"]["name"]
        run_dir = runs_root / run_name
        step_dirs = [
            item
            for item in (run_dir / "steps").iterdir()
            if item.is_dir() and item.name.startswith("gptq_")
        ]
        if not step_dirs:
            raise FileNotFoundError(f"No GPTQ step under {run_dir / 'steps'}")
        meta = json.loads((step_dirs[0] / "meta.json").read_text())
        gptq = meta["gptq"]
        diag = gptq["fisher_weight_diagnostics"]
        module_summaries = diag.get("module_summaries") or []
        neff = [float(item["neff"]) for item in module_summaries if item.get("neff") is not None]
        neff_ratio = [
            float(item["neff_ratio"])
            for item in module_summaries
            if item.get("neff_ratio") is not None
        ]
        top20 = [
            float(item["top20_weight_share"])
            for item in module_summaries
            if item.get("top20_weight_share") is not None
        ]
        p99 = [float(item["p99"]) for item in module_summaries if item.get("p99") is not None]
        max_w = [float(item["max"]) for item in module_summaries if item.get("max") is not None]
        positive_n = [
            int(item["positive_n"])
            for item in module_summaries
            if item.get("positive_n") is not None
        ]
        sample_count = int(cfg["metadata"]["sample_count"])
        token_budget = int(cfg["metadata"]["token_budget"])
        row = {
            "run_name": run_name,
            "sample_count": sample_count,
            "token_budget": token_budget,
            "module_count": int(diag["module_count"]),
            "positive_n_min": min(positive_n) if positive_n else None,
            "neff_min": min(neff) if neff else None,
            "neff_p10": pct(neff, 0.10),
            "neff_p50": pct(neff, 0.50),
            "neff_p90": pct(neff, 0.90),
            "neff_ratio_min": min(neff_ratio) if neff_ratio else None,
            "neff_ratio_p50": pct(neff_ratio, 0.50),
            "top20_share_max": max(top20) if top20 else None,
            "p99_p50": pct(p99, 0.50),
            "max_weight_max": max(max_w) if max_w else None,
        }
        rows.append(row)
        for item in sorted(module_summaries, key=lambda x: float(x.get("neff_ratio") or 999.0))[:10]:
            worst_rows.append({
                "sample_count": sample_count,
                "name": item["name"],
                "neff": item.get("neff"),
                "neff_ratio": item.get("neff_ratio"),
                "positive_n": item.get("positive_n"),
                "p99": item.get("p99"),
                "max": item.get("max"),
                "top20_weight_share": item.get("top20_weight_share"),
            })
    return sorted(rows, key=lambda row: row["sample_count"]), worst_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows, worst_rows = collect_rows(args.manifest, args.runs_root)
    json_path = args.output_dir / "gpt55_fisher_neff_diagnostics.json"
    csv_path = args.output_dir / "gpt55_fisher_neff_diagnostics.csv"
    md_path = args.output_dir / "gpt55_fisher_neff_diagnostics.md"
    json_path.write_text(json.dumps({"rows": rows, "worst_modules": worst_rows}, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# GPT-5.5/Gemma4 Fisher N_eff Diagnostics",
        "",
        f"- Manifest: `{args.manifest}`",
        f"- Runs root: `{args.runs_root}`",
        "- View: A5 merged exact all 5120, first N row views.",
        "- Mode: `gptq.diagnostics_only=true`; no Hessian accumulation, no weight quantization, no eval.",
        "- Fisher: `fisher_true_mc`, one MC sample, q=0.999 clipping, 10% token-baseline mix.",
        "",
        "| samples | token budget | modules | positive N min | N_eff min | N_eff p50 | N_eff p90 | N_eff/N min | N_eff/N p50 | top20 share max | p99 p50 | max weight |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sample_count']} | {row['token_budget']} | {row['module_count']} | "
            f"{fmt(row['positive_n_min'], 0)} | {fmt(row['neff_min'], 1)} | "
            f"{fmt(row['neff_p50'], 1)} | {fmt(row['neff_p90'], 1)} | "
            f"{fmt(row['neff_ratio_min'])} | {fmt(row['neff_ratio_p50'])} | "
            f"{fmt(row['top20_share_max'])} | {fmt(row['p99_p50'], 2)} | "
            f"{fmt(row['max_weight_max'], 1)} |"
        )
    lines.extend([
        "",
        "## Worst Modules",
        "",
        "| samples | module | N_eff | N_eff/N | positive N | p99 | max | top20 share |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for item in worst_rows:
        lines.append(
            f"| {item['sample_count']} | `{item['name']}` | {fmt(item['neff'], 1)} | "
            f"{fmt(item['neff_ratio'])} | {fmt(item['positive_n'], 0)} | "
            f"{fmt(item['p99'], 2)} | {fmt(item['max'], 1)} | "
            f"{fmt(item['top20_weight_share'])} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md_path)
    print(md_path.read_text())


if __name__ == "__main__":
    main()
PY
