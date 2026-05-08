#!/usr/bin/env python3
"""Evaluate pruning-only N:M baselines through the SpinQuant eval entrypoint.

The script installs a local monkeypatch for one process at a time, then
delegates model loading, calibration capture, WikiText2 PPL, and lm_eval to
SpinQuant/main.py. Production code stays untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
OBR_STANDALONE_ROOT = REPO_ROOT / "obr_standalone"
SPINQUANT_ROOT = REPO_ROOT / "SpinQuant"
RESEARCH_ROOT = OBR_STANDALONE_ROOT / "research"

METHODS = ("wanda", "no_comp", "schur", "maxdet")
DEFAULT_METHODS = ("no_comp", "schur", "maxdet")
LM_EVAL_TASKS = ("piqa", "boolq", "hellaswag", "arc_easy", "arc_challenge", "winogrande")


def install_paths() -> None:
    for path in (RESEARCH_ROOT, SPINQUANT_ROOT, OBR_STANDALONE_ROOT / "src"):
        path_text = str(path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)


def install_default_env() -> None:
    obr_home = os.environ.get("OBR_HOME")
    if obr_home:
        cache_root = os.environ.get("CACHE_ROOT", f"{obr_home}/cache")
    else:
        cache_root = os.environ.get("CACHE_ROOT", str(REPO_ROOT / "cache"))
    hf_home = os.environ.setdefault("HF_HOME", f"{cache_root}/huggingface")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", f"{hf_home}/hub")
    os.environ.setdefault("HF_DATASETS_CACHE", f"{hf_home}/datasets")
    os.environ.setdefault("TRANSFORMERS_CACHE", f"{hf_home}/transformers")
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")


def hf_token() -> str | None:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )


def default_run_root() -> Path:
    obr_home = os.environ.get("OBR_HOME")
    if obr_home:
        return Path(obr_home) / "runs" / "pruning_baseline_eval"
    return REPO_ROOT / "runs" / "pruning_baseline_eval"


def parse_methods(raw: str) -> list[str]:
    methods = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"Unknown method(s): {', '.join(unknown)}")
    if not methods:
        raise ValueError("At least one method is required")
    return methods


def str_bool(value: bool) -> str:
    return "True" if value else "False"


def build_spinquant_args(args: argparse.Namespace) -> list[str]:
    spinquant_args = [
        "--input_model",
        args.input_model,
        "--cache_dir",
        os.environ["HF_HOME"],
        "--do_train",
        "False",
        "--do_eval",
        "True",
        "--per_device_eval_batch_size",
        "1",
        "--model_max_length",
        str(args.model_max_length),
        "--fp16",
        str_bool(args.dtype == "fp16"),
        "--bf16",
        str_bool(args.dtype == "bf16"),
        "--save_safetensors",
        "False",
        "--w_bits",
        str(args.w_bits),
        "--a_bits",
        "16",
        "--k_bits",
        "16",
        "--v_bits",
        "16",
        "--nsamples",
        str(args.nsamples),
        "--calib_dataset",
        args.calib_dataset,
        "--seed",
        str(args.seed),
        "--percdamp",
        str(args.percdamp),
        "--qep_alpha",
        "0.0",
        "--obr_quant_fit_mode",
        "dense",
        "--obr_gptq_quant_mode",
        "full",
        "--obr_prune_score",
        "wanda",
        "--prune_n",
        str(args.prune_n),
        "--prune_m",
        str(args.prune_m),
    ]
    if args.w_clip:
        spinquant_args.append("--w_clip")
    if args.w_groupsize > 0:
        spinquant_args.extend(["--w_groupsize", str(args.w_groupsize)])
    if args.ppl_eval:
        spinquant_args.append("--ppl_eval")
    if args.lm_eval:
        spinquant_args.append("--lm_eval")
    if args.max_obr_layers is not None:
        spinquant_args.extend(["--max_obr_layers", str(args.max_obr_layers)])
    if args.profile_stdout:
        spinquant_args.append("--obr_profile_stdout")
    token = hf_token()
    if token:
        spinquant_args.extend(["--access_token", token])
    return spinquant_args


def redacted_command(cmd: list[str]) -> list[str]:
    redacted = []
    hide_next = False
    for arg in cmd:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        redacted.append(arg)
        if arg == "--access_token":
            hide_next = True
    return redacted


def run_parent(args: argparse.Namespace) -> int:
    install_default_env()
    methods = parse_methods(args.methods)
    run_root = Path(args.run_root) if args.run_root else default_run_root()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = args.run_name or (
        f"llama2_7b_pruning_baselines_n{args.prune_n}m{args.prune_m}_{stamp}"
    )
    root = run_root / run_name
    root.mkdir(parents=True, exist_ok=True)

    spinquant_args = build_spinquant_args(args) + args.spinquant_args
    summary: dict[str, object] = {
        "run_root": str(root),
        "methods": methods,
        "tasks": list(LM_EVAL_TASKS),
        "spinquant_args": redacted_command(spinquant_args),
        "results": [],
    }

    for method in methods:
        method_dir = root / method
        method_dir.mkdir(parents=True, exist_ok=True)
        log_path = method_dir / "run.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--run-one",
            "--method",
            method,
            "--row-chunk",
            str(args.row_chunk),
            "--mask-damp",
            str(args.mask_damp),
            "--",
            *spinquant_args,
        ]
        print(f"RUN method={method} log={log_path}", flush=True)
        if args.dry_run:
            print("CMD " + " ".join(redacted_command(cmd)), flush=True)
            returncode = 0
            elapsed_s = 0.0
        else:
            start = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log:
                log.write("CMD " + " ".join(redacted_command(cmd)) + "\n")
                log.flush()
                completed = subprocess.run(
                    cmd,
                    cwd=REPO_ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            elapsed_s = time.perf_counter() - start
            returncode = completed.returncode

        result = {
            "method": method,
            "returncode": returncode,
            "elapsed_s": elapsed_s,
            "log": str(log_path),
        }
        summary["results"].append(result)
        with (root / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        if returncode != 0 and not args.keep_going:
            print(f"FAILED method={method} returncode={returncode}", flush=True)
            return returncode

    print(f"Wrote {root / 'summary.json'}", flush=True)
    return 0


def torch_dtype(name: str):
    import torch

    if name == "fp64":
        return torch.float64
    return torch.float32


def install_pruning_patch(method: str, row_chunk: int, mask_damp: float) -> None:
    install_paths()
    install_default_env()

    import torch
    import eval_utils.obr_utils as obr_utils
    from eval_utils.obr_utils import OBR_Wrapper
    from pruning_snippet import select_nm_mask

    @torch.no_grad()
    def pruning_only(
        self,
        percdamp=.01,
        sparsity_ratio=0.5,
        prune_n=0,
        prune_m=0,
        obr_rtn=False,
        obr_alpha=0.5,
        obr_alpha_final=None,
        blocksize=128,
        split_mode="retained",
        gptq_quant_mode="full",
        permutation_mode="none",
        permutation_reverse=False,
        quant_fit_mode="dense",
        qep_alpha=0.0,
        prune_score_mode="wanda",
        ria_alpha=0.5,
        debug_sync=False,
    ):
        if int(prune_n) <= 0 or int(prune_m) <= 0:
            raise ValueError("run_pruning_baseline_eval.py supports structured N:M pruning only")
        if int(prune_n) >= int(prune_m):
            raise ValueError(f"Expected prune_n < prune_m, got {prune_n}:{prune_m}")
        if float(qep_alpha) != 0.0:
            raise ValueError("Pruning-only baselines do not use qep_alpha; pass --qep_alpha 0.0")
        if permutation_mode != "none" or permutation_reverse:
            raise ValueError("Pruning-only baseline runner keeps original column order")

        weight = self.layer.weight.data.detach().clone().float()
        hessian = self.H.float()
        dead = torch.diag(hessian) == 0
        hessian[dead, dead] = 1
        weight[:, dead] = 0

        diag = torch.arange(hessian.shape[0], device=hessian.device)
        hessian[diag, diag] += float(percdamp) * torch.mean(torch.diag(hessian))
        keep_mask = select_nm_mask(
            weight,
            hessian,
            method=method,
            n=int(prune_n),
            m=int(prune_m),
            row_chunk=row_chunk,
            damp=mask_damp,
            dtype=torch_dtype("fp32"),
        )
        pruned = weight * keep_mask.to(weight.dtype)
        self.layer.weight.data = pruned.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )
        if torch.any(torch.isnan(self.layer.weight.data)):
            raise ValueError(f"NaN in weights after pruning method={method}")

    pruning_only.__name__ = "optimal_brain_restoration"
    OBR_Wrapper.optimal_brain_restoration = pruning_only
    obr_utils.OBR_Wrapper.optimal_brain_restoration = pruning_only
    print(
        "PRUNING_BASELINE_PATCH "
        f"method={method} row_chunk={row_chunk} mask_damp={mask_damp}",
        flush=True,
    )


def run_child(args: argparse.Namespace) -> int:
    if args.method not in METHODS:
        raise ValueError(f"Unknown method: {args.method}")
    if not args.spinquant_args:
        raise ValueError("Child mode requires SpinQuant args after '--'")
    install_pruning_patch(args.method, args.row_chunk, args.mask_damp)
    import runpy

    sys.argv = [str(SPINQUANT_ROOT / "main.py"), *args.spinquant_args]
    runpy.run_path(str(SPINQUANT_ROOT / "main.py"), run_name="__main__")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated methods. Choices: " + ",".join(METHODS),
    )
    parser.add_argument("--run-one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS, default="")
    parser.add_argument("--input-model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--run-root", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--model-max-length", type=int, default=2048)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--calib-dataset", default="wikitext2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--w-groupsize", type=int, default=64)
    parser.add_argument("--no-w-clip", dest="w_clip", action="store_false")
    parser.set_defaults(w_clip=True)
    parser.add_argument("--prune-n", type=int, default=4)
    parser.add_argument("--prune-m", type=int, default=8)
    parser.add_argument("--row-chunk", type=int, default=512)
    parser.add_argument("--mask-damp", type=float, default=1e-4)
    parser.add_argument("--max-obr-layers", type=int, default=None)
    parser.add_argument("--no-ppl-eval", dest="ppl_eval", action="store_false")
    parser.add_argument("--no-lm-eval", dest="lm_eval", action="store_false")
    parser.add_argument("--profile-stdout", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("spinquant_args", nargs=argparse.REMAINDER)
    parser.set_defaults(ppl_eval=True, lm_eval=True)
    args = parser.parse_args(argv)
    if args.spinquant_args and args.spinquant_args[0] == "--":
        args.spinquant_args = args.spinquant_args[1:]
    if not args.ppl_eval and not args.lm_eval:
        parser.error("at least one of PPL or lm_eval must stay enabled")
    if args.row_chunk < 1:
        parser.error("--row-chunk must be >= 1")
    if not args.run_one and args.w_bits >= 16:
        parser.error("--w-bits must be < 16 so SpinQuant enters the pruning forward path")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.run_one:
        return run_child(args)
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
