from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline.datasets import load_token_batches
from pipeline.evaluation.lm_eval_harness import run_lm_eval_harness


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _to_device(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _collect_sparsity(modules: list[torch.nn.Linear]) -> dict[str, float]:
    total_params = 0
    total_zeros = 0
    for module in modules:
        weight = module.weight.detach()
        total_params += int(weight.numel())
        total_zeros += int((weight == 0).sum().item())
    density = 1.0 if total_params == 0 else 1.0 - (total_zeros / total_params)
    return {
        "density": density,
        "sparsity": 1.0 - density,
        "total_params": float(total_params),
        "total_zeros": float(total_zeros),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run native qlip-algorithms SparseGPTQ on PIQA with axis=0.",
    )
    parser.add_argument(
        "--run-name",
        default="native_sparsegptq_llama3_1_8b_piqa_axis0",
    )
    parser.add_argument(
        "--model-name",
        default="meta-llama/Meta-Llama-3.1-8B",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--calibration-iterations", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--damp-percent", type=float, default=0.01)
    parser.add_argument("--quant-block-size", type=int, default=64)
    parser.add_argument("--eval-max-batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)

    if args.device != "cuda":
        raise ValueError("This runner is intended for CUDA execution.")

    dtype = getattr(torch, args.dtype)
    runs_root = Path(os.environ.get("TORSIONQUANT_RUNS_ROOT", "/workspace/logs"))
    run_dir = runs_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = {
        "dataset": "wikitext2-raw",
        "split": "train",
        "n_samples": args.calibration_iterations,
        "seq_len": 2048,
        "sample_mode": "joined_random_windows",
    }
    eval_cfg = {
        "tasks": ["piqa"],
        "num_fewshot": 0,
        "batch_size": "auto",
        "max_batch_size": args.eval_max_batch_size,
        "add_bos_token": True,
    }
    run_config = {
        "model_name": args.model_name,
        "seed": args.seed,
        "device": args.device,
        "dtype": args.dtype,
        "sparsegptq": {
            "pruning_type": "semi-structured",
            "n": 2,
            "m": 4,
            "weights_scheme": {"type": "int", "n_bit": 4, "symmetric": False},
            "weights_granularity": {
                "type": "block",
                "axis": 0,
                "block_size": args.quant_block_size,
            },
            "block_size": args.block_size,
            "damp_percent": args.damp_percent,
            "calibration_iterations": args.calibration_iterations,
            "exclude_lm_head": True,
        },
        "calibration_data": data_cfg,
        "eval": eval_cfg,
    }
    _json_dump(run_dir / "config.json", run_config)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(args.device)
    model.eval()

    calibration_batches, data_snapshot = load_token_batches(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        seed=args.seed,
    )
    _json_dump(run_dir / "calibration_data_snapshot.json", data_snapshot)

    from qlip_algorithms.pruning.sparsegptq import SparseGPTQ

    linear_modules = [
        module
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name != "lm_head"
    ]
    managers, _unused, _strategy = SparseGPTQ.setup_modules(
        modules=linear_modules,
        pruning_type="semi-structured",
        n=2,
        m=4,
        weights_scheme={"type": "int", "n_bit": 4, "symmetric": False},
        weights_granularity={
            "type": "block",
            "axis": 0,
            "block_size": args.quant_block_size,
        },
        block_size=args.block_size,
        damp_percent=args.damp_percent,
        calibration_iterations=len(calibration_batches),
    )

    with torch.no_grad():
        for batch in calibration_batches:
            model(**_to_device(batch, args.device))

    lm_eval = run_lm_eval_harness(
        model=model,
        tokenizer=tokenizer,
        config=eval_cfg,
        device=args.device,
        seed=args.seed,
    )

    results = {
        "sparsegptq": _collect_sparsity(linear_modules),
        "eval_lm": lm_eval["tasks"],
        "lm_eval_version": lm_eval["lm_eval_version"],
    }
    _json_dump(run_dir / "metrics.json", results)
    _json_dump(run_dir / "lm_eval_results.json", lm_eval["raw_results"])

    managers["quantization"].remove()
    managers["pruning"].remove()


if __name__ == "__main__":
    main()
