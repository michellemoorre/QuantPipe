from __future__ import annotations

import json
import os
import random
from pathlib import Path

from datasets import load_dataset
from lm_eval import evaluator, tasks
from lm_eval.models.huggingface import HFLM
from qlip_algorithms.pruning.sparsegptq import SparseGPTQ
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


RUN_NAME = "native_sparsegptq_llama3_1_8b_piqa_axis1"
MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B"
SEED = 42
DEVICE = "cuda"
DTYPE = torch.float16

CALIBRATION_ITERATIONS = 128
SEQ_LEN = 2048
SPARSEGPT_BLOCK_SIZE = 128
DAMP_PERCENT = 0.01

WEIGHTS_SCHEME = {"type": "int", "n_bit": 4, "symmetric": False}
WEIGHTS_GRANULARITY = {"type": "block", "axis": 1, "block_size": 64}

EVAL_TASKS = ["piqa"]
EVAL_BATCH_SIZE = 64
HF_CACHE_DIR = os.environ.get("HF_HOME") or "/workspace/misc/cache/huggingface"


def json_dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def joined_random_windows(tokenizer: AutoTokenizer) -> tuple[list[dict[str, torch.Tensor]], dict]:
    dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="train",
        cache_dir=HF_CACHE_DIR,
    )
    texts = [text for text in dataset["text"] if text and text.strip()]
    joined_text = "\n\n".join(texts)
    encoded = tokenizer(joined_text, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"]
    total_tokens = int(input_ids.shape[1])
    max_start = total_tokens - SEQ_LEN - 1
    if max_start < 0:
        raise ValueError(f"Need at least {SEQ_LEN + 1} tokens, got {total_tokens}.")

    rng = random.Random(SEED)
    batches: list[dict[str, torch.Tensor]] = []
    windows: list[dict[str, int]] = []
    for index in range(CALIBRATION_ITERATIONS):
        start = rng.randint(0, max_start)
        end = start + SEQ_LEN
        batch_input_ids = input_ids[:, start:end].clone()
        batch = {
            "input_ids": batch_input_ids,
            "attention_mask": torch.ones_like(batch_input_ids),
        }
        batches.append(batch)
        windows.append(
            {
                "window_index": index,
                "token_start": start,
                "token_end": end,
            }
        )

    snapshot = {
        "dataset": "wikitext2-raw",
        "split": "train",
        "sample_mode": "joined_random_windows",
        "n_samples": CALIBRATION_ITERATIONS,
        "seq_len": SEQ_LEN,
        "seed": SEED,
        "actual_n_samples": len(batches),
        "total_joined_tokens": total_tokens,
        "windows": windows,
    }
    return batches, snapshot


def to_device(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.to(DEVICE) for key, value in batch.items()}


def collect_sparsity(modules: list[torch.nn.Linear]) -> dict[str, float]:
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


def evaluate_piqa(model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> dict[str, dict]:
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        device=torch.device(DEVICE),
        dtype=DTYPE,
        batch_size=EVAL_BATCH_SIZE,
    )

    results: dict[str, dict] = {}
    for task_name in EVAL_TASKS:
        task_dict = tasks.get_task_dict([task_name])
        result = evaluator.evaluate(lm=lm, task_dict=task_dict)
        results[task_name] = result["results"].get(task_name, {})
    return results


def main() -> None:
    if DEVICE != "cuda":
        raise ValueError("This script is intended for CUDA execution.")

    torch.manual_seed(SEED)

    default_runs_root = "/mount/mikhail/logs" if Path("/mount/mikhail").exists() else "/workspace/logs"
    runs_root = Path(os.environ.get("TORSIONQUANT_RUNS_ROOT", default_runs_root))
    run_dir = runs_root / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "run_name": RUN_NAME,
        "model_name": MODEL_NAME,
        "seed": SEED,
        "device": DEVICE,
        "dtype": str(DTYPE),
        "calibration_iterations": CALIBRATION_ITERATIONS,
        "seq_len": SEQ_LEN,
        "sparsegpt_block_size": SPARSEGPT_BLOCK_SIZE,
        "damp_percent": DAMP_PERCENT,
        "weights_scheme": WEIGHTS_SCHEME,
        "weights_granularity": WEIGHTS_GRANULARITY,
        "eval_tasks": EVAL_TASKS,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "hf_cache_dir": HF_CACHE_DIR,
    }
    json_dump(run_dir / "config.json", run_config)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        token=os.getenv("HF_TOKEN"),
        cache_dir=HF_CACHE_DIR,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        token=os.getenv("HF_TOKEN"),
        cache_dir=HF_CACHE_DIR,
        torch_dtype=DTYPE,
        attn_implementation="sdpa",
    )
    model.to(DEVICE)
    model.eval()

    calibration_batches, data_snapshot = joined_random_windows(tokenizer)
    json_dump(run_dir / "calibration_data_snapshot.json", data_snapshot)

    linears = [
        module
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and name != "lm_head"
    ]

    managers, _unused, _strategy = SparseGPTQ.setup_modules(
        modules=linears,
        pruning_type="semi-structured",
        n=2,
        m=4,
        weights_scheme=WEIGHTS_SCHEME,
        weights_granularity=WEIGHTS_GRANULARITY,
        block_size=SPARSEGPT_BLOCK_SIZE,
        damp_percent=DAMP_PERCENT,
        calibration_iterations=CALIBRATION_ITERATIONS,
    )

    with torch.no_grad():
        for batch in calibration_batches:
            model(**to_device(batch))

    eval_results = evaluate_piqa(model, tokenizer)
    metrics = {
        "sparsegptq": collect_sparsity(linears),
        "eval_lm": eval_results,
    }
    json_dump(run_dir / "metrics.json", metrics)
    json_dump(run_dir / "lm_eval_results.json", {"results": eval_results})

    managers["quantization"].remove()
    managers["pruning"].remove()


if __name__ == "__main__":
    main()
