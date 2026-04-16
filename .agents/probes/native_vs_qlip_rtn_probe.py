from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.context import RunContext
from pipeline.datasets import load_token_batches
from pipeline.quantization.spinquant_ptq import ActQuantWrapper, find_qlayers
from pipeline.steps.load import load_step
from pipeline.steps.quantize import quantize_step


RUNS_ROOT = Path("/workspace/logs/_codex_probes")
SEED = 42
LOAD_CFG = {
    "kind": "hf_causal_lm",
    "hf_id": "meta-llama/Llama-3.2-1B",
    "dtype": "bfloat16",
    "device": "cuda",
}
DATA_CFG = {
    "dataset": "wikitext2-raw",
    "split": "test",
    "n_samples": 1,
    "seq_len": 512,
    "sample_mode": "joined_chunks",
}
NATIVE_CFG = {
    "backend": "spinquant",
    "method": "ptq",
    "exclude_lm_head": True,
    "weight_clip": True,
    "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
    "activations": {"type": "int", "n_bit": 8, "symmetric": False, "granularity": "per-token"},
}
QLIP_CFG = {
    "backend": "qlip",
    "method": "ptq",
    "quantization_mode": "dynamic",
    "exclude_lm_head": True,
    "weights": {"type": "int", "n_bit": 4, "symmetric": True, "granularity": "per-channel"},
    "activations": {"type": "int", "n_bit": 8, "symmetric": True, "granularity": "per-token"},
}
SAMPLE_NAMES = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.self_attn.o_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.8.self_attn.q_proj",
    "model.layers.8.self_attn.o_proj",
    "model.layers.8.mlp.down_proj",
]


def resolve_module(module, dotted: str):
    current = module
    for part in dotted.split("."):
        current = getattr(current, part)
    return current


def tensor_stats(ref: torch.Tensor, cur: torch.Tensor) -> dict[str, float]:
    diff = (cur - ref).float()
    ref_f = ref.float()
    diff_norm = diff.norm().item()
    ref_norm = ref_f.norm().item()
    return {
        "ref_norm": float(ref_norm),
        "diff_norm": float(diff_norm),
        "rel_l2": float(diff_norm / (ref_norm + 1e-12)),
        "max_abs": float(diff.abs().max().item()),
        "mse": float(diff.pow(2).mean().item()),
    }


def logits_stats(ref: torch.Tensor, cur: torch.Tensor) -> dict[str, float]:
    ref_f = ref.reshape(-1).float()
    cur_f = cur.reshape(-1).float()
    diff = cur_f - ref_f
    diff_norm = diff.norm().item()
    ref_norm = ref_f.norm().item()
    cosine = torch.nn.functional.cosine_similarity(ref_f.unsqueeze(0), cur_f.unsqueeze(0)).item()
    return {
        "ref_norm": float(ref_norm),
        "diff_norm": float(diff_norm),
        "rel_l2": float(diff_norm / (ref_norm + 1e-12)),
        "max_abs": float(diff.abs().max().item()),
        "mse": float(diff.pow(2).mean().item()),
        "cosine": float(cosine),
    }


def collect_batch(tokenizer, device: str) -> dict[str, torch.Tensor]:
    batches, _ = load_token_batches(DATA_CFG, tokenizer, SEED)
    batch = batches[0]
    return {key: value.to(device) for key, value in batch.items()}


def run_baseline() -> tuple[dict[str, torch.Tensor], dict[str, dict[str, object]], torch.Tensor]:
    context = RunContext("probe_baseline", SEED, RUNS_ROOT / "baseline")
    context.ensure(force=True)
    load_step(context, LOAD_CFG, context.step_artifacts("load"))
    model = context.state["model"]
    tokenizer = context.state["tokenizer"]
    device = context.state["device"]

    batch = collect_batch(tokenizer, device)
    samples: dict[str, dict[str, object]] = {}
    for name in SAMPLE_NAMES:
        module = resolve_module(model, name)
        samples[name] = {
            "type": type(module).__name__,
            "weight": module.weight.detach().float().cpu().clone(),
            "shape": list(module.weight.shape),
        }

    with torch.no_grad():
        logits = model(**batch).logits.detach().float().cpu()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return batch, samples, logits


def run_quantized(
    label: str,
    quant_cfg: dict[str, object],
    baseline_batch: dict[str, torch.Tensor],
) -> dict[str, object]:
    context = RunContext(f"probe_{label}", SEED, RUNS_ROOT / label)
    context.ensure(force=True)
    load_step(context, LOAD_CFG, context.step_artifacts("load"))
    model = context.state["model"]

    before_weights = {
        name: resolve_module(model, name).weight.detach().float().cpu().clone()
        for name in SAMPLE_NAMES
    }
    before_types = {
        name: type(resolve_module(model, name)).__name__
        for name in SAMPLE_NAMES
    }

    quantize_step(context, quant_cfg, context.step_artifacts("quantize"))
    model = context.state["model"]
    qlayers = find_qlayers(model)

    samples: dict[str, dict[str, object]] = {}
    for name in SAMPLE_NAMES:
        module = resolve_module(model, name)
        wrapped = isinstance(module, ActQuantWrapper)
        inner = module.module if wrapped else module
        samples[name] = {
            "type_before": before_types[name],
            "type_after": type(module).__name__,
            "wrapped": wrapped,
            "inner_type": type(inner).__name__,
            "weight_stats": tensor_stats(
                before_weights[name],
                inner.weight.detach().float().cpu(),
            ),
        }

    batch = {key: value.to(context.state["device"]) for key, value in baseline_batch.items()}
    with torch.no_grad():
        logits = model(**batch).logits.detach().float().cpu()

    runtime = context.runtime_namespace("quantization")
    result = {
        "wrapper_count": len(qlayers),
        "wrapper_names_head": list(sorted(qlayers))[:20],
        "runtime_quantization": {
            "backend": runtime.get("backend"),
            "method": runtime.get("method"),
            "materialized": runtime.get("materialized"),
            "weights": runtime.get("weights"),
            "activations": runtime.get("activations"),
            "quantization_mode": runtime.get("quantization_mode"),
        },
        "samples": samples,
        "logits": logits,
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    baseline_batch, baseline_samples, baseline_logits = run_baseline()
    report: dict[str, object] = {
        "baseline_sample_types": {name: sample["type"] for name, sample in baseline_samples.items()},
        "baseline_sample_shapes": {name: sample["shape"] for name, sample in baseline_samples.items()},
    }
    for label, cfg in (("native_rtn", NATIVE_CFG), ("qlip_rtn", QLIP_CFG)):
        result = run_quantized(label, cfg, baseline_batch)
        logits = result.pop("logits")
        report[label] = {
            **result,
            "logits_stats_vs_baseline": logits_stats(baseline_logits, logits),
        }

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
