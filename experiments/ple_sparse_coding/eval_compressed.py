#!/usr/bin/env python3

"""
Run lm-eval-harness on the (optionally sparse-coded) Gemma 4 model.

Tasks run sequentially so each metric is printed as soon as it is ready.
Use --limit to restrict samples for quick smoke evals.

Examples:
    # Baseline (original PLE) — for code/harness validation vs official numbers
    python eval_compressed.py --tasks ifeval mmlu_pro --limit 100

    # Variant A (G=1, K=32k, s=4, int4)
    python eval_compressed.py \
        --sparse_ple /workspace/compyui/gemma_sparse_K32k_s4_G1_aint4/sparse_ple.pt \
        --tasks ifeval mmlu_pro --limit 100

    # Variant B (G=4, K=8k, s=2, int4)
    python eval_compressed.py \
        --sparse_ple /workspace/compyui/gemma_sparse_K8k_s2_G4_aint4/sparse_ple.pt \
        --tasks ifeval mmlu_pro --limit 100
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from code_book_ple import find_module_with_attr
from sparse_coding_embeddings import SparseCodedPLEEmbedding


def load_sparse_ple_into_model(model, payload_path: str, device: torch.device) -> None:
    print(f"[sparse] loading payload: {payload_path}")
    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    print(f"[sparse] keys: {sorted(payload.keys())}")

    owner_name, owner = find_module_with_attr(model, "embed_tokens_per_layer")
    print(f"[sparse] owner module: {owner_name}")

    original_module_type = type(owner.embed_tokens_per_layer).__name__
    original_module_id = id(owner.embed_tokens_per_layer)

    common_kwargs = dict(
        indices=payload["indices"],
        num_layers=int(payload["num_layers"]),
        num_groups=int(payload["num_groups"]),
        ple_dim=int(payload["ple_dim"]),
        subdim=int(payload["subdim"]),
        num_atoms=int(payload["num_atoms"]),
        num_sparse=int(payload["num_sparse"]),
        vocab_size=int(payload["vocab_size"]),
        embed_scale=float(payload["embed_scale"]),
        compute_dtype=torch.bfloat16,
    )

    dict_kwargs = {}
    if payload.get("dict_quantized", False):
        dict_kwargs.update(
            dict_q4=payload["dict_q4"],
            dict_scales=payload["dict_scales"],
            dict_offsets=payload["dict_offsets"],
            dict_group_size=int(payload["dict_group_size"]),
        )
    else:
        dict_kwargs.update(dict_fp=payload["dict_fp"])

    coef_kwargs = {}
    if payload.get("coef_quantized", False):
        coef_kwargs.update(
            coef_q4=payload["coef_q4"],
            coef_scales=payload["coef_scales"],
            coef_offsets=payload["coef_offsets"],
            coef_group_size=int(payload["coef_group_size"]),
        )
    else:
        coef_kwargs.update(coef_fp=payload["coef_fp"])

    prenorm_kwargs = {}
    if payload.get("use_prenorm", False):
        prenorm_kwargs.update(
            row_mu=payload["row_mu"],
            row_sigma=payload["row_sigma"],
        )

    compressed = SparseCodedPLEEmbedding(
        **common_kwargs, **dict_kwargs, **coef_kwargs, **prenorm_kwargs
    )
    compressed = compressed.to(device)

    owner.embed_tokens_per_layer = compressed

    patched = owner.embed_tokens_per_layer
    print(f"[sparse] swapped {original_module_type} (id={original_module_id}) "
          f"-> {type(patched).__name__} (id={id(patched)})")
    print(f"[sparse] dict_quantized={compressed.dict_quantized}, "
          f"coef_quantized={compressed.coef_quantized}, "
          f"prenorm={compressed.use_prenorm}, "
          f"G={compressed.num_groups}, K={compressed.num_atoms}, "
          f"s={compressed.num_sparse}, subdim={compressed.subdim}")

    bd = compressed.storage_bytes()
    total_mib = bd["total"] / (1024 ** 2)
    print(f"[sparse] total PLE storage: {total_mib:.2f} MiB")


# --------------------------------------------------------------------------- #
# lm_eval driver                                                              #
# --------------------------------------------------------------------------- #


# Per-task metric keys we want to surface.
_METRIC_PREFERENCE = {
    "ifeval": [
        "prompt_level_strict_acc,none",
        "inst_level_strict_acc,none",
        "prompt_level_loose_acc,none",
        "inst_level_loose_acc,none",
    ],
    "mmlu_pro": [
        "exact_match,custom-extract",
        "acc,none",
    ],
}


def _print_task_summary(task: str, task_results: dict) -> None:
    print()
    print("-" * 80)
    print(f"[result] task = {task}")
    preferred = _METRIC_PREFERENCE.get(task, [])
    shown = set()
    for k in preferred:
        if k in task_results:
            print(f"  {k:50s} = {task_results[k]}")
            shown.add(k)
    for k, v in task_results.items():
        if k in shown:
            continue
        if k.startswith("alias"):
            continue
        if isinstance(v, (int, float, str)):
            print(f"  {k:50s} = {v}")
    print("-" * 80)
    sys.stdout.flush()


def run_evals(
    model,
    tokenizer,
    tasks: list,
    limit: Optional[int],
    batch_size: int,
    out_path: Optional[str],
    apply_chat_template: bool,
):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    print(f"\n[lm_eval] wrapping model in HFLM ...")
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=8192,  # MMLU-Pro CoT wants up to 2048 gen tokens + few-shot context
    )

    all_results = {}
    for i, task in enumerate(tasks):
        print(f"\n{'=' * 88}")
        print(f"[lm_eval] ({i + 1}/{len(tasks)}) running task: {task}  "
              f"limit={limit}  batch_size={batch_size}  "
              f"apply_chat_template={apply_chat_template}")
        print("=" * 88)
        t0 = time.time()
        try:
            out = simple_evaluate(
                model=lm,
                tasks=[task],
                limit=limit,
                batch_size=batch_size,
                apply_chat_template=apply_chat_template,
                fewshot_as_multiturn=apply_chat_template,
                cache_requests=False,
                random_seed=0,
                numpy_random_seed=0,
                torch_random_seed=0,
                fewshot_random_seed=0,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[lm_eval][ERROR] task {task} failed: {type(e).__name__}: {e}")
            all_results[task] = {"_error": f"{type(e).__name__}: {e}"}
            continue

        dt = time.time() - t0
        print(f"[lm_eval] task {task} finished in {dt:.1f}s")

        # Find the task-level results dict; lm-eval keys may include a parent for groups.
        results_section = out.get("results", {})
        task_res = results_section.get(task)
        if task_res is None:
            # mmlu_pro is a group: surface the group aggregate if present.
            group_section = out.get("groups", {})
            task_res = group_section.get(task)
        if task_res is None:
            # fall back: show whatever is in the results section
            for k, v in results_section.items():
                _print_task_summary(k, v)
                all_results[k] = v
        else:
            _print_task_summary(task, task_res)
            all_results[task] = task_res

        if out_path:
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2, default=str)
            print(f"[lm_eval] progress saved -> {out_path}")

    return all_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="google/gemma-4-E2B-it")
    p.add_argument("--sparse_ple", default=None,
                   help="Path to sparse_ple.pt; if set, patches the model with sparse PLE.")
    p.add_argument("--tasks", nargs="+",
                   default=["ifeval", "mmlu_pro"])
    p.add_argument("--limit", type=int, default=100,
                   help="Cap samples per task for quick eval.")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--apply_chat_template", action="store_true", default=True,
                   help="Use the model's chat template (Gemma 4 -it is instruction tuned).")
    p.add_argument("--no_chat_template", dest="apply_chat_template", action="store_false")
    p.add_argument("--out", default=None,
                   help="Optional JSON file to dump per-task results progressively.")
    args = p.parse_args()

    torch.set_grad_enabled(False)

    print(f"Loading model: {args.model_id}")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    if args.sparse_ple:
        device = next(model.parameters()).device
        load_sparse_ple_into_model(model, args.sparse_ple, device)
    else:
        print("[sparse] no sparse_ple provided; running ORIGINAL uncompressed model")

    tokenizer = getattr(processor, "tokenizer", processor)

    out_path = args.out
    if out_path is None:
        tag = "baseline" if not args.sparse_ple else os.path.basename(
            os.path.dirname(args.sparse_ple)
        )
        out_path = f"/workspace/compyui/eval_results_{tag}_limit{args.limit}.json"
    print(f"[lm_eval] results will be written to: {out_path}")

    all_results = run_evals(
        model=model,
        tokenizer=tokenizer,
        tasks=args.tasks,
        limit=args.limit,
        batch_size=args.batch_size,
        out_path=out_path,
        apply_chat_template=args.apply_chat_template,
    )

    print("\n" + "=" * 88)
    print("FINAL SUMMARY")
    print("=" * 88)
    if args.sparse_ple:
        print(f"sparse_ple: {args.sparse_ple}")
    else:
        print("variant: BASELINE (original PLE)")
    print(f"limit:    {args.limit}")
    for task, res in all_results.items():
        if "_error" in res:
            print(f"  {task:20s} ERROR: {res['_error']}")
            continue
        prefs = _METRIC_PREFERENCE.get(task, [])
        printed = False
        for k in prefs:
            if k in res:
                print(f"  {task:20s} {k:45s} = {res[k]}")
                printed = True
                break
        if not printed:
            for k, v in res.items():
                if isinstance(v, (int, float)):
                    print(f"  {task:20s} {k:45s} = {v}")
                    break
    print("=" * 88)


if __name__ == "__main__":
    main()
