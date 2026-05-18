#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OBR_SRC = ROOT / "obr_standalone" / "src"
if str(OBR_SRC) not in sys.path:
    sys.path.insert(0, str(OBR_SRC))

from experiments.maskllm_lite_4x8.data import collate_token_batches, load_data_mixture
from experiments.maskllm_lite_4x8.masking import (
    CandidateSwapMaskedLinear,
    FixedMaskedLinear,
    cleanup_all_logits,
    get_module,
    mask_parameters,
    select_linear_module_names,
    set_gumbel_scale,
    set_mask_mode,
    set_tau,
)
from experiments.maskllm_lite_4x8.run_maskllm_lite import (
    BatchIterator,
    amp_context,
    collect_activation_rms,
    freeze_model,
    load_model,
    load_yaml,
    model_forward,
    prepare_run_dir,
    resolve_amp_dtype,
    set_seed,
    write_json,
    write_yaml,
)
from experiments.maskllm_lite_4x8.run_maskshift_blockwise import (
    BLOCK_OUTPUT_OBJECTIVES,
    candidate_diagnostics,
    detach_tree,
    first_tensor_output,
    get_current_block_module,
    local_output_loss,
    select_layer_order,
    wrap_candidate_layer,
)
from obr_standalone.backends._pcg_hvp_helpers import resolve_preconditioner_inv
from obr_standalone.backends.eoq_joint1_core import _pcg_delta
from pipeline.steps.obr import _resolve_mask_learning_config


def main() -> int:
    args = parse_args()
    cfg = load_yaml(args.config)
    bench_cfg = resolve_bench_config(cfg, layer_index=args.layer_index)
    seed = int(bench_cfg.get("run", {}).get("seed", 42))
    set_seed(seed)

    run_name = args.run_name or f"{Path(args.config).stem}_envelope_pcg_bench"
    runs_root = Path(args.runs_root or "/workspace/logs/maskshift_envelope_pcg_bench")
    run_dir = runs_root / run_name
    prepare_run_dir(run_dir, force=args.force)
    write_yaml(run_dir / "resolved_config.yaml", bench_cfg)
    write_json(
        run_dir / "manifest.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "script": str(Path(__file__).relative_to(ROOT)),
            "mode": "maskshift_envelope_pcg_speed_bench",
            "config": str(args.config),
            "layer_index": args.layer_index,
            "pcg_iters": args.pcg_iters,
        },
    )

    print(f"[envelope-pcg-bench] run_dir={run_dir}", flush=True)
    model, tokenizer, processor = load_model(bench_cfg.get("model", {}))
    device = torch.device(str(bench_cfg.get("model", {}).get("device", "cuda")))
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    freeze_model(model)

    train_batches, _val_batches, data_snapshot = load_data_mixture(
        bench_cfg["data"],
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    write_json(run_dir / "data_snapshot.json", data_snapshot)
    print(
        f"[envelope-pcg-bench] data train={len(train_batches)} seq_len={data_snapshot['seq_len']}",
        flush=True,
    )

    target_names = select_targets(model, bench_cfg.get("target", {}))
    layers = group_by_layer(target_names)
    selected_layers = select_layer_order(layers, bench_cfg.get("blockwise", {}))
    if args.layer_index is not None:
        selected_layers = [int(args.layer_index)]
    if len(selected_layers) != 1:
        raise RuntimeError(
            "This microbenchmark expects one layer. Use --layer-index or a config with one selected layer."
        )
    layer_index = selected_layers[0]
    names = layers[layer_index]
    print(
        f"[envelope-pcg-bench] layer={layer_index} modules={len(names)}",
        flush=True,
    )

    rms = collect_activation_rms(
        model,
        names,
        train_batches,
        tokenizer=tokenizer,
        device=device,
        max_sequences=int(bench_cfg.get("wanda", {}).get("max_sequences", 256)),
        micro_batch_size=int(bench_cfg.get("wanda", {}).get("micro_batch_size", 4)),
    )
    current = wrap_candidate_layer(model, names, rms, bench_cfg)
    completed: list[FixedMaskedLinear] = []
    block_module = get_current_block_module(model, current)
    amp_dtype = resolve_amp_dtype(bench_cfg.get("training", {}).get("amp_dtype"))
    iterator = BatchIterator(train_batches, seed=seed + 404)
    micro_batch_size = int(args.micro_batch_size or bench_cfg.get("training", {}).get("micro_batch_size", 1))
    tau = float(args.tau or bench_cfg.get("training", {}).get("tau_start", 1.0))
    gumbel = float(args.gumbel_scale)
    set_tau(current, tau)
    set_gumbel_scale(current, gumbel)

    timings: list[dict[str, Any]] = []
    pcg_iters_values = parse_int_list(args.pcg_iters)
    all_modes: list[tuple[str, int | None]] = [("baseline", None)]
    all_modes.extend(("envelope_pcg", value) for value in pcg_iters_values)
    total_steps = args.warmup + args.repeats

    for mode, pcg_iters in all_modes:
        for step_idx in range(total_steps):
            is_warmup = step_idx < args.warmup
            batch_items = iterator.next(micro_batch_size)
            batch = collate_token_batches(batch_items, tokenizer=tokenizer, device=device)
            for param in mask_parameters(current):
                param.grad = None
            cleanup_cuda()
            started = cuda_timer()
            if mode == "baseline":
                result = run_baseline_step(
                    model,
                    block_module=block_module,
                    completed=completed,
                    current=current,
                    batch=batch,
                    tau=tau,
                    amp_dtype=amp_dtype,
                )
            else:
                result = run_envelope_pcg_step(
                    model,
                    block_module=block_module,
                    completed=completed,
                    current=current,
                    batch=batch,
                    tau=tau,
                    amp_dtype=amp_dtype,
                    pcg_iters=int(pcg_iters or 1),
                    row_batch_size=int(args.row_batch_size),
                    percdamp=float(args.percdamp),
                    preconditioner=str(args.preconditioner),
                    max_hessian_tokens=args.max_hessian_tokens,
                )
            total_s = elapsed_since(started)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                mask_parameters(current),
                max_norm=float(args.grad_clip_norm),
            )
            # We only benchmark one backward step; keep logits fixed between modes.
            for param in mask_parameters(current):
                param.grad = None

            record = {
                "mode": mode,
                "pcg_iters": pcg_iters,
                "warmup": is_warmup,
                "step": step_idx + 1,
                "total_s": total_s,
                "loss": float(result["loss"]),
                "token_count": float(result["token_count"]),
                "grad_norm_logits": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
            }
            record.update({key: value for key, value in result.items() if key.endswith("_s")})
            record.update(candidate_diagnostics(current, tau=tau))
            timings.append(record)
            print(format_record(record), flush=True)

    summary = summarize_timings(timings)
    write_json(run_dir / "timings.json", {"records": timings, "summary": summary})
    print("[envelope-pcg-bench] summary", flush=True)
    for row in summary:
        print(
            "[envelope-pcg-bench] "
            f"{row['mode']} pcg={row.get('pcg_iters')} "
            f"mean_total={row['mean_total_s']:.4f}s "
            f"median_total={row['median_total_s']:.4f}s "
            f"slowdown_vs_baseline={row.get('slowdown_vs_baseline', 1.0):.2f}x",
            flush=True,
        )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark detached envelope-PCG MaskShift steps.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--layer-index", type=int, default=None)
    parser.add_argument("--pcg-iters", default="4,8,24")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--gumbel-scale", type=float, default=0.0)
    parser.add_argument("--row-batch-size", type=int, default=1024)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--preconditioner", default="jacobi", choices=["jacobi", "identity"])
    parser.add_argument("--max-hessian-tokens", type=int, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    return parser.parse_args()


def resolve_bench_config(raw_cfg: dict[str, Any], *, layer_index: int | None) -> dict[str, Any]:
    if "model" in raw_cfg and "data" in raw_cfg and "target" in raw_cfg:
        resolved = copy.deepcopy(raw_cfg)
    else:
        pipeline = raw_cfg.get("pipeline") or []
        load_step = next((step for step in pipeline if step.get("step") == "load"), None)
        obr_step = next((step for step in pipeline if step.get("step") == "obr"), None)
        if load_step is None or obr_step is None:
            raise ValueError("Expected either a MaskShift config or a pipeline config with load+obr steps.")
        load_key = str(load_step.get("use") or load_step.get("name"))
        obr_key = str(obr_step.get("use") or obr_step.get("name"))
        load_cfg = copy.deepcopy(raw_cfg["load"][load_key])
        obr_cfg = copy.deepcopy(raw_cfg["obr"][obr_key])
        mask_cfg = _resolve_mask_learning_config(obr_cfg)
        if mask_cfg is None:
            raise ValueError(f"OBR config {obr_key!r} does not enable mask_learning.")
        resolved = {
            "run": {"name": raw_cfg.get("run", {}).get("name", obr_key), "seed": raw_cfg.get("run", {}).get("seed", 42)},
            "model": {
                "hf_id": load_cfg["hf_id"],
                "dtype": load_cfg.get("dtype", "bfloat16"),
                "device": load_cfg.get("device", "cuda"),
                "processor": load_cfg.get("processor", "auto"),
            },
            "data": mask_cfg["data"],
            "wanda": mask_cfg.get("wanda", {}),
            "candidate": mask_cfg.get("candidate", {}),
            "mask": mask_cfg.get("mask", {}),
            "training": mask_cfg.get("training", {}),
            "eval": mask_cfg.get("eval", {}),
            "d_transform": {"enabled": False},
            "target": {
                "include_patterns": obr_cfg.get("include_module_patterns") or ["*.mlp.*_proj"],
                "exclude_patterns": obr_cfg.get("exclude_module_patterns") or ["lm_head", "*.embed_tokens"],
                "require_in_features_multiple_of": 8,
            },
            "blockwise": {},
        }
    if layer_index is not None:
        resolved.setdefault("blockwise", {})["layer_indices"] = [int(layer_index)]
    return resolved


def select_targets(model: torch.nn.Module, target_cfg: dict[str, Any]) -> list[str]:
    return select_linear_module_names(
        model,
        include_patterns=target_cfg.get("include_patterns") or ["*.mlp.*_proj"],
        exclude_patterns=target_cfg.get("exclude_patterns") or ["lm_head", "*.embed_tokens"],
        require_in_features_multiple_of=int(target_cfg.get("require_in_features_multiple_of", 8)),
        max_modules=target_cfg.get("max_modules"),
    )


def group_by_layer(target_names: list[str]) -> dict[int, list[str]]:
    import re

    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    layers: dict[int, list[str]] = {}
    for name in target_names:
        match = layer_re.search(name)
        if match is None:
            raise ValueError(f"Cannot infer transformer layer index from module name: {name}")
        layers.setdefault(int(match.group(1)), []).append(name)
    return dict(sorted(layers.items()))


def run_baseline_step(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    tau: float,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    capture_start = cuda_timer()
    block_inputs, block_kwargs, teacher_output = capture_dense_block_and_linear_inputs(
        model,
        module=block_module,
        completed=completed,
        current=current,
        batch=batch,
        amp_dtype=amp_dtype,
        capture_linear_inputs=False,
    )[:3]
    capture_s = elapsed_since(capture_start)
    backward_start = cuda_timer()
    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    with amp_context(batch=batch, amp_dtype=amp_dtype):
        student_raw = block_module(*block_inputs, **block_kwargs)
    student_output = first_tensor_output(student_raw)
    loss, stats = local_output_loss(
        teacher_output=teacher_output,
        student_output=student_output,
        attention_mask=batch.get("attention_mask"),
        prefix="bench",
    )
    loss.backward()
    backward_s = elapsed_since(backward_start)
    return {
        "loss": float(loss.detach().item()),
        "token_count": float(stats["bench_local_token_count"]),
        "capture_s": capture_s,
        "student_backward_s": backward_s,
        "pcg_s": 0.0,
        "hessian_s": 0.0,
    }


def run_envelope_pcg_step(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    tau: float,
    amp_dtype: torch.dtype | None,
    pcg_iters: int,
    row_batch_size: int,
    percdamp: float,
    preconditioner: str,
    max_hessian_tokens: int | None,
) -> dict[str, float]:
    capture_start = cuda_timer()
    block_inputs, block_kwargs, teacher_output, linear_inputs = capture_dense_block_and_linear_inputs(
        model,
        module=block_module,
        completed=completed,
        current=current,
        batch=batch,
        amp_dtype=amp_dtype,
        capture_linear_inputs=True,
    )
    capture_s = elapsed_since(capture_start)

    hessian_s = 0.0
    pcg_s = 0.0
    corrections: dict[str, torch.Tensor] = {}
    for wrapper in current:
        x = linear_inputs.get(wrapper.name)
        if x is None:
            raise RuntimeError(f"Missing captured input for {wrapper.name}.")
        h_started = cuda_timer()
        H = build_hessian(
            x,
            percdamp=percdamp,
            max_tokens=max_hessian_tokens,
        )
        preconditioner_inv = resolve_preconditioner_inv(H, preconditioner)
        hessian_s += elapsed_since(h_started)

        pcg_started = cuda_timer()
        W = wrapper.linear.weight.detach().float()
        mask = wrapper.hard_mask_flat().to(device=W.device, dtype=torch.bool)
        delta = _pcg_delta(
            W,
            H,
            mask,
            pcg_iters=pcg_iters,
            preconditioner_inv=preconditioner_inv,
            row_batch_size=row_batch_size,
        )
        corrections[wrapper.name] = delta.to(device=wrapper.linear.weight.device, dtype=wrapper.linear.weight.dtype)
        pcg_s += elapsed_since(pcg_started)
        del H, preconditioner_inv

    backward_start = cuda_timer()
    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    with temporary_corrected_weights(current, corrections):
        with amp_context(batch=batch, amp_dtype=amp_dtype):
            student_raw = block_module(*block_inputs, **block_kwargs)
        student_output = first_tensor_output(student_raw)
        loss, stats = local_output_loss(
            teacher_output=teacher_output,
            student_output=student_output,
            attention_mask=batch.get("attention_mask"),
            prefix="bench",
        )
        loss.backward()
    backward_s = elapsed_since(backward_start)
    return {
        "loss": float(loss.detach().item()),
        "token_count": float(stats["bench_local_token_count"]),
        "capture_s": capture_s,
        "hessian_s": hessian_s,
        "pcg_s": pcg_s,
        "student_backward_s": backward_s,
    }


@torch.no_grad()
def capture_dense_block_and_linear_inputs(
    model: torch.nn.Module,
    *,
    module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    amp_dtype: torch.dtype | None,
    capture_linear_inputs: bool,
) -> tuple[tuple[Any, ...], dict[str, Any], torch.Tensor, dict[str, torch.Tensor]]:
    captured: dict[str, Any] = {}
    linear_inputs: dict[str, torch.Tensor] = {}

    def block_hook(
        _module: torch.nn.Module,
        inputs: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        captured["inputs"] = detach_tree(inputs)
        captured["kwargs"] = detach_tree(kwargs)
        captured["output"] = first_tensor_output(output).detach()

    def make_linear_hook(name: str):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if inputs:
                linear_inputs[name] = inputs[0].detach()

        return hook

    handles = [module.register_forward_hook(block_hook, with_kwargs=True)]
    if capture_linear_inputs:
        handles.extend(wrapper.register_forward_pre_hook(make_linear_hook(wrapper.name)) for wrapper in current)
    set_mask_mode(completed, "dense")
    set_mask_mode(current, "dense")
    try:
        with amp_context(batch=batch, amp_dtype=amp_dtype):
            model_forward(model, batch)
    finally:
        for handle in handles:
            handle.remove()
    if "inputs" not in captured or "kwargs" not in captured or "output" not in captured:
        raise RuntimeError("Failed to capture transformer block input/output.")
    return captured["inputs"], captured["kwargs"], captured["output"], linear_inputs


def build_hessian(
    x: torch.Tensor,
    *,
    percdamp: float,
    max_tokens: int | None,
) -> torch.Tensor:
    flat = x.reshape(-1, x.shape[-1]).float()
    if max_tokens is not None and int(max_tokens) > 0 and flat.shape[0] > int(max_tokens):
        flat = flat[: int(max_tokens)]
    denom = max(int(flat.shape[0]), 1)
    H = flat.t().matmul(flat)
    H.div_(float(denom))
    diag = H.diagonal()
    damp = float(percdamp) * diag.mean().clamp_min(1e-8)
    H.diagonal().add_(damp)
    return H


@contextmanager
def temporary_corrected_weights(
    wrappers: list[CandidateSwapMaskedLinear],
    corrections: dict[str, torch.Tensor],
):
    originals: list[tuple[CandidateSwapMaskedLinear, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for wrapper in wrappers:
                original = wrapper.linear.weight.detach().clone()
                originals.append((wrapper, original))
                wrapper.linear.weight.data.add_(corrections[wrapper.name])
        yield
    finally:
        with torch.no_grad():
            for wrapper, original in originals:
                wrapper.linear.weight.data.copy_(original)


def parse_int_list(raw: str) -> list[int]:
    values = [int(part.strip()) for part in str(raw).split(",") if part.strip()]
    if not values:
        raise ValueError("--pcg-iters must contain at least one integer.")
    return values


def cuda_timer() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def elapsed_since(started: float) -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - started


def cleanup_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def format_record(record: dict[str, Any]) -> str:
    pcg = "-" if record["pcg_iters"] is None else str(record["pcg_iters"])
    return (
        "[envelope-pcg-bench] "
        f"mode={record['mode']} pcg={pcg} warmup={record['warmup']} "
        f"total={record['total_s']:.4f}s capture={record.get('capture_s', 0.0):.4f}s "
        f"hessian={record.get('hessian_s', 0.0):.4f}s pcg_solve={record.get('pcg_s', 0.0):.4f}s "
        f"student+bw={record.get('student_backward_s', 0.0):.4f}s "
        f"loss={record['loss']:.6f} grad={record['grad_norm_logits']:.4f}"
    )


def summarize_timings(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("warmup"):
            continue
        grouped.setdefault((str(record["mode"]), record.get("pcg_iters")), []).append(record)
    baseline_mean = None
    rows: list[dict[str, Any]] = []
    for (mode, pcg_iters), group in grouped.items():
        totals = sorted(float(item["total_s"]) for item in group)
        if not totals:
            continue
        mean_total = sum(totals) / len(totals)
        median_total = totals[len(totals) // 2]
        row = {
            "mode": mode,
            "pcg_iters": pcg_iters,
            "count": len(totals),
            "mean_total_s": mean_total,
            "median_total_s": median_total,
            "mean_capture_s": mean_key(group, "capture_s"),
            "mean_hessian_s": mean_key(group, "hessian_s"),
            "mean_pcg_s": mean_key(group, "pcg_s"),
            "mean_student_backward_s": mean_key(group, "student_backward_s"),
        }
        if mode == "baseline":
            baseline_mean = mean_total
        rows.append(row)
    if baseline_mean and baseline_mean > 0:
        for row in rows:
            row["slowdown_vs_baseline"] = float(row["mean_total_s"] / baseline_mean)
    return rows


def mean_key(group: list[dict[str, Any]], key: str) -> float:
    return sum(float(item.get(key, 0.0)) for item in group) / max(len(group), 1)


if __name__ == "__main__":
    raise SystemExit(main())
