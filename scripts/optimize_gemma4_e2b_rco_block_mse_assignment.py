#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline.logging as log
from pipeline.datasets import load_token_batches
from pipeline.quantization.packed_checkpoint import load_hybrid_checkpoint
from pipeline.rco.gumbel_bank import PackedOptionInterpolatedModel, _assignment_one_hot, load_option_payloads
from pipeline.rco.option_db import RCO_ASSIGNMENT_FORMAT, load_option_db_manifest
from pipeline.steps.load import _apply_hybrid_checkpoint
from scripts.optimize_gemma4_e2b_rco_gumbel_assignment import (
    _build_train_data_cfg,
    _load_model_and_tokenizer,
    _resolve_target_variable_bytes,
)


_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class _StopAtLayer(RuntimeError):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential RCO assignment trained by transformer-block MSE.")
    parser.add_argument("--option-db", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference-option", default="w4_gs16_sideq4")
    parser.add_argument("--target-total-bytes", type=int)
    parser.add_argument("--target-variable-bytes", type=int)
    parser.add_argument("--target-option")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--val-data", type=Path)
    parser.add_argument("--val-samples", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--train-format", choices=("plain", "chat_template"), default="plain")
    parser.add_argument("--train-chat-role", default="user")
    parser.add_argument("--train-chat-content-format", default="text")
    parser.add_argument("--train-chat-parse-role-prefixes", action="store_true")
    parser.add_argument("--train-chat-add-generation-prompt", action="store_true")
    parser.add_argument("--train-chat-enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-chat-preserve-baked", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-assignment", type=Path)
    parser.add_argument("--init-strength", type=float, default=2.5)
    parser.add_argument("--steps-per-layer", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--batches-per-step", type=int, default=4)
    parser.add_argument("--val-max-batches", type=int, default=16)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--byte-granularity", type=int, default=65536)
    parser.add_argument("--layer-start", type=int, default=0)
    parser.add_argument("--layer-end", type=int)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(int(args.seed))
    option_db = load_option_db_manifest(args.option_db)
    option_names = [str(entry["name"]) for entry in option_db["options"]]
    reference_option = str(args.reference_option)
    if reference_option not in option_names:
        raise SystemExit(f"reference option {reference_option!r} not found in {option_names}")
    target_variable_bytes = _resolve_target_variable_bytes(
        option_db=option_db,
        target_total_bytes=args.target_total_bytes,
        target_variable_bytes=args.target_variable_bytes,
        target_option=args.target_option,
    )

    log.info("RCO block-MSE: loading option payloads")
    option_payloads = load_option_payloads(option_db)
    dtype = getattr(torch, str(args.dtype))
    student, tokenizer = _load_model_and_tokenizer(
        model_id=str(args.model),
        dtype=dtype,
        device=str(args.device),
    )
    template_checkpoint = load_hybrid_checkpoint(Path(str(option_db["template_checkpoint"])))
    _apply_hybrid_checkpoint(
        model=student,
        checkpoint=template_checkpoint,
        checkpoint_path=Path(str(option_db["template_checkpoint"])),
        strict=True,
    )
    student.to(str(args.device))
    student.eval()

    teacher, _ = _load_model_and_tokenizer(
        model_id=str(args.model),
        dtype=dtype,
        device=str(args.device),
    )
    teacher.to(str(args.device))
    teacher.eval()
    teacher.requires_grad_(False)

    interp = PackedOptionInterpolatedModel(
        model=student,
        option_db=option_db,
        option_payloads=option_payloads,
        option_names=option_names,
        reference_option=reference_option,
        device=str(args.device),
    )
    interp.setup()
    if args.init_assignment is not None:
        init_payload = json.loads(args.init_assignment.read_text(encoding="utf-8"))
        init_assignments = init_payload.get("assignments")
        if isinstance(init_assignments, dict):
            interp.init_alpha_from_assignments(init_assignments, strength=float(args.init_strength))
            log.info(f"RCO block-MSE: initialized logits from {args.init_assignment}")

    student_layers = _resolve_decoder_layers(student)
    teacher_layers = _resolve_decoder_layers(teacher)
    if len(student_layers) != len(teacher_layers):
        raise RuntimeError(f"Layer count mismatch: student={len(student_layers)} teacher={len(teacher_layers)}")
    layer_to_modules = _modules_by_layer(option_db["modules"])
    layer_start = max(0, int(args.layer_start))
    layer_end = len(student_layers) if args.layer_end is None else min(len(student_layers), int(args.layer_end))
    if layer_start >= layer_end:
        raise ValueError(f"Empty layer range: {layer_start}:{layer_end}")

    data_cfg = _build_train_data_cfg(
        data_path=args.train_data,
        n_samples=int(args.train_samples),
        seq_len=int(args.seq_len),
        args=args,
    )
    train_batches, train_snapshot = load_token_batches(data_cfg=data_cfg, tokenizer=tokenizer, seed=int(args.seed))
    if args.val_data is not None and int(args.val_samples) > 0:
        val_cfg = _build_train_data_cfg(
            data_path=args.val_data,
            n_samples=int(args.val_samples),
            seq_len=int(args.seq_len),
            args=args,
        )
        val_batches, val_snapshot = load_token_batches(val_cfg, tokenizer=tokenizer, seed=int(args.seed) + 1)
    else:
        val_batches, val_snapshot = [], None

    log.info(
        f"RCO block-MSE: layers={layer_start}:{layer_end} train={len(train_batches)} "
        f"val={len(val_batches)} target_variable={target_variable_bytes} "
        f"fixed_payload={option_db.get('fixed_payload_bytes')} options={option_names}"
    )

    assignments: dict[str, str] = {}
    history: list[dict[str, Any]] = []
    train_cache = _capture_layer0_inputs(model=student, layer=student_layers[layer_start], batches=train_batches, device=str(args.device))
    val_cache = _capture_layer0_inputs(model=student, layer=student_layers[layer_start], batches=val_batches, device=str(args.device)) if val_batches else []

    for layer_index in range(layer_start, layer_end):
        modules = layer_to_modules.get(layer_index, [])
        if not modules:
            log.info(f"[RCO-BLOCK layer={layer_index:02d}] no bank modules, propagating cache")
            train_cache = _propagate_cache(
                layer=student_layers[layer_index],
                cache=train_cache,
                interp=interp,
                assignments=assignments,
                default_option=reference_option,
            )
            if val_cache:
                val_cache = _propagate_cache(
                    layer=student_layers[layer_index],
                    cache=val_cache,
                    interp=interp,
                    assignments=assignments,
                    default_option=reference_option,
                )
            continue

        module_indices = [interp.module_names.index(name) for name in modules]
        layer_start_time = time.time()
        optimizer = torch.optim.Adam([interp.alpha], lr=float(args.lr))
        best_val = math.inf
        for step in range(int(args.steps_per_layer)):
            optimizer.zero_grad(set_to_none=True)
            selected = torch.randperm(len(train_cache))[: max(1, int(args.batches_per_step))].tolist()
            loss = None
            for cache_index in selected:
                item = train_cache[cache_index]
                current_loss = _block_mse_loss(
                    teacher_layer=teacher_layers[layer_index],
                    student_layer=student_layers[layer_index],
                    item=item,
                )
                current_loss = current_loss / float(len(selected))
                loss = current_loss if loss is None else loss + current_loss
            if loss is None:
                raise RuntimeError("No cached train batches selected.")
            loss.backward()
            _mask_alpha_grad(interp=interp, module_indices=module_indices)
            grad_norm = float(interp.alpha.grad[module_indices].norm().item()) if interp.alpha.grad is not None else 0.0
            optimizer.step()

            if step == 0 or step == int(args.steps_per_layer) - 1 or step % int(args.log_interval) == 0:
                train_loss = float(loss.detach().cpu())
                val_loss = _mean_block_mse(
                    teacher_layer=teacher_layers[layer_index],
                    student_layer=student_layers[layer_index],
                    cache=val_cache[: int(args.val_max_batches)] if val_cache else [],
                )
                best_val = min(best_val, val_loss) if math.isfinite(val_loss) else best_val
                probs = torch.softmax(interp.alpha[module_indices], dim=-1).detach().cpu()
                counts = Counter(interp.option_names[int(index)] for index in probs.argmax(dim=-1).tolist())
                log.info(
                    f"[RCO-BLOCK layer={layer_index:02d} step={step:03d}] "
                    f"train_mse={train_loss:.6e} val_mse={val_loss:.6e} "
                    f"grad={grad_norm:.4f} argmax={dict(sorted(counts.items()))}"
                )

        layer_assignment = _round_layer_with_remaining_budget(
            option_db=option_db,
            option_names=option_names,
            probabilities=interp.prob_dict(),
            layer_modules=modules,
            assignments_so_far=assignments,
            target_variable_bytes=int(target_variable_bytes),
            byte_granularity=int(args.byte_granularity),
        )
        assignments.update(layer_assignment)
        layer_counts = Counter(layer_assignment.values())
        used_bytes = _assignment_bytes(option_db=option_db, assignments=assignments)
        history.append(
            {
                "layer": int(layer_index),
                "modules": modules,
                "assigned": layer_assignment,
                "counts": dict(sorted(layer_counts.items())),
                "used_variable_bytes": int(used_bytes),
                "elapsed_sec": float(time.time() - layer_start_time),
                "best_val_mse": float(best_val),
            }
        )
        log.info(
            f"[RCO-BLOCK layer={layer_index:02d}] fixed counts={dict(sorted(layer_counts.items()))} "
            f"used={used_bytes / 1048576.0:.1f}MiB/{target_variable_bytes / 1048576.0:.1f}MiB"
        )

        train_cache = _propagate_cache(
            layer=student_layers[layer_index],
            cache=train_cache,
            interp=interp,
            assignments=assignments,
            default_option=reference_option,
        )
        if val_cache:
            val_cache = _propagate_cache(
                layer=student_layers[layer_index],
                cache=val_cache,
                interp=interp,
                assignments=assignments,
                default_option=reference_option,
            )

    missing = [str(module["name"]) for module in option_db["modules"] if str(module["name"]) not in assignments]
    for module_name in missing:
        assignments[module_name] = reference_option
    variable_bytes = _assignment_bytes(option_db=option_db, assignments=assignments)
    output = {
        "format": RCO_ASSIGNMENT_FORMAT,
        "option_db": str(args.option_db),
        "target_total_bytes": int(option_db["fixed_payload_bytes"]) + int(target_variable_bytes),
        "target_variable_bytes": int(target_variable_bytes),
        "variable_bytes": int(variable_bytes),
        "byte_granularity": int(args.byte_granularity),
        "score_source": "sequential_block_mse",
        "assignments": assignments,
        "option_counts": dict(sorted(Counter(assignments.values()).items())),
        "history": history,
        "data_snapshot": train_snapshot,
        "val_data_snapshot": val_snapshot,
        "config": _jsonable(vars(args)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log.info(
        f"RCO block-MSE: wrote {args.output} bytes={variable_bytes} "
        f"counts={output['option_counts']}"
    )


def _resolve_decoder_layers(model: Any) -> list[torch.nn.Module]:
    for path in ("model.language_model.layers", "language_model.layers", "model.layers", "layers"):
        current = model
        ok = True
        for part in path.split("."):
            if not hasattr(current, part):
                ok = False
                break
            current = getattr(current, part)
        if ok and isinstance(current, torch.nn.ModuleList):
            return list(current)
    raise RuntimeError("Could not resolve decoder layers.")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _modules_by_layer(modules: list[dict[str, Any]]) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = {}
    for module in modules:
        name = str(module["name"])
        match = _LAYER_RE.search(name)
        if match is None:
            continue
        grouped.setdefault(int(match.group(1)), []).append(name)
    return {layer: sorted(names) for layer, names in sorted(grouped.items())}


def _capture_layer0_inputs(
    *,
    model: Any,
    layer: torch.nn.Module,
    batches: list[dict[str, Any]],
    device: str,
) -> list[dict[str, Any]]:
    cache: list[dict[str, Any]] = []

    def hook(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        cache.append(
            {
                "args": _detach_tree(args),
                "kwargs": _detach_tree(kwargs),
                "attention_mask": _detach_tree(current_attention_mask),
            }
        )
        raise _StopAtLayer()

    handle = layer.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for batch in batches:
            current_attention_mask = batch.get("attention_mask")
            if current_attention_mask is not None:
                current_attention_mask = current_attention_mask.to(device=device, non_blocking=True)
            forward_kwargs = {
                "input_ids": batch["input_ids"].to(device=device, non_blocking=True),
                "attention_mask": current_attention_mask,
                "use_cache": False,
            }
            try:
                with torch.no_grad():
                    model(**forward_kwargs)
            except _StopAtLayer:
                pass
    finally:
        handle.remove()
    return cache


def _detach_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach_tree(item) for item in value)
    if isinstance(value, list):
        return [_detach_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _detach_tree(item) for key, item in value.items()}
    return value


def _block_mse_loss(
    *,
    teacher_layer: torch.nn.Module,
    student_layer: torch.nn.Module,
    item: dict[str, Any],
) -> torch.Tensor:
    args = item["args"]
    kwargs = item["kwargs"]
    with torch.no_grad():
        target = _first_tensor(teacher_layer(*args, **kwargs)).detach()
    predicted = _first_tensor(student_layer(*args, **kwargs))
    return _masked_mse(predicted.float(), target.float(), item.get("attention_mask"))


def _mean_block_mse(
    *,
    teacher_layer: torch.nn.Module,
    student_layer: torch.nn.Module,
    cache: list[dict[str, Any]],
) -> float:
    if not cache:
        return float("nan")
    total = 0.0
    with torch.no_grad():
        for item in cache:
            target = _first_tensor(teacher_layer(*item["args"], **item["kwargs"]))
            predicted = _first_tensor(student_layer(*item["args"], **item["kwargs"]))
            total += float(_masked_mse(predicted.float(), target.float(), item.get("attention_mask")).item())
    return total / float(len(cache))


def _first_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    raise RuntimeError(f"Could not extract tensor hidden states from layer output {type(output)!r}.")


def _masked_mse(predicted: torch.Tensor, target: torch.Tensor, attention_mask: Any) -> torch.Tensor:
    err = (predicted - target).square()
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 and err.ndim == 3:
        mask = attention_mask.to(device=err.device, dtype=err.dtype).unsqueeze(-1)
        return (err * mask).sum() / (mask.sum() * err.shape[-1]).clamp_min(1.0)
    return err.mean()


def _mask_alpha_grad(*, interp: PackedOptionInterpolatedModel, module_indices: list[int]) -> None:
    if interp.alpha.grad is None:
        return
    mask = torch.zeros_like(interp.alpha.grad)
    mask[module_indices, :] = 1.0
    interp.alpha.grad.mul_(mask)


def _round_layer_with_remaining_budget(
    *,
    option_db: dict[str, Any],
    option_names: list[str],
    probabilities: dict[str, dict[str, float]],
    layer_modules: list[str],
    assignments_so_far: dict[str, str],
    target_variable_bytes: int,
    byte_granularity: int,
) -> dict[str, str]:
    modules_by_name = {str(module["name"]): module for module in option_db["modules"]}
    used = _assignment_bytes(option_db=option_db, assignments=assignments_so_far)
    remaining_modules = [
        str(module["name"])
        for module in option_db["modules"]
        if str(module["name"]) not in assignments_so_far and str(module["name"]) not in set(layer_modules)
    ]
    min_future = sum(
        min(int(modules_by_name[name]["costs"][option]) for option in option_names)
        for name in remaining_modules
    )
    layer_budget = int(target_variable_bytes) - int(used) - int(min_future)
    if layer_budget < 0:
        raise RuntimeError(
            f"No feasible budget before layer: used={used}, min_future={min_future}, target={target_variable_bytes}"
        )
    states: dict[int, tuple[float, tuple[str, ...], int]] = {0: (0.0, (), 0)}
    for module_name in layer_modules:
        module = modules_by_name[module_name]
        next_states: dict[int, tuple[float, tuple[str, ...], int]] = {}
        for used_units, (score_so_far, options_so_far, bytes_so_far) in states.items():
            for option in option_names:
                cost = int(module["costs"][option])
                next_bytes = bytes_so_far + cost
                if next_bytes > layer_budget:
                    continue
                next_units = used_units + math.ceil(cost / int(byte_granularity))
                score = score_so_far + math.log(max(float(probabilities[module_name][option]), 1e-12))
                previous = next_states.get(next_units)
                if previous is None or (score, next_bytes) > (previous[0], previous[2]):
                    next_states[next_units] = (score, (*options_so_far, option), next_bytes)
        if not next_states:
            raise RuntimeError(f"No feasible layer rounding state after {module_name}.")
        states = _prune_states(next_states)
    _units, (_score, selected_options, _bytes) = max(
        states.items(),
        key=lambda item: (item[1][0], item[1][2]),
    )
    return {
        module_name: option
        for module_name, option in zip(layer_modules, selected_options)
    }


def _prune_states(states: dict[int, tuple[float, tuple[str, ...], int]]) -> dict[int, tuple[float, tuple[str, ...], int]]:
    best = sorted(states.items(), key=lambda item: (item[0], -item[1][0]))
    pruned: dict[int, tuple[float, tuple[str, ...], int]] = {}
    best_score = -math.inf
    for units, state in best:
        score = state[0]
        if score > best_score:
            pruned[units] = state
            best_score = score
    return pruned


def _assignment_bytes(*, option_db: dict[str, Any], assignments: dict[str, str]) -> int:
    modules_by_name = {str(module["name"]): module for module in option_db["modules"]}
    return sum(int(modules_by_name[name]["costs"][option]) for name, option in assignments.items())


def _propagate_cache(
    *,
    layer: torch.nn.Module,
    cache: list[dict[str, Any]],
    interp: PackedOptionInterpolatedModel,
    assignments: dict[str, str],
    default_option: str,
) -> list[dict[str, Any]]:
    full_assignments = {
        module_name: assignments.get(module_name, default_option)
        for module_name in interp.module_names
    }
    interp.set_probs_override(_assignment_one_hot(interp=interp, assignments=full_assignments))
    next_cache: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for item in cache:
                output = _first_tensor(layer(*item["args"], **item["kwargs"])).detach()
                args = item["args"]
                if not isinstance(args, tuple) or not args:
                    raise RuntimeError("Layer cache args must be a non-empty tuple.")
                next_args = (output,) + tuple(args[1:])
                next_cache.append(
                    {
                        "args": _detach_tree(next_args),
                        "kwargs": item["kwargs"],
                        "attention_mask": item.get("attention_mask"),
                    }
                )
    finally:
        interp.clear_probs_override()
    return next_cache


if __name__ == "__main__":
    main()
