#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OBR_SRC = ROOT / "obr_standalone" / "src"
if str(OBR_SRC) not in sys.path:
    sys.path.insert(0, str(OBR_SRC))

from experiments.maskllm_lite_4x8.data import collate_token_batches, load_data_mixture
from experiments.maskllm_lite_4x8.masking import (
    CandidateSwapMaskedLinear,
    CandidateSubset70MaskedLinear,
    FixedMaskedLinear,
    cleanup_all_logits,
    get_module,
    make_grouped_topk_mask,
    mask_parameters,
    replace_module,
    select_linear_module_names,
    set_gumbel_scale,
    set_mask_mode,
    set_tau,
)
from experiments.maskllm_lite_4x8.run_maskllm_lite import (
    BatchIterator,
    amp_context,
    collect_activation_rms,
    default_runs_root,
    freeze_model,
    load_model,
    load_yaml,
    model_forward,
    prepare_run_dir,
    resolve_amp_dtype,
    resolve_torch_dtype,
    safe_exp,
    schedule_value,
    set_model_cache,
    set_seed,
    shifted_valid_mask,
    teacher_kl_loss,
    top1_agreement_sum,
    write_json,
    write_yaml,
)
from obr_standalone.backends._pcg_hvp_helpers import resolve_preconditioner_inv
from obr_standalone.backends.eoq_joint1_core import _pcg_delta
from obr_standalone.obr_math import hessian_nm_pruning


LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
LOCAL_OUTPUT_OBJECTIVES = {"mlp_output", "block_output_mse", "block_mse", "layer_output_mse"}
BLOCK_OUTPUT_OBJECTIVES = {"block_output_mse", "block_mse", "layer_output_mse"}


class DTransformState(torch.nn.Module):
    """Trainable exact FFN gauge scale for up/down hidden channels."""

    def __init__(self, *, init_scale: torch.Tensor, clip: float, lr: float) -> None:
        super().__init__()
        if clip <= 1.0:
            raise ValueError(f"d_transform clip must be > 1, got {clip}.")
        self.clip = float(clip)
        self.lr = float(lr)
        max_log = math.log(float(clip))
        init_log = init_scale.detach().float().clamp(1.0 / clip, clip).log()
        init_unit = (init_log / max_log).clamp(-0.999, 0.999)
        self.raw_logit = torch.nn.Parameter(torch.atanh(init_unit))

    def log_d(self) -> torch.Tensor:
        return math.log(self.clip) * torch.tanh(self.raw_logit.float())

    def scale(self) -> torch.Tensor:
        return self.log_d().exp()

    def inverse_scale(self) -> torch.Tensor:
        return self.log_d().neg().exp()

    @torch.no_grad()
    def restore_log_d(self, log_d: torch.Tensor) -> None:
        max_log = math.log(self.clip)
        unit = (log_d.detach().to(device=self.raw_logit.device, dtype=torch.float32) / max_log).clamp(
            -0.999,
            0.999,
        )
        self.raw_logit.data.copy_(torch.atanh(unit).to(dtype=self.raw_logit.dtype))


def main() -> int:
    args = parse_args()
    cfg = load_yaml(args.config)
    seed = int(cfg.get("run", {}).get("seed", 42))
    set_seed(seed)

    run_name = args.run_name or str(cfg.get("run", {}).get("name", args.config.stem))
    runs_root = Path(args.runs_root or default_runs_root())
    run_dir = runs_root / run_name
    prepare_run_dir(run_dir, force=args.force)
    metrics_path = run_dir / "metrics.jsonl"

    write_yaml(run_dir / "config.yaml", cfg)
    write_json(
        run_dir / "manifest.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "script": str(Path(__file__).name),
            "method": "maskshift_blockwise_4x8",
            "candidate_space": "no_op_plus_top_one_swaps",
        },
    )

    print(f"[maskshift] run_dir={run_dir}", flush=True)
    model, tokenizer, processor = load_model(cfg.get("model", {}))
    device = torch.device(str(cfg.get("model", {}).get("device", "cuda")))
    model.eval()
    model.config.use_cache = False
    freeze_model(model)

    train_batches, val_batches, data_snapshot = load_data_mixture(
        cfg["data"],
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    fixed_hessian_cfg = resolve_fixed_hessian_config(cfg)
    fixed_hessian_batches = None
    fixed_hessian_snapshot = None
    if fixed_hessian_cfg is not None:
        fixed_hessian_batches, _unused_val, fixed_hessian_snapshot = load_data_mixture(
            fixed_hessian_cfg["data"],
            tokenizer=tokenizer,
            processor=processor,
            seed=seed + 271828,
        )
        write_json(run_dir / "fixed_hessian_data_snapshot.json", fixed_hessian_snapshot)
        print(
            f"[maskshift] fixed_hessian train={len(fixed_hessian_batches)} "
            f"seq_len={fixed_hessian_snapshot['seq_len']}",
            flush=True,
        )
    write_json(run_dir / "data_snapshot.json", data_snapshot)
    print(
        f"[maskshift] data train={len(train_batches)} val={len(val_batches)} seq_len={data_snapshot['seq_len']}",
        flush=True,
    )

    target_names = select_targets(model, cfg.get("target", {}))
    layers = group_by_layer(target_names)
    selected_layers = select_layer_order(layers, cfg.get("blockwise", {}))
    if not selected_layers:
        raise RuntimeError("No transformer layers selected for blockwise MaskShift.")
    selected_target_names = [name for index in selected_layers for name in layers[index]]
    write_json(
        run_dir / "target_modules.json",
        {
            "modules": selected_target_names,
            "all_matching_module_count": len(target_names),
            "layers": {str(index): layers[index] for index in selected_layers},
        },
    )
    print(
        f"[maskshift] selected {len(selected_target_names)} modules across {len(selected_layers)} layers "
        f"({len(target_names)} matching modules total)",
        flush=True,
    )

    rms = collect_activation_rms(
        model,
        selected_target_names,
        train_batches,
        tokenizer=tokenizer,
        device=device,
        max_sequences=int(cfg.get("wanda", {}).get("max_sequences", 256)),
        micro_batch_size=int(cfg.get("wanda", {}).get("micro_batch_size", 1)),
    )

    completed: list[FixedMaskedLinear] = []
    completed_by_name: dict[str, FixedMaskedLinear] = {}
    best_per_layer: dict[str, Any] = {}

    for layer_position, layer_index in enumerate(selected_layers):
        names = layers[layer_index]
        fixed_hessians = None
        init_masks = None
        if fixed_hessian_cfg is not None:
            block_module = get_block_module_for_names(model, names)
            fixed_hessians = collect_fixed_block_hessians(
                model,
                block_module=block_module,
                target_names=names,
                completed=completed,
                batches=fixed_hessian_batches or [],
                tokenizer=tokenizer,
                device=device,
                amp_dtype=resolve_amp_dtype(cfg.get("training", {}).get("amp_dtype")),
                max_sequences=int(fixed_hessian_cfg.get("max_sequences", len(fixed_hessian_batches or []))),
                micro_batch_size=int(fixed_hessian_cfg.get("micro_batch_size", 1)),
                percdamp=float(fixed_hessian_cfg.get("percdamp", cfg.get("training", {}).get("envelope_pcg", {}).get("percdamp", 0.01))),
                max_tokens=fixed_hessian_cfg.get("max_hessian_tokens"),
            )
            if str(fixed_hessian_cfg.get("init_mask", "schur")).lower() == "schur":
                init_masks = build_schur_init_masks(
                    model,
                    target_names=names,
                    hessians=fixed_hessians,
                    group_size=int(cfg.get("mask", {}).get("group_size", 8)),
                    keep=int(cfg.get("mask", {}).get("keep", 4)),
                    row_chunk=int(fixed_hessian_cfg.get("schur_row_chunk", 512)),
                )
            write_json(
                run_dir / f"layer_{layer_index:03d}_fixed_hessian.json",
                fixed_hessian_summary(fixed_hessians, init_masks=init_masks),
            )

        current = wrap_candidate_layer(model, names, rms, cfg, init_masks_by_name=init_masks)
        write_json(
            run_dir / f"layer_{layer_index:03d}_masked_modules.json",
            {"modules": [asdict(wrapper.summary()) for wrapper in current]},
        )
        print(
            f"[maskshift] layer={layer_index} modules={len(current)} "
            f"candidate_logits={sum(w.mask_logits.numel() for w in current):,}",
            flush=True,
        )

        layer_best = train_one_layer(
            model,
            tokenizer=tokenizer,
            train_batches=train_batches,
            val_batches=val_batches,
            completed=completed,
            current=current,
            cfg=cfg,
            device=device,
            seed=seed + 100003 * (layer_position + 1),
            layer_index=layer_index,
            metrics_path=metrics_path,
            fixed_envelope_hessians=fixed_hessians,
        )
        restore_candidate_logits(current, layer_best["logits"])
        fixed = freeze_current_layer(model, current)
        completed.extend(fixed)
        completed_by_name.update({wrapper.name: wrapper for wrapper in fixed})
        layer_best_public = dict(layer_best)
        layer_best_public.pop("logits", None)
        layer_best_public.pop("d_log", None)
        best_per_layer[str(layer_index)] = layer_best_public
        write_json(run_dir / "best_per_layer.json", best_per_layer)

        del current
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final = evaluate_with_modes(
        model,
        wrappers_dense=completed,
        wrappers_hard=completed,
        wrappers_soft=[],
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        max_sequences=int(cfg.get("eval", {}).get("final_max_sequences", len(val_batches))),
    )
    write_json(run_dir / "final_metrics.json", final)
    write_json(run_dir / "best_metrics.json", {"best_per_layer": best_per_layer, "final": final})
    save_fixed_masks(run_dir, completed_by_name)
    save_fixed_scales(run_dir, completed_by_name)
    write_summary(run_dir / "summary.md", cfg=cfg, final=final, best_per_layer=best_per_layer)
    print(
        f"[maskshift] done final_kl={final['val_hard_kl']:.6f} final_ppl={final['val_hard_ppl']:.4f}",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run blockwise MaskShift 4:8 training.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def select_targets(model: torch.nn.Module, target_cfg: dict[str, Any]) -> list[str]:
    return select_linear_module_names(
        model,
        include_patterns=target_cfg.get("include_patterns") or ["*.mlp.*_proj"],
        exclude_patterns=target_cfg.get("exclude_patterns") or ["lm_head", "*.embed_tokens"],
        require_in_features_multiple_of=int(target_cfg.get("require_in_features_multiple_of", 8)),
        max_modules=target_cfg.get("max_modules"),
    )


def group_by_layer(target_names: list[str]) -> dict[int, list[str]]:
    layers: dict[int, list[str]] = {}
    for name in target_names:
        match = LAYER_RE.search(name)
        if match is None:
            raise ValueError(f"Cannot infer transformer layer index from module name: {name}")
        layers.setdefault(int(match.group(1)), []).append(name)
    return dict(sorted(layers.items()))


def select_layer_order(layers: dict[int, list[str]], block_cfg: dict[str, Any]) -> list[int]:
    if block_cfg.get("layer_indices") is not None:
        selected = [int(index) for index in block_cfg["layer_indices"]]
    else:
        selected = list(layers)
    if block_cfg.get("start_layer") is not None:
        start = int(block_cfg["start_layer"])
        selected = [index for index in selected if index >= start]
    if block_cfg.get("end_layer") is not None:
        end = int(block_cfg["end_layer"])
        selected = [index for index in selected if index <= end]
    if block_cfg.get("max_layers") is not None:
        selected = selected[: int(block_cfg["max_layers"])]
    missing = [index for index in selected if index not in layers]
    if missing:
        raise ValueError(f"Requested layer indices not present in target modules: {missing}")
    return selected


def resolve_fixed_hessian_config(cfg: dict[str, Any]) -> dict[str, Any] | None:
    raw = cfg.get("fixed_hessian")
    if raw is None:
        raw = cfg.get("training", {}).get("fixed_hessian")
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("fixed_hessian must be a mapping, true, false, or omitted.")
    if not bool(raw.get("enabled", True)):
        return None
    if "data" not in raw:
        raise ValueError("fixed_hessian.enabled=true requires fixed_hessian.data.")
    return dict(raw)


def get_block_module_for_names(model: torch.nn.Module, target_names: list[str]) -> torch.nn.Module:
    block_paths: set[str] = set()
    for name in target_names:
        match = LAYER_RE.search(name)
        if match is None:
            raise ValueError(f"Cannot infer transformer block from module name: {name}")
        block_paths.add(name[: match.end() - 1])
    if len(block_paths) != 1:
        raise ValueError(f"Expected one transformer block for current names, got {sorted(block_paths)}")
    return get_module(model, next(iter(block_paths)))


@torch.no_grad()
def collect_fixed_block_hessians(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    target_names: list[str],
    completed: list[FixedMaskedLinear],
    batches: list[dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_sequences: int,
    micro_batch_size: int,
    percdamp: float,
    max_tokens: Any,
) -> dict[str, torch.Tensor]:
    stats: dict[str, dict[str, Any]] = {}
    for name in target_names:
        module = get_module(model, name)
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"{name} is not a torch.nn.Linear.")
        stats[name] = {
            "xtx": torch.zeros(
                module.in_features,
                module.in_features,
                device=device,
                dtype=torch.float32,
            ),
            "count": 0,
        }

    active_attention_mask: dict[str, torch.Tensor | None] = {"value": None}

    def make_hook(module_name: str):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs:
                return
            x = inputs[0]
            if not torch.is_tensor(x):
                return
            flat = flatten_envelope_input(
                x,
                attention_mask=active_attention_mask["value"],
                max_tokens=max_tokens,
            )
            if flat.numel() == 0:
                return
            payload = stats[module_name]
            payload["xtx"].add_(flat.t().matmul(flat))
            payload["count"] = int(payload["count"]) + int(flat.shape[0])

        return hook

    handles = [get_module(model, name).register_forward_pre_hook(make_hook(name)) for name in target_names]
    set_model_cache(model, enabled=False)
    try:
        limit = min(int(max_sequences), len(batches))
        for start in range(0, limit, max(int(micro_batch_size), 1)):
            items = batches[start : start + max(int(micro_batch_size), 1)]
            batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
            active_attention_mask["value"] = batch.get("attention_mask")
            set_mask_mode(completed, "hard")
            with amp_context(batch=batch, amp_dtype=amp_dtype):
                model_forward(model, batch)
    finally:
        active_attention_mask["value"] = None
        for handle in handles:
            handle.remove()

    hessians: dict[str, torch.Tensor] = {}
    for name, payload in stats.items():
        count = int(payload["count"])
        if count <= 0:
            raise RuntimeError(f"Collected zero fixed-H tokens for {name}.")
        hessians[name] = finalize_envelope_hessian(
            payload["xtx"],
            count=count,
            percdamp=float(percdamp),
        )
    return hessians


@torch.no_grad()
def build_schur_init_masks(
    model: torch.nn.Module,
    *,
    target_names: list[str],
    hessians: dict[str, torch.Tensor],
    group_size: int,
    keep: int,
    row_chunk: int,
) -> dict[str, torch.Tensor]:
    masks: dict[str, torch.Tensor] = {}
    prune_n = int(group_size) - int(keep)
    for name in target_names:
        module = get_module(model, name)
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"{name} is not a torch.nn.Linear.")
        weight = module.weight.detach().float()
        H = hessians[name].to(device=weight.device, dtype=torch.float32)
        mask_flat = hessian_nm_pruning(
            weight,
            H,
            prune_n=prune_n,
            prune_m=int(group_size),
            score_mode="schur",
            row_chunk=int(row_chunk),
            dtype=torch.float32,
        )
        masks[name] = mask_flat.bool().reshape(module.out_features, module.in_features // int(group_size), int(group_size))
    return masks


def fixed_hessian_summary(
    hessians: dict[str, torch.Tensor] | None,
    *,
    init_masks: dict[str, torch.Tensor] | None,
) -> dict[str, Any]:
    if hessians is None:
        return {"enabled": False}
    modules: dict[str, Any] = {}
    for name, H in sorted(hessians.items()):
        diag = H.diagonal().detach().float()
        payload: dict[str, Any] = {
            "shape": list(H.shape),
            "diag_mean": float(diag.mean().item()),
            "diag_min": float(diag.min().item()),
            "diag_max": float(diag.max().item()),
        }
        if init_masks is not None and name in init_masks:
            mask = init_masks[name].detach().to(torch.bool)
            payload.update(
                {
                    "init_mask_keep_frac": float(mask.float().mean().item()),
                    "init_mask_min_keep_per_group": float(mask.sum(dim=-1).min().item()),
                    "init_mask_max_keep_per_group": float(mask.sum(dim=-1).max().item()),
                }
            )
        modules[name] = payload
    return {"enabled": True, "modules": modules}


def attach_d_transform_if_enabled(
    current: list[CandidateSwapMaskedLinear],
    cfg: dict[str, Any],
    *,
    device: torch.device,
) -> DTransformState | None:
    raw = cfg.get("d_transform")
    if raw is None:
        raw = cfg.get("training", {}).get("d_transform")
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("d_transform must be a mapping, true, false, or omitted.")
    if raw.get("enabled", True) is False:
        return None

    up = next((wrapper for wrapper in current if wrapper.name.endswith(".up_proj")), None)
    down = next((wrapper for wrapper in current if wrapper.name.endswith(".down_proj")), None)
    if up is None or down is None:
        raise RuntimeError("d_transform requires current MLP to include both up_proj and down_proj.")
    if up.out_features != down.in_features:
        raise RuntimeError(
            f"d_transform shape mismatch: up.out={up.out_features} down.in={down.in_features}"
        )

    init_scale = initial_d_transform_scale(
        down.linear.weight.detach(),
        raw,
        device=device,
    )
    state = DTransformState(
        init_scale=init_scale,
        clip=float(raw.get("clip", raw.get("max", 1.5))),
        lr=float(raw.get("lr", cfg.get("training", {}).get("lr", 1e-3))),
    ).to(device=device)
    up.set_row_scale_provider(state.scale)
    down.set_input_scale_provider(state.inverse_scale)
    return state


def initial_d_transform_scale(
    down_weight: torch.Tensor,
    raw: dict[str, Any],
    *,
    device: torch.device,
) -> torch.Tensor:
    kind = str(raw.get("init", raw.get("kind", "column_norm"))).lower()
    hidden = int(down_weight.shape[1])
    if kind in {"ones", "identity", "none"}:
        return torch.ones(hidden, device=device, dtype=torch.float32)
    if kind not in {"column_norm", "col_norm", "down_col_norm", "l2"}:
        raise ValueError(f"Unsupported d_transform init: {kind!r}")
    beta = float(raw.get("beta", raw.get("init_beta", 0.5)))
    clip = float(raw.get("clip", raw.get("max", 1.5)))
    normalize = str(raw.get("normalize", "g64")).lower()
    group_size = int(raw.get("group_size", 64))
    score = down_weight.float().pow(2).sum(dim=0).sqrt().to(device=device).clamp_min(1e-12)
    if normalize in {"global", "global_median", "median"}:
        ref = score.median().expand_as(score)
    elif normalize in {"g64", "group64", "group_median", "local_median"}:
        ref = blockwise_median_reference(score, block_size=group_size)
    elif normalize in {"block8", "nm8", "8"}:
        ref = blockwise_median_reference(score, block_size=8)
    else:
        raise ValueError(f"Unsupported d_transform normalize: {normalize!r}")
    return (score / ref.clamp_min(1e-12)).pow(beta).clamp(1.0 / clip, clip).to(torch.float32)


def blockwise_median_reference(score: torch.Tensor, *, block_size: int) -> torch.Tensor:
    reference = torch.empty_like(score)
    width = max(int(block_size), 1)
    for start in range(0, int(score.numel()), width):
        end = min(int(score.numel()), start + width)
        reference[start:end] = score[start:end].median()
    return reference


def wrap_candidate_layer(
    model: torch.nn.Module,
    target_names: list[str],
    rms: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    *,
    init_masks_by_name: dict[str, torch.Tensor] | None = None,
) -> list[CandidateSwapMaskedLinear]:
    mask_cfg = cfg.get("mask", {})
    candidate_cfg = cfg.get("candidate", {})
    candidate_mode = str(candidate_cfg.get("mode", candidate_cfg.get("candidate_mode", "one_swap"))).lower()
    group_size = int(mask_cfg.get("group_size", 8))
    keep = int(mask_cfg.get("keep", 4))
    logit_dtype = resolve_torch_dtype(mask_cfg.get("logit_dtype", "float32"))
    wrappers: list[CandidateSwapMaskedLinear] = []
    for name in target_names:
        linear = get_module(model, name)
        if isinstance(linear, FixedMaskedLinear):
            raise RuntimeError(f"{name} is already fixed; duplicate layer selection?")
        if isinstance(linear, CandidateSwapMaskedLinear):
            raise RuntimeError(f"{name} is already wrapped as candidate.")
        if not isinstance(linear, torch.nn.Linear):
            raise TypeError(f"{name} is not a torch.nn.Linear.")
        weight = linear.weight.detach()
        rms_device = rms[name].to(device=weight.device, dtype=torch.float32)
        score = weight.abs().float() * rms_device.reshape(1, -1)
        if init_masks_by_name is not None and name in init_masks_by_name:
            mask = init_masks_by_name[name].to(device=weight.device, dtype=torch.bool)
            expected = (linear.out_features, linear.in_features // group_size, group_size)
            if tuple(mask.shape) != expected:
                raise ValueError(f"{name}: external init mask shape {tuple(mask.shape)} != {expected}")
            if not torch.all(mask.sum(dim=-1) == keep):
                raise ValueError(f"{name}: external init mask is not {keep}:{group_size}.")
        else:
            mask = make_grouped_topk_mask(score, group_size=group_size, keep=keep)
        score_grouped = score.reshape(linear.out_features, linear.in_features // group_size, group_size)
        if candidate_mode in {"full70", "full_70", "subset70", "all70"}:
            wrapper = CandidateSubset70MaskedLinear(
                name=name,
                linear=linear,
                init_mask_grouped=mask,
                score_grouped=score_grouped,
                no_op_margin=float(candidate_cfg.get("no_op_margin", 1.0)),
                candidate_score_beta=float(
                    candidate_cfg.get("candidate_score_beta", candidate_cfg.get("pair_gain_beta", 0.0))
                ),
                group_size=group_size,
                keep=keep,
                logit_dtype=logit_dtype,
                tau=float(cfg.get("training", {}).get("tau_start", 2.0)),
            )
        elif candidate_mode in {"one_swap", "swap", "top_one_swap"}:
            wrapper = CandidateSwapMaskedLinear(
                name=name,
                linear=linear,
                init_mask_grouped=mask,
                score_grouped=score_grouped,
                candidates_per_group=int(candidate_cfg.get("candidates_per_group", 8)),
                no_op_margin=float(candidate_cfg.get("no_op_margin", 1.0)),
                pair_gain_beta=float(candidate_cfg.get("pair_gain_beta", 0.0)),
                group_size=group_size,
                keep=keep,
                logit_dtype=logit_dtype,
                tau=float(cfg.get("training", {}).get("tau_start", 2.0)),
            )
        else:
            raise ValueError(f"Unsupported candidate.mode: {candidate_mode!r}")
        replace_module(model, name, wrapper)
        wrappers.append(wrapper)
    return wrappers


def train_one_layer(
    model: torch.nn.Module,
    *,
    tokenizer: Any,
    train_batches: list[dict[str, Any]],
    val_batches: list[dict[str, Any]],
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    layer_index: int,
    metrics_path: Path,
    fixed_envelope_hessians: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    training_cfg = cfg.get("training", {})
    d_transform = attach_d_transform_if_enabled(current, cfg, device=device)
    mask_params = mask_parameters(current)
    d_params = list(d_transform.parameters()) if d_transform is not None else []
    mask_optimizer = str(training_cfg.get("mask_optimizer", "adamw")).lower()
    if mask_optimizer in {"adam", "adamw"}:
        param_groups: list[dict[str, Any]] = [
            {"params": mask_params, "lr": float(training_cfg.get("lr", 1e-3))}
        ]
        if d_params:
            param_groups.append({"params": d_params, "lr": float(d_transform.lr)})
    elif mask_optimizer in {"mirror", "mirror_descent", "mirror_descend"}:
        param_groups = []
        if d_params:
            param_groups.append({"params": d_params, "lr": float(d_transform.lr)})
    else:
        raise ValueError(f"Unsupported mask_optimizer: {mask_optimizer!r}")
    eval_cfg = cfg.get("eval", {})
    optimizer = (
        torch.optim.AdamW(
            param_groups,
            betas=tuple(training_cfg.get("betas", [0.9, 0.999])),
            eps=float(training_cfg.get("eps", 1e-8)),
            weight_decay=float(training_cfg.get("weight_decay", 0.0)),
        )
        if param_groups
        else None
    )
    iterator = BatchIterator(train_batches, seed=seed + 404)
    train_steps = int(training_cfg.get("train_steps_per_layer", training_cfg.get("train_steps", 80)))
    grad_accum_steps = int(training_cfg.get("grad_accum_steps", 4))
    micro_batch_size = int(training_cfg.get("micro_batch_size", 1))
    eval_every = int(training_cfg.get("eval_every", 20))
    clamp_abs = float(training_cfg.get("logit_clamp_abs", 10.0))
    grad_clip_norm = float(training_cfg.get("grad_clip_norm", 1.0))
    amp_dtype = resolve_amp_dtype(training_cfg.get("amp_dtype"))
    objective = str(training_cfg.get("objective", "final_logits_kl"))
    local_objective = objective in LOCAL_OUTPUT_OBJECTIVES
    envelope_pcg_cfg = resolve_envelope_pcg_config(training_cfg)
    if envelope_pcg_cfg is not None and objective not in BLOCK_OUTPUT_OBJECTIVES:
        raise ValueError("training.envelope_pcg currently supports only block output objectives.")
    if fixed_envelope_hessians is not None and (
        envelope_pcg_cfg is None
        or not bool(envelope_pcg_cfg.get("accumulate_hessian_over_grad_accum", False))
        or objective not in BLOCK_OUTPUT_OBJECTIVES
    ):
        raise ValueError(
            "fixed_envelope_hessians requires block output objective and "
            "training.envelope_pcg.accumulate_hessian_over_grad_accum=true."
        )
    use_best_checkpoint = bool(training_cfg.get("use_best_checkpoint", not local_objective))
    metric_key = "val_hard_local_nmse" if local_objective else "val_hard_kl"
    mlp_module = get_current_mlp_module(model, current) if objective == "mlp_output" else None
    block_module = get_current_block_module(model, current) if objective in BLOCK_OUTPUT_OBJECTIVES else None

    initial = evaluate_layer_objective(
        model,
        completed=completed,
        current=current,
        mlp_module=mlp_module,
        block_module=block_module,
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        max_sequences=int(eval_cfg.get("max_sequences", len(val_batches))),
        objective=objective,
        current_mode="hard",
        fixed_envelope_hessians=fixed_envelope_hessians,
        envelope_pcg_cfg=envelope_pcg_cfg,
    )
    initial.update(candidate_diagnostics(current, tau=float(training_cfg.get("tau_start", 2.0))))
    initial.update(d_transform_diagnostics(d_transform))
    best = {
        "step": 0,
        "layer": layer_index,
        "logits": clone_logits(current),
        "d_log": clone_d_transform(d_transform),
        **initial,
    }
    append_jsonl(metrics_path, {"phase": "eval", "layer": layer_index, "step": 0, **strip_tensors(best)})
    if local_objective:
        print(
            "[maskshift] "
            f"layer={layer_index} step=0 "
            f"nmse={initial['val_hard_local_nmse']:.6f} "
            f"rel_rms={initial['val_hard_local_rel_rms']:.4f} "
            f"cos={initial['val_hard_local_cosine']:.4f} "
            f"change={initial.get('mask_change_rate_vs_init', 0.0):.4f}",
            flush=True,
        )
    else:
        print(
            "[maskshift] "
            f"layer={layer_index} step=0 val_kl={initial['val_hard_kl']:.6f} "
            f"val_ppl={initial['val_hard_ppl']:.4f} "
            f"change={initial.get('mask_change_rate_vs_init', 0.0):.4f}",
            flush=True,
        )

    for step in range(1, train_steps + 1):
        tau = schedule_value(
            start=float(training_cfg.get("tau_start", 2.0)),
            end=float(training_cfg.get("tau_end", 0.2)),
            step=step - 1,
            total=max(train_steps - 1, 1),
            mode=str(training_cfg.get("tau_schedule", "linear")),
        )
        gumbel = schedule_value(
            start=float(training_cfg.get("gumbel_noise_start", 0.05)),
            end=float(training_cfg.get("gumbel_noise_end", 0.0)),
            step=step - 1,
            total=max(train_steps - 1, 1),
            mode=str(training_cfg.get("gumbel_schedule", "linear")),
        )
        set_tau(current, tau)
        set_gumbel_scale(current, gumbel)

        for param in [*mask_params, *d_params]:
            param.grad = None
        train_kl_sum = 0.0
        train_tokens = 0.0
        train_extra_sums: dict[str, float] = {}
        if (
            envelope_pcg_cfg is not None
            and bool(envelope_pcg_cfg.get("accumulate_hessian_over_grad_accum", False))
            and objective in BLOCK_OUTPUT_OBJECTIVES
        ):
            if block_module is None:
                raise RuntimeError("block_module is required for block output objective.")
            batches = [
                collate_token_batches(iterator.next(micro_batch_size), tokenizer=tokenizer, device=device)
                for _ in range(grad_accum_steps)
            ]
            if fixed_envelope_hessians is not None:
                parts = block_teacher_student_loss_fixed_hessian_envelope_pcg_accumulated(
                    model,
                    block_module=block_module,
                    completed=completed,
                    current=current,
                    batches=batches,
                    tau=tau,
                    amp_dtype=amp_dtype,
                    envelope_cfg=envelope_pcg_cfg,
                    hessians=fixed_envelope_hessians,
                )
            else:
                parts = block_teacher_student_loss_envelope_pcg_accumulated(
                    model,
                    block_module=block_module,
                    completed=completed,
                    current=current,
                    batches=batches,
                    tau=tau,
                    amp_dtype=amp_dtype,
                    envelope_cfg=envelope_pcg_cfg,
                )
            train_kl_sum += float(parts["kl_sum"])
            train_tokens += float(parts["token_count"])
            for key, value in parts.items():
                if key in {"kl_sum", "token_count"}:
                    continue
                if isinstance(value, (int, float)):
                    # The accumulated path already returns optimizer-step totals;
                    # compensate for the common averaging below.
                    train_extra_sums[key] = train_extra_sums.get(key, 0.0) + float(value) * float(
                        max(grad_accum_steps, 1)
                    )
            del batches
        else:
            for _ in range(grad_accum_steps):
                items = iterator.next(micro_batch_size)
                batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
                if objective == "mlp_output":
                    if mlp_module is None:
                        raise RuntimeError("mlp_module is required for mlp_output objective.")
                    loss, parts = mlp_teacher_student_loss(
                        model,
                        mlp_module=mlp_module,
                        completed=completed,
                        current=current,
                        batch=batch,
                        tau=tau,
                        amp_dtype=amp_dtype,
                    )
                elif objective in BLOCK_OUTPUT_OBJECTIVES:
                    if block_module is None:
                        raise RuntimeError("block_module is required for block output objective.")
                    if envelope_pcg_cfg is None:
                        loss, parts = block_teacher_student_loss(
                            model,
                            block_module=block_module,
                            completed=completed,
                            current=current,
                            batch=batch,
                            tau=tau,
                            amp_dtype=amp_dtype,
                        )
                    else:
                        loss, parts = block_teacher_student_loss_envelope_pcg(
                            model,
                            block_module=block_module,
                            completed=completed,
                            current=current,
                            batch=batch,
                            tau=tau,
                            amp_dtype=amp_dtype,
                            envelope_cfg=envelope_pcg_cfg,
                        )
                else:
                    loss, parts = blockwise_teacher_student_loss(
                        model,
                        completed=completed,
                        current=current,
                        batch=batch,
                        cfg=cfg,
                        tau=tau,
                        amp_dtype=amp_dtype,
                    )
                (loss / float(grad_accum_steps)).backward()
                train_kl_sum += float(parts["kl_sum"])
                train_tokens += float(parts["token_count"])
                for key, value in parts.items():
                    if key in {"kl_sum", "token_count"}:
                        continue
                    if isinstance(value, (int, float)):
                        train_extra_sums[key] = train_extra_sums.get(key, 0.0) + float(value)

        trainable_params = [*mask_params, *d_params]
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
        mirror_stats: dict[str, float] = {}
        if mask_optimizer in {"mirror", "mirror_descent", "mirror_descend"}:
            eta = schedule_value(
                start=float(training_cfg.get("mirror_eta", training_cfg.get("lr", 1e-3))),
                end=float(training_cfg.get("mirror_eta_end", training_cfg.get("mirror_eta", training_cfg.get("lr", 1e-3)))),
                step=step - 1,
                total=max(train_steps - 1, 1),
                mode=str(training_cfg.get("mirror_eta_schedule", "linear")),
            )
            mirror_stats = mirror_update_candidate_logits(
                current,
                tau=tau,
                eta=eta,
                eps=float(training_cfg.get("mirror_eps", 1e-8)),
                normalize=str(training_cfg.get("mirror_normalize", "std")),
                clamp_abs=clamp_abs,
            )
            if optimizer is not None:
                optimizer.step()
        elif optimizer is not None:
            optimizer.step()
        cleanup_all_logits(current, clamp_abs=clamp_abs)

        train_value_key = "train_local_nmse" if local_objective else "train_kl"
        train_payload = {
            "phase": "train",
            "layer": layer_index,
            "step": step,
            "mask_optimizer": mask_optimizer,
            "tau": tau,
            "gumbel_scale": gumbel,
            train_value_key: train_kl_sum / max(train_tokens, 1.0),
            "grad_norm_logits": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
            "token_count": train_tokens,
        }
        for key, value in train_extra_sums.items():
            train_payload[key] = value / max(float(grad_accum_steps), 1.0)
        train_payload.update(mirror_stats)
        train_payload.update(candidate_diagnostics(current, tau=tau))
        train_payload.update(d_transform_diagnostics(d_transform))
        append_jsonl(metrics_path, train_payload)

        if step % eval_every == 0 or step == train_steps:
            metrics = evaluate_layer_objective(
                model,
                completed=completed,
                current=current,
                mlp_module=mlp_module,
                block_module=block_module,
                val_batches=val_batches,
                tokenizer=tokenizer,
                cfg=cfg,
                device=device,
                max_sequences=int(eval_cfg.get("max_sequences", len(val_batches))),
                objective=objective,
                current_mode="hard",
                fixed_envelope_hessians=fixed_envelope_hessians,
                envelope_pcg_cfg=envelope_pcg_cfg,
            )
            if local_objective and bool(eval_cfg.get("include_soft_local_eval", True)):
                soft_metrics = evaluate_layer_objective(
                    model,
                    completed=completed,
                    current=current,
                    mlp_module=mlp_module,
                    block_module=block_module,
                    val_batches=val_batches,
                    tokenizer=tokenizer,
                    cfg=cfg,
                    device=device,
                    max_sequences=int(eval_cfg.get("max_sequences", len(val_batches))),
                    objective=objective,
                    current_mode="soft",
                    fixed_envelope_hessians=fixed_envelope_hessians,
                    envelope_pcg_cfg=envelope_pcg_cfg,
                )
                metrics.update({key.replace("val_hard_", "val_soft_"): value for key, value in soft_metrics.items()})
            metrics.update(candidate_diagnostics(current, tau=tau))
            metrics.update(d_transform_diagnostics(d_transform))
            payload = {"phase": "eval", "layer": layer_index, "step": step, "tau": tau, **metrics}
            append_jsonl(metrics_path, payload)
            if local_objective:
                print(
                    "[maskshift] "
                    f"layer={layer_index} step={step} "
                    f"nmse={metrics['val_hard_local_nmse']:.6f} "
                    f"rel_rms={metrics['val_hard_local_rel_rms']:.4f} "
                    f"cos={metrics['val_hard_local_cosine']:.4f} "
                    f"change={metrics.get('mask_change_rate_vs_init', 0.0):.4f}",
                    flush=True,
                )
            else:
                print(
                    "[maskshift] "
                    f"layer={layer_index} step={step} val_kl={metrics['val_hard_kl']:.6f} "
                    f"val_ppl={metrics['val_hard_ppl']:.4f} "
                    f"change={metrics.get('mask_change_rate_vs_init', 0.0):.4f}",
                    flush=True,
                )
            if metrics[metric_key] < best[metric_key]:
                best = {
                    "step": step,
                    "layer": layer_index,
                    "logits": clone_logits(current),
                    "d_log": clone_d_transform(d_transform),
                    **metrics,
                }

    if use_best_checkpoint:
        restore_candidate_logits(current, best["logits"])
        restore_d_transform(d_transform, best.get("d_log"))
        return best
    final_metrics = evaluate_layer_objective(
        model,
        completed=completed,
        current=current,
        mlp_module=mlp_module,
        block_module=block_module,
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        max_sequences=int(eval_cfg.get("max_sequences", len(val_batches))),
        objective=objective,
        current_mode="hard",
        fixed_envelope_hessians=fixed_envelope_hessians,
        envelope_pcg_cfg=envelope_pcg_cfg,
    )
    final_metrics.update(candidate_diagnostics(current, tau=float(training_cfg.get("tau_end", 0.2))))
    final_metrics.update(d_transform_diagnostics(d_transform))
    return {
        "step": train_steps,
        "layer": layer_index,
        "logits": clone_logits(current),
        "d_log": clone_d_transform(d_transform),
        **final_metrics,
    }


def blockwise_teacher_student_loss(
    model: torch.nn.Module,
    *,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    tau: float,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    temperature = float(cfg.get("training", {}).get("teacher_temperature", 2.0))
    set_mask_mode(completed, "dense")
    set_mask_mode(current, "dense")
    with torch.no_grad(), amp_context(batch=batch, amp_dtype=amp_dtype):
        teacher_logits = model_forward(model, batch).logits

    set_mask_mode(completed, "hard")
    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    with amp_context(batch=batch, amp_dtype=amp_dtype):
        student_logits = model_forward(model, batch).logits

    loss, token_count, kl_sum = teacher_kl_loss(
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        attention_mask=batch.get("attention_mask"),
        temperature=temperature,
    )
    return loss, {"kl_sum": float(kl_sum), "token_count": float(token_count)}


def get_current_mlp_module(
    model: torch.nn.Module,
    current: list[CandidateSwapMaskedLinear],
) -> torch.nn.Module:
    parent_names = {wrapper.name.rsplit(".", 1)[0] for wrapper in current}
    if len(parent_names) != 1:
        raise ValueError(f"Expected one MLP parent for current layer, got {sorted(parent_names)}")
    return get_module(model, next(iter(parent_names)))


def get_current_block_module(
    model: torch.nn.Module,
    current: list[CandidateSwapMaskedLinear],
) -> torch.nn.Module:
    block_paths: set[str] = set()
    for wrapper in current:
        match = LAYER_RE.search(wrapper.name)
        if match is None:
            raise ValueError(f"Cannot infer transformer block from module name: {wrapper.name}")
        block_paths.add(wrapper.name[: match.end() - 1])
    if len(block_paths) != 1:
        raise ValueError(f"Expected one transformer block for current layer, got {sorted(block_paths)}")
    return get_module(model, next(iter(block_paths)))


def evaluate_layer_objective(
    model: torch.nn.Module,
    *,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    mlp_module: torch.nn.Module | None,
    block_module: torch.nn.Module | None,
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    max_sequences: int,
    objective: str,
    current_mode: str,
    fixed_envelope_hessians: dict[str, torch.Tensor] | None = None,
    envelope_pcg_cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    if objective == "mlp_output":
        if mlp_module is None:
            raise RuntimeError("mlp_module is required for mlp_output objective.")
        return evaluate_mlp_local(
            model,
            mlp_module=mlp_module,
            completed=completed,
            current=current,
            val_batches=val_batches,
            tokenizer=tokenizer,
            cfg=cfg,
            device=device,
            max_sequences=max_sequences,
            current_mode=current_mode,
        )
    if objective in BLOCK_OUTPUT_OBJECTIVES:
        if block_module is None:
            raise RuntimeError("block_module is required for block output objective.")
        if fixed_envelope_hessians is not None:
            if envelope_pcg_cfg is None:
                raise RuntimeError("fixed envelope eval requires envelope_pcg_cfg.")
            return evaluate_block_local_fixed_hessian_envelope_pcg(
                model,
                block_module=block_module,
                completed=completed,
                current=current,
                hessians=fixed_envelope_hessians,
                envelope_cfg=envelope_pcg_cfg,
                val_batches=val_batches,
                tokenizer=tokenizer,
                cfg=cfg,
                device=device,
                max_sequences=max_sequences,
                current_mode=current_mode,
            )
        return evaluate_block_local(
            model,
            block_module=block_module,
            completed=completed,
            current=current,
            val_batches=val_batches,
            tokenizer=tokenizer,
            cfg=cfg,
            device=device,
            max_sequences=max_sequences,
            current_mode=current_mode,
        )
    return evaluate_with_modes(
        model,
        wrappers_dense=[*completed, *current],
        wrappers_hard=completed,
        wrappers_soft=current,
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        max_sequences=max_sequences,
        current_mode=current_mode,
    )


def mlp_teacher_student_loss(
    model: torch.nn.Module,
    *,
    mlp_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    tau: float,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    mlp_input, teacher_output = capture_dense_mlp_io(
        model,
        mlp_module=mlp_module,
        completed=completed,
        current=current,
        batch=batch,
        amp_dtype=amp_dtype,
    )
    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    with amp_context(batch=batch, amp_dtype=amp_dtype):
        student_output = mlp_module(mlp_input)
    loss, stats = local_output_loss(
        teacher_output=teacher_output,
        student_output=student_output,
        attention_mask=batch.get("attention_mask"),
        prefix="train",
    )
    return loss, {"kl_sum": float(stats["train_local_nmse_sum"]), "token_count": float(stats["train_local_token_count"])}


def block_teacher_student_loss(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    tau: float,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    block_inputs, block_kwargs, teacher_output = capture_dense_module_io(
        model,
        module=block_module,
        completed=completed,
        current=current,
        batch=batch,
        amp_dtype=amp_dtype,
    )
    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    with amp_context(batch=batch, amp_dtype=amp_dtype):
        student_raw = block_module(*block_inputs, **block_kwargs)
    student_output = first_tensor_output(student_raw)
    loss, stats = local_output_loss(
        teacher_output=teacher_output,
        student_output=student_output,
        attention_mask=batch.get("attention_mask"),
        prefix="train",
    )
    return loss, {"kl_sum": float(stats["train_local_nmse_sum"]), "token_count": float(stats["train_local_token_count"])}


def block_teacher_student_loss_envelope_pcg(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    tau: float,
    amp_dtype: torch.dtype | None,
    envelope_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    capture_start = timed_start()
    block_inputs, block_kwargs, teacher_output, linear_inputs = capture_dense_module_io_with_linear_inputs(
        model,
        module=block_module,
        completed=completed,
        current=current,
        batch=batch,
        amp_dtype=amp_dtype,
    )
    capture_s = timed_elapsed(capture_start)

    hessian_s = 0.0
    pcg_s = 0.0
    corrections: dict[str, torch.Tensor] = {}
    for wrapper in current:
        linear_input = linear_inputs.get(wrapper.name)
        if linear_input is None:
            raise RuntimeError(f"Envelope-PCG MaskShift failed to capture input for {wrapper.name}.")
        h_start = timed_start()
        H = build_envelope_hessian(
            linear_input,
            attention_mask=batch.get("attention_mask"),
            percdamp=float(envelope_cfg["percdamp"]),
            max_tokens=envelope_cfg.get("max_hessian_tokens"),
        )
        preconditioner_inv = resolve_preconditioner_inv(H, str(envelope_cfg["preconditioner"]))
        hessian_s += timed_elapsed(h_start)

        pcg_start = timed_start()
        W = wrapper.linear.weight.detach().float()
        mask = wrapper.hard_mask_flat().to(device=W.device, dtype=torch.bool)
        delta = _pcg_delta(
            W,
            H,
            mask,
            pcg_iters=int(envelope_cfg["pcg_iters"]),
            preconditioner_inv=preconditioner_inv,
            row_batch_size=int(envelope_cfg["row_batch_size"]),
        )
        corrections[wrapper.name] = delta.to(device=wrapper.linear.weight.device, dtype=wrapper.linear.weight.dtype)
        pcg_s += timed_elapsed(pcg_start)
        del H, preconditioner_inv, delta

    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    forward_start = timed_start()
    with temporary_corrected_weights(current, corrections):
        with amp_context(batch=batch, amp_dtype=amp_dtype):
            student_raw = block_module(*block_inputs, **block_kwargs)
        student_output = first_tensor_output(student_raw)
        loss, stats = local_output_loss(
            teacher_output=teacher_output,
            student_output=student_output,
            attention_mask=batch.get("attention_mask"),
            prefix="train",
        )
    student_forward_s = timed_elapsed(forward_start)
    return loss, {
        "kl_sum": float(stats["train_local_nmse_sum"]),
        "token_count": float(stats["train_local_token_count"]),
        "envelope_capture_s": capture_s,
        "envelope_hessian_s": hessian_s,
        "envelope_pcg_s": pcg_s,
        "envelope_student_forward_s": student_forward_s,
        "envelope_pcg_calls": float(len(current)),
        "envelope_accumulated_microbatches": 1.0,
    }


def block_teacher_student_loss_envelope_pcg_accumulated(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batches: list[dict[str, torch.Tensor]],
    tau: float,
    amp_dtype: torch.dtype | None,
    envelope_cfg: dict[str, Any],
) -> dict[str, float]:
    records: list[dict[str, Any]] = []
    hessian_sums: dict[str, torch.Tensor] = {}
    hessian_counts: dict[str, int] = {}
    capture_s = 0.0
    hessian_s = 0.0

    for batch in batches:
        capture_start = timed_start()
        block_inputs, block_kwargs, teacher_output, linear_inputs = capture_dense_module_io_with_linear_inputs(
            model,
            module=block_module,
            completed=completed,
            current=current,
            batch=batch,
            amp_dtype=amp_dtype,
        )
        capture_s += timed_elapsed(capture_start)
        records.append(
            {
                "batch": batch,
                "block_inputs": block_inputs,
                "block_kwargs": block_kwargs,
                "teacher_output": teacher_output,
            }
        )

        h_start = timed_start()
        for wrapper in current:
            linear_input = linear_inputs.get(wrapper.name)
            if linear_input is None:
                raise RuntimeError(f"Envelope-PCG MaskShift failed to capture input for {wrapper.name}.")
            flat = flatten_envelope_input(
                linear_input,
                attention_mask=batch.get("attention_mask"),
                max_tokens=envelope_cfg.get("max_hessian_tokens"),
            )
            xtx = flat.t().matmul(flat)
            if wrapper.name not in hessian_sums:
                hessian_sums[wrapper.name] = xtx
                hessian_counts[wrapper.name] = int(flat.shape[0])
            else:
                hessian_sums[wrapper.name].add_(xtx)
                hessian_counts[wrapper.name] += int(flat.shape[0])
        hessian_s += timed_elapsed(h_start)
        del linear_inputs

    pcg_s = 0.0
    corrections: dict[str, torch.Tensor] = {}
    for wrapper in current:
        H = finalize_envelope_hessian(
            hessian_sums[wrapper.name],
            count=hessian_counts[wrapper.name],
            percdamp=float(envelope_cfg["percdamp"]),
        )
        preconditioner_inv = resolve_preconditioner_inv(H, str(envelope_cfg["preconditioner"]))
        pcg_start = timed_start()
        W = wrapper.linear.weight.detach().float()
        mask = wrapper.hard_mask_flat().to(device=W.device, dtype=torch.bool)
        delta = _pcg_delta(
            W,
            H,
            mask,
            pcg_iters=int(envelope_cfg["pcg_iters"]),
            preconditioner_inv=preconditioner_inv,
            row_batch_size=int(envelope_cfg["row_batch_size"]),
        )
        corrections[wrapper.name] = delta.to(device=wrapper.linear.weight.device, dtype=wrapper.linear.weight.dtype)
        pcg_s += timed_elapsed(pcg_start)
        del H, preconditioner_inv, delta

    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    student_forward_s = 0.0
    kl_sum = 0.0
    token_count = 0.0
    with temporary_corrected_weights(current, corrections):
        for record in records:
            forward_start = timed_start()
            with amp_context(batch=record["batch"], amp_dtype=amp_dtype):
                student_raw = block_module(*record["block_inputs"], **record["block_kwargs"])
            student_output = first_tensor_output(student_raw)
            loss, stats = local_output_loss(
                teacher_output=record["teacher_output"],
                student_output=student_output,
                attention_mask=record["batch"].get("attention_mask"),
                prefix="train",
            )
            student_forward_s += timed_elapsed(forward_start)
            (loss / float(max(len(records), 1))).backward()
            kl_sum += float(stats["train_local_nmse_sum"])
            token_count += float(stats["train_local_token_count"])

    return {
        "kl_sum": kl_sum,
        "token_count": token_count,
        "envelope_capture_s": capture_s,
        "envelope_hessian_s": hessian_s,
        "envelope_pcg_s": pcg_s,
        "envelope_student_forward_s": student_forward_s,
        "envelope_pcg_calls": float(len(current)),
        "envelope_accumulated_microbatches": float(len(records)),
    }


def block_teacher_student_loss_fixed_hessian_envelope_pcg_accumulated(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batches: list[dict[str, torch.Tensor]],
    tau: float,
    amp_dtype: torch.dtype | None,
    envelope_cfg: dict[str, Any],
    hessians: dict[str, torch.Tensor],
) -> dict[str, float]:
    records: list[dict[str, Any]] = []
    capture_s = 0.0
    for batch in batches:
        capture_start = timed_start()
        block_inputs, block_kwargs, teacher_output = capture_dense_module_io(
            model,
            module=block_module,
            completed=completed,
            current=current,
            batch=batch,
            amp_dtype=amp_dtype,
        )
        capture_s += timed_elapsed(capture_start)
        records.append(
            {
                "batch": batch,
                "block_inputs": block_inputs,
                "block_kwargs": block_kwargs,
                "teacher_output": teacher_output,
            }
        )

    corrections, pcg_s = build_fixed_envelope_corrections(
        current,
        hessians=hessians,
        envelope_cfg=envelope_cfg,
    )

    set_tau(current, tau)
    set_mask_mode(current, "soft_st")
    student_forward_s = 0.0
    kl_sum = 0.0
    token_count = 0.0
    with temporary_corrected_weights(current, corrections):
        for record in records:
            forward_start = timed_start()
            with amp_context(batch=record["batch"], amp_dtype=amp_dtype):
                student_raw = block_module(*record["block_inputs"], **record["block_kwargs"])
            student_output = first_tensor_output(student_raw)
            loss, stats = local_output_loss(
                teacher_output=record["teacher_output"],
                student_output=student_output,
                attention_mask=record["batch"].get("attention_mask"),
                prefix="train",
            )
            student_forward_s += timed_elapsed(forward_start)
            (loss / float(max(len(records), 1))).backward()
            kl_sum += float(stats["train_local_nmse_sum"])
            token_count += float(stats["train_local_token_count"])

    return {
        "kl_sum": kl_sum,
        "token_count": token_count,
        "fixed_hessian": 1.0,
        "envelope_capture_s": capture_s,
        "envelope_hessian_s": 0.0,
        "envelope_pcg_s": pcg_s,
        "envelope_student_forward_s": student_forward_s,
        "envelope_pcg_calls": float(len(current)),
        "envelope_accumulated_microbatches": float(len(records)),
    }


@torch.no_grad()
def build_fixed_envelope_corrections(
    current: list[CandidateSwapMaskedLinear],
    *,
    hessians: dict[str, torch.Tensor],
    envelope_cfg: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], float]:
    pcg_s = 0.0
    corrections: dict[str, torch.Tensor] = {}
    for wrapper in current:
        if wrapper.name not in hessians:
            raise RuntimeError(f"Missing fixed envelope Hessian for {wrapper.name}.")
        pcg_start = timed_start()
        W = wrapper.linear.weight.detach().float()
        H = hessians[wrapper.name].to(device=W.device, dtype=torch.float32)
        preconditioner_inv = resolve_preconditioner_inv(H, str(envelope_cfg["preconditioner"]))
        mask = wrapper.hard_mask_flat().to(device=W.device, dtype=torch.bool)
        delta = _pcg_delta(
            W,
            H,
            mask,
            pcg_iters=int(envelope_cfg["pcg_iters"]),
            preconditioner_inv=preconditioner_inv,
            row_batch_size=int(envelope_cfg["row_batch_size"]),
        )
        corrections[wrapper.name] = delta.to(device=wrapper.linear.weight.device, dtype=wrapper.linear.weight.dtype)
        pcg_s += timed_elapsed(pcg_start)
        del preconditioner_inv, delta
    return corrections, pcg_s


def resolve_envelope_pcg_config(training_cfg: dict[str, Any]) -> dict[str, Any] | None:
    raw = training_cfg.get("envelope_pcg")
    if raw is None:
        raw = training_cfg.get("envelope")
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("training.envelope_pcg must be a mapping, true, false, or omitted.")
    if not bool(raw.get("enabled", True)):
        return None
    return {
        "pcg_iters": int(raw.get("pcg_iters", 8)),
        "row_batch_size": int(raw.get("row_batch_size", 1024)),
        "percdamp": float(raw.get("percdamp", 0.01)),
        "preconditioner": str(raw.get("preconditioner", "jacobi")),
        "max_hessian_tokens": raw.get("max_hessian_tokens"),
        "accumulate_hessian_over_grad_accum": bool(
            raw.get(
                "accumulate_hessian_over_grad_accum",
                raw.get("accumulate_hessian", raw.get("accumulate_over_grad_accum", False)),
            )
        ),
    }


@torch.no_grad()
def evaluate_mlp_local(
    model: torch.nn.Module,
    *,
    mlp_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    max_sequences: int,
    current_mode: str,
) -> dict[str, float]:
    eval_cfg = cfg.get("eval", {})
    micro_batch_size = int(eval_cfg.get("micro_batch_size", 1))
    amp_dtype = resolve_amp_dtype(cfg.get("training", {}).get("amp_dtype"))
    totals = LocalOutputTotals()
    limit = min(max_sequences, len(val_batches))
    for start in range(0, limit, micro_batch_size):
        items = val_batches[start : start + micro_batch_size]
        batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
        mlp_input, teacher_output = capture_dense_mlp_io(
            model,
            mlp_module=mlp_module,
            completed=completed,
            current=current,
            batch=batch,
            amp_dtype=amp_dtype,
        )
        set_gumbel_scale(current, 0.0)
        set_mask_mode(current, current_mode)
        with amp_context(batch=batch, amp_dtype=amp_dtype):
            student_output = mlp_module(mlp_input)
        totals.add(teacher_output=teacher_output, student_output=student_output, attention_mask=batch.get("attention_mask"))
    prefix = "val_hard" if current_mode == "hard" else f"val_{current_mode}"
    result = totals.to_metrics(prefix=prefix)
    result[f"{prefix}_sequence_count"] = float(limit)
    return result


@torch.no_grad()
def evaluate_block_local(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    max_sequences: int,
    current_mode: str,
) -> dict[str, float]:
    eval_cfg = cfg.get("eval", {})
    micro_batch_size = int(eval_cfg.get("micro_batch_size", 1))
    amp_dtype = resolve_amp_dtype(cfg.get("training", {}).get("amp_dtype"))
    totals = LocalOutputTotals()
    limit = min(max_sequences, len(val_batches))
    for start in range(0, limit, micro_batch_size):
        items = val_batches[start : start + micro_batch_size]
        batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
        block_inputs, block_kwargs, teacher_output = capture_dense_module_io(
            model,
            module=block_module,
            completed=completed,
            current=current,
            batch=batch,
            amp_dtype=amp_dtype,
        )
        set_gumbel_scale(current, 0.0)
        set_mask_mode(current, current_mode)
        with amp_context(batch=batch, amp_dtype=amp_dtype):
            student_raw = block_module(*block_inputs, **block_kwargs)
        student_output = first_tensor_output(student_raw)
        totals.add(teacher_output=teacher_output, student_output=student_output, attention_mask=batch.get("attention_mask"))
    prefix = "val_hard" if current_mode == "hard" else f"val_{current_mode}"
    result = totals.to_metrics(prefix=prefix)
    result[f"{prefix}_sequence_count"] = float(limit)
    return result


@torch.no_grad()
def evaluate_block_local_fixed_hessian_envelope_pcg(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    hessians: dict[str, torch.Tensor],
    envelope_cfg: dict[str, Any],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    max_sequences: int,
    current_mode: str,
) -> dict[str, float]:
    eval_cfg = cfg.get("eval", {})
    micro_batch_size = int(eval_cfg.get("micro_batch_size", 1))
    amp_dtype = resolve_amp_dtype(cfg.get("training", {}).get("amp_dtype"))
    totals = LocalOutputTotals()
    limit = min(max_sequences, len(val_batches))
    records: list[dict[str, Any]] = []
    capture_s = 0.0
    for start in range(0, limit, micro_batch_size):
        items = val_batches[start : start + micro_batch_size]
        batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
        capture_start = timed_start()
        block_inputs, block_kwargs, teacher_output = capture_dense_module_io(
            model,
            module=block_module,
            completed=completed,
            current=current,
            batch=batch,
            amp_dtype=amp_dtype,
        )
        capture_s += timed_elapsed(capture_start)
        records.append(
            {
                "batch": batch,
                "block_inputs": block_inputs,
                "block_kwargs": block_kwargs,
                "teacher_output": teacher_output,
            }
        )

    corrections, pcg_s = build_fixed_envelope_corrections(
        current,
        hessians=hessians,
        envelope_cfg=envelope_cfg,
    )
    student_forward_s = 0.0
    with temporary_corrected_weights(current, corrections):
        for record in records:
            batch = record["batch"]
            set_gumbel_scale(current, 0.0)
            set_mask_mode(current, current_mode)
            forward_start = timed_start()
            with amp_context(batch=batch, amp_dtype=amp_dtype):
                student_raw = block_module(*record["block_inputs"], **record["block_kwargs"])
            student_forward_s += timed_elapsed(forward_start)
            student_output = first_tensor_output(student_raw)
            totals.add(
                teacher_output=record["teacher_output"],
                student_output=student_output,
                attention_mask=batch.get("attention_mask"),
            )
    prefix = "val_hard" if current_mode == "hard" else f"val_{current_mode}"
    result = totals.to_metrics(prefix=prefix)
    result[f"{prefix}_sequence_count"] = float(limit)
    result[f"{prefix}_fixed_hessian"] = 1.0
    result[f"{prefix}_envelope_pcg_s"] = pcg_s
    result[f"{prefix}_envelope_capture_s"] = capture_s
    result[f"{prefix}_envelope_student_forward_s"] = student_forward_s
    return result


@torch.no_grad()
def capture_dense_mlp_io(
    model: torch.nn.Module,
    *,
    mlp_module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    captured: dict[str, torch.Tensor] = {}

    def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        if not inputs:
            raise RuntimeError("MLP hook received no inputs.")
        captured["input"] = inputs[0].detach()
        captured["output"] = output.detach()

    handle = mlp_module.register_forward_hook(hook)
    set_mask_mode(completed, "hard")
    set_mask_mode(current, "dense")
    try:
        with amp_context(batch=batch, amp_dtype=amp_dtype):
            model_forward(model, batch)
    finally:
        handle.remove()
    if "input" not in captured or "output" not in captured:
        raise RuntimeError("Failed to capture MLP input/output.")
    return captured["input"], captured["output"]


@torch.no_grad()
def capture_dense_module_io(
    model: torch.nn.Module,
    *,
    module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    amp_dtype: torch.dtype | None,
) -> tuple[tuple[Any, ...], dict[str, Any], torch.Tensor]:
    captured: dict[str, Any] = {}

    def hook(
        _module: torch.nn.Module,
        inputs: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        captured["inputs"] = detach_tree(inputs)
        captured["kwargs"] = detach_tree(kwargs)
        captured["output"] = first_tensor_output(output).detach()

    handle = module.register_forward_hook(hook, with_kwargs=True)
    set_mask_mode(completed, "dense")
    set_mask_mode(current, "dense")
    try:
        with amp_context(batch=batch, amp_dtype=amp_dtype):
            model_forward(model, batch)
    finally:
        handle.remove()
    if "inputs" not in captured or "kwargs" not in captured or "output" not in captured:
        raise RuntimeError("Failed to capture transformer block input/output.")
    return captured["inputs"], captured["kwargs"], captured["output"]


@torch.no_grad()
def capture_dense_module_io_with_linear_inputs(
    model: torch.nn.Module,
    *,
    module: torch.nn.Module,
    completed: list[FixedMaskedLinear],
    current: list[CandidateSwapMaskedLinear],
    batch: dict[str, torch.Tensor],
    amp_dtype: torch.dtype | None,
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

    def make_linear_hook(module_name: str):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
            if inputs:
                linear_inputs[module_name] = inputs[0].detach()

        return hook

    handles = [module.register_forward_hook(block_hook, with_kwargs=True)]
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


def build_envelope_hessian(
    linear_input: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    percdamp: float,
    max_tokens: Any,
) -> torch.Tensor:
    flat = flatten_envelope_input(
        linear_input,
        attention_mask=attention_mask,
        max_tokens=max_tokens,
    )
    xtx = flat.t().matmul(flat)
    return finalize_envelope_hessian(xtx, count=int(flat.shape[0]), percdamp=percdamp)


def flatten_envelope_input(
    linear_input: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None,
    max_tokens: Any,
) -> torch.Tensor:
    x = linear_input.detach()
    if attention_mask is not None and x.ndim >= 3 and tuple(attention_mask.shape) == tuple(x.shape[:2]):
        valid = attention_mask.to(device=x.device, dtype=torch.bool)
        flat = x.reshape(-1, x.shape[-1])[valid.reshape(-1)].float()
    else:
        flat = x.reshape(-1, x.shape[-1]).float()
    if max_tokens is not None:
        limit = int(max_tokens)
        if limit > 0 and flat.shape[0] > limit:
            flat = flat[:limit]
    return flat


def finalize_envelope_hessian(
    xtx_sum: torch.Tensor,
    *,
    count: int,
    percdamp: float,
) -> torch.Tensor:
    H = xtx_sum.float().clone()
    H.div_(float(max(int(count), 1)))
    damp = float(percdamp) * H.diagonal().mean().clamp_min(1e-8)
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
                originals.append((wrapper, wrapper.linear.weight.detach().clone()))
                wrapper.linear.weight.data.add_(corrections[wrapper.name])
        yield
    finally:
        with torch.no_grad():
            for wrapper, original in originals:
                wrapper.linear.weight.data.copy_(original)


def timed_start() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def timed_elapsed(started: float) -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - started


def first_tensor_output(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    raise TypeError(f"Expected module output to contain a tensor, got {type(output).__name__}.")


def detach_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(detach_tree(item) for item in value)
    if isinstance(value, list):
        return [detach_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: detach_tree(item) for key, item in value.items()}
    return value


def local_output_loss(
    *,
    teacher_output: torch.Tensor,
    student_output: torch.Tensor,
    attention_mask: torch.Tensor | None,
    prefix: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = local_valid_mask(attention_mask, teacher_output)
    teacher = teacher_output.float()
    student = student_output.float()
    diff = student - teacher
    valid_f = valid.to(dtype=teacher.dtype).unsqueeze(-1)
    diff2_sum = (diff.pow(2) * valid_f).sum()
    teacher2_sum = (teacher.pow(2) * valid_f).sum().clamp_min(1e-8)
    token_count = valid_f.sum().clamp_min(1.0)
    hidden = max(int(teacher.shape[-1]), 1)
    mse_sum = diff2_sum / float(hidden)
    nmse = diff2_sum / teacher2_sum
    return nmse, {
        f"{prefix}_local_mse_sum": float(mse_sum.detach().item()),
        f"{prefix}_local_nmse_sum": float(nmse.detach().item() * token_count.detach().item()),
        f"{prefix}_local_token_count": float(token_count.detach().item()),
    }


class LocalOutputTotals:
    def __init__(self) -> None:
        self.diff2_sum = 0.0
        self.teacher2_sum = 0.0
        self.student2_sum = 0.0
        self.dot_sum = 0.0
        self.token_count = 0.0
        self.hidden = 1

    def add(
        self,
        *,
        teacher_output: torch.Tensor,
        student_output: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> None:
        valid = local_valid_mask(attention_mask, teacher_output)
        teacher = teacher_output.float()
        student = student_output.float()
        diff = student - teacher
        valid_f = valid.to(dtype=teacher.dtype).unsqueeze(-1)
        self.diff2_sum += float((diff.pow(2) * valid_f).sum().item())
        self.teacher2_sum += float((teacher.pow(2) * valid_f).sum().item())
        self.student2_sum += float((student.pow(2) * valid_f).sum().item())
        self.dot_sum += float((teacher * student * valid_f).sum().item())
        self.token_count += float(valid_f.sum().item())
        self.hidden = max(int(teacher.shape[-1]), 1)

    def to_metrics(self, *, prefix: str) -> dict[str, float]:
        denom = max(self.teacher2_sum, 1e-12)
        mse = self.diff2_sum / max(self.token_count * float(self.hidden), 1.0)
        nmse = self.diff2_sum / denom
        rel_rms = nmse ** 0.5
        cosine = self.dot_sum / max((self.teacher2_sum * self.student2_sum) ** 0.5, 1e-12)
        teacher_rms = (self.teacher2_sum / max(self.token_count * float(self.hidden), 1.0)) ** 0.5
        student_rms = (self.student2_sum / max(self.token_count * float(self.hidden), 1.0)) ** 0.5
        return {
            f"{prefix}_local_mse": mse,
            f"{prefix}_local_nmse": nmse,
            f"{prefix}_local_rel_rms": rel_rms,
            f"{prefix}_local_cosine": cosine,
            f"{prefix}_local_teacher_rms": teacher_rms,
            f"{prefix}_local_student_rms": student_rms,
            f"{prefix}_local_token_count": self.token_count,
        }


def local_valid_mask(attention_mask: torch.Tensor | None, reference: torch.Tensor) -> torch.Tensor:
    if attention_mask is None:
        return torch.ones(reference.shape[:-1], device=reference.device, dtype=torch.bool)
    return attention_mask.to(device=reference.device, dtype=torch.bool)


@torch.no_grad()
def evaluate_with_modes(
    model: torch.nn.Module,
    *,
    wrappers_dense: list[Any],
    wrappers_hard: list[Any],
    wrappers_soft: list[Any],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    max_sequences: int,
    current_mode: str = "hard",
) -> dict[str, float]:
    eval_cfg = cfg.get("eval", {})
    micro_batch_size = int(eval_cfg.get("micro_batch_size", 1))
    temperature = float(cfg.get("training", {}).get("teacher_temperature", 2.0))
    total_kl = 0.0
    total_ce = 0.0
    total_tokens = 0.0
    total_top1 = 0.0

    limit = min(max_sequences, len(val_batches))
    for start in range(0, limit, micro_batch_size):
        items = val_batches[start : start + micro_batch_size]
        batch = collate_token_batches(items, tokenizer=tokenizer, device=device)
        set_mask_mode(wrappers_dense, "dense")
        teacher_logits = model_forward(model, batch).logits

        set_mask_mode(wrappers_hard, "hard")
        set_gumbel_scale(wrappers_soft, 0.0)
        set_mask_mode(wrappers_soft, current_mode)
        student_logits = model_forward(model, batch).logits

        _loss, token_count, kl_sum = teacher_kl_loss(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            attention_mask=batch.get("attention_mask"),
            temperature=temperature,
        )
        ce_sum = student_ce_sum(
            student_logits=student_logits,
            labels=batch["labels"],
            attention_mask=batch.get("attention_mask"),
        )
        top1_sum = top1_agreement_sum(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            attention_mask=batch.get("attention_mask"),
        )
        total_kl += float(kl_sum)
        total_ce += float(ce_sum)
        total_tokens += float(token_count)
        total_top1 += float(top1_sum)

    avg_kl = total_kl / max(total_tokens, 1.0)
    avg_ce = total_ce / max(total_tokens, 1.0)
    return {
        "val_hard_kl": avg_kl,
        "val_hard_ce": avg_ce,
        "val_hard_ppl": safe_exp(avg_ce),
        "val_hard_top1_agreement": total_top1 / max(total_tokens, 1.0),
        "val_hard_token_count": total_tokens,
        "val_hard_sequence_count": float(limit),
    }


def student_ce_sum(
    *,
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> float:
    logits = student_logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:].to(torch.long)
    valid = shifted_valid_mask(attention_mask, student_logits.device)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        shifted_labels.reshape(-1),
        reduction="none",
    ).reshape_as(shifted_labels)
    valid_f = valid.to(dtype=loss.dtype)
    return float((loss * valid_f).sum().detach().item())


def candidate_diagnostics(wrappers: list[CandidateSwapMaskedLinear], *, tau: float) -> dict[str, float]:
    weighted: dict[str, float] = {}
    total = 0
    for wrapper in wrappers:
        diag = wrapper.diagnostics(tau=tau)
        weight = wrapper.mask_logits.numel()
        total += weight
        for key, value in diag.items():
            weighted[key] = weighted.get(key, 0.0) + float(value) * weight
    return {key: value / max(total, 1) for key, value in weighted.items()}


@torch.no_grad()
def mirror_update_candidate_logits(
    wrappers: list[CandidateSwapMaskedLinear],
    *,
    tau: float,
    eta: float,
    eps: float,
    normalize: str,
    clamp_abs: float,
) -> dict[str, float]:
    total = 0
    weighted_update_rms = 0.0
    weighted_gain_std = 0.0
    weighted_gain_abs = 0.0
    mode = normalize.lower()
    for wrapper in wrappers:
        grad = wrapper.mask_logits.grad
        if grad is None:
            continue
        logits = wrapper.mask_logits.detach().float()
        probs = torch.softmax(logits / max(float(tau), 1e-6), dim=-1).clamp_min(float(eps))
        gain = -max(float(tau), 1e-6) * grad.detach().float() / probs
        gain = gain - gain.mean(dim=-1, keepdim=True)
        if mode in {"std", "zscore", "normalized", "normalize"}:
            gain = gain / gain.std(dim=-1, keepdim=True, unbiased=False).clamp_min(float(eps))
        elif mode in {"max", "maxabs"}:
            gain = gain / gain.abs().amax(dim=-1, keepdim=True).clamp_min(float(eps))
        elif mode in {"none", "raw"}:
            pass
        else:
            raise ValueError(f"Unsupported mirror_normalize mode: {normalize!r}")
        update = float(eta) * gain
        wrapper.mask_logits.add_(update.to(device=wrapper.mask_logits.device, dtype=wrapper.mask_logits.dtype))
        wrapper.cleanup_logits(clamp_abs=clamp_abs)

        weight = int(wrapper.mask_logits.numel())
        total += weight
        weighted_update_rms += float(update.pow(2).mean().sqrt().item()) * weight
        weighted_gain_std += float(gain.std(unbiased=False).item()) * weight
        weighted_gain_abs += float(gain.abs().mean().item()) * weight
    denom = max(total, 1)
    return {
        "mirror_eta": float(eta),
        "mirror_update_rms": weighted_update_rms / denom,
        "mirror_gain_std": weighted_gain_std / denom,
        "mirror_gain_abs_mean": weighted_gain_abs / denom,
    }


def clone_logits(wrappers: list[CandidateSwapMaskedLinear]) -> dict[str, torch.Tensor]:
    return {wrapper.name: wrapper.mask_logits.detach().clone() for wrapper in wrappers}


def clone_d_transform(d_transform: DTransformState | None) -> torch.Tensor | None:
    if d_transform is None:
        return None
    return d_transform.log_d().detach().clone()


@torch.no_grad()
def restore_candidate_logits(
    wrappers: list[CandidateSwapMaskedLinear],
    logits_by_name: dict[str, torch.Tensor],
) -> None:
    for wrapper in wrappers:
        wrapper.mask_logits.data.copy_(logits_by_name[wrapper.name].to(wrapper.mask_logits.device))


@torch.no_grad()
def restore_d_transform(d_transform: DTransformState | None, log_d: torch.Tensor | None) -> None:
    if d_transform is None or log_d is None:
        return
    d_transform.restore_log_d(log_d)


@torch.no_grad()
def d_transform_diagnostics(d_transform: DTransformState | None) -> dict[str, float]:
    if d_transform is None:
        return {}
    scale = d_transform.scale().detach().float()
    quantiles = torch.quantile(
        scale,
        torch.tensor([0.05, 0.50, 0.95], dtype=scale.dtype, device=scale.device),
    )
    return {
        "d_transform_scale_min": float(scale.min().item()),
        "d_transform_scale_p05": float(quantiles[0].item()),
        "d_transform_scale_p50": float(quantiles[1].item()),
        "d_transform_scale_p95": float(quantiles[2].item()),
        "d_transform_scale_max": float(scale.max().item()),
        "d_transform_log_abs_mean": float(d_transform.log_d().detach().float().abs().mean().item()),
    }


def freeze_current_layer(
    model: torch.nn.Module,
    current: list[CandidateSwapMaskedLinear],
) -> list[FixedMaskedLinear]:
    fixed: list[FixedMaskedLinear] = []
    for wrapper in current:
        mask = wrapper.hard_mask_grouped().detach()
        row_scale = wrapper.current_row_scale()
        input_scale = wrapper.current_input_scale()
        fixed_wrapper = FixedMaskedLinear(
            name=wrapper.name,
            linear=wrapper.linear,
            mask_grouped=mask,
            row_scale=row_scale,
            input_scale=input_scale,
        )
        replace_module(model, wrapper.name, fixed_wrapper)
        fixed.append(fixed_wrapper)
    return fixed


def strip_tensors(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if not isinstance(value, dict) and not torch.is_tensor(value)
    }


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def save_fixed_masks(run_dir: Path, wrappers_by_name: dict[str, FixedMaskedLinear]) -> None:
    mask_indices = {
        name: wrapper.export_mask_indices().cpu()
        for name, wrapper in sorted(wrappers_by_name.items())
    }
    save_file(mask_indices, str(run_dir / "best_mask_indices.safetensors"))


def save_fixed_scales(run_dir: Path, wrappers_by_name: dict[str, FixedMaskedLinear]) -> None:
    tensors: dict[str, torch.Tensor] = {}
    for name, wrapper in sorted(wrappers_by_name.items()):
        if wrapper.row_scale.numel() > 0:
            tensors[f"{name}.row_scale"] = wrapper.row_scale.detach().cpu()
        if wrapper.input_scale.numel() > 0:
            tensors[f"{name}.input_scale"] = wrapper.input_scale.detach().cpu()
    if tensors:
        save_file(tensors, str(run_dir / "d_transform_scales.safetensors"))


def write_summary(
    path: Path,
    *,
    cfg: dict[str, Any],
    final: dict[str, float],
    best_per_layer: dict[str, Any],
) -> None:
    target = ", ".join(cfg.get("target", {}).get("include_patterns") or [])
    lines = [
        "# MaskShift blockwise 4:8 result",
        "",
        f"- Target patterns: `{target}`",
        f"- Layers trained: `{len(best_per_layer)}`",
        "",
        "| row | KL | PPL | top1 |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| final | {final['val_hard_kl']:.6f} | {final['val_hard_ppl']:.4f} | "
            f"{final['val_hard_top1_agreement']:.4f} |"
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
