# coding=utf-8
"""Expensive tensor-only EOQ quality oracle.

This module is intentionally separate from ``eoq_joint1_core``.  It is a
research oracle for asking whether a better local 4:8+w4 solution exists, not a
production backend.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch

from ._pcg_hvp_helpers import resolve_preconditioner_inv
from .eoq_joint1_core import (
    BACKEND_NAME,
    EOQJoint1TensorResult,
    _discrete_polish,
    _exact_delta_full,
    _expand_group_values,
    _h_loss,
    _initial_scales,
    _initial_subset_logits,
    _max_nonzero_code,
    _nearest_nonzero_codes,
    _normalized_loss,
    _objective_loss,
    _pcg_delta,
    _quantize_nonzero,
    _scale_refit,
    _subset_hard_mask,
    _subset_patterns,
    _ste_nonzero_codes,
    initial_keep_mask,
    prepare_weight_and_hessian,
)


QUALITY_BACKEND_NAME = "eoq_quality"


@dataclass(frozen=True)
class EOQQualityConfig:
    steps: int = 160
    objective: str = "h_loss"
    lr_mask: float = 0.03
    lr_scale: float = 0.01
    lr_gamma: float = 0.003
    train_scales: bool = True
    use_adaround: bool = True
    train_pcg_iters: int = 32
    final_pcg_iters: int = 128
    pcg_preconditioner: str = "jacobi"
    row_batch_size: int = 0
    scale_refit_sweeps: int = 8
    init_logit_gap: float = 6.0
    logit_noise: float = 0.001
    gamma_noise: float = 0.0
    tau_mask_start: float = 1.0
    tau_mask_end: float = 0.05
    tau_code_start: float = 0.30
    tau_code_end: float = 0.05
    trace_interval: int = 20
    top_c: int = 5
    grad_clip: float = 1.0
    local_kl_temperature: float = 1.0
    local_kl_batch_tokens: int = 256
    mixed_h_loss_weight: float = 1.0
    mixed_local_kl_weight: float = 1.0
    discrete_polish_mode: str = "none"
    discrete_polish_rounds: int = 0
    discrete_polish_budget_frac: float = 0.001
    discrete_polish_accept: bool = True


def run_eoq_quality_tensors(
    *,
    weight: torch.Tensor,
    hessian: torch.Tensor,
    scaler_row: torch.Tensor,
    backend_config: Any,
    quality_config: dict[str, Any] | None,
    group_size: int,
    bits: int = 4,
    percdamp: float = 0.01,
    sparsity_ratio: float = 0.5,
    prune_n: int = 4,
    prune_m: int = 8,
    prune_score_mode: str = "schur",
    ria_alpha: float = 0.5,
    compute_exact_baseline: bool = True,
    progress_label: str = "unknown",
    debug_sync: bool = False,
    local_output_inputs: torch.Tensor | None = None,
) -> EOQJoint1TensorResult:
    if int(bits) != 4:
        raise ValueError(f"EOQ quality oracle currently supports only W4, got W{bits}")
    if int(prune_n) != 4 or int(prune_m) != 8:
        raise ValueError("EOQ quality oracle currently supports only 4:8 masks")
    cfg = _resolve_quality_config(quality_config)
    objective = str(cfg.objective).lower()
    if objective not in {"h_loss", "local_kl", "mixed"}:
        raise ValueError(f"Unsupported EOQ quality objective: {cfg.objective!r}")
    started = time.perf_counter()
    W, H, _qep_cross, prep_stats = prepare_weight_and_hessian(
        weight,
        hessian,
        percdamp=percdamp,
        qep_cross=None,
    )
    rows, columns = W.shape
    reference_zero_loss = float(_h_loss(W, torch.zeros_like(W), H).item())
    preconditioner_inv = resolve_preconditioner_inv(H, cfg.pcg_preconditioner)
    local_inputs = _prepare_local_output_inputs(local_output_inputs, W) if objective != "h_loss" else None
    if objective != "h_loss" and local_inputs is None:
        raise ValueError(f"EOQ quality objective={objective!r} requires local_output_inputs.")

    mask_start = time.perf_counter()
    initial_mask = initial_keep_mask(
        W,
        H,
        scaler_row.detach().to(device=W.device, dtype=W.dtype),
        sparsity_ratio=float(sparsity_ratio),
        prune_n=int(prune_n),
        prune_m=int(prune_m),
        prune_score_mode=str(prune_score_mode),
        ria_alpha=float(ria_alpha),
    )
    mask_s = time.perf_counter() - mask_start

    initial_start = time.perf_counter()
    initial_delta = _pcg_delta(
        W,
        H,
        initial_mask,
        pcg_iters=int(getattr(backend_config, "pcg_iters", cfg.train_pcg_iters)),
        preconditioner_inv=preconditioner_inv,
        row_batch_size=max(1, int(getattr(backend_config, "row_batch_size", rows))),
    )
    _initial_q, initial_codes, initial_scales, initial_loss = _evaluate_hard_quality(
        W,
        H,
        initial_mask,
        initial_delta,
        _initial_scales(W + initial_delta, initial_mask, group_size, bits=bits),
        None,
        group_size,
        bits=bits,
        scale_refit_sweeps=cfg.scale_refit_sweeps,
    )
    initial_s = time.perf_counter() - initial_start

    exact_s = 0.0
    initial_exact_loss = None
    if compute_exact_baseline:
        exact_start = time.perf_counter()
        exact_delta = _exact_delta_full(W, H, initial_mask, progress_label=progress_label)
        _exact_q, _exact_codes, _exact_scales, initial_exact_loss = _evaluate_hard_quality(
            W,
            H,
            initial_mask,
            exact_delta,
            _initial_scales(W + exact_delta, initial_mask, group_size, bits=bits),
            None,
            group_size,
            bits=bits,
            scale_refit_sweeps=cfg.scale_refit_sweeps,
        )
        exact_s = time.perf_counter() - exact_start
        del exact_delta, _exact_q, _exact_codes, _exact_scales

    patterns = _subset_patterns(W.device, W.dtype)
    logits = torch.nn.Parameter(_initial_subset_logits(initial_mask, gap=cfg.init_logit_gap))
    if cfg.logit_noise > 0:
        with torch.no_grad():
            logits.add_(cfg.logit_noise * torch.randn_like(logits))
    log_scales_tensor = initial_scales.clamp_min(1e-8).log()
    log_scales = (
        torch.nn.Parameter(log_scales_tensor)
        if cfg.train_scales
        else log_scales_tensor.detach()
    )
    params: list[dict[str, Any]] = [{"params": [logits], "lr": cfg.lr_mask}]
    if cfg.train_scales:
        params.append({"params": [log_scales], "lr": cfg.lr_scale})
    gamma = None
    if cfg.use_adaround:
        gamma = torch.nn.Parameter(torch.zeros_like(W))
        if cfg.gamma_noise > 0:
            with torch.no_grad():
                gamma.add_(cfg.gamma_noise * torch.randn_like(gamma))
        params.append({"params": [gamma], "lr": cfg.lr_gamma})
    optimizer = torch.optim.Adam(params)

    checkpoints: list[dict[str, Any]] = []
    loss_trace: list[dict[str, float]] = []
    train_start = time.perf_counter()
    for step in range(max(0, cfg.steps)):
        optimizer.zero_grad(set_to_none=True)
        tau_m = _linear_schedule(cfg.tau_mask_start, cfg.tau_mask_end, step, cfg.steps)
        tau_q = _linear_schedule(cfg.tau_code_start, cfg.tau_code_end, step, cfg.steps)
        train_loss = _quality_backward_objective(
            W,
            H,
            logits,
            log_scales,
            gamma,
            patterns,
            group_size,
            objective=objective,
            local_inputs=local_inputs,
            reference_zero_loss=reference_zero_loss,
            tau_mask=tau_m,
            tau_code=tau_q,
            bits=bits,
            pcg_iters=int(cfg.train_pcg_iters),
            preconditioner_inv=preconditioner_inv,
            row_batch_size=int(cfg.row_batch_size),
            local_kl_temperature=cfg.local_kl_temperature,
            local_kl_batch_tokens=cfg.local_kl_batch_tokens,
            mixed_h_loss_weight=cfg.mixed_h_loss_weight,
            mixed_local_kl_weight=cfg.mixed_local_kl_weight,
        )
        mask_grad_norm = _grad_norm(logits.grad)
        scale_grad_norm = _grad_norm(getattr(log_scales, "grad", None))
        gamma_grad_norm = _grad_norm(gamma.grad if gamma is not None else None)
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [param for group in params for param in group["params"]],
                cfg.grad_clip,
            )
        optimizer.step()
        with torch.no_grad():
            log_scales.clamp_(min=math.log(1e-8), max=math.log(1e4))
        should_trace = (
            cfg.trace_interval > 0
            and (step == cfg.steps - 1 or step % cfg.trace_interval == 0)
        )
        if should_trace:
            checkpoint = _snapshot_checkpoint(
                step=step,
                train_loss=float(train_loss),
                tau_mask=tau_m,
                tau_code=tau_q,
                hard_mask=_subset_hard_mask(logits.detach(), patterns).detach(),
                log_scales=log_scales.detach(),
                gamma=gamma.detach() if gamma is not None else None,
                mask_grad_norm=mask_grad_norm,
                scale_grad_norm=scale_grad_norm,
                gamma_grad_norm=gamma_grad_norm,
            )
            eval_row = _finalize_quality_checkpoint(
                W,
                H,
                checkpoint,
                group_size,
                bits=bits,
                pcg_iters=cfg.final_pcg_iters,
                preconditioner_inv=preconditioner_inv,
                row_batch_size=max(1, cfg.row_batch_size or rows),
                scale_refit_sweeps=cfg.scale_refit_sweeps,
                objective=objective,
                local_inputs=local_inputs,
                reference_zero_loss=reference_zero_loss,
                local_kl_temperature=cfg.local_kl_temperature,
                local_kl_batch_tokens=cfg.local_kl_batch_tokens,
                mixed_h_loss_weight=cfg.mixed_h_loss_weight,
                mixed_local_kl_weight=cfg.mixed_local_kl_weight,
            )
            checkpoint.update(
                {
                    "hard_loss": eval_row["loss"],
                    "hard_loss_norm": _normalized_loss(eval_row["loss"], reference_zero_loss),
                    "hard_objective_loss": eval_row["objective_loss"],
                    "hard_local_kl": eval_row["local_kl_loss"],
                    "pcg_residual": eval_row["pcg_residual"],
                }
            )
            checkpoints.append(checkpoint)
            checkpoints = sorted(checkpoints, key=lambda item: float(item["hard_objective_loss"]))[
                : max(1, cfg.top_c)
            ]
            loss_trace.append(
                {
                    "step": float(step),
                    "batch_loss": float(train_loss),
                    "tau_mask": tau_m,
                    "tau_code": tau_q,
                    "hard_loss": float(eval_row["loss"]),
                    "hard_loss_norm": _normalized_loss(eval_row["loss"], reference_zero_loss),
                    "hard_objective_loss": float(eval_row["objective_loss"]),
                    "hard_local_kl": (
                        None
                        if eval_row["local_kl_loss"] is None
                        else float(eval_row["local_kl_loss"])
                    ),
                }
            )
            del eval_row
    train_s = time.perf_counter() - train_start

    if not checkpoints:
        with torch.no_grad():
            hard_mask = _subset_hard_mask(logits.detach(), patterns).bool()
            checkpoints.append(
                _snapshot_checkpoint(
                    step=max(0, cfg.steps - 1),
                    train_loss=float("nan"),
                    tau_mask=cfg.tau_mask_end,
                    tau_code=cfg.tau_code_end,
                    hard_mask=hard_mask,
                    log_scales=log_scales.detach(),
                    gamma=gamma.detach() if gamma is not None else None,
                    mask_grad_norm=0.0,
                    scale_grad_norm=0.0,
                    gamma_grad_norm=0.0,
                )
            )

    final_start = time.perf_counter()
    finalist_rows = []
    for rank, checkpoint in enumerate(checkpoints):
        row = _finalize_quality_checkpoint(
            W,
            H,
            checkpoint,
            group_size,
            bits=bits,
            pcg_iters=cfg.final_pcg_iters,
            preconditioner_inv=preconditioner_inv,
            row_batch_size=max(1, cfg.row_batch_size or rows),
            scale_refit_sweeps=cfg.scale_refit_sweeps,
            objective=objective,
            local_inputs=local_inputs,
            reference_zero_loss=reference_zero_loss,
            local_kl_temperature=cfg.local_kl_temperature,
            local_kl_batch_tokens=cfg.local_kl_batch_tokens,
            mixed_h_loss_weight=cfg.mixed_h_loss_weight,
            mixed_local_kl_weight=cfg.mixed_local_kl_weight,
        )
        row["rank"] = rank
        finalist_rows.append(row)
    best_row = min(finalist_rows, key=lambda item: float(item["objective_loss"]))
    final_s = time.perf_counter() - final_start
    best_checkpoint = checkpoints[int(best_row["rank"])]

    discrete_s = 0.0
    discrete_stats: dict[str, float | int | str] = {
        "discrete_polish_mode": cfg.discrete_polish_mode,
        "discrete_polish_rounds": cfg.discrete_polish_rounds,
        "discrete_polish_budget_frac": cfg.discrete_polish_budget_frac,
    }
    final_mask = best_row["mask"]
    final_delta = best_row["delta"]
    final_quantized = best_row["quantized"]
    final_codes = best_row["codes"]
    final_scales = best_row["scales"]
    final_loss = float(best_row["loss"])
    if cfg.discrete_polish_mode != "none" and cfg.discrete_polish_rounds > 0:
        discrete_start = time.perf_counter()
        (
            final_mask,
            final_quantized,
            final_codes,
            final_scales,
            final_loss,
            discrete_polish_stats,
        ) = _discrete_polish(
            W,
            H,
            final_mask,
            final_delta,
            final_quantized,
            final_codes,
            final_scales,
            group_size,
            mode=cfg.discrete_polish_mode,
            rounds=cfg.discrete_polish_rounds,
            row_batch_size=max(1, cfg.row_batch_size or rows),
            budget_frac=cfg.discrete_polish_budget_frac,
            scale_refit_sweeps=cfg.scale_refit_sweeps,
            support_target_mode="postquant_block8",
            accept_if_improves=cfg.discrete_polish_accept,
            bits=bits,
        )
        discrete_stats.update(discrete_polish_stats)
        discrete_s = time.perf_counter() - discrete_start

    final_zero_count = int((final_quantized == 0).sum().item())
    params_count = int(final_quantized.numel())
    active_zero_count = int((final_codes[final_mask] == 0).sum().item())
    initial_active = initial_mask.bool()
    initial_code_values = initial_codes[initial_active]
    final_code_values = final_codes[final_mask]
    same_active = final_mask & initial_mask
    code_change_rate = None
    if bool(same_active.any().item()):
        code_change_rate = float((final_codes[same_active] != initial_codes[same_active]).float().mean().item())
    exact_gap = None if initial_exact_loss is None else float(initial_loss - initial_exact_loss)
    final_pcg_residual = _pcg_residual_ratio(W, H, final_mask, final_delta)
    stats: dict[str, Any] = {
        "backend": QUALITY_BACKEND_NAME,
        "source_backend": BACKEND_NAME,
        "strict_nonzero_symmetric": True,
        "nonzero_code_bits": int(bits),
        "qep_alpha": 0.0,
        "qep_enabled": False,
        "loss_reference_zero": reference_zero_loss,
        "loss_initial_pcg_nonzero_refit": float(initial_loss),
        "loss_initial_exact_nonzero_refit": initial_exact_loss,
        "loss_eoq_pcg_final": float(final_loss),
        "loss_initial_pcg_nonzero_refit_norm": _normalized_loss(initial_loss, reference_zero_loss),
        "loss_initial_exact_nonzero_refit_norm": _normalized_loss(initial_exact_loss, reference_zero_loss),
        "loss_eoq_pcg_final_norm": _normalized_loss(final_loss, reference_zero_loss),
        "relative_gain_vs_initial_pcg": (float(initial_loss) - float(final_loss))
        / max(float(initial_loss), torch.finfo(torch.float32).eps),
        "exact_gap_initial": exact_gap,
        "fraction_mask_changed": float((final_mask != initial_mask).float().mean().item()),
        "effective_sparsity": float(final_zero_count / max(params_count, 1)),
        "active_zero_count": active_zero_count,
        "pcg_iters": int(cfg.final_pcg_iters),
        "pcg_preconditioner": cfg.pcg_preconditioner,
        "objective": "quality_oracle",
        "quality_objective": objective,
        "quality_objective_loss_final": float(best_row["objective_loss"]),
        "quality_local_kl_final": (
            None if best_row["local_kl_loss"] is None else float(best_row["local_kl_loss"])
        ),
        "quality_local_kl_tokens": 0 if local_inputs is None else int(local_inputs.shape[0]),
        "quality_local_kl_temperature": float(cfg.local_kl_temperature),
        "quality_local_kl_batch_tokens": int(cfg.local_kl_batch_tokens),
        "quality_mixed_h_loss_weight": float(cfg.mixed_h_loss_weight),
        "quality_mixed_local_kl_weight": float(cfg.mixed_local_kl_weight),
        "mask_parameterization": "subset70",
        "subset_temperature": None,
        "eoq_steps": int(cfg.steps),
        "row_batch_size": int(cfg.row_batch_size),
        "scale_refit_sweeps": int(cfg.scale_refit_sweeps),
        "loss_trace": loss_trace,
        "mask_trace": _quality_trace(
            checkpoints,
            initial_loss=initial_loss,
            reference_zero_loss=reference_zero_loss,
        ),
        "quality_use_adaround": bool(cfg.use_adaround),
        "quality_train_scales": bool(cfg.train_scales),
        "quality_top_c": int(cfg.top_c),
        "quality_selected_rank": int(best_row["rank"]),
        "quality_finalists": _finalist_stats(finalist_rows, reference_zero_loss),
        "quality_code_change_rate_same_active": code_change_rate,
        "quality_fraction_abs_code_eq_1": _code_abs_frac(final_code_values, 1),
        "quality_fraction_abs_code_eq_max": _code_abs_frac(final_code_values, _max_nonzero_code(bits)),
        "quality_initial_fraction_abs_code_eq_1": _code_abs_frac(initial_code_values, 1),
        "quality_initial_fraction_abs_code_eq_max": _code_abs_frac(
            initial_code_values,
            _max_nonzero_code(bits),
        ),
        "quality_pcg_residual_final": float(final_pcg_residual),
        "best_step": int(best_checkpoint["step"]),
        "best_trace_step": int(best_checkpoint["step"]),
        "best_trace_hard_loss_norm": _normalized_loss(final_loss, reference_zero_loss),
        "finalize_best_trace": True,
        "finalized_from_best_trace": True,
        "prepare": prep_stats,
        "timing": {
            "mask_init_s": mask_s,
            "initial_pcg_s": initial_s,
            "initial_exact_s": exact_s,
            "train_s": train_s,
            "final_pcg_refit_s": final_s,
            "postquant_polish_s": 0.0,
            "discrete_polish_s": discrete_s,
            "total_s": time.perf_counter() - started,
        },
        **discrete_stats,
    }
    if debug_sync and W.is_cuda:
        torch.cuda.synchronize()
    return EOQJoint1TensorResult(weight=final_quantized, stats=stats)


def _resolve_quality_config(raw: dict[str, Any] | None) -> EOQQualityConfig:
    raw = dict(raw or {})
    aliases = {
        "quality_objective": "objective",
        "quality_steps": "steps",
        "quality_lr_mask": "lr_mask",
        "quality_lr_scale": "lr_scale",
        "quality_lr_gamma": "lr_gamma",
        "quality_train_scales": "train_scales",
        "quality_use_adaround": "use_adaround",
        "quality_train_pcg_iters": "train_pcg_iters",
        "quality_final_pcg_iters": "final_pcg_iters",
        "quality_pcg_preconditioner": "pcg_preconditioner",
        "quality_row_batch_size": "row_batch_size",
        "quality_scale_refit_sweeps": "scale_refit_sweeps",
        "quality_init_logit_gap": "init_logit_gap",
        "quality_logit_noise": "logit_noise",
        "quality_gamma_noise": "gamma_noise",
        "quality_tau_mask_start": "tau_mask_start",
        "quality_tau_mask_end": "tau_mask_end",
        "quality_tau_code_start": "tau_code_start",
        "quality_tau_code_end": "tau_code_end",
        "quality_trace_interval": "trace_interval",
        "quality_top_c": "top_c",
        "quality_grad_clip": "grad_clip",
        "quality_local_kl_temperature": "local_kl_temperature",
        "quality_local_kl_batch_tokens": "local_kl_batch_tokens",
        "quality_mixed_h_loss_weight": "mixed_h_loss_weight",
        "quality_mixed_local_kl_weight": "mixed_local_kl_weight",
        "quality_discrete_polish_mode": "discrete_polish_mode",
        "quality_discrete_polish_rounds": "discrete_polish_rounds",
        "quality_discrete_polish_budget_frac": "discrete_polish_budget_frac",
        "quality_discrete_polish_accept": "discrete_polish_accept",
    }
    normalized: dict[str, Any] = {}
    for key, value in raw.items():
        normalized[aliases.get(key, key)] = value
    known = set(EOQQualityConfig.__dataclass_fields__)
    unknown = sorted(set(normalized) - known)
    if unknown:
        raise ValueError(f"Unknown EOQ quality config keys: {unknown}")
    return EOQQualityConfig(**normalized)


def _subset70_ste_mask(
    logits: torch.Tensor,
    patterns: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits / max(float(temperature), 1e-6), dim=-1)
    soft = torch.matmul(probs, patterns).reshape(logits.shape[0], logits.shape[1] * 8)
    hard = _subset_hard_mask(logits, patterns).to(dtype=soft.dtype)
    return hard + soft - soft.detach(), hard.bool()


def _prepare_local_output_inputs(
    inputs: torch.Tensor | None,
    reference: torch.Tensor,
) -> torch.Tensor | None:
    if inputs is None:
        return None
    if inputs.ndim != 2:
        raise ValueError(f"local_output_inputs must be 2D, got shape={tuple(inputs.shape)}")
    if int(inputs.shape[1]) != int(reference.shape[1]):
        raise ValueError(
            "local_output_inputs feature dimension does not match weight columns: "
            f"{inputs.shape[1]} vs {reference.shape[1]}"
        )
    return inputs.detach().to(device=reference.device, dtype=reference.dtype).contiguous()


def _quality_backward_objective(
    W: torch.Tensor,
    H: torch.Tensor,
    logits: torch.nn.Parameter,
    log_scales: torch.Tensor,
    gamma: torch.nn.Parameter | None,
    patterns: torch.Tensor,
    group_size: int,
    *,
    objective: str,
    local_inputs: torch.Tensor | None,
    reference_zero_loss: float,
    tau_mask: float,
    tau_code: float,
    bits: int,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
    row_batch_size: int,
    local_kl_temperature: float,
    local_kl_batch_tokens: int,
    mixed_h_loss_weight: float,
    mixed_local_kl_weight: float,
) -> float:
    if objective == "h_loss":
        return _quality_backward_full_layer(
            W,
            H,
            logits,
            log_scales,
            gamma,
            patterns,
            group_size,
            tau_mask=tau_mask,
            tau_code=tau_code,
            bits=bits,
            pcg_iters=pcg_iters,
            preconditioner_inv=preconditioner_inv,
            row_batch_size=row_batch_size,
        )

    quantized = _quality_quantized_full_layer(
        W,
        H,
        logits,
        log_scales,
        gamma,
        patterns,
        group_size,
        tau_mask=tau_mask,
        tau_code=tau_code,
        bits=bits,
        pcg_iters=pcg_iters,
        preconditioner_inv=preconditioner_inv,
        row_batch_size=row_batch_size,
    )
    local_kl = _local_output_kl_loss(
        local_inputs,
        reference_weight=W,
        candidate_weight=quantized,
        temperature=local_kl_temperature,
        batch_tokens=local_kl_batch_tokens,
    )
    if objective == "local_kl":
        loss = local_kl
    else:
        h_loss_norm = _objective_loss(W, quantized, H) / max(float(reference_zero_loss), 1e-12)
        loss = float(mixed_h_loss_weight) * h_loss_norm + float(mixed_local_kl_weight) * local_kl
    loss.backward()
    return float(loss.detach().item())


def _quality_quantized_full_layer(
    W: torch.Tensor,
    H: torch.Tensor,
    logits: torch.Tensor,
    log_scales: torch.Tensor,
    gamma: torch.Tensor | None,
    patterns: torch.Tensor,
    group_size: int,
    *,
    tau_mask: float,
    tau_code: float,
    bits: int,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
    row_batch_size: int,
) -> torch.Tensor:
    rows = W.shape[0]
    batch_size = int(row_batch_size or rows)
    chunks = []
    for start in range(0, rows, max(1, batch_size)):
        end = min(start + max(1, batch_size), rows)
        row_slice = slice(start, end)
        mask, _hard_mask = _subset70_ste_mask(logits[row_slice], patterns, tau_mask)
        delta = _diff_pcg_delta_batch(
            W[row_slice],
            H,
            mask,
            pcg_iters=pcg_iters,
            preconditioner_inv=preconditioner_inv,
        )
        scales = _expand_group_values(log_scales[row_slice].exp(), group_size).clamp_min(1e-8)
        target = mask * (W[row_slice] + delta)
        u = target / scales
        if gamma is not None:
            u = u + torch.tanh(gamma[row_slice])
        codes = _ste_nonzero_codes(u, tau_code, bits=bits)
        chunks.append(mask * scales * codes)
    return torch.cat(chunks, dim=0)


def _local_output_kl_loss(
    inputs: torch.Tensor | None,
    *,
    reference_weight: torch.Tensor,
    candidate_weight: torch.Tensor,
    temperature: float,
    batch_tokens: int,
) -> torch.Tensor:
    if inputs is None:
        raise ValueError("local_output_inputs are required for local KL objective.")
    temperature = max(float(temperature), 1e-6)
    batch_tokens = max(1, int(batch_tokens))
    total = candidate_weight.new_zeros(())
    token_count = 0
    for start in range(0, int(inputs.shape[0]), batch_tokens):
        end = min(start + batch_tokens, int(inputs.shape[0]))
        x = inputs[start:end]
        with torch.no_grad():
            reference_logits = x.matmul(reference_weight.t())
            reference_probs = torch.nn.functional.softmax(
                reference_logits / temperature,
                dim=-1,
            )
        candidate_logits = x.matmul(candidate_weight.t())
        candidate_log_probs = torch.nn.functional.log_softmax(
            candidate_logits / temperature,
            dim=-1,
        )
        batch_kl = torch.nn.functional.kl_div(
            candidate_log_probs,
            reference_probs,
            reduction="batchmean",
        )
        total = total + batch_kl * float(end - start)
        token_count += int(end - start)
    return total / float(max(token_count, 1))


def _quality_backward_full_layer(
    W: torch.Tensor,
    H: torch.Tensor,
    logits: torch.nn.Parameter,
    log_scales: torch.Tensor,
    gamma: torch.nn.Parameter | None,
    patterns: torch.Tensor,
    group_size: int,
    *,
    tau_mask: float,
    tau_code: float,
    bits: int,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
    row_batch_size: int,
) -> float:
    rows = W.shape[0]
    batch_size = int(row_batch_size or rows)
    total_loss = 0.0
    for start in range(0, rows, max(1, batch_size)):
        end = min(start + max(1, batch_size), rows)
        row_slice = slice(start, end)
        mask, _hard_mask = _subset70_ste_mask(logits[row_slice], patterns, tau_mask)
        delta = _diff_pcg_delta_batch(
            W[row_slice],
            H,
            mask,
            pcg_iters=pcg_iters,
            preconditioner_inv=preconditioner_inv,
        )
        scales = _expand_group_values(log_scales[row_slice].exp(), group_size).clamp_min(1e-8)
        target = mask * (W[row_slice] + delta)
        u = target / scales
        if gamma is not None:
            u = u + torch.tanh(gamma[row_slice])
        codes = _ste_nonzero_codes(u, tau_code, bits=bits)
        quantized = mask * scales * codes
        chunk_loss = _objective_loss(W[row_slice], quantized, H)
        (chunk_loss / float(rows)).backward()
        total_loss += float(chunk_loss.detach().item())
    return total_loss


def _diff_pcg_delta(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    *,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
    row_batch_size: int,
) -> torch.Tensor:
    rows = W.shape[0]
    batch_size = int(row_batch_size or rows)
    if batch_size <= 0 or batch_size >= rows:
        return _diff_pcg_delta_batch(
            W,
            H,
            mask,
            pcg_iters=pcg_iters,
            preconditioner_inv=preconditioner_inv,
        )
    chunks = []
    for start in range(0, rows, batch_size):
        end = min(start + batch_size, rows)
        chunks.append(
            _diff_pcg_delta_batch(
                W[start:end],
                H,
                mask[start:end],
                pcg_iters=pcg_iters,
                preconditioner_inv=preconditioner_inv,
            )
        )
    return torch.cat(chunks, dim=0)


def _diff_pcg_delta_batch(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    *,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
) -> torch.Tensor:
    mask = mask.to(dtype=W.dtype)
    rhs = mask * (((1.0 - mask) * W).matmul(H))
    x = torch.zeros_like(rhs)
    r = rhs
    if preconditioner_inv is None:
        z = r
    else:
        z = r * preconditioner_inv.reshape(1, -1).to(device=W.device, dtype=W.dtype)
    p = z
    rz_old = (r * z).sum(dim=1, keepdim=True)
    eps = torch.finfo(W.dtype).eps
    for _ in range(max(0, int(pcg_iters))):
        Ap = mask * ((mask * p).matmul(H))
        denom = (p * Ap).sum(dim=1, keepdim=True).clamp_min(eps)
        alpha = rz_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        if preconditioner_inv is None:
            z = r
        else:
            z = r * preconditioner_inv.reshape(1, -1).to(device=W.device, dtype=W.dtype)
        rz_new = (r * z).sum(dim=1, keepdim=True)
        beta = rz_new / rz_old.clamp_min(eps)
        p = z + beta * p
        rz_old = rz_new
    return x * mask


@torch.no_grad()
def _evaluate_hard_quality(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
    scales: torch.Tensor,
    gamma: torch.Tensor | None,
    group_size: int,
    *,
    bits: int,
    scale_refit_sweeps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    target = mask.to(dtype=W.dtype) * (W + delta)
    expanded = _expand_group_values(scales, group_size).clamp_min(1e-8)
    u = target / expanded
    if gamma is not None:
        u = u + torch.tanh(gamma)
    codes = _nearest_nonzero_codes(u, bits=bits) * mask.to(dtype=W.dtype)
    scales, quantized = _scale_refit(
        W,
        H,
        mask,
        codes,
        scales,
        group_size,
        sweeps=scale_refit_sweeps,
    )
    loss = float(_objective_loss(W, quantized, H).item())
    return quantized, codes, scales, loss


@torch.no_grad()
def _finalize_quality_checkpoint(
    W: torch.Tensor,
    H: torch.Tensor,
    checkpoint: dict[str, Any],
    group_size: int,
    *,
    bits: int,
    pcg_iters: int,
    preconditioner_inv: torch.Tensor | None,
    row_batch_size: int,
    scale_refit_sweeps: int,
    objective: str,
    local_inputs: torch.Tensor | None,
    reference_zero_loss: float,
    local_kl_temperature: float,
    local_kl_batch_tokens: int,
    mixed_h_loss_weight: float,
    mixed_local_kl_weight: float,
) -> dict[str, Any]:
    mask = checkpoint["mask"].bool()
    scales = checkpoint["scales"].clone()
    gamma = checkpoint.get("gamma")
    delta = _pcg_delta(
        W,
        H,
        mask,
        pcg_iters=pcg_iters,
        preconditioner_inv=preconditioner_inv,
        row_batch_size=row_batch_size,
    )
    quantized, codes, scales, loss = _evaluate_hard_quality(
        W,
        H,
        mask,
        delta,
        scales,
        gamma,
        group_size,
        bits=bits,
        scale_refit_sweeps=scale_refit_sweeps,
    )
    local_kl_loss = None
    if objective != "h_loss":
        local_kl_loss = float(
            _local_output_kl_loss(
                local_inputs,
                reference_weight=W,
                candidate_weight=quantized,
                temperature=local_kl_temperature,
                batch_tokens=local_kl_batch_tokens,
            ).item()
        )
    if objective == "h_loss":
        objective_loss = float(loss)
    elif objective == "local_kl":
        objective_loss = float(local_kl_loss)
    else:
        objective_loss = (
            float(mixed_h_loss_weight) * _normalized_loss(float(loss), reference_zero_loss)
            + float(mixed_local_kl_weight) * float(local_kl_loss)
        )
    return {
        "mask": mask,
        "delta": delta,
        "quantized": quantized,
        "codes": codes,
        "scales": scales,
        "loss": loss,
        "objective_loss": float(objective_loss),
        "local_kl_loss": local_kl_loss,
        "pcg_residual": _pcg_residual_ratio(W, H, mask, delta),
        "step": int(checkpoint["step"]),
    }


def _snapshot_checkpoint(
    *,
    step: int,
    train_loss: float,
    tau_mask: float,
    tau_code: float,
    hard_mask: torch.Tensor,
    log_scales: torch.Tensor,
    gamma: torch.Tensor | None,
    mask_grad_norm: float,
    scale_grad_norm: float,
    gamma_grad_norm: float,
) -> dict[str, Any]:
    return {
        "step": int(step),
        "train_loss": float(train_loss),
        "tau_mask": float(tau_mask),
        "tau_code": float(tau_code),
        "mask": hard_mask.detach().bool().clone(),
        "scales": log_scales.detach().exp().clone(),
        "gamma": gamma.detach().clone() if gamma is not None else None,
        "mask_grad_norm": float(mask_grad_norm),
        "scale_grad_norm": float(scale_grad_norm),
        "gamma_grad_norm": float(gamma_grad_norm),
    }


@torch.no_grad()
def _pcg_residual_ratio(
    W: torch.Tensor,
    H: torch.Tensor,
    mask: torch.Tensor,
    delta: torch.Tensor,
) -> float:
    mask_f = mask.to(dtype=W.dtype)
    rhs = mask_f * (((1.0 - mask_f) * W).matmul(H))
    residual = mask_f * ((mask_f * delta).matmul(H)) - rhs
    return float(residual.norm().item() / max(float(rhs.norm().item()), 1e-12))


def _linear_schedule(start: float, end: float, step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return float(end)
    t = float(step) / float(total_steps - 1)
    return float(start) + (float(end) - float(start)) * t


def _grad_norm(grad: torch.Tensor | None) -> float:
    if grad is None:
        return 0.0
    return float(grad.detach().norm().item())


def _code_abs_frac(codes: torch.Tensor, value: int) -> float | None:
    if codes.numel() == 0:
        return None
    return float((codes.abs() == int(value)).float().mean().item())


def _quality_trace(
    checkpoints: list[dict[str, Any]],
    *,
    initial_loss: float,
    reference_zero_loss: float,
) -> list[dict[str, Any]]:
    rows = []
    previous = float(initial_loss)
    for checkpoint in sorted(checkpoints, key=lambda item: int(item["step"])):
        hard_loss = float(checkpoint.get("hard_loss", checkpoint.get("train_loss", initial_loss)))
        rows.append(
            {
                "step": int(checkpoint["step"]),
                "tau": float(checkpoint["tau_code"]),
                "tau_mask": float(checkpoint["tau_mask"]),
                "tau_code": float(checkpoint["tau_code"]),
                "soft_batch_loss": float(checkpoint["train_loss"]),
                "hard_loss": hard_loss,
                "hard_objective_loss": float(checkpoint.get("hard_objective_loss", hard_loss)),
                "hard_local_kl": checkpoint.get("hard_local_kl"),
                "hard_loss_norm": _normalized_loss(hard_loss, reference_zero_loss),
                "hard_gain_vs_initial_pcg": (float(initial_loss) - hard_loss)
                / max(float(initial_loss), 1e-12),
                "hard_gain_vs_prev_eval": (previous - hard_loss) / max(previous, 1e-12),
                "mask_grad_norm": float(checkpoint["mask_grad_norm"]),
                "scale_grad_norm": float(checkpoint["scale_grad_norm"]),
                "gamma_grad_norm": float(checkpoint["gamma_grad_norm"]),
                "mask_scale_grad_ratio": float(checkpoint["mask_grad_norm"])
                / max(float(checkpoint["scale_grad_norm"]), 1e-12),
                "visited_rows_frac": 1.0,
                "pcg_residual": float(checkpoint.get("pcg_residual", 0.0)),
            }
        )
        previous = hard_loss
    return rows


def _finalist_stats(rows: list[dict[str, Any]], reference_zero_loss: float) -> list[dict[str, Any]]:
    return [
        {
            "rank": int(row["rank"]),
            "step": int(row["step"]),
            "loss": float(row["loss"]),
            "loss_norm": _normalized_loss(float(row["loss"]), reference_zero_loss),
            "objective_loss": float(row.get("objective_loss", row["loss"])),
            "local_kl_loss": row.get("local_kl_loss"),
            "pcg_residual": float(row["pcg_residual"]),
        }
        for row in rows
    ]
