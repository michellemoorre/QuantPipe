# coding=utf-8
"""Experimental sparse-aware exact OBR backend.

This backend intentionally lives beside ``exact_quantopt`` instead of changing
its default behavior. It reuses the exact OBR math but changes the quantizer fit
and final quantization contract for structurally sparse weights:

* quantization parameters are fitted on kept, non-zero weights only;
* final dequantized weights are masked again so pruned positions stay exactly 0;
* asymmetric quantization is allowed through the configured quantizer.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import MethodType
from typing import Any

import torch

from . import exact_quantopt
from ._exact_quantizer_no_sync import install_no_sync_quantizer_methods


BACKEND_NAME = "experimental_sparse_quantopt"


def run_backend(wrapper, backend_config, **kwargs):
    del backend_config
    if bool(kwargs.get("obr_rtn", False)):
        raise NotImplementedError(
            "experimental_sparse_quantopt requires GPTQ final quantization; "
            "obr_rtn=True does not pass W_mask to the final quantizer."
        )

    stats: dict[str, Any] = {
        "quant_fit_mode": "kept_nonzero_only",
        "zero_preserve_final": True,
    }
    with (
        install_no_sync_quantizer_methods(wrapper.quantizer),
        _patched_sparse_find_params(wrapper.quantizer, stats),
        _patched_zero_preserving_final_quant(stats),
    ):
        result = exact_quantopt.optimal_brain_restoration_exact_quantopt(wrapper, **kwargs)
    wrapper.experimental_sparse_quantopt_stats = stats
    return result


@contextmanager
def _patched_sparse_find_params(quantizer, stats: dict[str, Any]):
    original = quantizer.find_params

    def _find_params(self, x):
        return _find_params_kept_nonzero_only(self, x, stats)

    quantizer.find_params = MethodType(_find_params, quantizer)
    try:
        yield
    finally:
        quantizer.find_params = original


@contextmanager
def _patched_zero_preserving_final_quant(stats: dict[str, Any]):
    original = exact_quantopt.apply_obr_gptq_quantization_no_sync

    def _apply_zero_preserving(W, quantizer, XTX, blocksize, W_mask, obr_alpha_final, quant_mode):
        q = original(W, quantizer, XTX, blocksize, W_mask, obr_alpha_final, quant_mode)
        mask = W_mask.bool()
        if mask.numel():
            pre_mask_nonzeros = int((q[~mask] != 0).sum().item())
            q = q * W_mask
            post_mask_nonzeros = int((q[~mask] != 0).sum().item())
            stats["final_pre_mask_nonzeros"] = stats.get("final_pre_mask_nonzeros", 0) + pre_mask_nonzeros
            stats["final_post_mask_nonzeros"] = (
                stats.get("final_post_mask_nonzeros", 0) + post_mask_nonzeros
            )
            stats["final_masked_positions"] = stats.get("final_masked_positions", 0) + int(
                (~mask).sum().item()
            )
        return q

    exact_quantopt.apply_obr_gptq_quantization_no_sync = _apply_zero_preserving
    try:
        yield
    finally:
        exact_quantopt.apply_obr_gptq_quantization_no_sync = original


@torch.no_grad()
def _find_params_kept_nonzero_only(quantizer, x, stats: dict[str, Any]) -> None:
    if quantizer.bits == 16:
        return
    quantizer.maxq = quantizer.maxq.to(x.device)

    kept_mask = x != 0
    stats["fit_total_values"] = stats.get("fit_total_values", 0) + int(x.numel())
    stats["fit_kept_values"] = stats.get("fit_kept_values", 0) + int(kept_mask.sum().item())

    if quantizer.weight_groupsize > 0:
        _find_groupwise_params_kept_only(quantizer, x, kept_mask)
    else:
        _find_channel_params_kept_only(quantizer, x, kept_mask)


def _find_groupwise_params_kept_only(quantizer, x, kept_mask) -> None:
    init_shape = x.shape
    group_size = int(quantizer.weight_groupsize)
    if init_shape[-1] % group_size != 0:
        raise ValueError(
            f"weight dimension {init_shape[-1]} is not divisible by group size {group_size}"
        )

    grouped = x.reshape(init_shape[-2], init_shape[-1] // group_size, group_size)
    grouped_mask = kept_mask.reshape_as(grouped)
    xmin, xmax = _masked_minmax(grouped, grouped_mask, dim=-1, keepdim=True)
    scale, zero = _scale_zero_from_minmax(quantizer, xmin, xmax)
    scale = scale.repeat(1, 1, group_size)
    zero = zero.repeat(1, 1, group_size)

    if quantizer.mse:
        best = torch.full(grouped.shape[:2], float("inf"), device=x.device, dtype=grouped.dtype)
        for i in range(int(quantizer.maxshrink * quantizer.grid)):
            shrink = 1 - i / quantizer.grid
            scale1_base, zero1_base = _scale_zero_from_minmax(
                quantizer,
                shrink * xmin,
                shrink * xmax,
            )
            scale1 = scale1_base.repeat(1, 1, group_size)
            zero1 = zero1_base.repeat(1, 1, group_size)
            q = _quant_dequant(quantizer, grouped, scale1, zero1)
            err = ((q - grouped).abs().pow(quantizer.norm) * grouped_mask).sum(-1)
            update = err < best
            if torch.any(update):
                best[update] = err[update]
                scale[update] = scale1[update]
                zero[update] = zero1[update]

    quantizer.scale = scale.reshape(init_shape)
    quantizer.zero = zero.reshape(init_shape)


def _find_channel_params_kept_only(quantizer, x, kept_mask) -> None:
    shape = x.shape
    if quantizer.perchannel:
        values = x.flatten(1)
        mask = kept_mask.flatten(1)
    else:
        values = x.flatten().unsqueeze(0)
        mask = kept_mask.flatten().unsqueeze(0)

    xmin, xmax = _masked_minmax(values, mask, dim=1, keepdim=False)
    scale, zero = _scale_zero_from_minmax(quantizer, xmin, xmax)

    if quantizer.mse:
        best = torch.full([values.shape[0]], float("inf"), device=x.device, dtype=values.dtype)
        for i in range(int(quantizer.maxshrink * quantizer.grid)):
            shrink = 1 - i / quantizer.grid
            scale1, zero1 = _scale_zero_from_minmax(quantizer, shrink * xmin, shrink * xmax)
            q = _quant_dequant(quantizer, values, scale1.unsqueeze(1), zero1.unsqueeze(1))
            err = ((q - values).abs().pow(quantizer.norm) * mask).sum(1)
            update = err < best
            if torch.any(update):
                best[update] = err[update]
                scale[update] = scale1[update]
                zero[update] = zero1[update]

    if not quantizer.perchannel:
        scale = scale.repeat(shape[0])
        zero = zero.repeat(shape[0])

    out_shape = [-1] + [1] * (len(shape) - 1)
    quantizer.scale = scale.reshape(out_shape)
    quantizer.zero = zero.reshape(out_shape)


def _masked_minmax(values, mask, *, dim: int, keepdim: bool):
    pos_inf = torch.full_like(values, float("inf"))
    neg_inf = torch.full_like(values, float("-inf"))
    xmin = values.masked_fill(~mask, pos_inf).amin(dim=dim, keepdim=keepdim)
    xmax = values.masked_fill(~mask, neg_inf).amax(dim=dim, keepdim=keepdim)
    empty = ~mask.any(dim=dim, keepdim=keepdim)
    xmin = torch.where(empty, torch.full_like(xmin, -1), xmin)
    xmax = torch.where(empty, torch.full_like(xmax, 1), xmax)
    return xmin, xmax


def _scale_zero_from_minmax(quantizer, xmin, xmax):
    if quantizer.sym:
        xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
        scale = xmax / quantizer.maxq
        zero = torch.zeros_like(scale)
        return scale, zero

    empty = (xmin == 0) & (xmax == 0)
    xmin = torch.where(empty, torch.full_like(xmin, -1), xmin)
    xmax = torch.where(empty, torch.full_like(xmax, 1), xmax)
    scale = (xmax - xmin).clamp(min=1e-5) / quantizer.maxq
    zero = torch.round(-xmin / scale)
    return scale, zero


def _quant_dequant(quantizer, values, scale, zero):
    if quantizer.sym:
        q = torch.clamp(torch.round(values / scale), -(quantizer.maxq + 1), quantizer.maxq)
        return scale * q
    q = torch.clamp(torch.round(values / scale) + zero, 0, quantizer.maxq)
    return scale * (q - zero)
