# coding=utf-8
"""Experimental EOQ-Joint-1 backend.

The backend adapter is intentionally small: all algorithmic work lives in
``eoq_joint1_core`` so experiments can compare H-loss without mutating a model.
"""

from __future__ import annotations

from typing import Any

import torch

from .eoq_joint1_core import (
    BACKEND_NAME,
    _exact_delta_full,
    _h_loss,
    _hypersimplex_relaxation,
    _nearest_nonzero_codes,
    _pcg_delta,
    _quantize_nonzero,
    _scale_refit,
    _subset_hard_mask,
    _subset_patterns,
    _subset_ste_mask,
    _topk_mask,
    run_eoq_joint1_tensors,
)


def run_backend(wrapper, backend_config, **kwargs):
    return optimal_eoq_joint1(wrapper, backend_config, **kwargs)


@torch.no_grad()
def _validate_config(wrapper, kwargs: dict[str, Any]) -> None:
    quantizer = wrapper.quantizer
    bits = int(getattr(quantizer, "bits", 0))
    group_size = int(getattr(quantizer, "weight_groupsize", 0))
    if bits < 4:
        raise ValueError(f"eoq_joint1 requires w_bits>=4, got {bits}")
    if not bool(getattr(quantizer, "sym", False)):
        raise ValueError("eoq_joint1 v1 requires strict symmetric scale-only quantization")
    if group_size <= 0:
        raise ValueError(f"eoq_joint1 requires group-wise scales, got group_size={group_size}")
    if int(kwargs.get("prune_n", 0)) != 4 or int(kwargs.get("prune_m", 0)) != 8:
        raise ValueError("eoq_joint1 v1 requires prune_n=4 and prune_m=8")
    if float(kwargs.get("qep_alpha", 0.0)) != 0.0 and wrapper.qep_cross is None:
        raise ValueError("eoq_joint1 QEP run requires collected qep_cross statistics")
    columns = int(wrapper.columns)
    if columns % 8 != 0:
        raise ValueError(f"eoq_joint1 requires columns divisible by 8, got {columns}")
    if columns % group_size != 0:
        raise ValueError(
            f"eoq_joint1 requires columns divisible by group_size, got {columns} and {group_size}"
        )


def optimal_eoq_joint1(
    wrapper,
    backend_config,
    *,
    percdamp=.01,
    sparsity_ratio=0.5,
    prune_n=4,
    prune_m=8,
    obr_rtn=False,
    obr_alpha=0.5,
    obr_alpha_final=None,
    blocksize=128,
    split_mode="retained",
    gptq_quant_mode="full",
    permutation_mode="none",
    permutation_reverse=False,
    quant_fit_mode="post_prune_comp",
    qep_alpha=0.0,
    prune_score_mode="schur",
    ria_alpha=0.5,
    debug_sync=False,
    **_unused,
):
    del obr_rtn, obr_alpha, obr_alpha_final, blocksize, split_mode
    del gptq_quant_mode, permutation_reverse, quant_fit_mode
    if permutation_mode != "none":
        raise ValueError("eoq_joint1 v1 requires permutation=none")
    kwargs = {
        "prune_n": prune_n,
        "prune_m": prune_m,
        "qep_alpha": qep_alpha,
    }
    _validate_config(wrapper, kwargs)
    bits = int(getattr(wrapper.quantizer, "bits", 0))
    group_size = int(wrapper.quantizer.weight_groupsize)

    result = run_eoq_joint1_tensors(
        weight=wrapper.layer.weight.detach(),
        hessian=wrapper.H,
        scaler_row=wrapper.scaler_row,
        qep_cross=wrapper.qep_cross,
        qep_alpha=float(qep_alpha),
        backend_config=backend_config,
        group_size=group_size,
        bits=bits,
        percdamp=float(percdamp),
        sparsity_ratio=float(sparsity_ratio),
        prune_n=int(prune_n),
        prune_m=int(prune_m),
        prune_score_mode=str(prune_score_mode),
        ria_alpha=float(ria_alpha),
        compute_exact_baseline=bool(getattr(backend_config, "eoq_compute_exact_baseline", False)),
        progress_label=str(getattr(wrapper, "name", "unknown")),
        debug_sync=bool(debug_sync),
    )

    wrapper.layer.weight.data = result.weight.reshape(wrapper.layer.weight.shape).to(
        dtype=wrapper.layer.weight.data.dtype
    )
    wrapper.experimental_sparse_quantopt_stats = dict(result.stats)
    wrapper.eoq_joint1_stats = dict(result.stats)
    if torch.isnan(wrapper.layer.weight.data).any():
        raise ValueError("NaN in eoq_joint1 weights")
