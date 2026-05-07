"""Cropped exact K-FAC solver diagnostics for one Llama linear layer."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch
import transformers

from .backends.grad_kfac_pcg import (
    _kfac_rhs_transform,
    _masked_kfac_cholesky_solve,
    _masked_kfac_pcg_solve,
)
from .bench_one_block import (
    _capture_layer_inputs,
    _collect_kfac_output_curvature,
    _dtype_from_name,
    _resolve_device,
)
from .config import StandaloneConfig, load_config
from .data import get_calibration_loader
from .layer_runner import (
    LayerRunnerOptions,
    cleanup_memory,
    layer_kwargs,
    resolve_module,
    selected_group_indices,
    selected_module_names,
    sync_device,
)
from .models import load_llama_model
from .obr import OBRWrapper
from .obr_math import wanda_pruning
from .runtime import hf_token


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    config = load_config(args.config)
    _apply_overrides(config, args)
    result = run_crop_diagnostic(config, args)
    _print_result(result)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"Wrote {path}", flush=True)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to an obr_standalone YAML config.")
    parser.add_argument("--layer-idx", type=int, default=0)
    parser.add_argument("--module", default="self_attn.o_proj")
    parser.add_argument("--groups", default="1")
    parser.add_argument("--nsamples", type=int, default=None)
    parser.add_argument("--qep-alpha", type=float, default=0.0)
    parser.add_argument("--crop-rows", type=int, default=16)
    parser.add_argument("--crop-cols", type=int, default=128)
    parser.add_argument("--row-offset", type=int, default=0)
    parser.add_argument("--col-offset", type=int, default=0)
    parser.add_argument("--pcg-iters", type=int, default=384)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kfac-collector", default="curvlinops", choices=["internal", "curvlinops"])
    parser.add_argument("--curvlinops-fisher-type", default="mc", choices=["mc", "empirical", "forward-only"])
    parser.add_argument("--curvlinops-mc-samples", type=int, default=1)
    parser.add_argument("--curvlinops-kfac-approx", default="expand", choices=["expand", "reduce"])
    parser.add_argument("--curvlinops-seed", type=int, default=2147483647)
    parser.add_argument("--curvlinops-force-fp32", action="store_true")
    parser.add_argument("--profile-stdout", action="store_true")
    parser.add_argument("--output-json", default="")
    return parser.parse_args(argv)


def _apply_overrides(config: StandaloneConfig, args: argparse.Namespace) -> None:
    if args.nsamples is not None:
        object.__setattr__(config.calibration, "nsamples", int(args.nsamples))
    if args.qep_alpha is not None:
        object.__setattr__(config.compression, "qep_alpha", float(args.qep_alpha))
    object.__setattr__(config.backend, "kfac_g_mode", "explicit")
    object.__setattr__(config.backend, "kfac_g_transform", "raw")
    object.__setattr__(config.backend, "kfac_g_alpha", 1.0)
    object.__setattr__(config.backend, "kfac_g_damping", 0.0)
    object.__setattr__(config.backend, "pcg_iters", int(args.pcg_iters))


def run_crop_diagnostic(config: StandaloneConfig, args: argparse.Namespace) -> dict[str, object]:
    if config.model.family != "llama":
        raise ValueError(f"Only llama model family is supported, got {config.model.family!r}")
    if config.rotation.enabled:
        raise ValueError("kfac_cholesky_crop_diagnostics currently validates no-rotate only")
    if config.compression.permutation != "none":
        raise ValueError("Crop diagnostics currently expects permutation='none'")
    if float(config.compression.qep_alpha) != 0.0:
        raise ValueError("Crop diagnostics intentionally isolates the qep_alpha=0 solve")

    device = _resolve_device(args.device)
    dtype = _dtype_from_name(config.model.dtype)
    transformers.set_seed(config.calibration.seed)

    load_start = time.perf_counter()
    model = load_llama_model(config, dtype)
    load_s = time.perf_counter() - load_start

    data_start = time.perf_counter()
    trainloader = get_calibration_loader(
        config.calibration.dataset,
        nsamples=config.calibration.nsamples,
        seed=config.calibration.seed,
        seqlen=config.calibration.seqlen,
        model=config.model.input_model,
        token=hf_token(),
        cache_dir=os.environ.get("HF_HOME"),
    )
    data_s = time.perf_counter() - data_start

    capture_start = time.perf_counter()
    inps, cache, base_layer = _capture_layer_inputs(model, trainloader, config, args, device)
    sync_device(device)
    capture_s = time.perf_counter() - capture_start

    options = LayerRunnerOptions(
        selected_groups=selected_group_indices(args.groups),
        selected_modules=selected_module_names(args.module),
        profile_stdout=args.profile_stdout,
    )
    if args.module not in _module_names_for_options(options):
        raise ValueError(f"Module {args.module!r} is not selected by --groups/--module")

    kfac_start = time.perf_counter()
    _, full_g_by_module = _collect_kfac_output_curvature(
        model,
        trainloader,
        config,
        args,
        device,
        [args.module],
    )
    sync_device(device)
    kfac_s = time.perf_counter() - kfac_start
    if full_g_by_module is None or args.module not in full_g_by_module:
        raise RuntimeError(f"K-FAC collector did not return full G for {args.module}")
    full_g = full_g_by_module[args.module]
    if not isinstance(full_g, torch.Tensor):
        raise TypeError(f"Expected tensor G, got {full_g!r}")

    a_start = time.perf_counter()
    full_a, scaler_row, weight = _collect_module_stats(
        base_layer,
        args.module,
        inps,
        cache,
        config,
        device,
    )
    sync_device(device)
    a_s = time.perf_counter() - a_start

    crop = _crop_tensors(
        full_a,
        full_g,
        scaler_row,
        weight,
        row_offset=args.row_offset,
        col_offset=args.col_offset,
        crop_rows=args.crop_rows,
        crop_cols=args.crop_cols,
    )
    result = _run_solver_crop(config, args, crop, device)

    model = model.cpu()
    del model, base_layer, inps
    cleanup_memory()
    result["setup"] = {
        "load_s": load_s,
        "data_s": data_s,
        "capture_s": capture_s,
        "kfac_s": kfac_s,
        "a_s": a_s,
    }
    return result


@torch.no_grad()
def _collect_module_stats(
    base_layer: torch.nn.Module,
    module_name: str,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    config: StandaloneConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer = copy.deepcopy(base_layer).to(device)
    layer.eval()
    module = resolve_module(layer, module_name)
    wrapper = OBRWrapper(module)

    handle = module.register_forward_hook(
        lambda _module, inp, out: wrapper.add_batch(inp[0].data, out.data)
    )
    try:
        for sample_idx in range(config.calibration.nsamples):
            sample = inps[sample_idx].unsqueeze(0)
            layer(sample, **layer_kwargs(cache, 1))
    finally:
        handle.remove()

    a_factor = wrapper.H.detach().float().clone()
    scaler_row = wrapper.scaler_row.detach().float().clone()
    weight = module.weight.detach().float().clone()
    wrapper.free()
    layer = layer.cpu()
    del layer
    cleanup_memory()
    return a_factor, scaler_row, weight


def _crop_tensors(
    full_a: torch.Tensor,
    full_g: torch.Tensor,
    scaler_row: torch.Tensor,
    weight: torch.Tensor,
    *,
    row_offset: int,
    col_offset: int,
    crop_rows: int,
    crop_cols: int,
) -> dict[str, torch.Tensor]:
    row_stop = row_offset + crop_rows
    col_stop = col_offset + crop_cols
    if row_offset < 0 or col_offset < 0 or crop_rows < 1 or crop_cols < 1:
        raise ValueError("Crop offsets must be non-negative and sizes must be positive")
    if row_stop > weight.shape[0] or row_stop > full_g.shape[0]:
        raise ValueError(
            f"Row crop [{row_offset}, {row_stop}) exceeds weight/G rows "
            f"{weight.shape[0]}/{full_g.shape[0]}"
        )
    if col_stop > weight.shape[1] or col_stop > full_a.shape[0]:
        raise ValueError(
            f"Column crop [{col_offset}, {col_stop}) exceeds weight/A columns "
            f"{weight.shape[1]}/{full_a.shape[0]}"
        )
    return {
        "A": full_a[col_offset:col_stop, col_offset:col_stop].contiguous(),
        "G": full_g[row_offset:row_stop, row_offset:row_stop].contiguous(),
        "scaler_row": scaler_row[col_offset:col_stop].contiguous(),
        "W": weight[row_offset:row_stop, col_offset:col_stop].contiguous(),
    }


def _run_solver_crop(
    config: StandaloneConfig,
    args: argparse.Namespace,
    crop: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, object]:
    a_factor = crop["A"].to(device=device, dtype=torch.float32)
    g_factor = crop["G"].to(device=device, dtype=torch.float32)
    weight = crop["W"].to(device=device, dtype=torch.float32)
    scaler_row = crop["scaler_row"].to(device=device, dtype=torch.float32)

    _apply_dead_columns_and_damp(weight, a_factor, float(config.compression.percdamp))
    g_factor = 0.5 * (g_factor + g_factor.t())
    mask = wanda_pruning(
        weight=weight,
        scaler_row=scaler_row,
        sparsity_ratio=(
            0.5
            if config.compression.sparsity_ratio is None
            else float(config.compression.sparsity_ratio)
        ),
        prune_n=config.compression.prune_n,
        prune_m=config.compression.prune_m,
        score_mode=config.compression.prune_score,
        ria_alpha=config.compression.ria_alpha,
    ).bool()
    pruned_weights = weight * (~mask).to(dtype=weight.dtype)
    rhs_base = pruned_weights.matmul(a_factor)

    identity_case = _solve_case(
        "identity",
        a_factor,
        None,
        rhs_base,
        mask,
        pruned_weights,
        args.pcg_iters,
    )
    kfac_rhs = _kfac_rhs_transform(g_factor, rhs_base, batch_start=0)
    kfac_case = _solve_case(
        "kfac",
        a_factor,
        g_factor,
        kfac_rhs,
        mask,
        pruned_weights,
        args.pcg_iters,
    )

    return {
        "config": {
            "layer_idx": args.layer_idx,
            "module": args.module,
            "nsamples": config.calibration.nsamples,
            "crop_rows": args.crop_rows,
            "crop_cols": args.crop_cols,
            "row_offset": args.row_offset,
            "col_offset": args.col_offset,
            "pcg_iters": args.pcg_iters,
            "curvlinops_force_fp32": args.curvlinops_force_fp32,
            "curvlinops_fisher_type": args.curvlinops_fisher_type,
            "curvlinops_mc_samples": args.curvlinops_mc_samples,
            "prune_n": config.compression.prune_n,
            "prune_m": config.compression.prune_m,
            "percdamp": config.compression.percdamp,
        },
        "factors": {
            "A": _matrix_summary(a_factor),
            "G": _matrix_summary(g_factor),
            "A_eigs": _eig_summary(a_factor),
            "G_eigs": _eig_summary(g_factor),
            "mask_density": float(mask.float().mean().item()),
            "free_variables": int(mask.sum().item()),
        },
        "cases": {
            "identity": identity_case,
            "kfac": kfac_case,
        },
    }


def _apply_dead_columns_and_damp(weight: torch.Tensor, a_factor: torch.Tensor, percdamp: float) -> None:
    dead = a_factor.diagonal() == 0
    a_factor.diagonal().masked_fill_(dead, 1)
    weight.mul_((~dead).to(dtype=weight.dtype).unsqueeze(0))
    damp = percdamp * torch.mean(torch.diag(a_factor))
    a_factor.add_(damp * torch.eye(a_factor.shape[0], device=a_factor.device, dtype=a_factor.dtype))


def _solve_case(
    name: str,
    a_factor: torch.Tensor,
    g_factor: torch.Tensor | None,
    rhs: torch.Tensor,
    mask: torch.Tensor,
    pruned_weights: torch.Tensor,
    pcg_iters: int,
) -> dict[str, object]:
    del name
    rhs = rhs * mask.to(dtype=rhs.dtype)
    preconditioner_inv = torch.diag(a_factor).reciprocal()
    pcg = _masked_kfac_pcg_solve(
        a_factor,
        rhs,
        mask,
        pcg_iters,
        output_curvature=g_factor,
        preconditioner_inv=preconditioner_inv,
    )
    exact = _masked_kfac_cholesky_solve(
        a_factor.double(),
        rhs.double(),
        mask,
        output_curvature=None if g_factor is None else g_factor.double(),
    )
    return {
        "pcg": _solution_summary(a_factor, g_factor, pcg, rhs, mask, pruned_weights),
        "cholesky": _solution_summary(a_factor, g_factor, exact, rhs, mask, pruned_weights),
        "pcg_minus_cholesky": _diff_summary(pcg, exact),
    }


def _solution_summary(
    a_factor: torch.Tensor,
    g_factor: torch.Tensor | None,
    delta: torch.Tensor,
    rhs: torch.Tensor,
    mask: torch.Tensor,
    pruned_weights: torch.Tensor,
) -> dict[str, float]:
    residual = _masked_hvp(a_factor, g_factor, delta, mask) - rhs
    residual = residual * mask.to(dtype=residual.dtype)
    rhs_norm = torch.linalg.vector_norm(rhs.detach().float()).clamp_min(torch.finfo(torch.float32).eps)
    system_rel_residual = torch.linalg.vector_norm(residual.detach().float()) / rhs_norm
    before_q = _quadratic(a_factor, g_factor, -pruned_weights)
    after_q = _quadratic(a_factor, g_factor, delta - pruned_weights)
    return {
        "solution_norm": float(torch.linalg.vector_norm(delta.detach().float()).item()),
        "solution_max_abs": float(delta.detach().float().abs().max().item()),
        "system_rel_residual": float(system_rel_residual.item()),
        "system_abs_residual": float(torch.linalg.vector_norm(residual.detach().float()).item()),
        "q_before": before_q,
        "q_after": after_q,
        "q_decrease": before_q - after_q,
        "q_after_over_before": after_q / max(before_q, torch.finfo(torch.float32).eps),
    }


def _masked_hvp(
    a_factor: torch.Tensor,
    g_factor: torch.Tensor | None,
    delta: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    mask_f = mask.to(dtype=delta.dtype)
    work = delta * mask_f
    if g_factor is not None:
        work = g_factor.to(dtype=delta.dtype).matmul(work)
    out = work.matmul(a_factor.to(dtype=delta.dtype))
    return out * mask_f


def _quadratic(
    a_factor: torch.Tensor,
    g_factor: torch.Tensor | None,
    error: torch.Tensor,
) -> float:
    error_d = error.detach().double()
    a_d = a_factor.detach().double()
    if g_factor is None:
        value = (error_d.matmul(a_d) * error_d).sum()
    else:
        g_d = g_factor.detach().double()
        value = (g_d.matmul(error_d).matmul(a_d) * error_d).sum()
    return float(value.item())


def _diff_summary(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    diff = left.detach().float() - right.detach().float()
    denom = torch.linalg.vector_norm(right.detach().float()).clamp_min(torch.finfo(torch.float32).eps)
    mse = diff.pow(2).mean()
    return {
        "mse": float(mse.item()),
        "rmse": float(torch.sqrt(mse).item()),
        "rel_norm": float((torch.linalg.vector_norm(diff) / denom).item()),
        "max_abs": float(diff.abs().max().item()),
    }


def _matrix_summary(matrix: torch.Tensor) -> dict[str, float]:
    values = matrix.detach().float()
    diag = values.diagonal()
    asym = torch.linalg.vector_norm(values - values.t()) / torch.linalg.vector_norm(values).clamp_min(
        torch.finfo(values.dtype).eps
    )
    return {
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "mean": float(values.mean().item()),
        "diag_min": float(diag.min().item()),
        "diag_max": float(diag.max().item()),
        "diag_mean": float(diag.mean().item()),
        "asym_rel": float(asym.item()),
    }


def _eig_summary(matrix: torch.Tensor) -> dict[str, float]:
    values = torch.linalg.eigvalsh(0.5 * (matrix.detach().double() + matrix.detach().double().t()))
    max_abs = values.abs().max().clamp_min(torch.finfo(values.dtype).eps)
    negative_tol = -1e-6 * max_abs
    return {
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "mean": float(values.mean().item()),
        "num_negative": float((values < negative_tol).sum().item()),
        "condition": float((values.max() / values.min().clamp_min(torch.finfo(values.dtype).eps)).item()),
        "negative_tol": float(negative_tol.item()),
    }


def _module_names_for_options(options: LayerRunnerOptions) -> list[str]:
    names = []
    from .layer_runner import SEQUENTIAL_GROUPS

    for group_index, group_names in enumerate(SEQUENTIAL_GROUPS):
        if group_index not in options.selected_groups:
            continue
        for module_name in group_names:
            if options.selected_modules is not None and module_name not in options.selected_modules:
                continue
            names.append(module_name)
    return names


def _print_result(result: dict[str, object]) -> None:
    factors = result["factors"]
    print(
        "OBR_STANDALONE_KFAC_CHOLESKY_CROP_FACTORS "
        f"free={factors['free_variables']} "
        f"mask_density={factors['mask_density']:.9g} "
        f"a_min={factors['A_eigs']['min']:.9g} "
        f"a_max={factors['A_eigs']['max']:.9g} "
        f"g_min={factors['G_eigs']['min']:.9g} "
        f"g_max={factors['G_eigs']['max']:.9g}",
        flush=True,
    )
    for case_name, case in result["cases"].items():
        pcg = case["pcg"]
        exact = case["cholesky"]
        diff = case["pcg_minus_cholesky"]
        print(
            "OBR_STANDALONE_KFAC_CHOLESKY_CROP_SOLVE "
            f"case={case_name} "
            f"pcg_rel_res={pcg['system_rel_residual']:.9g} "
            f"chol_rel_res={exact['system_rel_residual']:.9g} "
            f"diff_rel={diff['rel_norm']:.9g} "
            f"diff_max_abs={diff['max_abs']:.9g} "
            f"pcg_q_after={pcg['q_after']:.9g} "
            f"chol_q_after={exact['q_after']:.9g} "
            f"q_before={exact['q_before']:.9g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
