"""Small standalone one-block OBR parity check for Llama layers."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

from .backends import load_backend_runner
from .config import StandaloneConfig, load_config
from .layer_runner import (
    LayerRunnerOptions,
    SEQUENTIAL_GROUPS,
    cleanup_memory,
    compare_layer_outputs,
    configure_weight_quantizer,
    floating_state_dict,
    layer_kwargs,
    module_sparsity,
    obr_kwargs,
    resolve_module,
    run_layer_obr,
    selected_group_indices,
    selected_module_names,
    sync_device,
)
from .runtime import hf_token, install_default_env, install_paths

install_paths()
install_default_env()
os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")

import torch
import torch.nn.functional as F
import transformers

from eval_utils.obr_utils import OBR_Wrapper as ReferenceOBRWrapper

from .data import get_calibration_loader
from .models import LlamaForCausalLM, load_llama_model
from .obr import OBRWrapper
from .obr_math import wanda_pruning


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    config = load_config(args.config)
    _apply_overrides(config, args)
    result = run_one_block_check(config, args)
    print(
        "OBR_STANDALONE_COMPARE "
        f"weights_max_abs={result['comparison']['weights']['max_abs']:.9g} "
        f"output_max_abs={result['comparison']['output']['max_abs']:.9g} "
        f"baseline_solve_s={result['baseline']['solve_s']:.6f} "
        f"candidate_solve_s={result['candidate']['solve_s']:.6f}",
        flush=True,
    )
    _print_fp_flow_metrics("baseline", result["baseline"])
    _print_fp_flow_metrics("candidate", result["candidate"])
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"Wrote {output_path}", flush=True)
    if args.require_exact_match:
        _assert_exact(result["comparison"], args.match_atol)
        print(f"Exact-match check passed with atol={args.match_atol:g}", flush=True)


def _print_fp_flow_metrics(label: str, result: dict[str, object]) -> None:
    output = result.get("output_vs_fp")
    if not isinstance(output, dict):
        return
    parts = [
        "OBR_STANDALONE_FP_FLOW",
        f"label={label}",
        f"output_mse={float(output['mse']):.9g}",
        f"output_rel_mse={float(output.get('relative_mse', float('nan'))):.9g}",
        f"output_rmse={float(output['rmse']):.9g}",
        f"output_max_abs={float(output['max_abs']):.9g}",
    ]
    tail_kl = result.get("tail_kl_vs_fp")
    if isinstance(tail_kl, dict):
        parts.extend(
            [
                f"tail_kl={float(tail_kl['kl_mean']):.9g}",
                f"tail_kl_tokens={int(tail_kl['tokens'])}",
                f"tail_kl_samples={int(tail_kl['samples'])}",
            ]
        )
    print(" ".join(parts), flush=True)


@torch.no_grad()
def run_one_block_check(config: StandaloneConfig, args: argparse.Namespace) -> dict[str, object]:
    if config.model.family != "llama":
        raise ValueError(f"Only llama model family is supported, got {config.model.family!r}")
    if config.rotation.enabled:
        raise ValueError("bench_one_block currently validates the no-rotate path only")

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

    backend_runner = load_backend_runner(config.backend.name)
    options = LayerRunnerOptions(
        selected_groups=selected_group_indices(args.groups),
        selected_modules=selected_module_names(args.only_modules),
        compare_samples=args.compare_samples,
        forward_batch_size=args.forward_batch_size,
        profile_stdout=args.profile_stdout,
    )
    kfac_diag_s = 0.0
    kfac_output_curvature_diag_by_module = None
    kfac_output_curvature_by_module = None
    if _requires_kfac_collection(config):
        kfac_diag_start = time.perf_counter()
        (
            kfac_output_curvature_diag_by_module,
            kfac_output_curvature_by_module,
        ) = _collect_kfac_output_curvature(
            model,
            trainloader,
            config,
            args,
            device,
            _module_names_for_options(options),
        )
        sync_device(device)
        kfac_diag_s = time.perf_counter() - kfac_diag_start

    keep_model_for_tail_kl = args.tail_kl_samples > 0 or args.adaptive_rho
    if not keep_model_for_tail_kl:
        del model
        cleanup_memory()

    if args.baseline_standalone_backend:
        baseline_runner = load_backend_runner(args.baseline_standalone_backend)
        baseline, baseline_state = run_layer_obr(
            base_layer,
            inps,
            cache,
            config,
            device,
            label=args.baseline_standalone_backend,
            backend_runner=baseline_runner,
            options=options,
        )
    else:
        baseline, baseline_state = _run_reference_impl(
            base_layer,
            inps,
            cache,
            config,
            device,
            label="baseline",
            options=options,
        )
    candidate_config = copy.deepcopy(config)
    if args.candidate_pcg_iters is not None:
        object.__setattr__(candidate_config.backend, "pcg_iters", args.candidate_pcg_iters)
    adaptive_rho_context = None
    adaptive_rho_result = None
    if args.adaptive_rho:
        adaptive_rho_context = _fit_adaptive_rho(
            model,
            args.layer_idx,
            base_layer,
            baseline_state,
            inps,
            cache,
            config,
            args,
            device,
            options=options,
            kfac_output_curvature_by_module=kfac_output_curvature_by_module,
        )
        adaptive_rho_result = adaptive_rho_context["result"]
        object.__setattr__(candidate_config.backend, "kfac_g_transform", "raw")
        object.__setattr__(
            candidate_config.backend,
            "kfac_g_alpha",
            float(adaptive_rho_result["rho"]),
        )

    candidate, candidate_state = run_layer_obr(
        base_layer,
        inps,
        cache,
        candidate_config,
        device,
        label=candidate_config.backend.name,
        backend_runner=backend_runner,
        options=options,
        kfac_output_curvature_diag_by_module=kfac_output_curvature_diag_by_module,
        kfac_output_curvature_by_module=kfac_output_curvature_by_module,
    )
    if adaptive_rho_context is not None:
        _finalize_adaptive_rho_post_obr(
            adaptive_rho_context,
            baseline_state,
            candidate_state,
        )
        adaptive_rho_result = adaptive_rho_context["result"]
        _cleanup_adaptive_rho_context(adaptive_rho_context)
    comparison = _compare_impls(
        base_layer,
        baseline_state,
        candidate_state,
        inps,
        cache,
        config,
        device,
        options=options,
    )
    tail_kl_s = 0.0
    if keep_model_for_tail_kl:
        if args.tail_kl_samples > 0:
            tail_kl_start = time.perf_counter()
            baseline["tail_kl_vs_fp"] = compare_tail_kl_to_fp(
                model,
                args.layer_idx,
                base_layer,
                baseline_state,
                inps,
                cache,
                device,
                samples=args.tail_kl_samples,
                batch_size=args.tail_kl_batch_size,
            )
            candidate["tail_kl_vs_fp"] = compare_tail_kl_to_fp(
                model,
                args.layer_idx,
                base_layer,
                candidate_state,
                inps,
                cache,
                device,
                samples=args.tail_kl_samples,
                batch_size=args.tail_kl_batch_size,
            )
            sync_device(device)
            tail_kl_s = time.perf_counter() - tail_kl_start
        model = model.cpu()
        del model
        cleanup_memory()

    result = {
        "config": _result_config(candidate_config, args),
        "setup": {
            "load_s": load_s,
            "data_s": data_s,
            "capture_s": capture_s,
            "kfac_diag_s": kfac_diag_s,
            "tail_kl_s": tail_kl_s,
        },
        "baseline": baseline,
        "candidate": candidate,
        "comparison": comparison,
    }
    if adaptive_rho_result is not None:
        result["adaptive_rho"] = adaptive_rho_result
    return result


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to an obr_standalone YAML config.")
    parser.add_argument("--layer-idx", type=int, default=0)
    parser.add_argument("--only-modules", default="")
    parser.add_argument("--groups", default="")
    parser.add_argument("--nsamples", type=int, default=None)
    parser.add_argument("--qep-alpha", type=float, default=None)
    parser.add_argument("--compare-samples", type=int, default=0)
    parser.add_argument("--forward-batch-size", type=int, default=1)
    parser.add_argument(
        "--tail-kl-samples",
        type=int,
        default=0,
        help=(
            "Compute fp-flow teacher KL through the remaining FP decoder tail "
            "for this many captured samples. Disabled by default."
        ),
    )
    parser.add_argument("--tail-kl-batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", default="")
    parser.add_argument(
        "--baseline-standalone-backend",
        default="",
        help=(
            "Use another standalone backend as the baseline instead of the "
            "legacy SpinQuant OBR wrapper."
        ),
    )
    parser.add_argument("--require-exact-match", action="store_true")
    parser.add_argument("--match-atol", type=float, default=0.0)
    parser.add_argument("--kfac-g-transform", default=None, choices=["raw", "correlation"])
    parser.add_argument("--kfac-g-alpha", type=float, default=None)
    parser.add_argument("--kfac-g-damping", type=float, default=None)
    parser.add_argument("--kfac-g-rho", type=float, default=None)
    parser.add_argument("--kfac-g-corr-clip", type=float, default=None)
    parser.add_argument("--kfac-g-spectral-clip-min", type=float, default=None)
    parser.add_argument("--kfac-g-spectral-clip-max", type=float, default=None)
    parser.add_argument("--kfac-g-spectral-delta-neg", type=float, default=None)
    parser.add_argument("--kfac-g-spectral-delta-pos", type=float, default=None)
    parser.add_argument("--kfac-g-max-rows", type=int, default=None)
    parser.add_argument("--kfac-collector", default="internal", choices=["internal", "curvlinops"])
    parser.add_argument(
        "--curvlinops-fisher-type",
        default="mc",
        choices=["mc", "empirical", "forward-only"],
    )
    parser.add_argument("--curvlinops-mc-samples", type=int, default=1)
    parser.add_argument("--curvlinops-kfac-approx", default="expand", choices=["expand", "reduce"])
    parser.add_argument("--curvlinops-seed", type=int, default=2147483647)
    parser.add_argument(
        "--curvlinops-force-fp32",
        action="store_true",
        help="Temporarily cast the model to fp32 while curvlinops collects K-FAC factors.",
    )
    parser.add_argument("--kfac-warm-start", default=None, choices=["none", "identity"])
    parser.add_argument("--kfac-warm-start-iters", type=int, default=None)
    parser.add_argument("--kfac-pcg-log-residual", action="store_true")
    parser.add_argument(
        "--adaptive-rho",
        action="store_true",
        help=(
            "Fit kfac_g_alpha from teacher-KL curvature along real one-module "
            "compression directions, then run the candidate with raw G blending."
        ),
    )
    parser.add_argument(
        "--adaptive-rho-eps",
        type=float,
        default=0.25,
        help="Symmetric perturbation scale for KL curvature targets.",
    )
    parser.add_argument(
        "--adaptive-rho-samples",
        type=int,
        default=0,
        help=(
            "Total captured samples used for adaptive-rho KL targets. The harness "
            "splits them into train/heldout when at least two are available. "
            "Default: tail-kl-samples if set, otherwise min(nsamples, 8)."
        ),
    )
    parser.add_argument(
        "--adaptive-rho-min-corr-improvement",
        type=float,
        default=0.0,
        help=(
            "Required Pearson-correlation improvement of the fitted two-factor "
            "predictor over q0 on heldout targets, or train targets if no heldout "
            "split is available."
        ),
    )
    parser.add_argument(
        "--pcg-iters",
        type=int,
        default=None,
        help="Override pcg_iters for both baseline and candidate standalone backends.",
    )
    parser.add_argument(
        "--candidate-pcg-iters",
        type=int,
        default=None,
        help=(
            "Override pcg_iters only for the candidate backend. This keeps a "
            "pcg_hvp baseline at the config's iteration count."
        ),
    )
    parser.add_argument("--profile-stdout", action="store_true")
    return parser.parse_args(argv)


def _apply_overrides(config: StandaloneConfig, args: argparse.Namespace) -> None:
    if args.nsamples is not None:
        object.__setattr__(config.calibration, "nsamples", args.nsamples)
    if args.qep_alpha is not None:
        object.__setattr__(config.compression, "qep_alpha", args.qep_alpha)
    if args.kfac_g_transform is not None:
        object.__setattr__(config.backend, "kfac_g_transform", args.kfac_g_transform)
    if args.kfac_g_alpha is not None:
        object.__setattr__(config.backend, "kfac_g_alpha", args.kfac_g_alpha)
    if args.kfac_g_damping is not None:
        object.__setattr__(config.backend, "kfac_g_damping", args.kfac_g_damping)
    if args.kfac_g_rho is not None:
        object.__setattr__(config.backend, "kfac_g_rho", args.kfac_g_rho)
    if args.kfac_g_corr_clip is not None:
        object.__setattr__(config.backend, "kfac_g_corr_clip", args.kfac_g_corr_clip)
    if args.kfac_g_spectral_clip_min is not None:
        object.__setattr__(
            config.backend,
            "kfac_g_spectral_clip_min",
            args.kfac_g_spectral_clip_min,
        )
    if args.kfac_g_spectral_clip_max is not None:
        object.__setattr__(
            config.backend,
            "kfac_g_spectral_clip_max",
            args.kfac_g_spectral_clip_max,
        )
    if args.kfac_g_spectral_delta_neg is not None:
        object.__setattr__(
            config.backend,
            "kfac_g_spectral_delta_neg",
            args.kfac_g_spectral_delta_neg,
        )
    if args.kfac_g_spectral_delta_pos is not None:
        object.__setattr__(
            config.backend,
            "kfac_g_spectral_delta_pos",
            args.kfac_g_spectral_delta_pos,
        )
    if args.kfac_g_max_rows is not None:
        object.__setattr__(config.backend, "kfac_g_max_rows", args.kfac_g_max_rows)
    if args.kfac_warm_start is not None:
        object.__setattr__(config.backend, "kfac_warm_start", args.kfac_warm_start)
    if args.kfac_warm_start_iters is not None:
        object.__setattr__(
            config.backend,
            "kfac_warm_start_iters",
            args.kfac_warm_start_iters,
        )
    if args.kfac_pcg_log_residual:
        object.__setattr__(config.backend, "kfac_pcg_log_residual", True)
    if args.pcg_iters is not None:
        object.__setattr__(config.backend, "pcg_iters", args.pcg_iters)


@torch.no_grad()
def _capture_layer_inputs(
    model: LlamaForCausalLM,
    trainloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    config: StandaloneConfig,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None], torch.nn.Module]:
    layers = model.model.layers
    if args.layer_idx < 0 or args.layer_idx >= len(layers):
        raise ValueError(f"--layer-idx must be in [0, {len(layers) - 1}], got {args.layer_idx}")

    model.model.embed_tokens = model.model.embed_tokens.to(device)
    model.model.norm = model.model.norm.to(device)
    model.model.rotary_emb = model.model.rotary_emb.to(device)
    layers[0] = layers[0].to(device)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (config.calibration.nsamples, config.calibration.seqlen, model.config.hidden_size),
        dtype=dtype,
        device=device,
    )
    cache: dict[str, torch.Tensor | None] = {
        "attention_mask": None,
        "position_ids": None,
    }
    sample_index = {"i": 0}

    class Catcher(torch.nn.Module):
        def __init__(self, module: torch.nn.Module):
            super().__init__()
            self.module = module

        def forward(self, inp: torch.Tensor, **kwargs):
            inps[sample_index["i"]] = inp
            sample_index["i"] += 1
            cache["attention_mask"] = kwargs.get("attention_mask")
            cache["position_ids"] = kwargs.get("position_ids")
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in trainloader:
        try:
            model(batch[0].to(device))
        except ValueError:
            pass
    layers[0] = layers[0].module
    if sample_index["i"] != config.calibration.nsamples:
        raise RuntimeError(
            f"Captured {sample_index['i']} samples, expected {config.calibration.nsamples}"
        )

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    model.model.rotary_emb = model.model.rotary_emb.cpu()

    inps = _advance_inputs_to_layer(model, inps, cache, args, device)
    base_layer = copy.deepcopy(layers[args.layer_idx])
    layers[args.layer_idx] = layers[args.layer_idx].cpu()
    return inps, cache, base_layer


def _requires_kfac_collection(config: StandaloneConfig) -> bool:
    return config.backend.name == "grad_kfac_pcg" and config.backend.kfac_g_mode in {
        "diag",
        "explicit",
    }


def _module_names_for_options(options: LayerRunnerOptions) -> list[str]:
    names = []
    for group_index, group_names in enumerate(SEQUENTIAL_GROUPS):
        if group_index not in options.selected_groups:
            continue
        for module_name in group_names:
            if options.selected_modules is not None and module_name not in options.selected_modules:
                continue
            names.append(module_name)
    return names


def _collect_kfac_output_curvature(
    model: LlamaForCausalLM,
    trainloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    config: StandaloneConfig,
    args: argparse.Namespace,
    device: torch.device,
    module_names: list[str],
) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor] | None]:
    if args.kfac_collector == "curvlinops":
        return _collect_curvlinops_kfac_output_curvature(
            model,
            trainloader,
            config,
            args,
            device,
            module_names,
        )
    if args.kfac_collector != "internal":
        raise ValueError(f"Unsupported K-FAC collector: {args.kfac_collector}")
    if not module_names:
        return {}, {}
    if args.layer_idx < 0 or args.layer_idx >= len(model.model.layers):
        raise ValueError(f"--layer-idx must be in [0, {len(model.model.layers) - 1}]")
    mode = config.backend.kfac_g_mode

    model = model.to(device)
    model.eval()
    model.requires_grad_(False)

    layer = model.model.layers[args.layer_idx]
    diag_sums: dict[str, torch.Tensor] = {}
    full_sums: dict[str, torch.Tensor] = {}
    full_result: dict[str, torch.Tensor | str] = {}
    token_counts: dict[str, int] = {}
    handles = []
    for module_name in module_names:
        module = resolve_module(layer, module_name)
        rows = module.weight.shape[0]
        max_rows = config.backend.kfac_g_max_rows
        if mode == "explicit" and max_rows is not None and rows > int(max_rows):
            full_result[module_name] = "explicit_identity"
            if args.profile_stdout:
                print(
                    "OBR_STANDALONE_KFAC_EXPLICIT_SKIP "
                    f"module={module_name} rows={rows} "
                    f"max_rows={int(max_rows)} fallback=identity",
                    flush=True,
                )
            continue
        diag_sums[module_name] = torch.zeros((rows,), device=device, dtype=torch.float32)
        if mode == "explicit":
            full_sums[module_name] = torch.zeros(
                (rows, rows),
                device=device,
                dtype=torch.float32,
            )
        token_counts[module_name] = 0

        def capture_output(_, _inp, out, module_name=module_name):
            if not isinstance(out, torch.Tensor):
                raise TypeError(
                    f"K-FAC diag collection expects tensor output for {module_name}"
                )
            tracked = out.detach().requires_grad_(True)

            def collect_grad(grad, module_name=module_name):
                flat = grad.detach().float().reshape(-1, grad.shape[-1])
                diag_sums[module_name].add_(flat.pow(2).sum(dim=0))
                if module_name in full_sums:
                    full_sums[module_name].add_(flat.t().matmul(flat))
                token_counts[module_name] += flat.shape[0]

            tracked.register_hook(collect_grad)
            return tracked

        handles.append(module.register_forward_hook(capture_output))

    try:
        if handles:
            with torch.enable_grad():
                for input_ids, _target in trainloader:
                    input_ids = input_ids.to(device)
                    labels = input_ids.clone()
                    model.zero_grad(set_to_none=True)
                    output = model(input_ids, labels=labels)
                    loss = output.loss
                    if loss is None:
                        raise RuntimeError(
                            "Model did not return a loss for K-FAC diag collection"
                        )
                    loss.backward()
                    del output, loss, labels, input_ids
    finally:
        for handle in handles:
            handle.remove()

    diag_result = {}
    for module_name, diag_sum in diag_sums.items():
        count = max(token_counts[module_name], 1)
        diag = diag_sum / count
        raw_mean = diag.mean().clamp_min(1e-12)
        normalized_diag = (diag / raw_mean).clamp_min(1e-12).cpu()
        if args.profile_stdout:
            print(
                "OBR_STANDALONE_KFAC_DIAG "
                f"module={module_name} "
                f"tokens={count} "
                f"raw_mean={float(raw_mean.item()):.9g} "
                f"norm_min={float(normalized_diag.min().item()):.9g} "
                f"norm_max={float(normalized_diag.max().item()):.9g} "
                f"norm_mean={float(normalized_diag.mean().item()):.9g}",
                flush=True,
            )
        diag_result[module_name] = normalized_diag
        if module_name in full_sums:
            full = full_sums[module_name] / count
            full = 0.5 * (full + full.t())
            full = (full / raw_mean).cpu()
            if args.profile_stdout:
                full_diag = full.diagonal()
                offdiag_abs_max = (full - torch.diag(full_diag)).abs().max()
                print(
                    "OBR_STANDALONE_KFAC_FULL "
                    f"module={module_name} "
                    f"shape={tuple(full.shape)} "
                    f"diag_min={float(full_diag.min().item()):.9g} "
                    f"diag_max={float(full_diag.max().item()):.9g} "
                    f"diag_mean={float(full_diag.mean().item()):.9g} "
                    f"offdiag_abs_max={float(offdiag_abs_max.item()):.9g}",
                    flush=True,
                )
            full_result[module_name] = full
    model = model.cpu()
    cleanup_memory()
    if mode == "diag":
        return diag_result, None
    return None, full_result


def _collect_curvlinops_kfac_output_curvature(
    model: LlamaForCausalLM,
    trainloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    config: StandaloneConfig,
    args: argparse.Namespace,
    device: torch.device,
    module_names: list[str],
) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor | str] | None]:
    if not module_names:
        return {}, {}
    if args.layer_idx < 0 or args.layer_idx >= len(model.model.layers):
        raise ValueError(f"--layer-idx must be in [0, {len(model.model.layers) - 1}]")
    if config.backend.kfac_g_mode not in {"diag", "explicit"}:
        raise ValueError(
            "curvlinops K-FAC collection is only useful for kfac_g_mode='diag' "
            "or 'explicit'"
        )
    if args.curvlinops_fisher_type != "mc" and args.curvlinops_mc_samples != 1:
        raise ValueError("--curvlinops-mc-samples must be 1 unless fisher type is mc")

    try:
        from curvlinops import FisherType, KFACLinearOperator, KFACType
    except ImportError as exc:
        raise RuntimeError(
            "curvlinops-for-pytorch is required for --kfac-collector=curvlinops"
        ) from exc

    original_model_dtype = next(model.parameters()).dtype
    model = model.to(device)
    if args.curvlinops_force_fp32:
        model = model.to(dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)

    selected_params = []
    expected_module_names = set()
    full_name_to_short = {}
    layer = model.model.layers[args.layer_idx]
    for module_name in module_names:
        module = resolve_module(layer, module_name)
        rows = int(module.weight.shape[0])
        max_rows = config.backend.kfac_g_max_rows
        if config.backend.kfac_g_mode == "explicit" and max_rows is not None and rows > int(max_rows):
            continue
        module.weight.requires_grad_(True)
        selected_params.append(module.weight)
        full_name = f"model.model.layers.{args.layer_idx}.{module_name}"
        expected_module_names.add(module_name)
        full_name_to_short[full_name] = module_name

    full_result: dict[str, torch.Tensor | str] = {}
    if config.backend.kfac_g_mode == "explicit" and config.backend.kfac_g_max_rows is not None:
        for module_name in module_names:
            rows = int(resolve_module(layer, module_name).weight.shape[0])
            if rows > int(config.backend.kfac_g_max_rows):
                full_result[module_name] = "explicit_identity"
                if args.profile_stdout:
                    print(
                        "OBR_STANDALONE_KFAC_EXPLICIT_SKIP "
                        f"module={module_name} rows={rows} "
                        f"max_rows={int(config.backend.kfac_g_max_rows)} "
                        "fallback=identity",
                        flush=True,
                    )

    if not selected_params:
        model = model.cpu()
        cleanup_memory()
        return (None, full_result) if config.backend.kfac_g_mode == "explicit" else ({}, None)

    data = _curvlinops_shifted_lm_data(trainloader, device)
    wrapped_model = _CurvlinopsLlamaCrossEntropyModel(model)
    loss = torch.nn.CrossEntropyLoss(reduction="mean")
    fisher_type = {
        "mc": FisherType.MC,
        "empirical": FisherType.EMPIRICAL,
        "forward-only": FisherType.FORWARD_ONLY,
    }[args.curvlinops_fisher_type]
    kfac_approx = {
        "expand": KFACType.EXPAND,
        "reduce": KFACType.REDUCE,
    }[args.curvlinops_kfac_approx]

    with torch.enable_grad():
        operator = KFACLinearOperator(
            wrapped_model,
            loss,
            selected_params,
            data,
            progressbar=False,
            check_deterministic=False,
            seed=args.curvlinops_seed,
            fisher_type=fisher_type,
            mc_samples=args.curvlinops_mc_samples,
            kfac_approx=kfac_approx,
            num_per_example_loss_terms=config.calibration.seqlen - 1,
            separate_weight_and_bias=True,
            num_data=config.calibration.nsamples,
        )
        operator.compute_kronecker_factors()
        state = operator.state_dict()

    gradient_covariances = state["gradient_covariances"]
    input_covariances = state.get("input_covariances", {})
    diag_result: dict[str, torch.Tensor] = {}
    for full_name, gradient_covariance in gradient_covariances.items():
        module_name = full_name_to_short.get(full_name)
        if module_name is None:
            for expected in expected_module_names:
                suffix = f".layers.{args.layer_idx}.{expected}"
                if full_name.endswith(suffix):
                    module_name = expected
                    break
        if module_name is None:
            raise KeyError(
                "Could not map curvlinops module name "
                f"{full_name!r} to one of {sorted(expected_module_names)}"
            )
        raw_dtype = str(gradient_covariance.dtype)
        full = gradient_covariance.detach().float()
        raw_asym_rel = _relative_asymmetry(full)
        full = 0.5 * (full + full.t())
        diag = full.diagonal().clamp_min(1e-12)
        raw_mean = diag.mean().clamp_min(1e-12)
        normalized_full = (full / raw_mean).cpu()
        normalized_diag = (diag / raw_mean).cpu()
        diag_result[module_name] = normalized_diag
        if config.backend.kfac_g_mode == "explicit":
            full_result[module_name] = normalized_full
        if args.profile_stdout:
            input_covariance = input_covariances.get(full_name)
            input_diag_mean = None
            if isinstance(input_covariance, torch.Tensor):
                input_diag_mean = float(input_covariance.detach().float().diagonal().mean().item())
            full_diag = normalized_full.diagonal()
            offdiag_abs_max = (normalized_full - torch.diag(full_diag)).abs().max()
            print(
                "OBR_STANDALONE_KFAC_CURVLINOPS "
                f"module={module_name} full_name={full_name} "
                f"fisher={args.curvlinops_fisher_type} "
                f"kfac_approx={args.curvlinops_kfac_approx} "
                f"force_fp32={args.curvlinops_force_fp32} "
                f"raw_dtype={raw_dtype} "
                f"raw_asym_rel={raw_asym_rel:.9g} "
                f"raw_mean={float(raw_mean.item()):.9g} "
                f"diag_min={float(full_diag.min().item()):.9g} "
                f"diag_max={float(full_diag.max().item()):.9g} "
                f"diag_mean={float(full_diag.mean().item()):.9g} "
                f"offdiag_abs_max={float(offdiag_abs_max.item()):.9g} "
                f"input_diag_mean={input_diag_mean}",
                flush=True,
            )

    model.requires_grad_(False)
    if args.curvlinops_force_fp32 and original_model_dtype != torch.float32:
        model = model.to(dtype=original_model_dtype)
    model = model.cpu()
    cleanup_memory()
    if config.backend.kfac_g_mode == "diag":
        return diag_result, None
    return None, full_result


class _CurvlinopsLlamaCrossEntropyModel(torch.nn.Module):
    def __init__(self, model: LlamaForCausalLM):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_ids).logits
        shifted_logits = logits[..., :-1, :].contiguous()
        return shifted_logits.permute(0, 2, 1).contiguous().float()


def _curvlinops_shifted_lm_data(
    trainloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    data = []
    for input_ids, _target in trainloader:
        input_ids = input_ids.to(device)
        labels = input_ids[..., 1:].contiguous()
        data.append((input_ids, labels))
    return data


@torch.no_grad()
def _fit_adaptive_rho(
    model: LlamaForCausalLM,
    layer_idx: int,
    base_layer: torch.nn.Module,
    baseline_state: dict[str, torch.Tensor],
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    config: StandaloneConfig,
    args: argparse.Namespace,
    device: torch.device,
    *,
    options: LayerRunnerOptions,
    kfac_output_curvature_by_module: dict[str, torch.Tensor | str] | None,
) -> dict[str, object]:
    if config.backend.name != "grad_kfac_pcg":
        raise ValueError("--adaptive-rho is only supported for backend.name='grad_kfac_pcg'")
    if config.backend.kfac_g_mode != "explicit":
        raise ValueError("--adaptive-rho requires backend.kfac_g_mode='explicit'")
    module_names = _module_names_for_options(options)
    if len(module_names) != 1:
        raise ValueError(
            "--adaptive-rho currently expects exactly one selected module; "
            f"got {module_names}"
        )
    if args.adaptive_rho_eps <= 0.0:
        raise ValueError("--adaptive-rho-eps must be > 0")
    if kfac_output_curvature_by_module is None:
        raise ValueError("--adaptive-rho requires full explicit K-FAC output curvature")

    module_name = module_names[0]
    raw_g = kfac_output_curvature_by_module.get(module_name)
    if not isinstance(raw_g, torch.Tensor):
        raise ValueError(
            "--adaptive-rho requires tensor G for "
            f"{module_name}; got {type(raw_g).__name__}"
        )

    state_key = f"{module_name}.weight"
    base_state = floating_state_dict(base_layer)
    if state_key not in base_state:
        raise KeyError(f"Base layer state does not contain {state_key!r}")
    if state_key not in baseline_state:
        raise KeyError(f"Baseline state does not contain {state_key!r}")

    factor = _collect_obr_input_factor_for_module(
        base_layer,
        inps,
        cache,
        config,
        device,
        module_name,
    )
    a_factor = factor["A"].to(device=device, dtype=torch.float32)
    scaler_row = factor["scaler_row"].to(device=device, dtype=torch.float32)
    a_asym_rel = _relative_asymmetry(a_factor)

    gbar = raw_g.detach().to(device=device, dtype=torch.float32)
    g_asym_rel = _relative_asymmetry(gbar)
    gbar = 0.5 * (gbar + gbar.t())
    trace_mean_before = (torch.trace(gbar) / max(gbar.shape[0], 1)).clamp_min(1e-12)
    gbar = gbar / trace_mean_before
    trace_mean_after = torch.trace(gbar) / max(gbar.shape[0], 1)
    print(
        "OBR_STANDALONE_KFAC_FACTOR_SYMMETRY "
        f"module={module_name} "
        f"a_asym_rel={a_asym_rel:.9g} "
        f"g_asym_rel={g_asym_rel:.9g}",
        flush=True,
    )

    w0 = resolve_module(base_layer, module_name).weight.detach().to(
        device=device,
        dtype=torch.float32,
    )
    directions = _adaptive_rho_directions(
        w0,
        baseline_state[state_key].detach().to(device=device, dtype=torch.float32),
        scaler_row,
        config,
        module_name,
    )
    total_samples = _adaptive_rho_total_samples(args, config)
    train_samples, heldout_samples = _adaptive_rho_split_samples(total_samples)

    direction_rows = []
    fit_start = time.perf_counter()
    for direction_name, delta in directions.items():
        q0, q1 = _adaptive_quadratic_features(delta, a_factor, gbar)
        train_target = _adaptive_kl_target_for_direction(
            model,
            layer_idx,
            base_layer,
            base_state,
            state_key,
            w0,
            delta,
            inps,
            cache,
            device,
            eps=args.adaptive_rho_eps,
            samples=train_samples,
            sample_offset=0,
            batch_size=args.tail_kl_batch_size,
        )
        row = {
            "name": direction_name,
            "q0": q0,
            "q1": q1,
            "train_y": train_target["y"],
            "train_y_raw": train_target["y_raw"],
            "train_kl_plus": train_target["kl_plus"],
            "train_kl_minus": train_target["kl_minus"],
        }
        if heldout_samples > 0:
            heldout_target = _adaptive_kl_target_for_direction(
                model,
                layer_idx,
                base_layer,
                base_state,
                state_key,
                w0,
                delta,
                inps,
                cache,
                device,
                eps=args.adaptive_rho_eps,
                samples=heldout_samples,
                sample_offset=train_samples,
                batch_size=args.tail_kl_batch_size,
            )
            row.update(
                {
                    "heldout_y": heldout_target["y"],
                    "heldout_y_raw": heldout_target["y_raw"],
                    "heldout_kl_plus": heldout_target["kl_plus"],
                    "heldout_kl_minus": heldout_target["kl_minus"],
                }
            )
        direction_rows.append(row)
        print(
            "OBR_STANDALONE_ADAPTIVE_RHO_DIR "
            f"module={module_name} name={direction_name} "
            f"q0={q0:.9g} q1={q1:.9g} "
            f"train_y={float(row['train_y']):.9g} "
            f"train_kl_plus={float(row['train_kl_plus']):.9g} "
            f"train_kl_minus={float(row['train_kl_minus']):.9g}"
            + (
                " "
                f"heldout_y={float(row['heldout_y']):.9g} "
                f"heldout_kl_plus={float(row['heldout_kl_plus']):.9g} "
                f"heldout_kl_minus={float(row['heldout_kl_minus']):.9g}"
                if heldout_samples > 0
                else ""
            ),
            flush=True,
        )

    train_fit = _fit_nonnegative_two_feature_model(direction_rows, "train_y")
    eval_key = "heldout_y" if heldout_samples > 0 else "train_y"
    eval_fit = _evaluate_adaptive_fit(direction_rows, eval_key, train_fit["a"], train_fit["b"])
    heldout_fit = (
        _fit_nonnegative_two_feature_model(direction_rows, "heldout_y")
        if heldout_samples > 0
        else None
    )

    corr_fit = float(eval_fit["corr_fit"])
    corr_q0 = float(eval_fit["corr_q0"])
    corr_q1 = float(eval_fit["corr_q1"])
    corr_improvement = corr_fit - corr_q0
    corr_improved = (
        math.isfinite(corr_fit)
        and (
            not math.isfinite(corr_q0)
            or corr_improvement > float(args.adaptive_rho_min_corr_improvement)
        )
    )
    rho_fit = float(train_fit["rho"])
    fallback_reason = ""
    if float(train_fit["b"]) <= 0.0:
        rho = 0.0
        fallback_reason = "b_nonpositive"
    elif not corr_improved:
        rho = 0.0
        fallback_reason = "corr_not_improved"
    else:
        rho = rho_fit

    train_corr_q1 = float(train_fit["corr_q1"])
    train_corr_qrho_fit = _adaptive_rho_correlation(direction_rows, "train_y", rho_fit)
    train_corr_qrho = _adaptive_rho_correlation(direction_rows, "train_y", rho)
    eval_corr_qrho_fit = _adaptive_rho_correlation(direction_rows, eval_key, rho_fit)
    eval_corr_qrho = _adaptive_rho_correlation(direction_rows, eval_key, rho)

    for row in direction_rows:
        row["q_rho_fit"] = _mix_q(float(row["q0"]), float(row["q1"]), rho_fit)
        row["q_rho"] = _mix_q(float(row["q0"]), float(row["q1"]), rho)

    eig_start = time.perf_counter()
    a_eigvals = _symmetric_eigvalues(a_factor, dtype=torch.float32)
    g_eigvals = _symmetric_eigvalues(gbar, dtype=torch.float32)
    a_eigvals64 = _symmetric_eigvalues(a_factor, dtype=torch.float64)
    g_eigvals64 = _symmetric_eigvalues(gbar, dtype=torch.float64)
    a_eigs = _eig_summary_from_values(a_eigvals)
    g_eigs = _eig_summary_from_values(g_eigvals)
    a_eigs64 = _eig_summary_from_values(a_eigvals64)
    g_eigs64 = _eig_summary_from_values(g_eigvals64)
    c_fit_eigs = _eig_summary_from_values(_identity_mix_eigvalues(g_eigvals, rho_fit))
    c_eigs = _eig_summary_from_values(_identity_mix_eigvalues(g_eigvals, rho))
    c_fit_eigs64 = _eig_summary_from_values(_identity_mix_eigvalues(g_eigvals64, rho_fit))
    c_eigs64 = _eig_summary_from_values(_identity_mix_eigvalues(g_eigvals64, rho))
    eig_s = time.perf_counter() - eig_start
    print(
        "OBR_STANDALONE_KFAC_FACTOR_EIG "
        f"module={module_name} "
        f"a_min={a_eigs['min']:.9g} a_max={a_eigs['max']:.9g} "
        f"a_neg={int(a_eigs['num_negative'])} "
        f"g_min={g_eigs['min']:.9g} g_max={g_eigs['max']:.9g} "
        f"g_neg={int(g_eigs['num_negative'])} "
        f"rho_fit={rho_fit:.9g} "
        f"c_fit_min={c_fit_eigs['min']:.9g} c_fit_max={c_fit_eigs['max']:.9g} "
        f"c_fit_neg={int(c_fit_eigs['num_negative'])} "
        f"rho={rho:.9g} "
        f"c_min={c_eigs['min']:.9g} c_max={c_eigs['max']:.9g} "
        f"c_neg={int(c_eigs['num_negative'])} "
        f"eig_s={eig_s:.6f}",
        flush=True,
    )
    print(
        "OBR_STANDALONE_KFAC_FACTOR_EIG64 "
        f"module={module_name} "
        f"a_min={a_eigs64['min']:.9g} a_max={a_eigs64['max']:.9g} "
        f"a_neg={int(a_eigs64['num_negative'])} "
        f"g_min={g_eigs64['min']:.9g} g_max={g_eigs64['max']:.9g} "
        f"g_neg={int(g_eigs64['num_negative'])} "
        f"rho_fit={rho_fit:.9g} "
        f"c_fit_min={c_fit_eigs64['min']:.9g} c_fit_max={c_fit_eigs64['max']:.9g} "
        f"c_fit_neg={int(c_fit_eigs64['num_negative'])} "
        f"rho={rho:.9g} "
        f"c_min={c_eigs64['min']:.9g} c_max={c_eigs64['max']:.9g} "
        f"c_neg={int(c_eigs64['num_negative'])} "
        f"eig_s={eig_s:.6f}",
        flush=True,
    )

    result = {
        "module": module_name,
        "state_key": state_key,
        "eps": float(args.adaptive_rho_eps),
        "samples_total": int(total_samples),
        "train_samples": int(train_samples),
        "heldout_samples": int(heldout_samples),
        "rho": float(rho),
        "rho_chosen": float(rho),
        "rho_fit": rho_fit,
        "fallback_reason": fallback_reason,
        "a": float(train_fit["a"]),
        "b": float(train_fit["b"]),
        "train_corr_fit": float(train_fit["corr_fit"]),
        "train_corr_q0": float(train_fit["corr_q0"]),
        "train_corr_q1": train_corr_q1,
        "train_corr_qrho_fit": float(train_corr_qrho_fit),
        "train_corr_qrho": float(train_corr_qrho),
        "eval_key": eval_key,
        "eval_corr_fit": corr_fit,
        "eval_corr_q0": corr_q0,
        "eval_corr_q1": corr_q1,
        "eval_corr_qrho_fit": float(eval_corr_qrho_fit),
        "eval_corr_qrho": float(eval_corr_qrho),
        "eval_corr_improvement": float(corr_improvement),
        "trace_mean_before": float(trace_mean_before.item()),
        "trace_mean_after": float(trace_mean_after.item()),
        "a_asym_rel": float(a_asym_rel),
        "g_asym_rel": float(g_asym_rel),
        "a_eigs": a_eigs,
        "gbar_eigs": g_eigs,
        "c_rho_fit_eigs": c_fit_eigs,
        "c_rho_eigs": c_eigs,
        "a_eigs_fp64": a_eigs64,
        "gbar_eigs_fp64": g_eigs64,
        "c_rho_fit_eigs_fp64": c_fit_eigs64,
        "c_rho_eigs_fp64": c_eigs64,
        "eig_seconds": eig_s,
        "fit_seconds": time.perf_counter() - fit_start,
        "directions": direction_rows,
    }
    if heldout_fit is not None:
        result["heldout_rho_fit"] = float(heldout_fit["rho"])
        result["rho_split_abs_delta"] = abs(rho_fit - float(heldout_fit["rho"]))
        result["heldout_fit_corr_fit"] = float(heldout_fit["corr_fit"])
        result["heldout_fit_corr_q0"] = float(heldout_fit["corr_q0"])
        result["heldout_fit_corr_q1"] = float(heldout_fit["corr_q1"])

    print(
        "OBR_STANDALONE_ADAPTIVE_RHO "
        f"module={module_name} rho_chosen={rho:.9g} rho={rho:.9g} rho_fit={rho_fit:.9g} "
        f"a={float(train_fit['a']):.9g} b={float(train_fit['b']):.9g} "
        f"eval_key={eval_key} corr_q0={corr_q0:.9g} corr_q1={corr_q1:.9g} "
        f"corr_qrho_fit={eval_corr_qrho_fit:.9g} corr_qrho={eval_corr_qrho:.9g} "
        f"corr_fit={corr_fit:.9g} "
        f"corr_improvement={corr_improvement:.9g} "
        f"trace_mean_after={float(trace_mean_after.item()):.9g} "
        f"fallback_reason={fallback_reason or 'none'}",
        flush=True,
    )

    return {
        "result": result,
        "module_name": module_name,
        "state_key": state_key,
        "A": a_factor,
        "Gbar": gbar,
        "W0": w0,
    }


@torch.no_grad()
def _collect_obr_input_factor_for_module(
    base_layer: torch.nn.Module,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    config: StandaloneConfig,
    device: torch.device,
    module_name: str,
) -> dict[str, torch.Tensor]:
    layer = copy.deepcopy(base_layer).to(device)
    layer.eval()
    module = resolve_module(layer, module_name)
    wrapper = OBRWrapper(module)
    wrapper.name = module_name

    def add_batch(_, inp, out):
        wrapper.add_batch(inp[0].data, out.data)

    handle = module.register_forward_hook(add_batch)
    try:
        for sample_idx in range(config.calibration.nsamples):
            layer(inps[sample_idx].unsqueeze(0), **layer_kwargs(cache, 1))
    finally:
        handle.remove()

    result = {
        "A": wrapper.H.detach().float().clone(),
        "scaler_row": wrapper.scaler_row.detach().float().clone(),
    }
    wrapper.free()
    layer = layer.cpu()
    del layer
    cleanup_memory()
    return result


def _adaptive_rho_directions(
    w0: torch.Tensor,
    baseline_weight: torch.Tensor,
    scaler_row: torch.Tensor,
    config: StandaloneConfig,
    module_name: str,
) -> dict[str, torch.Tensor]:
    sparsity_ratio = config.compression.sparsity_ratio
    if sparsity_ratio is None:
        sparsity_ratio = 0.5
    retained = wanda_pruning(
        w0,
        scaler_row,
        float(sparsity_ratio),
        config.compression.prune_n,
        config.compression.prune_m,
        config.compression.prune_score,
        config.compression.ria_alpha,
    ).to(device=w0.device, dtype=w0.dtype)
    w_prune = w0 * retained

    quantizer = configure_weight_quantizer(config, module_name)
    quantizer.find_params(w0)
    w_quant, _, _ = quantizer.fake_quantize(w0)
    if w_quant is None:
        w_quant = w0

    prune_quantizer = configure_weight_quantizer(config, module_name)
    prune_quantizer.find_params(w_prune)
    w_prune_quant, _, _ = prune_quantizer.fake_quantize(w_prune)
    if w_prune_quant is None:
        w_prune_quant = w_prune

    return {
        "prune": w_prune - w0,
        "quant": w_quant.float() - w0,
        "prune_quant": w_prune_quant.float() - w0,
        "obr": baseline_weight.float() - w0,
    }


def _adaptive_rho_total_samples(args: argparse.Namespace, config: StandaloneConfig) -> int:
    if args.adaptive_rho_samples > 0:
        requested = int(args.adaptive_rho_samples)
    elif args.tail_kl_samples > 0:
        requested = int(args.tail_kl_samples)
    else:
        requested = min(int(config.calibration.nsamples), 8)
    return max(1, min(requested, int(config.calibration.nsamples)))


def _adaptive_rho_split_samples(total_samples: int) -> tuple[int, int]:
    total_samples = max(1, int(total_samples))
    if total_samples < 2:
        return total_samples, 0
    train_samples = max(1, total_samples // 2)
    return train_samples, total_samples - train_samples


@torch.no_grad()
def _adaptive_kl_target_for_direction(
    model: LlamaForCausalLM,
    layer_idx: int,
    base_layer: torch.nn.Module,
    base_state: dict[str, torch.Tensor],
    state_key: str,
    w0: torch.Tensor,
    delta: torch.Tensor,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    device: torch.device,
    *,
    eps: float,
    samples: int,
    sample_offset: int,
    batch_size: int,
) -> dict[str, float]:
    kl_plus = _tail_kl_for_weight_delta(
        model,
        layer_idx,
        base_layer,
        base_state,
        state_key,
        w0,
        delta,
        inps,
        cache,
        device,
        scale=eps,
        samples=samples,
        sample_offset=sample_offset,
        batch_size=batch_size,
    )
    kl_minus = _tail_kl_for_weight_delta(
        model,
        layer_idx,
        base_layer,
        base_state,
        state_key,
        w0,
        delta,
        inps,
        cache,
        device,
        scale=-eps,
        samples=samples,
        sample_offset=sample_offset,
        batch_size=batch_size,
    )
    y_raw = (kl_plus + kl_minus) / (eps * eps)
    y = max(0.0, y_raw)
    return {
        "kl_plus": float(kl_plus),
        "kl_minus": float(kl_minus),
        "y_raw": float(y_raw),
        "y": float(y),
    }


@torch.no_grad()
def _tail_kl_for_weight_delta(
    model: LlamaForCausalLM,
    layer_idx: int,
    base_layer: torch.nn.Module,
    base_state: dict[str, torch.Tensor],
    state_key: str,
    w0: torch.Tensor,
    delta: torch.Tensor,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    device: torch.device,
    *,
    scale: float,
    samples: int,
    sample_offset: int,
    batch_size: int,
) -> float:
    candidate_state = dict(base_state)
    target_dtype = base_state[state_key].dtype
    perturbed = w0 + float(scale) * delta
    candidate_state[state_key] = perturbed.detach().to(
        device="cpu",
        dtype=target_dtype,
    )
    kl = compare_tail_kl_to_fp(
        model,
        layer_idx,
        base_layer,
        candidate_state,
        inps,
        cache,
        device,
        samples=samples,
        batch_size=batch_size,
        sample_offset=sample_offset,
    )
    return float(kl["kl_mean"])


def _adaptive_quadratic_features(
    delta: torch.Tensor,
    a_factor: torch.Tensor,
    gbar: torch.Tensor,
) -> tuple[float, float]:
    delta = delta.to(device=a_factor.device, dtype=torch.float32)
    delta_a = delta.matmul(a_factor)
    q0 = torch.sum(delta_a * delta).item()
    g_delta = gbar.matmul(delta)
    q1 = torch.sum(delta_a * g_delta).item()
    tolerance = 1e-5 * max(1.0, abs(float(q0)), abs(float(q1)))
    if q0 < -tolerance or q1 < -tolerance:
        raise ValueError(
            "Adaptive-rho quadratic features must be nonnegative; "
            f"got q0={q0:.9g}, q1={q1:.9g}"
        )
    if q0 < 0.0:
        q0 = 0.0
    if q1 < 0.0:
        q1 = 0.0
    return float(q0), float(q1)


def _fit_nonnegative_two_feature_model(
    rows: list[dict[str, float]],
    target_key: str,
) -> dict[str, object]:
    q0 = torch.tensor([float(row["q0"]) for row in rows], dtype=torch.float64)
    q1 = torch.tensor([float(row["q1"]) for row in rows], dtype=torch.float64)
    y = torch.tensor([float(row[target_key]) for row in rows], dtype=torch.float64)
    x = torch.stack((q0, q1), dim=1)
    scales = torch.linalg.norm(x, dim=0).clamp_min(1.0)
    x_scaled = x / scales
    candidates = []

    try:
        scaled_solution = torch.linalg.lstsq(x_scaled, y).solution[:2]
        if torch.all(scaled_solution >= -1e-12):
            coeff = torch.clamp(scaled_solution, min=0.0) / scales
            candidates.append((float(coeff[0].item()), float(coeff[1].item()), "both"))
    except RuntimeError:
        pass

    denom_q0 = torch.dot(q0, q0).clamp_min(torch.finfo(torch.float64).eps)
    denom_q1 = torch.dot(q1, q1).clamp_min(torch.finfo(torch.float64).eps)
    candidates.append((max(0.0, float((torch.dot(q0, y) / denom_q0).item())), 0.0, "q0"))
    candidates.append((0.0, max(0.0, float((torch.dot(q1, y) / denom_q1).item())), "q1"))
    candidates.append((0.0, 0.0, "zero"))

    best = None
    for a_value, b_value, active_set in candidates:
        evaluated = _evaluate_adaptive_fit(rows, target_key, a_value, b_value)
        evaluated["active_set"] = active_set
        if best is None or float(evaluated["sse"]) < float(best["sse"]):
            best = evaluated
    if best is None:
        raise RuntimeError("No adaptive-rho fit candidates were evaluated")
    return best


def _evaluate_adaptive_fit(
    rows: list[dict[str, float]],
    target_key: str,
    a_value: float,
    b_value: float,
) -> dict[str, object]:
    y = [float(row[target_key]) for row in rows]
    q0 = [float(row["q0"]) for row in rows]
    q1 = [float(row["q1"]) for row in rows]
    pred = [float(a_value) * q0_i + float(b_value) * q1_i for q0_i, q1_i in zip(q0, q1)]
    sse = sum((pred_i - y_i) ** 2 for pred_i, y_i in zip(pred, y))
    denom = float(a_value) + float(b_value)
    rho = 0.0 if denom <= 0.0 else float(b_value) / denom
    return {
        "a": float(a_value),
        "b": float(b_value),
        "rho": float(rho),
        "sse": float(sse),
        "corr_fit": _pearson_corr(y, pred),
        "corr_q0": _pearson_corr(y, q0),
        "corr_q1": _pearson_corr(y, q1),
        "predictions": pred,
    }


def _adaptive_rho_correlation(
    rows: list[dict[str, float]],
    target_key: str,
    rho: float,
) -> float:
    y = [float(row[target_key]) for row in rows]
    qrho = [_mix_q(float(row["q0"]), float(row["q1"]), rho) for row in rows]
    return _pearson_corr(y, qrho)


def _pearson_corr(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return float("nan")
    left_tensor = torch.tensor(left, dtype=torch.float64)
    right_tensor = torch.tensor(right, dtype=torch.float64)
    left_centered = left_tensor - left_tensor.mean()
    right_centered = right_tensor - right_tensor.mean()
    denom = torch.linalg.norm(left_centered) * torch.linalg.norm(right_centered)
    if float(denom.item()) <= torch.finfo(torch.float64).eps:
        return float("nan")
    return float((torch.dot(left_centered, right_centered) / denom).item())


def _mix_q(q0: float, q1: float, rho: float) -> float:
    return (1.0 - float(rho)) * float(q0) + float(rho) * float(q1)


def _relative_asymmetry(matrix: torch.Tensor) -> float:
    values = matrix.detach().float()
    denom = torch.linalg.norm(values).clamp_min(torch.finfo(torch.float32).eps)
    return float((torch.linalg.norm(values - values.t()) / denom).item())


def _symmetric_eigvalues(matrix: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    values = matrix.detach().to(dtype=dtype)
    sym = 0.5 * (values + values.t())
    return torch.linalg.eigvalsh(sym)


def _identity_mix_eigvalues(eigvals: torch.Tensor, rho: float) -> torch.Tensor:
    rho = float(rho)
    return (1.0 - rho) + rho * eigvals.detach()


def _eig_summary_from_values(eigvals: torch.Tensor) -> dict[str, float]:
    values = eigvals.detach()
    min_value = float(values.min().item())
    max_value = float(values.max().item())
    scale = max(1.0, abs(min_value), abs(max_value))
    negative_tol = -1e-6 * scale
    return {
        "min": min_value,
        "max": max_value,
        "mean": float(values.mean().item()),
        "num_negative": float((values < negative_tol).sum().item()),
        "negative_tol": float(negative_tol),
    }


@torch.no_grad()
def _finalize_adaptive_rho_post_obr(
    context: dict[str, object],
    baseline_state: dict[str, torch.Tensor],
    candidate_state: dict[str, torch.Tensor],
) -> None:
    result = context["result"]
    state_key = str(context["state_key"])
    a_factor = context["A"]
    gbar = context["Gbar"]
    w0 = context["W0"]
    if not isinstance(result, dict):
        raise TypeError("adaptive-rho context result must be a dict")
    if not isinstance(a_factor, torch.Tensor) or not isinstance(gbar, torch.Tensor):
        raise TypeError("adaptive-rho factors must be tensors")
    if not isinstance(w0, torch.Tensor):
        raise TypeError("adaptive-rho W0 must be a tensor")

    rho = float(result["rho"])
    post = {}
    for label, state in (("baseline", baseline_state), ("candidate", candidate_state)):
        if state_key not in state:
            continue
        delta = state[state_key].detach().to(device=w0.device, dtype=torch.float32) - w0
        q0, q1 = _adaptive_quadratic_features(delta, a_factor, gbar)
        post[label] = {
            "q0": q0,
            "q1": q1,
            "q_rho": _mix_q(q0, q1, rho),
        }

    before_row = next(
        (row for row in result.get("directions", []) if row.get("name") == "prune_quant"),
        None,
    )
    if before_row is not None:
        before_qrho = _mix_q(float(before_row["q0"]), float(before_row["q1"]), rho)
        post["before_prune_quant"] = {
            "q0": float(before_row["q0"]),
            "q1": float(before_row["q1"]),
            "q_rho": before_qrho,
        }
        for label in ("baseline", "candidate"):
            if label in post:
                post[label]["q_rho_decreased_vs_before"] = (
                    float(post[label]["q_rho"]) < before_qrho
                )

    result["post_obr"] = post
    if "candidate" in post:
        before_value = float(post.get("before_prune_quant", {}).get("q_rho", float("nan")))
        baseline_value = float(post.get("baseline", {}).get("q_rho", float("nan")))
        candidate_value = float(post["candidate"]["q_rho"])
        print(
            "OBR_STANDALONE_ADAPTIVE_RHO_POST "
            f"module={context['module_name']} "
            f"q_before={before_value:.9g} "
            f"q_after_baseline={baseline_value:.9g} "
            f"q_after_candidate={candidate_value:.9g} "
            f"before_qrho={before_value:.9g} "
            f"baseline_qrho={baseline_value:.9g} "
            f"candidate_qrho={candidate_value:.9g} "
            f"candidate_decreased={post['candidate'].get('q_rho_decreased_vs_before')}",
            flush=True,
        )


def _cleanup_adaptive_rho_context(context: dict[str, object]) -> None:
    for key in ("A", "Gbar", "W0"):
        context.pop(key, None)
    cleanup_memory()


@torch.no_grad()
def _advance_inputs_to_layer(
    model: LlamaForCausalLM,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    if args.layer_idx == 0:
        return inps

    layers = model.model.layers
    for layer_idx in range(args.layer_idx):
        layer = layers[layer_idx].to(device)
        layer.eval()
        outs = torch.zeros_like(inps)
        for sample_idx in range(inps.shape[0]):
            outs[sample_idx] = layer(
                inps[sample_idx].unsqueeze(0),
                **layer_kwargs(cache, 1),
            )[0]
        layers[layer_idx] = layer.cpu()
        del layer
        cleanup_memory()
        inps = outs
    return inps


@torch.no_grad()
def _run_reference_impl(
    base_layer: torch.nn.Module,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    config: StandaloneConfig,
    device: torch.device,
    *,
    label: str,
    options: LayerRunnerOptions,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    layer = copy.deepcopy(base_layer).to(device)
    reference_layer = copy.deepcopy(base_layer).to(device)
    layer.eval()
    reference_layer.eval()

    result: dict[str, object] = {
        "label": label,
        "groups": [],
    }
    use_qep = float(config.compression.qep_alpha) != 0.0

    total_start = time.perf_counter()
    for group_index, group_names in enumerate(SEQUENTIAL_GROUPS):
        if group_index not in options.selected_groups:
            continue
        names = list(group_names)
        if options.selected_modules is not None:
            names = [name for name in names if name in options.selected_modules]
            if not names:
                continue

        wrappers: dict[str, ReferenceOBRWrapper] = {}
        target_inputs: dict[str, torch.Tensor] = {}
        handles = []
        reference_handles = []
        for module_name in names:
            module = resolve_module(layer, module_name)
            wrapper = ReferenceOBRWrapper(module)
            wrapper.quantizer = configure_weight_quantizer(config, module_name)
            wrapper.name = module_name
            wrappers[module_name] = wrapper

            def capture_target(_, inp, _out, module_name=module_name):
                target_inputs[module_name] = inp[0].data

            def add_batch(_, inp, out, module_name=module_name):
                wrappers[module_name].add_batch(
                    inp[0].data,
                    out.data,
                    target_inp=target_inputs.get(module_name) if use_qep else None,
                )

            handles.append(module.register_forward_hook(add_batch))
            if use_qep:
                reference_module = resolve_module(reference_layer, module_name)
                reference_handles.append(reference_module.register_forward_hook(capture_target))

        sync_device(device)
        collect_start = time.perf_counter()
        for sample_idx in range(config.calibration.nsamples):
            target_inputs.clear()
            sample = inps[sample_idx].unsqueeze(0)
            kwargs = layer_kwargs(cache, 1)
            if use_qep:
                reference_layer(sample, **kwargs)
            layer(sample, **kwargs)
        sync_device(device)
        collect_s = time.perf_counter() - collect_start

        for handle in handles:
            handle.remove()
        for handle in reference_handles:
            handle.remove()

        module_results = []
        solve_start = time.perf_counter()
        for module_name, wrapper in wrappers.items():
            module_start = time.perf_counter()
            wrapper.optimal_brain_restoration(**obr_kwargs(config))
            sync_device(device)
            method_s = time.perf_counter() - module_start
            module_results.append({"module": module_name, "method_s": method_s})
            wrapper.free()
        sync_device(device)
        solve_s = time.perf_counter() - solve_start

        if options.profile_stdout:
            print(
                "OBR_STANDALONE_ONE_BLOCK "
                f"label={label} group={group_index} modules={','.join(names)} "
                f"collect_s={collect_s:.6f} solve_s={solve_s:.6f}",
                flush=True,
            )
        result["groups"].append(
            {
                "group_index": group_index,
                "modules": names,
                "collect_s": collect_s,
                "solve_s": solve_s,
                "module_results": module_results,
            }
        )

    output_vs_fp = compare_layer_outputs(
        reference_layer,
        layer,
        inps,
        cache,
        device,
        compare_samples=options.compare_samples,
        forward_batch_size=options.forward_batch_size,
    )
    state = floating_state_dict(layer)
    result["solve_s"] = sum(float(group["solve_s"]) for group in result["groups"])
    result["collect_s"] = sum(float(group["collect_s"]) for group in result["groups"])
    result["total_s"] = time.perf_counter() - total_start
    result["output_vs_fp"] = output_vs_fp
    result["module_sparsity"] = module_sparsity(layer)

    layer = layer.cpu()
    reference_layer = reference_layer.cpu()
    del layer
    del reference_layer
    cleanup_memory()
    return result, state


@torch.no_grad()
def _compare_impls(
    base_layer: torch.nn.Module,
    baseline_state: dict[str, torch.Tensor],
    candidate_state: dict[str, torch.Tensor],
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    config: StandaloneConfig,
    device: torch.device,
    options: LayerRunnerOptions,
) -> dict[str, object]:
    del config
    baseline_layer = copy.deepcopy(base_layer).to(device)
    candidate_layer = copy.deepcopy(base_layer).to(device)
    baseline_layer.load_state_dict(baseline_state, strict=False)
    candidate_layer.load_state_dict(candidate_state, strict=False)
    output = compare_layer_outputs(
        baseline_layer,
        candidate_layer,
        inps,
        cache,
        device,
        compare_samples=options.compare_samples,
        forward_batch_size=options.forward_batch_size,
    )
    baseline_layer = baseline_layer.cpu()
    candidate_layer = candidate_layer.cpu()
    del baseline_layer
    del candidate_layer
    cleanup_memory()
    return {
        "weights": _state_diff_metrics(baseline_state, candidate_state),
        "output": output,
    }


@torch.no_grad()
def compare_tail_kl_to_fp(
    model: LlamaForCausalLM,
    layer_idx: int,
    fp_layer: torch.nn.Module,
    candidate_state: dict[str, torch.Tensor],
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    device: torch.device,
    *,
    samples: int,
    batch_size: int,
    sample_offset: int = 0,
) -> dict[str, float]:
    sample_offset = max(0, int(sample_offset))
    if sample_offset >= inps.shape[0]:
        raise ValueError(
            f"sample_offset={sample_offset} is outside captured samples "
            f"(nsamples={inps.shape[0]})"
        )
    total = min(inps.shape[0] - sample_offset, max(1, int(samples)))
    batch_size = max(1, int(batch_size))
    fp_layer = copy.deepcopy(fp_layer).to(device)
    candidate_layer = copy.deepcopy(fp_layer).to(device)
    candidate_layer.load_state_dict(candidate_state, strict=False)
    fp_layer.eval()
    candidate_layer.eval()

    tail_start_layer = layer_idx + 1
    _move_decoder_tail_from(model, tail_start_layer, device)

    kl_sum = 0.0
    token_count = 0
    start = time.perf_counter()
    stop = sample_offset + total
    for begin in range(sample_offset, stop, batch_size):
        end = min(begin + batch_size, stop)
        kwargs = layer_kwargs(cache, end - begin)
        fp_hidden = fp_layer(inps[begin:end], **kwargs)[0]
        candidate_hidden = candidate_layer(inps[begin:end], **kwargs)[0]
        fp_logits = _forward_decoder_tail_logits(
            model,
            tail_start_layer,
            fp_hidden,
            cache,
        )
        candidate_logits = _forward_decoder_tail_logits(
            model,
            tail_start_layer,
            candidate_hidden,
            cache,
        )
        fp_shift = fp_logits[..., :-1, :].contiguous()
        candidate_shift = candidate_logits[..., :-1, :].contiguous()
        fp_log_probs = F.log_softmax(fp_shift, dim=-1)
        candidate_log_probs = F.log_softmax(candidate_shift, dim=-1)
        kl_sum += F.kl_div(
            candidate_log_probs,
            fp_log_probs.exp(),
            reduction="sum",
        ).item()
        token_count += fp_shift.shape[0] * fp_shift.shape[1]
        del (
            fp_hidden,
            candidate_hidden,
            fp_logits,
            candidate_logits,
            fp_shift,
            candidate_shift,
            fp_log_probs,
            candidate_log_probs,
        )
        cleanup_memory()

    sync_device(device)
    fp_layer = fp_layer.cpu()
    candidate_layer = candidate_layer.cpu()
    del fp_layer, candidate_layer
    cleanup_memory()
    return {
        "samples": float(total),
        "sample_offset": float(sample_offset),
        "tokens": float(token_count),
        "kl_sum": float(kl_sum),
        "kl_mean": float(kl_sum / max(token_count, 1)),
        "seconds": time.perf_counter() - start,
    }


def _move_decoder_tail_from(
    model: LlamaForCausalLM,
    start_layer_idx: int,
    device: torch.device,
) -> None:
    for idx in range(start_layer_idx, len(model.model.layers)):
        model.model.layers[idx] = model.model.layers[idx].to(device)
    model.model.norm = model.model.norm.to(device)
    model.lm_head = model.lm_head.to(device)


def _forward_decoder_tail_logits(
    model: LlamaForCausalLM,
    start_layer_idx: int,
    hidden_states: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
) -> torch.Tensor:
    kwargs = layer_kwargs(cache, hidden_states.shape[0])
    for decoder_layer in model.model.layers[start_layer_idx:]:
        hidden_states = decoder_layer(hidden_states, **kwargs)[0]
    hidden_states = model.model.norm(hidden_states)
    return model.lm_head(hidden_states).float()


def _state_diff_metrics(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> dict[str, float]:
    sq_sum = 0.0
    abs_sum = 0.0
    max_abs = 0.0
    count = 0
    for key, left_value in left.items():
        if key not in right:
            continue
        diff = left_value.float() - right[key].float()
        sq_sum += diff.pow(2).sum().item()
        abs_sum += diff.abs().sum().item()
        max_abs = max(max_abs, diff.abs().max().item())
        count += diff.numel()
    mse = sq_sum / max(count, 1)
    return {
        "mse": mse,
        "rmse": mse**0.5,
        "mae": abs_sum / max(count, 1),
        "max_abs": max_abs,
        "numel": float(count),
    }


def _assert_exact(comparison: dict[str, object], atol: float) -> None:
    weight_max_abs = float(comparison["weights"]["max_abs"])
    output_max_abs = float(comparison["output"]["max_abs"])
    failures = []
    if weight_max_abs > atol:
        failures.append(f"weights max_abs={weight_max_abs:.9g} > {atol:.9g}")
    if output_max_abs > atol:
        failures.append(f"outputs max_abs={output_max_abs:.9g} > {atol:.9g}")
    if failures:
        raise AssertionError("Exact-match check failed: " + "; ".join(failures))


def _result_config(config: StandaloneConfig, args: argparse.Namespace) -> dict[str, object]:
    return {
        "input_model": config.model.input_model,
        "layer_idx": args.layer_idx,
        "only_modules": args.only_modules,
        "groups": args.groups,
        "backend": config.backend.name,
        "baseline_standalone_backend": args.baseline_standalone_backend,
        "pcg_iters": config.backend.pcg_iters,
        "pcg_iters_override": args.pcg_iters,
        "candidate_pcg_iters_override": args.candidate_pcg_iters,
        "kfac_collector": args.kfac_collector,
        "curvlinops_fisher_type": args.curvlinops_fisher_type,
        "curvlinops_mc_samples": args.curvlinops_mc_samples,
        "curvlinops_kfac_approx": args.curvlinops_kfac_approx,
        "curvlinops_seed": args.curvlinops_seed,
        "curvlinops_force_fp32": args.curvlinops_force_fp32,
        "tail_kl_samples": args.tail_kl_samples,
        "tail_kl_batch_size": args.tail_kl_batch_size,
        "adaptive_rho": args.adaptive_rho,
        "adaptive_rho_eps": args.adaptive_rho_eps,
        "adaptive_rho_samples": args.adaptive_rho_samples,
        "adaptive_rho_min_corr_improvement": args.adaptive_rho_min_corr_improvement,
        "kfac_g_mode": config.backend.kfac_g_mode,
        "kfac_g_transform": config.backend.kfac_g_transform,
        "kfac_g_alpha": config.backend.kfac_g_alpha,
        "kfac_g_damping": config.backend.kfac_g_damping,
        "kfac_g_rho": config.backend.kfac_g_rho,
        "kfac_g_corr_clip": config.backend.kfac_g_corr_clip,
        "kfac_g_spectral_clip_min": config.backend.kfac_g_spectral_clip_min,
        "kfac_g_spectral_clip_max": config.backend.kfac_g_spectral_clip_max,
        "kfac_g_spectral_delta_neg": config.backend.kfac_g_spectral_delta_neg,
        "kfac_g_spectral_delta_pos": config.backend.kfac_g_spectral_delta_pos,
        "kfac_g_max_rows": config.backend.kfac_g_max_rows,
        "kfac_warm_start": config.backend.kfac_warm_start,
        "kfac_warm_start_iters": config.backend.kfac_warm_start_iters,
        "kfac_pcg_log_residual": config.backend.kfac_pcg_log_residual,
        "calib_dataset": config.calibration.dataset,
        "nsamples": config.calibration.nsamples,
        "seqlen": config.calibration.seqlen,
        "w_bits": config.compression.w_bits,
        "w_groupsize": config.compression.w_groupsize,
        "prune_n": config.compression.prune_n,
        "prune_m": config.compression.prune_m,
        "qep_alpha": config.compression.qep_alpha,
        "quant_fit_mode": config.compression.quant_fit_mode,
    }


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype {name!r}")


def _resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    return torch.device(name)


if __name__ == "__main__":
    main()
