"""K-FAC output-curvature spectrum diagnostics for Llama layers."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from .config import StandaloneConfig, load_config
from .data import get_calibration_loader
from .layer_runner import cleanup_memory, resolve_module, sync_device
from .models import LlamaForCausalLM, load_llama_model
from .runtime import hf_token, install_default_env, install_paths

install_paths()
install_default_env()
os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")

import torch
import transformers


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    config = load_config(args.config)
    _apply_overrides(config, args)
    result = run_diagnostics(config, args)
    print(
        "OBR_STANDALONE_KFAC_SPECTRUM_DONE "
        f"targets={len(result['results'])} "
        f"collect_s={result['setup']['collect_s']:.6f} "
        f"spectrum_s={result['setup']['spectrum_s']:.6f}",
        flush=True,
    )
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"Wrote {output_path}", flush=True)


def run_diagnostics(config: StandaloneConfig, args: argparse.Namespace) -> dict[str, object]:
    if config.model.family != "llama":
        raise ValueError(f"Only llama model family is supported, got {config.model.family!r}")
    if config.rotation.enabled:
        raise ValueError("kfac_spectrum_diagnostics currently supports the no-rotate path only")

    device = _resolve_device(args.device)
    dtype = _dtype_from_name(config.model.dtype)
    transformers.set_seed(config.calibration.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    layers = _parse_ints(args.layers)
    module_names = _parse_strings(args.modules)
    if not layers:
        raise ValueError("--layers must select at least one layer")
    if not module_names:
        raise ValueError("--modules must select at least one module")

    load_start = time.perf_counter()
    model = load_llama_model(config, dtype)
    load_s = time.perf_counter() - load_start

    layer_count = len(model.model.layers)
    unknown_layers = [layer for layer in layers if layer < 0 or layer >= layer_count]
    if unknown_layers:
        raise ValueError(f"--layers must be in [0, {layer_count - 1}], got {unknown_layers}")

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

    collect_start = time.perf_counter()
    targets, full_sums, token_counts = _collect_output_curvature(
        model,
        trainloader,
        config,
        args,
        device,
        layers,
        module_names,
    )
    sync_device(device)
    collect_s = time.perf_counter() - collect_start

    spectrum_start = time.perf_counter()
    results = []
    for target in targets:
        key = _target_key(target["layer_idx"], target["module"])
        stats = _spectrum_stats(
            full_sums[key],
            token_counts[key],
            eps=args.eps,
            topk=args.topk,
        )
        entry = {
            **target,
            "tokens": token_counts[key],
            **stats,
        }
        results.append(entry)
        if args.profile_stdout:
            print(
                "OBR_STANDALONE_KFAC_SPECTRUM "
                f"layer={entry['layer_idx']} "
                f"module={entry['module']} "
                f"rows={entry['rows']} "
                f"tokens={entry['tokens']} "
                f"diag_norm_min={entry['diag_norm_min']:.9g} "
                f"diag_norm_max={entry['diag_norm_max']:.9g} "
                f"eig_min={entry['eig_min']:.9g} "
                f"eig_max={entry['eig_max']:.9g} "
                f"eig_p99={entry['eig_p99']:.9g} "
                f"top10_share={entry['top10_share']:.9g} "
                f"participation={entry['participation']:.9g} "
                f"offdiag_energy={entry['offdiag_energy']:.9g}",
                flush=True,
            )
        del full_sums[key]
        cleanup_memory()
    sync_device(device)
    spectrum_s = time.perf_counter() - spectrum_start

    model = model.cpu()
    del model
    cleanup_memory()
    return {
        "config": {
            "input_model": config.model.input_model,
            "calib_dataset": config.calibration.dataset,
            "nsamples": config.calibration.nsamples,
            "seqlen": config.calibration.seqlen,
            "layers": layers,
            "modules": module_names,
            "max_rows": args.max_rows,
            "topk": args.topk,
            "eps": args.eps,
        },
        "setup": {
            "load_s": load_s,
            "data_s": data_s,
            "collect_s": collect_s,
            "spectrum_s": spectrum_s,
        },
        "results": results,
    }


def _collect_output_curvature(
    model: LlamaForCausalLM,
    trainloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    config: StandaloneConfig,
    args: argparse.Namespace,
    device: torch.device,
    layers: list[int],
    module_names: list[str],
) -> tuple[list[dict[str, object]], dict[str, torch.Tensor], dict[str, int]]:
    model = model.to(device)
    model.eval()
    model.requires_grad_(False)

    targets: list[dict[str, object]] = []
    full_sums: dict[str, torch.Tensor] = {}
    token_counts: dict[str, int] = {}
    handles = []
    for layer_idx in layers:
        layer = model.model.layers[layer_idx]
        for module_name in module_names:
            module = resolve_module(layer, module_name)
            rows = int(module.weight.shape[0])
            key = _target_key(layer_idx, module_name)
            if rows > args.max_rows:
                print(
                    "OBR_STANDALONE_KFAC_SPECTRUM_SKIP "
                    f"layer={layer_idx} module={module_name} rows={rows} "
                    f"max_rows={args.max_rows}",
                    flush=True,
                )
                continue
            targets.append({"layer_idx": layer_idx, "module": module_name, "rows": rows})
            full_sums[key] = torch.zeros((rows, rows), device=device, dtype=torch.float32)
            token_counts[key] = 0

            def capture_output(_, _inp, out, key=key, module_name=module_name):
                if not isinstance(out, torch.Tensor):
                    raise TypeError(
                        f"K-FAC spectrum diagnostics expects tensor output for {module_name}"
                    )
                tracked = out if out.requires_grad else out.detach().requires_grad_(True)

                def collect_grad(grad, key=key):
                    flat = grad.detach().float().reshape(-1, grad.shape[-1])
                    full_sums[key].add_(flat.t().matmul(flat))
                    token_counts[key] += flat.shape[0]

                tracked.register_hook(collect_grad)
                return tracked

            handles.append(module.register_forward_hook(capture_output))

    if not targets:
        raise ValueError("No targets left after applying --max-rows")

    try:
        with torch.enable_grad():
            for sample_idx, (input_ids, _target) in enumerate(trainloader):
                input_ids = input_ids.to(device)
                labels = input_ids.clone()
                model.zero_grad(set_to_none=True)
                output = model(input_ids, labels=labels)
                loss = output.loss
                if loss is None:
                    raise RuntimeError("Model did not return a loss for K-FAC diagnostics")
                loss.backward()
                if args.progress_every and (sample_idx + 1) % args.progress_every == 0:
                    print(
                        "OBR_STANDALONE_KFAC_SPECTRUM_PROGRESS "
                        f"samples={sample_idx + 1}/{config.calibration.nsamples}",
                        flush=True,
                    )
                del output, loss, labels, input_ids
                cleanup_memory()
    finally:
        for handle in handles:
            handle.remove()

    return targets, full_sums, token_counts


def _spectrum_stats(
    full_sum: torch.Tensor,
    token_count: int,
    *,
    eps: float,
    topk: int,
) -> dict[str, object]:
    count = max(int(token_count), 1)
    g = full_sum / count
    g = 0.5 * (g + g.t())
    diag = g.diagonal().clamp_min(eps)
    raw_diag_mean = diag.mean()
    diag_norm = diag / raw_diag_mean.clamp_min(eps)
    inv_sqrt = torch.rsqrt(diag)
    corr = inv_sqrt[:, None] * g * inv_sqrt[None, :]
    corr = 0.5 * (corr + corr.t())

    corr_norm_sq = corr.pow(2).sum()
    diag_norm_sq = corr.diagonal().pow(2).sum()
    offdiag_norm_sq = (corr_norm_sq - diag_norm_sq).clamp_min(0.0)
    offdiag_energy = torch.sqrt(offdiag_norm_sq) / corr_norm_sq.clamp_min(eps).sqrt()

    eigvals = torch.linalg.eigvalsh(corr).double()
    eig_sum = eigvals.sum()
    eig_sq_sum = eigvals.pow(2).sum()
    top_count = min(topk, eigvals.numel())
    top_values = eigvals.topk(top_count).values
    top_share = top_values.sum() / eig_sum.clamp_min(eps)
    participation = eig_sum.pow(2) / eig_sq_sum.clamp_min(eps)
    quantiles = torch.quantile(
        eigvals,
        torch.tensor([0.5, 0.9, 0.95, 0.99], device=eigvals.device, dtype=eigvals.dtype),
    )
    negative_count = int((eigvals < -1e-5).sum().item())

    return {
        "raw_diag_mean": float(raw_diag_mean.item()),
        "diag_norm_min": float(diag_norm.min().item()),
        "diag_norm_max": float(diag_norm.max().item()),
        "diag_norm_mean": float(diag_norm.mean().item()),
        "eig_min": float(eigvals.min().item()),
        "eig_max": float(eigvals.max().item()),
        "eig_mean": float(eigvals.mean().item()),
        "eig_sum": float(eig_sum.item()),
        "eig_p50": float(quantiles[0].item()),
        "eig_p90": float(quantiles[1].item()),
        "eig_p95": float(quantiles[2].item()),
        "eig_p99": float(quantiles[3].item()),
        "eig_negative_count": negative_count,
        "top10_share": float(top_share.item()),
        "top_eigvals": [float(value.item()) for value in top_values],
        "participation": float(participation.item()),
        "offdiag_energy": float(offdiag_energy.item()),
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to an obr_standalone YAML config.")
    parser.add_argument("--layers", default="0")
    parser.add_argument("--modules", default="self_attn.o_proj")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--nsamples", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-rows", type=int, default=4096)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--progress-every", type=int, default=8)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--profile-stdout", action="store_true")
    return parser.parse_args(argv)


def _apply_overrides(config: StandaloneConfig, args: argparse.Namespace) -> None:
    if args.dataset is not None:
        object.__setattr__(config.calibration, "dataset", args.dataset)
    if args.nsamples is not None:
        object.__setattr__(config.calibration, "nsamples", args.nsamples)


def _parse_ints(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _parse_strings(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _target_key(layer_idx: int, module_name: str) -> str:
    return f"layer{layer_idx}.{module_name}"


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
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


if __name__ == "__main__":
    main()
