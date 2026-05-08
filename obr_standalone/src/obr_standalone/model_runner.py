"""Standalone Llama model OBR runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable

from .backends import load_backend_runner
from .checkpoints import save_state_dict
from .config import StandaloneConfig, load_config
from .data import get_calibration_loader
from .eval import eval_wikitext2_ppl
from .layer_runner import (
    LayerRunnerOptions,
    SEQUENTIAL_GROUPS,
    cleanup_memory,
    layer_kwargs,
    run_layer_obr,
    resolve_module,
    selected_group_indices,
    selected_module_names,
    sync_device,
)
from .models import LlamaForCausalLM, load_llama_model
from .runtime import hf_token, install_default_env, install_paths

install_paths()
install_default_env()

import torch
import torch.nn.functional as F
import transformers


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    config = load_config(args.config)
    _apply_overrides(config, args)
    result = run_model(config, args)
    print(
        "OBR_STANDALONE_MODEL "
        f"layers={len(result['layers'])} "
        f"kfac_s={result['summary']['kfac_s']:.6f} "
        f"collect_s={result['summary']['collect_s']:.6f} "
        f"solve_s={result['summary']['solve_s']:.6f} "
        f"total_s={result['summary']['total_s']:.6f}",
        flush=True,
    )
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"Wrote {output_path}", flush=True)


@torch.no_grad()
def run_model(config: StandaloneConfig, args: argparse.Namespace) -> dict[str, object]:
    if config.model.family != "llama":
        raise ValueError(f"Only llama model family is supported, got {config.model.family!r}")
    if config.rotation.enabled:
        raise ValueError("model_runner currently supports the no-rotate path only")

    device = _resolve_device(args.device)
    dtype = _dtype_from_name(config.model.dtype)
    transformers.set_seed(config.calibration.seed)

    qmodel_load_path = _qmodel_load_path(config, args)
    load_start = time.perf_counter()
    model = load_llama_model(config, dtype, qmodel_path=qmodel_load_path)
    load_s = time.perf_counter() - load_start

    if qmodel_load_path:
        if args.max_layers not in (None, 0):
            raise ValueError(
                "Loaded qmodels are eval/save only; do not combine --load-qmodel-path "
                "with layer compression"
            )
        layer_count = 0
    else:
        layer_count = _resolve_layer_count(model, config, args.max_layers)

    layer_results = []
    data_s = 0.0
    capture_s = 0.0
    if layer_count:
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
        calib_input_ids = torch.cat([input_ids for input_ids, _ in trainloader], dim=0)
        data_s = time.perf_counter() - data_start

        capture_start = time.perf_counter()
        inps, cache = _capture_first_layer_inputs(model, trainloader, config, device)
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
        module_names = _module_names_for_options(options)

        for layer_idx in range(layer_count):
            layer_start = time.perf_counter()
            base_layer = model.model.layers[layer_idx]
            kfac_s = 0.0
            kfac_output_curvature_diag_by_module = None
            kfac_output_curvature_by_module = None
            if _requires_kfac_collection(config):
                kfac_start = time.perf_counter()
                (
                    kfac_output_curvature_diag_by_module,
                    kfac_output_curvature_by_module,
                ) = _collect_layer_kfac_output_curvature(
                    model,
                    layer_idx,
                    inps,
                    calib_input_ids,
                    cache,
                    config,
                    device,
                    module_names,
                    profile_stdout=args.profile_stdout,
                )
                sync_device(device)
                kfac_s = time.perf_counter() - kfac_start
            layer_result, layer_state = run_layer_obr(
                base_layer,
                inps,
                cache,
                config,
                device,
                label=config.backend.name,
                backend_runner=backend_runner,
                options=options,
                kfac_output_curvature_diag_by_module=kfac_output_curvature_diag_by_module,
                kfac_output_curvature_by_module=kfac_output_curvature_by_module,
            )
            compressed_layer = base_layer.to(device)
            compressed_layer.load_state_dict(layer_state, strict=False)
            compressed_layer.eval()
            inps = _forward_layer_inputs(
                compressed_layer,
                inps,
                cache,
                args.forward_batch_size,
                device,
            )
            model.model.layers[layer_idx] = compressed_layer.cpu()
            del compressed_layer
            cleanup_memory()

            layer_result["layer_idx"] = layer_idx
            layer_result["kfac_s"] = kfac_s
            layer_result["total_wall_s"] = time.perf_counter() - layer_start
            layer_results.append(layer_result)
            if args.profile_stdout:
                print(
                    "OBR_STANDALONE_LAYER "
                    f"layer={layer_idx} "
                    f"kfac_s={kfac_s:.6f} "
                    f"collect_s={layer_result['collect_s']:.6f} "
                    f"solve_s={layer_result['solve_s']:.6f} "
                    f"total_s={layer_result['total_wall_s']:.6f}",
                    flush=True,
                )

    total_s = sum(float(layer["total_wall_s"]) for layer in layer_results)
    checkpoint_result = _maybe_save_qmodel(model, config, args)
    eval_result = _maybe_eval_model(model, config, args, device)
    model = model.cpu()
    del model
    cleanup_memory()
    return {
        "config": _result_config(config, args, layer_count),
        "setup": {
            "load_s": load_s,
            "data_s": data_s,
            "capture_s": capture_s,
        },
        "layers": layer_results,
        "checkpoint": checkpoint_result,
        "evaluation": eval_result,
        "summary": {
            "kfac_s": sum(float(layer.get("kfac_s", 0.0)) for layer in layer_results),
            "collect_s": sum(float(layer["collect_s"]) for layer in layer_results),
            "solve_s": sum(float(layer["solve_s"]) for layer in layer_results),
            "total_s": total_s,
        },
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to an obr_standalone YAML config.")
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--groups", default="")
    parser.add_argument("--only-modules", default="")
    parser.add_argument("--nsamples", type=int, default=None)
    parser.add_argument("--compare-samples", type=int, default=0)
    parser.add_argument("--forward-batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--load-qmodel-path", default="")
    parser.add_argument("--save-qmodel-path", default="")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--ppl-max-samples", type=int, default=None)
    parser.add_argument("--ppl-batch-size", type=int, default=None)
    parser.add_argument("--profile-stdout", action="store_true")
    return parser.parse_args(argv)


def _apply_overrides(config: StandaloneConfig, args: argparse.Namespace) -> None:
    if args.nsamples is not None:
        object.__setattr__(config.calibration, "nsamples", args.nsamples)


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
            if options.selected_modules is None or module_name in options.selected_modules:
                names.append(module_name)
    return names


def _collect_layer_kfac_output_curvature(
    model: LlamaForCausalLM,
    layer_idx: int,
    inps: torch.Tensor,
    input_ids: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    config: StandaloneConfig,
    device: torch.device,
    module_names: list[str],
    *,
    profile_stdout: bool,
) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor | str] | None]:
    if not module_names:
        return {}, {}

    mode = config.backend.kfac_g_mode
    max_rows = config.backend.kfac_g_max_rows
    if max_rows is not None and int(max_rows) < 1:
        raise ValueError(f"kfac_g_max_rows must be positive or null, got {max_rows}")

    _move_decoder_tail(model, layer_idx, device)
    model.eval()
    model.requires_grad_(False)

    layer = model.model.layers[layer_idx]
    diag_sums: dict[str, torch.Tensor] = {}
    full_sums: dict[str, torch.Tensor] = {}
    token_counts: dict[str, int] = {}
    full_result: dict[str, torch.Tensor | str] = {}
    handles = []

    for module_name in module_names:
        module = resolve_module(layer, module_name)
        rows = int(module.weight.shape[0])
        if mode == "explicit" and max_rows is not None and rows > int(max_rows):
            full_result[module_name] = "explicit_identity"
            if profile_stdout:
                print(
                    "OBR_STANDALONE_KFAC_EXPLICIT_SKIP "
                    f"layer={layer_idx} module={module_name} rows={rows} "
                    f"max_rows={int(max_rows)} fallback=identity",
                    flush=True,
                )
            continue

        diag_sums[module_name] = torch.zeros((rows,), device=device, dtype=torch.float32)
        if mode == "explicit":
            full_sums[module_name] = torch.zeros((rows, rows), device=device, dtype=torch.float32)
        token_counts[module_name] = 0

        def capture_output(_, _inp, out, module_name=module_name):
            if not isinstance(out, torch.Tensor):
                raise TypeError(
                    f"K-FAC output-curvature collection expects tensor output for {module_name}"
                )
            tracked = out if out.requires_grad else out.detach().requires_grad_(True)

            def collect_grad(grad, module_name=module_name):
                flat = grad.detach().float().reshape(-1, grad.shape[-1])
                diag_sums[module_name].add_(flat.pow(2).sum(dim=0))
                if module_name in full_sums:
                    full_sums[module_name].add_(flat.t().matmul(flat))
                token_counts[module_name] += flat.shape[0]

            tracked.register_hook(collect_grad)
            return tracked

        handles.append(module.register_forward_hook(capture_output))

    if handles:
        try:
            with torch.enable_grad():
                for sample_idx in range(config.calibration.nsamples):
                    hidden_states = inps[sample_idx : sample_idx + 1].to(device)
                    labels = input_ids[sample_idx : sample_idx + 1].to(device)
                    model.zero_grad(set_to_none=True)
                    loss = _forward_tail_loss(
                        model,
                        layer_idx,
                        hidden_states,
                        labels,
                        cache,
                    )
                    loss.backward()
                    del loss, labels, hidden_states
                    cleanup_memory()
        finally:
            for handle in handles:
                handle.remove()

    diag_result: dict[str, torch.Tensor] = {}
    for module_name, diag_sum in diag_sums.items():
        count = max(token_counts[module_name], 1)
        diag = diag_sum / count
        raw_mean = diag.mean().clamp_min(1e-12)
        normalized_diag = (diag / raw_mean).clamp_min(1e-12).cpu()
        if profile_stdout:
            print(
                "OBR_STANDALONE_KFAC_DIAG "
                f"layer={layer_idx} module={module_name} tokens={count} "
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
            if profile_stdout:
                full_diag = full.diagonal()
                offdiag_abs_max = (full - torch.diag(full_diag)).abs().max()
                print(
                    "OBR_STANDALONE_KFAC_FULL "
                    f"layer={layer_idx} module={module_name} shape={tuple(full.shape)} "
                    f"diag_min={float(full_diag.min().item()):.9g} "
                    f"diag_max={float(full_diag.max().item()):.9g} "
                    f"diag_mean={float(full_diag.mean().item()):.9g} "
                    f"offdiag_abs_max={float(offdiag_abs_max.item()):.9g}",
                    flush=True,
                )
            full_result[module_name] = full

    _move_decoder_tail(model, layer_idx, torch.device("cpu"))
    cleanup_memory()
    if mode == "diag":
        return diag_result, None
    return None, full_result


def _forward_tail_loss(
    model: LlamaForCausalLM,
    layer_idx: int,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
) -> torch.Tensor:
    kwargs = layer_kwargs(cache, hidden_states.shape[0])
    for decoder_layer in model.model.layers[layer_idx:]:
        hidden_states = decoder_layer(hidden_states, **kwargs)[0]
    hidden_states = model.model.norm(hidden_states)
    logits = model.lm_head(hidden_states).float()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
    return F.cross_entropy(
        shift_logits.view(-1, model.config.vocab_size),
        shift_labels.view(-1),
    )


def _move_decoder_tail(
    model: LlamaForCausalLM,
    layer_idx: int,
    device: torch.device,
) -> None:
    for idx in range(layer_idx, len(model.model.layers)):
        model.model.layers[idx] = model.model.layers[idx].to(device)
    model.model.norm = model.model.norm.to(device)
    model.lm_head = model.lm_head.to(device)


@torch.no_grad()
def _capture_first_layer_inputs(
    model: LlamaForCausalLM,
    trainloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    config: StandaloneConfig,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
    layers = model.model.layers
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
    cache: dict[str, torch.Tensor | None] = {"attention_mask": None, "position_ids": None}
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
    layers[0] = layers[0].module.cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    model.model.rotary_emb = model.model.rotary_emb.cpu()
    if sample_index["i"] != config.calibration.nsamples:
        raise RuntimeError(
            f"Captured {sample_index['i']} samples, expected {config.calibration.nsamples}"
        )
    return inps, cache


@torch.no_grad()
def _forward_layer_inputs(
    layer: torch.nn.Module,
    inps: torch.Tensor,
    cache: dict[str, torch.Tensor | None],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    outs = torch.zeros_like(inps)
    batch_size = max(1, batch_size)
    for begin in range(0, inps.shape[0], batch_size):
        end = min(begin + batch_size, inps.shape[0])
        outs[begin:end] = layer(inps[begin:end], **layer_kwargs(cache, end - begin))[0]
    sync_device(device)
    return outs


def _resolve_layer_count(
    model: LlamaForCausalLM,
    config: StandaloneConfig,
    max_layers: int | None,
) -> int:
    limit = len(model.model.layers)
    if config.compression.max_obr_layers is not None:
        limit = min(limit, config.compression.max_obr_layers)
    if max_layers is not None:
        if max_layers < 0:
            raise ValueError("--max-layers must be non-negative")
        limit = min(limit, max_layers)
    return limit


def _qmodel_load_path(config: StandaloneConfig, args: argparse.Namespace) -> str | None:
    return args.load_qmodel_path or config.evaluation.load_qmodel_path


def _qmodel_save_path(config: StandaloneConfig, args: argparse.Namespace) -> str | None:
    return args.save_qmodel_path or config.evaluation.save_qmodel_path


def _maybe_save_qmodel(
    model: LlamaForCausalLM,
    config: StandaloneConfig,
    args: argparse.Namespace,
) -> dict[str, object] | None:
    output_path = _qmodel_save_path(config, args)
    if not output_path:
        return None
    saved_path = save_state_dict(model.state_dict(), output_path)
    print(f"OBR_STANDALONE_SAVE_QMODEL path={saved_path}", flush=True)
    return {"path": str(saved_path), "format": "state_dict"}


def _maybe_eval_model(
    model: LlamaForCausalLM,
    config: StandaloneConfig,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, object] | None:
    if args.skip_ppl or not config.evaluation.ppl_eval:
        return None
    if config.evaluation.lm_eval:
        raise NotImplementedError("Standalone lm_eval is not implemented yet; use the legacy bridge")
    max_samples = args.ppl_max_samples
    if max_samples is None:
        max_samples = config.evaluation.ppl_max_samples
    batch_size = args.ppl_batch_size
    if batch_size is None:
        batch_size = config.evaluation.ppl_batch_size
    result = eval_wikitext2_ppl(
        model,
        model_name=config.model.input_model,
        seqlen=config.calibration.seqlen,
        device=device,
        batch_size=batch_size,
        max_samples=max_samples,
    )
    print(
        "OBR_STANDALONE_PPL "
        f"dataset={result['dataset']} "
        f"samples={int(result['samples'])} "
        f"ppl={result['ppl']:.6f} "
        f"seconds={result['seconds']:.6f}",
        flush=True,
    )
    return result


def _result_config(
    config: StandaloneConfig,
    args: argparse.Namespace,
    layer_count: int,
) -> dict[str, object]:
    return {
        "input_model": config.model.input_model,
        "backend": config.backend.name,
        "calib_dataset": config.calibration.dataset,
        "nsamples": config.calibration.nsamples,
        "seqlen": config.calibration.seqlen,
        "layers": layer_count,
        "groups": args.groups,
        "only_modules": args.only_modules,
        "pcg_iters": config.backend.pcg_iters,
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
