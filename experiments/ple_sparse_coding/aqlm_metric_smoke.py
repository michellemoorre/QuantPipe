#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ple_sparse_coding.codec import gpu_kmeans, load_sparse_ple_payload, make_dct_basis


DEFAULT_MODEL_ID = "google/gemma-4-E2B-it"
DEFAULT_LAYERS = (2, 4, 9, 12)


@dataclass
class MetricAQResult:
    layer: int
    variant: str
    metric: str
    stages: int
    num_codes: int
    beam_size: int
    train_tokens: int
    val_tokens: int
    normalized_tail: bool
    lowband_r: int
    raw_full_rel_mse: float
    raw_tail_rel_mse: float
    metric_full_rel_mse: float
    metric_tail_rel_mse: float
    lowband_raw_rel_mse: float
    seconds: float
    est_total_mib_q4_lowband_q8_gain: float | None


def parse_ints(raw: str | None, default: Iterable[int]) -> list[int]:
    if raw is None or raw.strip() == "":
        return list(default)
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_names(raw: str | None, default: Iterable[str]) -> list[str]:
    if raw is None or raw.strip() == "":
        return list(default)
    return [part.strip() for part in raw.split(",") if part.strip()]


def stable_name_offset(name: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(name)) % 997


def find_ple_weight(model: torch.nn.Module) -> torch.Tensor:
    for module in model.modules():
        if hasattr(module, "embed_tokens_per_layer"):
            emb = module.embed_tokens_per_layer
            if not hasattr(emb, "weight"):
                raise RuntimeError("embed_tokens_per_layer exists but does not expose weight")
            return emb.weight
    raise RuntimeError("Could not find embed_tokens_per_layer.weight")


def normalize_diag(weight: torch.Tensor, *, clip: float, power: float) -> torch.Tensor:
    out = weight.float().clamp_min(1.0e-8)
    out = out / out.mean(dim=-1, keepdim=True).clamp_min(1.0e-8)
    if power != 1.0:
        out = out.pow(float(power))
        out = out / out.mean(dim=-1, keepdim=True).clamp_min(1.0e-8)
    if clip > 0:
        out = out.clamp(max=float(clip))
        out = out / out.mean(dim=-1, keepdim=True).clamp_min(1.0e-8)
    return out.clamp_min(1.0e-8)


def build_consumer_diag(
    model: torch.nn.Module,
    *,
    num_layers: int,
    ple_dim: int,
    clip: float,
    power: float,
) -> torch.Tensor:
    modules = dict(model.named_modules())
    rows = []
    for layer_idx in range(num_layers):
        proj_name = f"model.language_model.layers.{layer_idx}.per_layer_projection"
        norm_name = f"model.language_model.layers.{layer_idx}.post_per_layer_input_norm"
        if proj_name not in modules:
            raise RuntimeError(f"Missing PLE consumer projection module {proj_name!r}")
        proj_weight = modules[proj_name].weight.detach().float().cpu()
        if proj_weight.ndim != 2 or int(proj_weight.shape[1]) != ple_dim:
            raise RuntimeError(
                f"{proj_name}.weight shape {tuple(proj_weight.shape)} is incompatible with ple_dim={ple_dim}"
            )
        if norm_name in modules and hasattr(modules[norm_name], "weight"):
            norm_weight = modules[norm_name].weight.detach().float().cpu()
            if int(norm_weight.numel()) == int(proj_weight.shape[0]):
                proj_weight = proj_weight * norm_weight.view(-1, 1)
        rows.append(proj_weight.square().sum(dim=0))
    return normalize_diag(torch.stack(rows, dim=0), clip=clip, power=power)


def load_diag_file(
    path: Path,
    *,
    num_layers: int,
    ple_dim: int,
    clip: float,
    power: float,
) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        for key in (
            "weights",
            "objective_weights",
            "ple_objective_weights",
            "ple_fisher_diag",
            "fisher_diag",
            "grad_diag",
            "diag",
        ):
            if key in payload:
                payload = payload[key]
                break
        else:
            raise RuntimeError(f"{path} has no supported objective-weight tensor key")
    tensor = torch.as_tensor(payload, dtype=torch.float32)
    if tuple(tensor.shape) == (num_layers, ple_dim):
        return normalize_diag(tensor, clip=clip, power=power)
    if tensor.ndim == 3 and int(tensor.shape[0]) == num_layers and int(tensor.numel()) == num_layers * ple_dim:
        return normalize_diag(tensor.reshape(num_layers, ple_dim), clip=clip, power=power)
    raise RuntimeError(f"{path} shape {tuple(tensor.shape)} is incompatible with {(num_layers, ple_dim)}")


def build_metric_map(
    model: torch.nn.Module,
    *,
    metric_names: list[str],
    objective_weight_file: Path | None,
    num_layers: int,
    ple_dim: int,
    clip: float,
    power: float,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name in metric_names:
        key = name.strip().lower()
        if key in {"identity", "i"}:
            out["identity"] = torch.ones(num_layers, ple_dim, dtype=torch.float32)
        elif key in {"consumer", "consumer_diag", "projection_colnorm"}:
            out["consumer_diag"] = build_consumer_diag(model, num_layers=num_layers, ple_dim=ple_dim, clip=clip, power=power)
        elif key in {"file", "fisher", "fisher_diag", "objective_file"}:
            if objective_weight_file is None:
                print(f"Skipping metric={name}: --objective-weight-file was not provided", flush=True)
                continue
            out["diag_file"] = load_diag_file(
                objective_weight_file,
                num_layers=num_layers,
                ple_dim=ple_dim,
                clip=clip,
                power=power,
            )
        else:
            raise ValueError(f"Unknown metric {name!r}")
    return out


def assign_nearest_metric(x: torch.Tensor, centers: torch.Tensor, chunk: int) -> torch.Tensor:
    labels = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    center_norms = centers.square().sum(dim=1)
    for start in range(0, x.shape[0], chunk):
        stop = min(start + chunk, x.shape[0])
        xb = x[start:stop]
        distances = xb.square().sum(dim=1, keepdim=True) + center_norms.unsqueeze(0) - 2.0 * (xb @ centers.T)
        labels[start:stop] = distances.argmin(dim=1)
    return labels


def update_centers_from_assignments(
    targets: torch.Tensor,
    labels: torch.Tensor,
    old_centers: torch.Tensor,
) -> torch.Tensor:
    centers = torch.zeros_like(old_centers)
    counts = torch.zeros(old_centers.shape[0], dtype=targets.dtype, device=targets.device)
    centers.index_add_(0, labels, targets)
    counts.index_add_(0, labels, torch.ones_like(labels, dtype=targets.dtype))
    nonempty = counts > 0
    centers[nonempty] = centers[nonempty] / counts[nonempty, None]
    centers[~nonempty] = old_centers[~nonempty]
    return centers


def train_residual_codebooks_metric(
    x_metric: torch.Tensor,
    *,
    num_codes: int,
    stages: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    seed: int,
    refit_iters: int,
) -> list[torch.Tensor]:
    codebooks: list[torch.Tensor] = []
    residual = x_metric
    for stage_idx in range(stages):
        centers, labels = gpu_kmeans(
            residual,
            num_codes=num_codes,
            n_iter=kmeans_iters,
            chunk=kmeans_chunk,
            seed=seed + 1009 * stage_idx,
        )
        codebooks.append(centers.contiguous())
        residual = residual - centers[labels]
    if refit_iters <= 0:
        return codebooks

    recon, labels_by_stage = reconstruct_greedy_metric(x_metric, codebooks, chunk=assign_chunk, return_labels=True)
    for _ in range(refit_iters):
        for stage_idx in range(stages):
            labels = labels_by_stage[stage_idx]
            old_contribution = codebooks[stage_idx][labels]
            target = x_metric - recon + old_contribution
            centers = update_centers_from_assignments(target, labels, codebooks[stage_idx])
            new_labels = assign_nearest_metric(target, centers, assign_chunk)
            new_contribution = centers[new_labels]
            recon = recon - old_contribution + new_contribution
            codebooks[stage_idx] = centers.contiguous()
            labels_by_stage[stage_idx] = new_labels
    return codebooks


def reconstruct_greedy_metric(
    x_metric: torch.Tensor,
    codebooks: list[torch.Tensor],
    *,
    chunk: int,
    return_labels: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    residual = x_metric
    recon = torch.zeros_like(x_metric)
    labels_out: list[torch.Tensor] = []
    for centers in codebooks:
        labels = assign_nearest_metric(residual, centers, chunk)
        contribution = centers[labels]
        recon = recon + contribution
        residual = residual - contribution
        if return_labels:
            labels_out.append(labels)
    if return_labels:
        return recon, labels_out
    return recon


def reconstruct_beam_metric(
    x_metric: torch.Tensor,
    codebooks: list[torch.Tensor],
    *,
    beam_size: int,
    chunk: int,
) -> torch.Tensor:
    if beam_size <= 1:
        return reconstruct_greedy_metric(x_metric, codebooks, chunk=chunk)  # type: ignore[return-value]
    pieces = []
    for start in range(0, x_metric.shape[0], chunk):
        stop = min(start + chunk, x_metric.shape[0])
        x = x_metric[start:stop]
        bsz, dim = x.shape
        beam_sums = torch.zeros(bsz, 1, dim, dtype=x.dtype, device=x.device)
        beam_scores = x.square().sum(dim=1, keepdim=True)
        active_beam = 1
        for centers in codebooks:
            residual = x[:, None, :] - beam_sums
            flat_residual = residual.reshape(bsz * active_beam, dim)
            center_norms = centers.square().sum(dim=1)
            distances = (
                flat_residual.square().sum(dim=1, keepdim=True)
                + center_norms.unsqueeze(0)
                - 2.0 * (flat_residual @ centers.T)
            )
            candidate_scores = distances.view(bsz, active_beam * centers.shape[0])
            next_beam = min(int(beam_size), int(candidate_scores.shape[1]))
            top_scores, top_indices = torch.topk(candidate_scores, k=next_beam, dim=1, largest=False)
            prev_beam = top_indices // centers.shape[0]
            center_idx = top_indices % centers.shape[0]
            selected_sums = beam_sums.gather(1, prev_beam.unsqueeze(-1).expand(-1, -1, dim))
            beam_sums = selected_sums + centers[center_idx]
            beam_scores = top_scores
            active_beam = next_beam
        best = beam_scores.argmin(dim=1)
        pieces.append(beam_sums[torch.arange(bsz, device=x.device), best])
    return torch.cat(pieces, dim=0)


def raw_relative_mse(err: torch.Tensor, target: torch.Tensor) -> float:
    return float(err.float().square().sum().div(target.float().square().sum().clamp_min(1.0e-12)).item())


def weighted_relative_mse(err: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> float:
    w = weight.to(device=err.device, dtype=torch.float32)
    while w.ndim < err.ndim:
        w = w.unsqueeze(0)
    num = (err.float().square() * w).sum()
    den = (target.float().square() * w).sum().clamp_min(1.0e-12)
    return float(num.div(den).item())


def estimate_storage_mib(
    *,
    vocab_size: int,
    num_layers: int,
    lowband_r: int,
    tail_dim: int,
    num_fit_groups: int,
    num_codes: int,
    stages: int,
    normalized_tail: bool,
) -> float | None:
    assignment_bits = math.ceil(math.log2(num_codes))
    assign_bytes = vocab_size * num_layers * num_fit_groups * stages * assignment_bits / 8.0
    codebook_bytes = num_layers * num_fit_groups * stages * num_codes * (tail_dim / num_fit_groups) * 2.0
    lowband_q4_bytes = vocab_size * num_layers * lowband_r * 4.0 / 8.0
    gain_q8_bytes = vocab_size * num_layers if normalized_tail else 0.0
    return (assign_bytes + codebook_bytes + lowband_q4_bytes + gain_q8_bytes) / (1024.0 * 1024.0)


def make_group_slices(width: int, group_size: int) -> list[slice]:
    if group_size <= 0 or group_size >= width:
        return [slice(0, width)]
    if width % group_size != 0:
        raise ValueError(f"group_size={group_size} must divide fit width {width}")
    return [slice(start, start + group_size) for start in range(0, width, group_size)]


def evaluate_sparse_payload(
    *,
    payload_name: str,
    payload_module: torch.nn.Module,
    payload_mib: float,
    val_ids: torch.Tensor,
    layer: int,
    x_val: torch.Tensor,
    tail_val: torch.Tensor,
    lowband_rel: float,
    coord_weight: torch.Tensor,
    tail_weight: torch.Tensor,
    tail_basis: torch.Tensor,
    num_layers: int,
    ple_dim: int,
    assign_chunk: int,
    metric_name: str,
) -> MetricAQResult:
    t0 = time.perf_counter()
    sparse_parts = []
    for start in range(0, val_ids.numel(), assign_chunk):
        stop = min(start + assign_chunk, val_ids.numel())
        out = payload_module(val_ids[start:stop].view(1, -1))
        sparse_parts.append(out.reshape(stop - start, num_layers, ple_dim)[:, layer].float())
    sparse_val = torch.cat(sparse_parts, dim=0) / float(payload_module.embed_scale)
    seconds = time.perf_counter() - t0
    sparse_tail = sparse_val @ tail_basis.T
    err_full = x_val - sparse_val
    err_tail = tail_val - sparse_tail
    return MetricAQResult(
        layer=layer,
        variant=f"sparse_payload:{payload_name}",
        metric=metric_name,
        stages=0,
        num_codes=0,
        beam_size=0,
        train_tokens=0,
        val_tokens=int(val_ids.numel()),
        normalized_tail=False,
        lowband_r=int(ple_dim - tail_basis.shape[0]),
        raw_full_rel_mse=raw_relative_mse(err_full, x_val),
        raw_tail_rel_mse=raw_relative_mse(err_tail, tail_val),
        metric_full_rel_mse=weighted_relative_mse(err_full, x_val, coord_weight),
        metric_tail_rel_mse=weighted_relative_mse(err_tail, tail_val, tail_weight),
        lowband_raw_rel_mse=lowband_rel,
        seconds=seconds,
        est_total_mib_q4_lowband_q8_gain=float(payload_mib),
    )


def run_layer_metric(
    weight: torch.Tensor,
    *,
    layer: int,
    metric_name: str,
    coord_weight_cpu: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    low_basis: torch.Tensor,
    tail_basis: torch.Tensor,
    stages_grid: list[int],
    num_codes: int,
    kmeans_iters: int,
    kmeans_chunk: int,
    assign_chunk: int,
    beam_sizes: list[int],
    seed: int,
    normalized_tail: bool,
    group_size: int,
    refit_iters: int,
    sparse_payloads: list[tuple[str, torch.nn.Module, float]],
    num_layers: int,
    ple_dim: int,
) -> list[MetricAQResult]:
    start_col = layer * ple_dim
    stop_col = start_col + ple_dim
    x_train = weight.index_select(0, train_ids)[:, start_col:stop_col].float()
    x_val = weight.index_select(0, val_ids)[:, start_col:stop_col].float()
    low_train = x_train @ low_basis.T if low_basis.numel() else torch.empty(x_train.shape[0], 0, device=x_train.device)
    low_val = x_val @ low_basis.T if low_basis.numel() else torch.empty(x_val.shape[0], 0, device=x_val.device)
    tail_train = x_train @ tail_basis.T
    tail_val = x_val @ tail_basis.T
    low_recon_val = low_val @ low_basis if low_basis.numel() else torch.zeros_like(x_val)
    lowband_rel = raw_relative_mse(x_val - low_recon_val, x_val)
    coord_weight = coord_weight_cpu.to(device=x_val.device, dtype=torch.float32)
    tail_weight = (tail_basis.float().square() @ coord_weight).clamp_min(1.0e-8)
    tail_weight = tail_weight / tail_weight.mean().clamp_min(1.0e-8)
    sqrt_tail_weight = tail_weight.sqrt().to(device=x_val.device, dtype=torch.float32)

    results: list[MetricAQResult] = []
    for payload_name, payload_module, payload_mib in sparse_payloads:
        results.append(
            evaluate_sparse_payload(
                payload_name=payload_name,
                payload_module=payload_module,
                payload_mib=payload_mib,
                val_ids=val_ids,
                layer=layer,
                x_val=x_val,
                tail_val=tail_val,
                lowband_rel=lowband_rel,
                coord_weight=coord_weight,
                tail_weight=tail_weight,
                tail_basis=tail_basis,
                num_layers=num_layers,
                ple_dim=ple_dim,
                assign_chunk=assign_chunk,
                metric_name=metric_name,
            )
        )

    if normalized_tail:
        train_gain = tail_train.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
        val_gain = tail_val.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-6)
        y_train = tail_train / train_gain
        y_val = tail_val / val_gain
    else:
        val_gain = None
        y_train = tail_train
        y_val = tail_val

    y_train_metric = y_train * sqrt_tail_weight
    y_val_metric = y_val * sqrt_tail_weight
    max_stages = max(stages_grid)
    group_slices = make_group_slices(int(tail_basis.shape[0]), group_size)
    t0 = time.perf_counter()
    codebooks_by_group: list[list[torch.Tensor]] = []
    seed_base = seed + 100_003 * layer + 41 * stable_name_offset(metric_name)
    for group_idx, group_slice in enumerate(group_slices):
        codebooks_by_group.append(
            train_residual_codebooks_metric(
                y_train_metric[:, group_slice],
                num_codes=num_codes,
                stages=max_stages,
                kmeans_iters=kmeans_iters,
                kmeans_chunk=kmeans_chunk,
                assign_chunk=assign_chunk,
                seed=seed_base + 7001 * group_idx,
                refit_iters=refit_iters,
            )
        )
    train_seconds = time.perf_counter() - t0

    for stages in stages_grid:
        greedy_metric_hat = torch.empty_like(y_val_metric)
        for group_slice, group_codebooks in zip(group_slices, codebooks_by_group):
            greedy_metric_hat[:, group_slice] = reconstruct_greedy_metric(
                y_val_metric[:, group_slice],
                group_codebooks[:stages],
                chunk=assign_chunk,
            )
        for variant_name, beam_size, metric_hat in [("greedy", 1, greedy_metric_hat)]:
            y_hat = metric_hat / sqrt_tail_weight
            tail_hat = y_hat * val_gain if normalized_tail else y_hat
            x_hat = low_recon_val + tail_hat @ tail_basis
            err_full = x_val - x_hat
            err_tail = tail_val - tail_hat
            results.append(
                MetricAQResult(
                    layer=layer,
                    variant=f"metric_aq_{variant_name}",
                    metric=metric_name,
                    stages=stages,
                    num_codes=num_codes,
                    beam_size=beam_size,
                    train_tokens=int(train_ids.numel()),
                    val_tokens=int(val_ids.numel()),
                    normalized_tail=normalized_tail,
                    lowband_r=int(low_basis.shape[0]),
                    raw_full_rel_mse=raw_relative_mse(err_full, x_val),
                    raw_tail_rel_mse=raw_relative_mse(err_tail, tail_val),
                    metric_full_rel_mse=weighted_relative_mse(err_full, x_val, coord_weight),
                    metric_tail_rel_mse=weighted_relative_mse(err_tail, tail_val, tail_weight),
                    lowband_raw_rel_mse=lowband_rel,
                    seconds=train_seconds,
                    est_total_mib_q4_lowband_q8_gain=estimate_storage_mib(
                        vocab_size=weight.shape[0],
                        num_layers=num_layers,
                        lowband_r=int(low_basis.shape[0]),
                        tail_dim=int(tail_basis.shape[0]),
                        num_fit_groups=len(group_slices),
                        num_codes=num_codes,
                        stages=stages,
                        normalized_tail=normalized_tail,
                    ),
                )
            )
        for beam_size in beam_sizes:
            if beam_size <= 1:
                continue
            t_beam = time.perf_counter()
            beam_metric_hat = torch.empty_like(y_val_metric)
            for group_slice, group_codebooks in zip(group_slices, codebooks_by_group):
                beam_metric_hat[:, group_slice] = reconstruct_beam_metric(
                    y_val_metric[:, group_slice],
                    group_codebooks[:stages],
                    beam_size=beam_size,
                    chunk=assign_chunk,
                )
            beam_seconds = time.perf_counter() - t_beam
            y_hat = beam_metric_hat / sqrt_tail_weight
            tail_hat = y_hat * val_gain if normalized_tail else y_hat
            x_hat = low_recon_val + tail_hat @ tail_basis
            err_full = x_val - x_hat
            err_tail = tail_val - tail_hat
            results.append(
                MetricAQResult(
                    layer=layer,
                    variant=f"metric_aq_beam{beam_size}",
                    metric=metric_name,
                    stages=stages,
                    num_codes=num_codes,
                    beam_size=beam_size,
                    train_tokens=int(train_ids.numel()),
                    val_tokens=int(val_ids.numel()),
                    normalized_tail=normalized_tail,
                    lowband_r=int(low_basis.shape[0]),
                    raw_full_rel_mse=raw_relative_mse(err_full, x_val),
                    raw_tail_rel_mse=raw_relative_mse(err_tail, tail_val),
                    metric_full_rel_mse=weighted_relative_mse(err_full, x_val, coord_weight),
                    metric_tail_rel_mse=weighted_relative_mse(err_tail, tail_val, tail_weight),
                    lowband_raw_rel_mse=lowband_rel,
                    seconds=train_seconds + beam_seconds,
                    est_total_mib_q4_lowband_q8_gain=estimate_storage_mib(
                        vocab_size=weight.shape[0],
                        num_layers=num_layers,
                        lowband_r=int(low_basis.shape[0]),
                        tail_dim=int(tail_basis.shape[0]),
                        num_fit_groups=len(group_slices),
                        num_codes=num_codes,
                        stages=stages,
                        normalized_tail=normalized_tail,
                    ),
                )
            )
    return results


def write_reports(results: list[MetricAQResult], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    by_key: dict[tuple[str, str, int], list[MetricAQResult]] = {}
    for result in results:
        by_key.setdefault((result.metric, result.variant, result.stages), []).append(result)
    summary_rows = []
    for (metric, variant, stages), group in sorted(by_key.items()):
        summary_rows.append(
            {
                "metric": metric,
                "variant": variant,
                "stages": stages,
                "layers": len(group),
                "mean_raw_full_rel_mse": sum(item.raw_full_rel_mse for item in group) / len(group),
                "mean_raw_tail_rel_mse": sum(item.raw_tail_rel_mse for item in group) / len(group),
                "mean_metric_full_rel_mse": sum(item.metric_full_rel_mse for item in group) / len(group),
                "mean_metric_tail_rel_mse": sum(item.metric_tail_rel_mse for item in group) / len(group),
                "est_total_mib_q4_lowband_q8_gain": group[0].est_total_mib_q4_lowband_q8_gain,
            }
        )
    payload = {
        "args": vars(args),
        "summary": summary_rows,
        "per_layer": rows,
    }
    (out_dir / "ple_aqlm_metric_smoke.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# PLE AQLM Metric Smoke",
        "",
        "This smoke compares greedy additive codebooks against beam-search code assignment under identity and task metrics.",
        "",
        "## Summary",
        "",
        "| metric | variant | stages | layers | raw full relMSE | metric full relMSE | metric tail relMSE | est MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary_rows, key=lambda item: (item["metric"], item["mean_metric_full_rel_mse"])):
        mib = row["est_total_mib_q4_lowband_q8_gain"]
        lines.append(
            "| {metric} | {variant} | {stages} | {layers} | {mean_raw_full_rel_mse:.6f} | "
            "{mean_metric_full_rel_mse:.6f} | {mean_metric_tail_rel_mse:.6f} | {mib} |".format(
                **row,
                mib="n/a" if mib is None else f"{mib:.1f}",
            )
        )
    lines.extend(
        [
            "",
            "## Per Layer",
            "",
            "| layer | metric | variant | stages | raw full | metric full | metric tail | seconds |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for result in sorted(results, key=lambda item: (item.layer, item.metric, item.variant, item.stages)):
        lines.append(
            f"| {result.layer} | {result.metric} | {result.variant} | {result.stages} | "
            f"{result.raw_full_rel_mse:.6f} | {result.metric_full_rel_mse:.6f} | "
            f"{result.metric_tail_rel_mse:.6f} | {result.seconds:.1f} |"
        )
    (out_dir / "ple_aqlm_metric_smoke.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Metric-aware AQLM-style additive-codebook smoke for Gemma4 PLE.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--layers", default=",".join(str(v) for v in DEFAULT_LAYERS))
    parser.add_argument("--metrics", default="identity,consumer_diag")
    parser.add_argument("--objective-weight-file", default=None)
    parser.add_argument("--objective-weight-clip", type=float, default=30.0)
    parser.add_argument("--objective-weight-power", type=float, default=1.0)
    parser.add_argument("--train-tokens", type=int, default=16384)
    parser.add_argument("--val-tokens", type=int, default=4096)
    parser.add_argument("--lowband-r", type=int, default=2)
    parser.add_argument("--num-codes", type=int, default=256)
    parser.add_argument("--stages", default="8,12,16")
    parser.add_argument("--beam-sizes", default="4")
    parser.add_argument("--kmeans-iters", type=int, default=6)
    parser.add_argument("--kmeans-chunk", type=int, default=4096)
    parser.add_argument("--assign-chunk", type=int, default=2048)
    parser.add_argument(
        "--group-size",
        type=int,
        default=0,
        help="Fit AQ independently over tail chunks of this size. 0 means one full-tail group.",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--normalized-tail", action="store_true")
    parser.add_argument("--refit-iters", type=int, default=0)
    parser.add_argument(
        "--sparse-payload",
        action="append",
        default=[],
        help="Optional NAME=PATH sparse_ple payload baseline to evaluate on the same val rows.",
    )
    parser.add_argument("--sparse-payload-mib", type=float, default=None)
    parser.add_argument("--out-dir", default="/workspace/logs/ple_aqlm_metric_smoke")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    layers = parse_ints(args.layers, DEFAULT_LAYERS)
    metric_names = parse_names(args.metrics, ("identity", "consumer_diag"))
    stages_grid = parse_ints(args.stages, (8, 12, 16))
    beam_sizes = parse_ints(args.beam_sizes, (4,))

    from transformers import AutoModelForCausalLM

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype, token=token)
    model.to(device)
    model.eval()
    weight = find_ple_weight(model).detach()
    vocab_size, packed_dim = weight.shape
    if packed_dim % 256 != 0:
        raise RuntimeError(f"Unexpected PLE packed dim {packed_dim}; expected multiple of 256")
    num_layers = packed_dim // 256
    ple_dim = 256
    if args.lowband_r < 0 or args.lowband_r >= ple_dim:
        raise ValueError(f"--lowband-r must be in [0, {ple_dim - 1}]")

    metrics = build_metric_map(
        model,
        metric_names=metric_names,
        objective_weight_file=Path(args.objective_weight_file) if args.objective_weight_file else None,
        num_layers=num_layers,
        ple_dim=ple_dim,
        clip=float(args.objective_weight_clip),
        power=float(args.objective_weight_power),
    )
    if not metrics:
        raise RuntimeError("No metrics selected.")

    needed = args.train_tokens + args.val_tokens
    if needed > vocab_size:
        raise ValueError(f"train+val token count {needed} exceeds vocab size {vocab_size}")
    perm = torch.randperm(vocab_size, generator=torch.Generator(device="cpu").manual_seed(args.seed))
    train_ids = perm[: args.train_tokens].to(device=device)
    val_ids = perm[args.train_tokens : needed].to(device=device)
    low_basis = make_dct_basis(ple_dim, start=0, stop=args.lowband_r, device=device, dtype=torch.float32)
    tail_basis = make_dct_basis(ple_dim, start=args.lowband_r, stop=ple_dim, device=device, dtype=torch.float32)

    sparse_payloads: list[tuple[str, torch.nn.Module, float]] = []
    for item in args.sparse_payload:
        if "=" in item:
            name, raw_path = item.split("=", 1)
        else:
            raw_path = item
            name = Path(raw_path).stem
        payload_module = load_sparse_ple_payload(Path(raw_path), compute_dtype=dtype).to(device)
        payload_module.eval()
        payload_mib = (
            float(args.sparse_payload_mib)
            if args.sparse_payload_mib is not None
            else sum(payload_module.storage_bytes().values()) / (1024.0 * 1024.0)
        )
        sparse_payloads.append((name, payload_module, payload_mib))

    all_results: list[MetricAQResult] = []
    with torch.no_grad():
        for metric_name, coord_weights in metrics.items():
            print(f"=== metric {metric_name} ===", flush=True)
            for layer in layers:
                print(f"=== layer {layer} ===", flush=True)
                all_results.extend(
                    run_layer_metric(
                        weight,
                        layer=layer,
                        metric_name=metric_name,
                        coord_weight_cpu=coord_weights[layer],
                        train_ids=train_ids,
                        val_ids=val_ids,
                        low_basis=low_basis,
                        tail_basis=tail_basis,
                        stages_grid=stages_grid,
                        num_codes=args.num_codes,
                        kmeans_iters=args.kmeans_iters,
                        kmeans_chunk=args.kmeans_chunk,
                        assign_chunk=args.assign_chunk,
                        beam_sizes=beam_sizes,
                        seed=args.seed,
                        normalized_tail=bool(args.normalized_tail),
                        group_size=int(args.group_size),
                        refit_iters=int(args.refit_iters),
                        sparse_payloads=sparse_payloads,
                        num_layers=num_layers,
                        ple_dim=ple_dim,
                    )
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    write_reports(all_results, Path(args.out_dir), args)
    print(f"Wrote reports to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
