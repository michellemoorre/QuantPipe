from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    W = _load_down_weight(
        model_id=args.model_id,
        layer=args.layer,
        device=args.device,
    )
    signal = W.square().sum().clamp_min(1.0e-12)
    candidates = _build_candidate_orders(W, group_size=args.group_size, seed=args.seed)

    rows: list[dict[str, Any]] = []
    for name, order in candidates.items():
        rows.append(
            _evaluate_order(
                W,
                order,
                name=name,
                bits=args.bits,
                group_size=args.group_size,
                mse_grid=args.mse_grid,
                maxshrink=args.maxshrink,
                signal=signal,
            )
        )

    best = min(rows, key=lambda row: float(row["rel_mse_mseclip"]))
    polished_order, polish_info = _swap_polish(
        W,
        candidates[str(best["candidate"])],
        group_size=args.group_size,
        bits=args.bits,
        signal=signal,
        max_trials=args.swap_trials,
        worst_groups=args.worst_groups,
        swaps_per_group=args.swaps_per_group,
        seed=args.seed,
        mse_grid=args.polish_grid,
        maxshrink=args.maxshrink,
    )
    rows.append(
        {
            **_evaluate_order(
                W,
                polished_order,
                name=f'{best["candidate"]}+swap',
                bits=args.bits,
                group_size=args.group_size,
                mse_grid=args.mse_grid,
                maxshrink=args.maxshrink,
                signal=signal,
            ),
            **{f"polish_{key}": value for key, value in polish_info.items()},
        }
    )
    rows.sort(key=lambda row: float(row["rel_mse_mseclip"]))

    summary = {
        "model_id": args.model_id,
        "layer": args.layer,
        "module": "mlp.down_proj",
        "shape": list(W.shape),
        "bits": args.bits,
        "group_size": args.group_size,
        "mse_grid": args.mse_grid,
        "polish_grid": args.polish_grid,
        "swap_trials": args.swap_trials,
        "elapsed_s": time.perf_counter() - started,
        "best": rows[0],
        "rows": rows,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_markdown(output_dir / "summary.md", summary)
    _print_table(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--layer", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--mse-grid", type=int, default=40)
    parser.add_argument("--polish-grid", type=int, default=12)
    parser.add_argument("--maxshrink", type=float, default=0.8)
    parser.add_argument("--swap-trials", type=int, default=256)
    parser.add_argument("--worst-groups", type=int, default=12)
    parser.add_argument("--swaps-per-group", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _load_down_weight(*, model_id: str, layer: int, device: str) -> torch.Tensor:
    from huggingface_hub import get_token
    from transformers import AutoModelForCausalLM

    token = get_token()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        token=token,
    )
    layers = _resolve_decoder_layers(model)
    if layer < 0 or layer >= len(layers):
        raise ValueError(f"Layer {layer} is outside [0, {len(layers) - 1}].")
    down = layers[layer].mlp.down_proj
    W = down.weight.detach().to(device=device, dtype=torch.float32).contiguous()
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return W


def _resolve_decoder_layers(model: Any) -> list[Any]:
    for prefix in (
        "model.language_model.layers",
        "language_model.layers",
        "model.layers",
        "layers",
    ):
        try:
            current: Any = model
            for part in prefix.split("."):
                current = getattr(current, part)
        except AttributeError:
            continue
        if isinstance(current, (list, tuple, torch.nn.ModuleList)):
            return list(current)
    raise ValueError("Could not resolve decoder layers from the loaded model.")


def _build_candidate_orders(W: torch.Tensor, *, group_size: int, seed: int) -> dict[str, torch.Tensor]:
    columns = W.shape[1]
    base = torch.arange(columns, device=W.device)
    col_l2 = W.square().sum(dim=0).sqrt()
    col_max = W.abs().amax(dim=0)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    rand = torch.randperm(columns, generator=rng).to(W.device)

    by_l2 = torch.argsort(col_l2, descending=True)
    by_max = torch.argsort(col_max, descending=True)
    candidates = {
        "identity": base,
        "random": rand,
        "l2_desc": by_l2,
        "max_desc": by_max,
        "l2_highlow": _high_low_order(by_l2),
        "l2_balanced": _balanced_groups(by_l2, group_size=group_size),
        "max_balanced": _balanced_groups(by_max, group_size=group_size),
    }
    pc_order = _profile_pc_order(W, seed=seed)
    candidates["profile_pc1"] = pc_order
    candidates["profile_pc1_balanced"] = _balanced_groups(pc_order, group_size=group_size)
    return candidates


def _high_low_order(order: torch.Tensor) -> torch.Tensor:
    chunks = []
    left = 0
    right = int(order.numel()) - 1
    while left <= right:
        chunks.append(order[left])
        left += 1
        if left <= right:
            chunks.append(order[right])
            right -= 1
    return torch.stack(chunks).to(order.device)


def _balanced_groups(order: torch.Tensor, *, group_size: int) -> torch.Tensor:
    columns = int(order.numel())
    groups = math.ceil(columns / group_size)
    buckets: list[list[torch.Tensor]] = [[] for _ in range(groups)]
    for rank, col in enumerate(order):
        cycle = rank // groups
        rem = rank % groups
        group_index = rem if cycle % 2 == 0 else groups - 1 - rem
        buckets[group_index].append(col)
    return torch.cat([torch.stack(bucket) for bucket in buckets if bucket]).to(order.device)


def _profile_pc_order(W: torch.Tensor, *, seed: int) -> torch.Tensor:
    rows = int(W.shape[0])
    sample = min(512, rows)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 17)
    row_idx = torch.randperm(rows, generator=gen)[:sample].to(W.device)
    features = torch.log1p(W.index_select(0, row_idx).abs()).T
    features = features - features.mean(dim=0, keepdim=True)
    _, _, v = torch.pca_lowrank(features, q=1, center=False, niter=2)
    score = features @ v[:, 0]
    return torch.argsort(score, descending=False)


def _evaluate_order(
    W: torch.Tensor,
    order: torch.Tensor,
    *,
    name: str,
    bits: int,
    group_size: int,
    mse_grid: int,
    maxshrink: float,
    signal: torch.Tensor,
) -> dict[str, Any]:
    Wp = W.index_select(1, order)
    q_plain, plain_err = _quantize_groupwise_affine(
        Wp,
        bits=bits,
        group_size=group_size,
        mse_grid=0,
        maxshrink=maxshrink,
        return_group_error=True,
    )
    q_mse, mse_err = _quantize_groupwise_affine(
        Wp,
        bits=bits,
        group_size=group_size,
        mse_grid=mse_grid,
        maxshrink=maxshrink,
        return_group_error=True,
    )
    rel_plain = (q_plain - Wp).square().sum() / signal
    rel_mse = (q_mse - Wp).square().sum() / signal
    group_rel = mse_err / signal
    return {
        "candidate": name,
        "rel_mse_plain": float(rel_plain.item()),
        "rel_mse_mseclip": float(rel_mse.item()),
        "group_p50": float(torch.quantile(group_rel, 0.50).item()),
        "group_p90": float(torch.quantile(group_rel, 0.90).item()),
        "group_p95": float(torch.quantile(group_rel, 0.95).item()),
        "group_max": float(group_rel.max().item()),
    }


def _swap_polish(
    W: torch.Tensor,
    order: torch.Tensor,
    *,
    group_size: int,
    bits: int,
    signal: torch.Tensor,
    max_trials: int,
    worst_groups: int,
    swaps_per_group: int,
    seed: int,
    mse_grid: int,
    maxshrink: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    del signal
    current = order.clone()
    Wp = W.index_select(1, current)
    _, group_err = _quantize_groupwise_affine(
        Wp,
        bits=bits,
        group_size=group_size,
        mse_grid=mse_grid,
        maxshrink=maxshrink,
        return_group_error=True,
    )
    current_cost = group_err.sum()
    accepted = 0
    trials = 0
    rng = random.Random(seed + 123)
    group_count = int(group_err.numel())
    if group_count < 2:
        return current, {"accepted": 0, "trials": 0, "proxy_gain": 0.0}
    initial_cost = float(current_cost.item())

    while trials < max_trials:
        hard = torch.argsort(group_err, descending=True)[: max(1, min(worst_groups, group_count))]
        improved = False
        for group_a_tensor in hard:
            group_a = int(group_a_tensor.item())
            for _ in range(swaps_per_group):
                trials += 1
                if trials > max_trials:
                    break
                group_b = rng.randrange(group_count - 1)
                if group_b >= group_a:
                    group_b += 1
                pos_a = group_a * group_size + rng.randrange(group_size)
                pos_b = group_b * group_size + rng.randrange(group_size)
                if pos_a >= current.numel() or pos_b >= current.numel():
                    continue

                cols_a = current[group_a * group_size : (group_a + 1) * group_size].clone()
                cols_b = current[group_b * group_size : (group_b + 1) * group_size].clone()
                local_a = pos_a - group_a * group_size
                local_b = pos_b - group_b * group_size
                cols_a[local_a], cols_b[local_b] = cols_b[local_b].clone(), cols_a[local_a].clone()
                cost_a = _group_cost(
                    W.index_select(1, cols_a),
                    bits=bits,
                    mse_grid=mse_grid,
                    maxshrink=maxshrink,
                )
                cost_b = _group_cost(
                    W.index_select(1, cols_b),
                    bits=bits,
                    mse_grid=mse_grid,
                    maxshrink=maxshrink,
                )
                old = group_err[group_a] + group_err[group_b]
                new = cost_a + cost_b
                if new < old:
                    current[pos_a], current[pos_b] = current[pos_b].clone(), current[pos_a].clone()
                    group_err[group_a] = cost_a
                    group_err[group_b] = cost_b
                    current_cost = current_cost + (new - old)
                    accepted += 1
                    improved = True
        if not improved:
            break
    final_cost = float(current_cost.item())
    return current, {
        "accepted": accepted,
        "trials": trials,
        "proxy_gain": (initial_cost - final_cost) / max(initial_cost, 1.0e-12),
    }


def _group_cost(
    W_group: torch.Tensor,
    *,
    bits: int,
    mse_grid: int,
    maxshrink: float,
) -> torch.Tensor:
    _, err = _quantize_groupwise_affine(
        W_group,
        bits=bits,
        group_size=W_group.shape[1],
        mse_grid=mse_grid,
        maxshrink=maxshrink,
        return_group_error=True,
    )
    return err.sum()


def _quantize_groupwise_affine(
    W: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    mse_grid: int,
    maxshrink: float,
    return_group_error: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = W.shape
    usable = (columns // group_size) * group_size
    if usable <= 0:
        q = W.clone()
        err = (q - W).square().sum().reshape(1)
        return q, err
    maxq = float(2**bits - 1)
    main = W[:, :usable].reshape(rows, usable // group_size, group_size)
    xmin = main.amin(dim=-1, keepdim=True)
    xmax = main.amax(dim=-1, keepdim=True)
    empty = (xmin == 0) & (xmax == 0)
    xmin = torch.where(empty, torch.full_like(xmin, -1.0), xmin)
    xmax = torch.where(empty, torch.full_like(xmax, 1.0), xmax)
    scale = (xmax - xmin).clamp_min(1.0e-5) / maxq
    zero = torch.round(-xmin / scale)
    best_q = _dequant_affine(main, scale, zero, maxq)
    best_err = (best_q - main).abs().pow(2.4).sum(dim=-1)
    if mse_grid > 0:
        for idx in range(int(maxshrink * mse_grid)):
            shrink = 1.0 - idx / float(mse_grid)
            xmin1 = shrink * xmin
            xmax1 = shrink * xmax
            scale1 = (xmax1 - xmin1).clamp_min(1.0e-5) / maxq
            zero1 = torch.round(-xmin1 / scale1)
            q1 = _dequant_affine(main, scale1, zero1, maxq)
            err1 = (q1 - main).abs().pow(2.4).sum(dim=-1)
            update = err1 < best_err
            if torch.any(update):
                best_err = torch.where(update, err1, best_err)
                best_q = torch.where(update.unsqueeze(-1), q1, best_q)
    q_main = best_q.reshape(rows, usable)
    if usable < columns:
        tail_q, _ = _quantize_groupwise_affine(
            W[:, usable:],
            bits=bits,
            group_size=max(1, columns - usable),
            mse_grid=mse_grid,
            maxshrink=maxshrink,
            return_group_error=True,
        )
        q = torch.cat([q_main, tail_q], dim=1)
    else:
        q = q_main
    if return_group_error:
        error = (q[:, :usable] - W[:, :usable]).square().reshape(rows, usable // group_size, group_size)
        group_error = error.sum(dim=(0, 2))
        if usable < columns:
            group_error = torch.cat([group_error, (q[:, usable:] - W[:, usable:]).square().sum().reshape(1)])
        return q, group_error
    return q, torch.empty(0, device=W.device)


def _dequant_affine(x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, maxq: float) -> torch.Tensor:
    q = torch.clamp(torch.round(x / scale + zero), 0.0, maxq)
    return scale * (q - zero)


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    lines = [
        "# FFN Down Permutation Layer Smoke",
        "",
        f"- model: `{summary['model_id']}`",
        f"- layer: `{summary['layer']}`",
        f"- module: `{summary['module']}`",
        f"- shape: `{summary['shape']}`",
        f"- bits/group: W{summary['bits']} gs{summary['group_size']}",
        "",
        "| candidate | rel MSE plain | rel MSE mseclip | p95 group | max group | notes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        notes = ""
        if "polish_accepted" in row:
            notes = f"accepted={row['polish_accepted']}, proxy_gain={row['polish_proxy_gain']:.4g}"
        lines.append(
            "| {candidate} | {rel_mse_plain:.6g} | {rel_mse_mseclip:.6g} | "
            "{group_p95:.6g} | {group_max:.6g} | {notes} |".format(**row, notes=notes)
        )
    path.write_text("\n".join(lines) + "\n")


def _print_table(rows: list[dict[str, Any]]) -> None:
    print("candidate,rel_mse_plain,rel_mse_mseclip,group_p95,group_max")
    for row in rows:
        print(
            f"{row['candidate']},"
            f"{row['rel_mse_plain']:.8g},"
            f"{row['rel_mse_mseclip']:.8g},"
            f"{row['group_p95']:.8g},"
            f"{row['group_max']:.8g}"
        )


if __name__ == "__main__":
    main()
