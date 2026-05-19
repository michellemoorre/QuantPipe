from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch

from experiments.ple_structure_diag.run_ple_structure_diag import (
    DEFAULT_TENSOR_NAME,
    block_ranges,
    bytes_to_mb,
    choose_device,
    estimate_direct_quant_mb,
    infer_ple_shape,
    load_ple_tensor,
    write_csv,
    write_json,
)


CODE_VALUES = (-2.0, -1.0, 0.0, 1.0)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed)

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    feature_dim = shape.layers * shape.dim
    sample_tokens = min(args.sample_tokens, shape.vocab)
    if args.sample_mode == "first":
        token_ids = torch.arange(sample_tokens)
    else:
        token_ids = torch.randperm(shape.vocab, generator=gen)[:sample_tokens].sort().values
    matrix = ple_raw[token_ids].float().reshape(sample_tokens, feature_dim).contiguous()
    del ple_raw

    print(
        "PLE_Q2_GSQ "
        f"shape=({shape.vocab},{feature_dim}) sample_tokens={sample_tokens} "
        f"group_size={args.group_size} steps={args.steps} row_block={args.row_block_size}"
    )

    rows: list[dict[str, Any]] = []
    totals = MetricTotals()
    for start, stop in block_ranges(sample_tokens, args.row_block_size):
        x = matrix[start:stop].to(device=device, dtype=torch.float32)
        block = run_block(x, args=args, device=device)
        rows.append({"row_start": start, "row_stop": stop, **block.row_metrics})
        totals.add(block)
        print(
            "PLE_Q2_GSQ block "
            f"{stop}/{sample_tokens} init={block.loss_init / block.energy:.6g} "
            f"scale={block.loss_scale_refit / block.energy:.6g} "
            f"lloyd={block.loss_lloyd / block.energy:.6g} "
            f"gsq={block.loss_gsq_refit / block.energy:.6g}"
        )
        del x

    summary_rows = totals.summary_rows(
        sample_tokens=sample_tokens,
        feature_dim=feature_dim,
        group_size=args.group_size,
        scale_bits=args.scale_bits,
    )
    write_csv(tables_dir / "row_blocks.csv", rows)
    write_csv(tables_dir / "summary.csv", summary_rows)
    metrics = {
        "shape": {"vocab": shape.vocab, "layers": shape.layers, "dim": shape.dim},
        "feature_dim": feature_dim,
        "sample_tokens": sample_tokens,
        "sample_mode": args.sample_mode,
        "group_size": args.group_size,
        "steps": args.steps,
        "lr_logits": args.lr_logits,
        "lr_scales": args.lr_scales,
        "best_scale_mode": args.best_scale_mode,
        "final_scale_polish_steps": args.final_scale_polish_steps,
        "final_scale_polish_lr": args.final_scale_polish_lr,
        "tau_start": args.tau_start,
        "tau_end": args.tau_end,
        "init_logit_gap": args.init_logit_gap,
        "init_noise": args.init_noise,
        "lloyd_iters": args.lloyd_iters,
        "summary": summary_rows,
    }
    write_json(output_dir / "metrics.json", metrics)
    write_summary(output_dir / "summary.md", metrics)
    print(f"PLE_Q2_GSQ done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PLE q2 GSQ/logit MSE diagnostic.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default="/workspace/logs/ple_diag/gemma4_e2b/q2_gsq_mse")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--sample-tokens", type=int, default=2048)
    parser.add_argument("--sample-mode", choices=("random", "first"), default="random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--row-block-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lloyd-iters", type=int, default=20)
    parser.add_argument("--lr-logits", type=float, default=0.05)
    parser.add_argument("--lr-scales", type=float, default=0.02)
    parser.add_argument("--best-scale-mode", choices=("learned", "refit"), default="refit")
    parser.add_argument("--final-scale-polish-steps", type=int, default=0)
    parser.add_argument("--final-scale-polish-lr", type=float, default=0.01)
    parser.add_argument("--tau-start", type=float, default=1.0)
    parser.add_argument("--tau-end", type=float, default=0.1)
    parser.add_argument("--init-logit-gap", type=float, default=3.0)
    parser.add_argument("--init-noise", type=float, default=0.01)
    parser.add_argument("--scale-bits", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--no-ste", action="store_true")
    return parser.parse_args()


class BlockResult:
    def __init__(
        self,
        *,
        energy: float,
        loss_init: float,
        loss_scale_refit: float,
        loss_lloyd: float,
        loss_gsq_hard: float,
        loss_gsq_refit: float,
        loss_gsq_polished: float,
        changed_frac: float,
        row_metrics: dict[str, Any],
    ) -> None:
        self.energy = energy
        self.loss_init = loss_init
        self.loss_scale_refit = loss_scale_refit
        self.loss_lloyd = loss_lloyd
        self.loss_gsq_hard = loss_gsq_hard
        self.loss_gsq_refit = loss_gsq_refit
        self.loss_gsq_polished = loss_gsq_polished
        self.changed_frac = changed_frac
        self.row_metrics = row_metrics


class MetricTotals:
    def __init__(self) -> None:
        self.energy = 0.0
        self.loss_init = 0.0
        self.loss_scale_refit = 0.0
        self.loss_lloyd = 0.0
        self.loss_gsq_hard = 0.0
        self.loss_gsq_refit = 0.0
        self.loss_gsq_polished = 0.0
        self.weighted_changed = 0.0
        self.values = 0

    def add(self, result: BlockResult) -> None:
        self.energy += result.energy
        self.loss_init += result.loss_init
        self.loss_scale_refit += result.loss_scale_refit
        self.loss_lloyd += result.loss_lloyd
        self.loss_gsq_hard += result.loss_gsq_hard
        self.loss_gsq_refit += result.loss_gsq_refit
        self.loss_gsq_polished += result.loss_gsq_polished
        n = int(result.row_metrics["num_values"])
        self.weighted_changed += result.changed_frac * n
        self.values += n

    def summary_rows(
        self,
        *,
        sample_tokens: int,
        feature_dim: int,
        group_size: int,
        scale_bits: int,
    ) -> list[dict[str, Any]]:
        storage_mb = estimate_direct_quant_mb(
            sample_tokens,
            feature_dim,
            bits=2,
            group_size=group_size,
            scale_bits=scale_bits,
        )
        full_storage_mb = estimate_direct_quant_mb(
            262144,
            feature_dim,
            bits=2,
            group_size=group_size,
            scale_bits=scale_bits,
        )
        return [
            row("llama_k_q2_init", self.loss_init, self.energy, storage_mb, full_storage_mb),
            row("init_codes_scale_refit", self.loss_scale_refit, self.energy, storage_mb, full_storage_mb),
            row("hard_lloyd_codes_scales", self.loss_lloyd, self.energy, storage_mb, full_storage_mb),
            row("gsq_logits_best_hard", self.loss_gsq_hard, self.energy, storage_mb, full_storage_mb),
            row("gsq_logits_best_hard_scale_polish", self.loss_gsq_polished, self.energy, storage_mb, full_storage_mb),
            {
                **row("gsq_logits_best_hard_scale_refit", self.loss_gsq_refit, self.energy, storage_mb, full_storage_mb),
                "changed_frac_vs_init": self.weighted_changed / max(1, self.values),
            },
        ]


def row(name: str, loss: float, energy: float, storage_mb: float, full_storage_mb: float) -> dict[str, Any]:
    return {
        "method": name,
        "rel_mse": loss / max(energy, 1e-30),
        "loss_sum": loss,
        "energy_sum": energy,
        "sample_storage_mb_codes_plus_scales": storage_mb,
        "full_ple_storage_mb_codes_plus_scales": full_storage_mb,
        "changed_frac_vs_init": "",
    }


def run_block(x: torch.Tensor, *, args: argparse.Namespace, device: torch.device) -> BlockResult:
    del device
    grouped = reshape_groups(x, args.group_size)
    values = torch.tensor(CODE_VALUES, device=x.device, dtype=x.dtype)
    scale0, init_idx = llama_k_q2_init(grouped, values)
    init_codes = values[init_idx]
    init_q = scale0.unsqueeze(-1) * init_codes
    energy = float(grouped.square().sum().item())
    loss_init = float((grouped - init_q).square().sum().item())

    scale_refit = refit_scales(grouped, init_codes)
    q_scale_refit = scale_refit.unsqueeze(-1) * init_codes
    loss_scale_refit = float((grouped - q_scale_refit).square().sum().item())

    lloyd_scale, lloyd_idx = hard_lloyd(grouped, values, scale0, init_idx, iters=args.lloyd_iters)
    lloyd_codes = values[lloyd_idx]
    lloyd_q = lloyd_scale.unsqueeze(-1) * lloyd_codes
    loss_lloyd = float((grouped - lloyd_q).square().sum().item())

    gsq_idx, gsq_scale, trace = optimize_gsq(grouped, values, scale_refit, init_idx, args=args)
    gsq_codes = values[gsq_idx]
    gsq_q = gsq_scale.unsqueeze(-1) * gsq_codes
    loss_gsq_hard = float((grouped - gsq_q).square().sum().item())
    gsq_scale_polished = polish_scales_adam(
        grouped,
        gsq_codes,
        init_scale=gsq_scale,
        steps=args.final_scale_polish_steps,
        lr=args.final_scale_polish_lr,
    )
    gsq_q_polished = gsq_scale_polished.unsqueeze(-1) * gsq_codes
    loss_gsq_polished = float((grouped - gsq_q_polished).square().sum().item())
    gsq_scale_refit = refit_scales(grouped, gsq_codes)
    gsq_q_refit = gsq_scale_refit.unsqueeze(-1) * gsq_codes
    loss_gsq_refit = float((grouped - gsq_q_refit).square().sum().item())
    changed_frac = float((gsq_idx != init_idx).float().mean().item())

    row_metrics = {
        "num_values": int(grouped.numel()),
        "energy": energy,
        "rel_mse_init": loss_init / max(energy, 1e-30),
        "rel_mse_scale_refit": loss_scale_refit / max(energy, 1e-30),
        "rel_mse_lloyd": loss_lloyd / max(energy, 1e-30),
        "rel_mse_gsq_hard": loss_gsq_hard / max(energy, 1e-30),
        "rel_mse_gsq_polished": loss_gsq_polished / max(energy, 1e-30),
        "rel_mse_gsq_refit": loss_gsq_refit / max(energy, 1e-30),
        "changed_frac_vs_init": changed_frac,
        "last_train_loss": trace[-1]["loss"] if trace else None,
    }
    for idx, val in enumerate(CODE_VALUES):
        row_metrics[f"gsq_code_frac_{int(val)}"] = float((gsq_idx == idx).float().mean().item())
        row_metrics[f"init_code_frac_{int(val)}"] = float((init_idx == idx).float().mean().item())

    return BlockResult(
        energy=energy,
        loss_init=loss_init,
        loss_scale_refit=loss_scale_refit,
        loss_lloyd=loss_lloyd,
        loss_gsq_hard=loss_gsq_hard,
        loss_gsq_refit=loss_gsq_refit,
        loss_gsq_polished=loss_gsq_polished,
        changed_frac=changed_frac,
        row_metrics=row_metrics,
    )


def reshape_groups(x: torch.Tensor, group_size: int) -> torch.Tensor:
    if x.shape[1] % group_size:
        raise ValueError(f"feature_dim={x.shape[1]} is not divisible by group_size={group_size}")
    return x.reshape(x.shape[0], x.shape[1] // group_size, group_size)


def llama_k_q2_init(grouped: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = grouped.abs().amax(dim=-1).clamp_min(1e-8) / 2.0
    rounded = torch.round(grouped / scale.unsqueeze(-1)).clamp(-2.0, 1.0)
    idx = nearest_code_indices(rounded, values)
    return scale, idx


def nearest_code_indices(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    dist = (x.unsqueeze(-1) - values.view(*([1] * x.ndim), -1)).square()
    return dist.argmin(dim=-1)


def refit_scales(grouped: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    numerator = (grouped * codes).sum(dim=-1)
    denominator = codes.square().sum(dim=-1).clamp_min(1e-12)
    return (numerator / denominator).clamp_min(1e-8)


def hard_lloyd(
    grouped: torch.Tensor,
    values: torch.Tensor,
    scale: torch.Tensor,
    idx: torch.Tensor,
    *,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    codes = values[idx]
    scale = scale.clone()
    idx = idx.clone()
    for _ in range(max(0, iters)):
        scale = refit_scales(grouped, codes)
        candidates = scale.unsqueeze(-1).unsqueeze(-1) * values.view(1, 1, 1, -1)
        idx = (grouped.unsqueeze(-1) - candidates).square().argmin(dim=-1)
        codes = values[idx]
    scale = refit_scales(grouped, codes)
    return scale, idx


def polish_scales_adam(
    grouped: torch.Tensor,
    codes: torch.Tensor,
    *,
    init_scale: torch.Tensor,
    steps: int,
    lr: float,
) -> torch.Tensor:
    if steps <= 0:
        return init_scale.detach()
    log_scales = torch.nn.Parameter(init_scale.clamp_min(1e-8).log())
    opt = torch.optim.Adam([log_scales], lr=lr)
    for _ in range(steps):
        scales = log_scales.exp().clamp_min(1e-8)
        q = scales.unsqueeze(-1) * codes
        loss = (grouped - q).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return log_scales.detach().exp().clamp_min(1e-8)


def optimize_gsq(
    grouped: torch.Tensor,
    values: torch.Tensor,
    scale0: torch.Tensor,
    init_idx: torch.Tensor,
    *,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]]]:
    one_hot = torch.nn.functional.one_hot(init_idx, num_classes=len(CODE_VALUES)).to(dtype=grouped.dtype)
    logits = one_hot * args.init_logit_gap
    if args.init_noise > 0:
        logits = logits + args.init_noise * torch.randn_like(logits)
    logits = torch.nn.Parameter(logits)
    log_scales = torch.nn.Parameter(scale0.clamp_min(1e-8).log())
    opt = torch.optim.Adam(
        [
            {"params": [logits], "lr": args.lr_logits},
            {"params": [log_scales], "lr": args.lr_scales},
        ]
    )

    trace: list[dict[str, float]] = []
    with torch.no_grad():
        best_idx = init_idx.detach().clone()
        best_scale = select_hard_scale(grouped, values, scale0, best_idx, mode=args.best_scale_mode).detach()
        best_loss = hard_loss(grouped, values, best_scale, best_idx)
    for step in range(max(0, args.steps)):
        if args.steps <= 1:
            tau = args.tau_end
        else:
            mix = step / float(args.steps - 1)
            tau = args.tau_start * (args.tau_end / args.tau_start) ** mix
        probs = torch.softmax(logits / tau, dim=-1)
        soft_codes = (probs * values.view(1, 1, 1, -1)).sum(dim=-1)
        if args.no_ste:
            codes = soft_codes
        else:
            hard_idx = probs.argmax(dim=-1)
            hard_codes = values[hard_idx]
            codes = hard_codes + soft_codes - soft_codes.detach()
        scales = log_scales.exp().clamp_min(1e-8)
        q = scales.unsqueeze(-1) * codes
        loss = (grouped - q).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_scales.clamp_(min=math.log(1e-8), max=math.log(float(scale0.max().item()) * 16.0 + 1e-8))
            hard_idx = logits.argmax(dim=-1)
            learned_scale = log_scales.exp().clamp_min(1e-8)
            hard_scale = select_hard_scale(grouped, values, learned_scale, hard_idx, mode=args.best_scale_mode)
            current_hard_loss = hard_loss(grouped, values, hard_scale, hard_idx)
            if current_hard_loss < best_loss:
                best_loss = current_hard_loss
                best_idx = hard_idx.detach().clone()
                best_scale = hard_scale.detach().clone()
        if args.log_every > 0 and (step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps):
            trace.append(
                {
                    "step": float(step + 1),
                    "tau": float(tau),
                    "loss": float(loss.item()),
                    "hard_loss": float(current_hard_loss.item()),
                    "best_hard_loss": float(best_loss.item()),
                }
            )

    return best_idx.detach(), best_scale.detach(), trace


def hard_loss(grouped: torch.Tensor, values: torch.Tensor, scale: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    codes = values[idx]
    return (grouped - scale.unsqueeze(-1) * codes).square().sum()


def select_hard_scale(
    grouped: torch.Tensor,
    values: torch.Tensor,
    learned_scale: torch.Tensor,
    idx: torch.Tensor,
    *,
    mode: str,
) -> torch.Tensor:
    if mode == "learned":
        return learned_scale
    if mode == "refit":
        return refit_scales(grouped, values[idx])
    raise ValueError(f"Unknown best_scale_mode={mode!r}")


def write_summary(path: Path, metrics: dict[str, Any]) -> None:
    lines = [
        "# PLE q2 GSQ MSE Diagnostic",
        "",
        f"- sample_tokens: `{metrics['sample_tokens']}`",
        f"- group_size: `{metrics['group_size']}`",
        f"- steps: `{metrics['steps']}`",
        f"- lloyd_iters: `{metrics['lloyd_iters']}`",
        f"- best_scale_mode: `{metrics['best_scale_mode']}`",
        f"- final_scale_polish_steps: `{metrics['final_scale_polish_steps']}`",
        "",
        "| method | rel MSE | full PLE MB | changed frac |",
        "|---|---:|---:|---:|",
    ]
    for item in metrics["summary"]:
        lines.append(
            "| {method} | {rel:.6g} | {mb:.1f} | {chg} |".format(
                method=item["method"],
                rel=item["rel_mse"],
                mb=item["full_ple_storage_mb_codes_plus_scales"],
                chg=format_optional_float(item.get("changed_frac_vs_init")),
            )
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def format_optional_float(value: object) -> str:
    if value in (None, ""):
        return ""
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
