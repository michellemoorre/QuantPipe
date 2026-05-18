#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from experiments.maskllm_lite_4x8.data import collate_token_batches, load_data_mixture
from experiments.maskllm_lite_4x8.masking import (
    CandidateSwapMaskedLinear,
    set_gumbel_scale,
    set_mask_mode,
    set_tau,
)
from experiments.maskllm_lite_4x8.run_maskllm_lite import (
    BatchIterator,
    collect_activation_rms,
    default_runs_root,
    freeze_model,
    load_model,
    load_yaml,
    prepare_run_dir,
    resolve_amp_dtype,
    set_seed,
    write_json,
    write_yaml,
)
from experiments.maskllm_lite_4x8.run_maskshift_blockwise import (
    block_teacher_student_loss_fixed_hessian_envelope_pcg_accumulated,
    build_schur_init_masks,
    candidate_diagnostics,
    clone_logits,
    collect_fixed_block_hessians,
    evaluate_layer_objective,
    get_block_module_for_names,
    group_by_layer,
    resolve_envelope_pcg_config,
    restore_candidate_logits,
    select_layer_order,
    select_targets,
    wrap_candidate_layer,
)


BASE_CONFIG = Path("experiments/maskllm_lite_4x8/configs/e2b_maskshift_fixedh_schur_l10_downproj_debug.yaml")
RUN_NAME = "gemma4_e2b_maskshift_fixedh_l10_downproj_hard_oracle"


def main() -> int:
    cfg = load_yaml(BASE_CONFIG)
    cfg["run"]["name"] = RUN_NAME
    cfg["training"]["use_best_checkpoint"] = False
    seed = int(cfg.get("run", {}).get("seed", 58))
    set_seed(seed)

    run_dir = Path(default_runs_root()) / RUN_NAME
    prepare_run_dir(run_dir, force=True)
    write_yaml(run_dir / "config.yaml", cfg)
    write_json(
        run_dir / "manifest.json",
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "script": Path(__file__).name,
            "method": "maskshift_fixedh_single_module_hard_oracle",
        },
    )

    model, tokenizer, processor = load_model(cfg.get("model", {}))
    device = torch.device(str(cfg.get("model", {}).get("device", "cuda")))
    model.eval()
    model.config.use_cache = False
    freeze_model(model)

    train_batches, val_batches, data_snapshot = load_data_mixture(
        cfg["data"],
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    write_json(run_dir / "data_snapshot.json", data_snapshot)

    fixed_cfg = dict(cfg["fixed_hessian"])
    fixed_batches, _unused_val, fixed_snapshot = load_data_mixture(
        fixed_cfg["data"],
        tokenizer=tokenizer,
        processor=processor,
        seed=seed + 271828,
    )
    write_json(run_dir / "fixed_hessian_data_snapshot.json", fixed_snapshot)

    target_names = select_targets(model, cfg.get("target", {}))
    if len(target_names) != 1:
        raise RuntimeError(f"Expected exactly one target module, got {target_names}")
    layers = group_by_layer(target_names)
    selected_layers = select_layer_order(layers, cfg.get("blockwise", {}))
    if selected_layers != [10]:
        raise RuntimeError(f"Expected only layer 10, got {selected_layers}")
    target_name = target_names[0]
    block_module = get_block_module_for_names(model, target_names)

    rms = collect_activation_rms(
        model,
        target_names,
        train_batches,
        tokenizer=tokenizer,
        device=device,
        max_sequences=int(cfg.get("wanda", {}).get("max_sequences", 128)),
        micro_batch_size=int(cfg.get("wanda", {}).get("micro_batch_size", 4)),
    )
    fixed_hessians = collect_fixed_block_hessians(
        model,
        block_module=block_module,
        target_names=target_names,
        completed=[],
        batches=fixed_batches,
        tokenizer=tokenizer,
        device=device,
        amp_dtype=resolve_amp_dtype(cfg.get("training", {}).get("amp_dtype")),
        max_sequences=int(fixed_cfg.get("max_sequences", len(fixed_batches))),
        micro_batch_size=int(fixed_cfg.get("micro_batch_size", 1)),
        percdamp=float(fixed_cfg.get("percdamp", 0.01)),
        max_tokens=fixed_cfg.get("max_hessian_tokens"),
    )
    init_masks = build_schur_init_masks(
        model,
        target_names=target_names,
        hessians=fixed_hessians,
        group_size=int(cfg.get("mask", {}).get("group_size", 8)),
        keep=int(cfg.get("mask", {}).get("keep", 4)),
        row_chunk=int(fixed_cfg.get("schur_row_chunk", 256)),
    )
    current = wrap_candidate_layer(model, target_names, rms, cfg, init_masks_by_name=init_masks)
    if len(current) != 1 or not isinstance(current[0], CandidateSwapMaskedLinear):
        raise RuntimeError("Hard oracle currently expects one CandidateSwapMaskedLinear wrapper.")
    wrapper = current[0]
    write_json(
        run_dir / "target_module.json",
        {
            "target": target_name,
            "rows": wrapper.out_features,
            "columns": wrapper.in_features,
            "groups": wrapper.groups,
            "candidate_logits": int(wrapper.mask_logits.numel()),
        },
    )

    training_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("eval", {})
    envelope_cfg = resolve_envelope_pcg_config(training_cfg)
    if envelope_cfg is None:
        raise RuntimeError("Hard oracle requires training.envelope_pcg.")
    amp_dtype = resolve_amp_dtype(training_cfg.get("amp_dtype"))

    baseline = evaluate_aligned(
        model,
        block_module=block_module,
        current=current,
        fixed_hessians=fixed_hessians,
        envelope_cfg=envelope_cfg,
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        max_sequences=int(eval_cfg.get("max_sequences", len(val_batches))),
    )
    baseline.update(candidate_diagnostics(current, tau=float(training_cfg.get("tau_start", 1.2))))
    write_json(run_dir / "baseline.json", baseline)
    print(
        f"[oracle] baseline val_nmse={baseline['val_hard_local_nmse']:.8f} "
        f"change={baseline['mask_change_rate_vs_init']:.6f}",
        flush=True,
    )

    grad_scores = collect_gradient_proposal_scores(
        model,
        block_module=block_module,
        current=current,
        fixed_hessians=fixed_hessians,
        train_batches=train_batches,
        tokenizer=tokenizer,
        device=device,
        amp_dtype=amp_dtype,
        envelope_cfg=envelope_cfg,
        tau=float(training_cfg.get("tau_start", 1.2)),
        micro_batch_size=int(training_cfg.get("micro_batch_size", 4)),
        grad_accum_steps=int(training_cfg.get("grad_accum_steps", 4)),
        proposal_steps=8,
        seed=seed + 91919,
    )
    moves = top_group_moves_from_scores(grad_scores, max_moves=8192)
    write_json(
        run_dir / "proposal_summary.json",
        {
            "proposal_count": len(moves),
            "score_max": float(moves[0][3]) if moves else 0.0,
            "score_min": float(moves[-1][3]) if moves else 0.0,
            "positive_groups": int((grad_scores.max(dim=-1).values > 0).sum().item()),
        },
    )
    print(f"[oracle] proposals={len(moves)}", flush=True)

    initial_logits = clone_logits(current)
    budget_rows = run_budget_scan(
        model,
        block_module=block_module,
        current=current,
        fixed_hessians=fixed_hessians,
        envelope_cfg=envelope_cfg,
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        moves=moves,
        baseline_logits=initial_logits,
        budgets=[0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    )
    write_json(run_dir / "budget_scan.json", budget_rows)

    restore_candidate_logits(current, initial_logits)
    greedy_rows = run_greedy_chunks(
        model,
        block_module=block_module,
        current=current,
        fixed_hessians=fixed_hessians,
        envelope_cfg=envelope_cfg,
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        moves=moves,
        baseline_nmse=float(baseline["val_hard_local_nmse"]),
        chunk_size=32,
        max_moves=1024,
    )
    write_json(run_dir / "greedy_chunks.json", greedy_rows)

    final = {
        "baseline": baseline,
        "best_budget": min(budget_rows, key=lambda row: row["val_hard_local_nmse"]) if budget_rows else None,
        "best_greedy": min(greedy_rows, key=lambda row: row["best_nmse"]) if greedy_rows else None,
        "budget_scan": budget_rows,
        "greedy_chunks": greedy_rows,
    }
    write_json(run_dir / "oracle_summary.json", final)
    print("[oracle] done", flush=True)
    return 0


def evaluate_aligned(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    current: list[CandidateSwapMaskedLinear],
    fixed_hessians: dict[str, torch.Tensor],
    envelope_cfg: dict[str, Any],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    max_sequences: int,
) -> dict[str, float]:
    return evaluate_layer_objective(
        model,
        completed=[],
        current=current,
        mlp_module=None,
        block_module=block_module,
        val_batches=val_batches,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
        max_sequences=max_sequences,
        objective=str(cfg.get("training", {}).get("objective", "block_output_mse")),
        current_mode="hard",
        fixed_envelope_hessians=fixed_hessians,
        envelope_pcg_cfg=envelope_cfg,
    )


def collect_gradient_proposal_scores(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    current: list[CandidateSwapMaskedLinear],
    fixed_hessians: dict[str, torch.Tensor],
    train_batches: list[dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    envelope_cfg: dict[str, Any],
    tau: float,
    micro_batch_size: int,
    grad_accum_steps: int,
    proposal_steps: int,
    seed: int,
) -> torch.Tensor:
    wrapper = current[0]
    iterator = BatchIterator(train_batches, seed=seed)
    wrapper.mask_logits.grad = None
    set_tau(current, tau)
    set_gumbel_scale(current, 0.0)
    for _ in range(int(proposal_steps)):
        batches = [
            collate_token_batches(iterator.next(micro_batch_size), tokenizer=tokenizer, device=device)
            for _inner in range(int(grad_accum_steps))
        ]
        block_teacher_student_loss_fixed_hessian_envelope_pcg_accumulated(
            model,
            block_module=block_module,
            completed=[],
            current=current,
            batches=batches,
            tau=tau,
            amp_dtype=amp_dtype,
            envelope_cfg=envelope_cfg,
            hessians=fixed_hessians,
        )
    if wrapper.mask_logits.grad is None:
        raise RuntimeError("No gradient collected for hard oracle proposals.")
    grad = wrapper.mask_logits.grad.detach().float() / float(max(int(proposal_steps), 1))
    score = -grad[..., 1:]
    return score.cpu()


def top_group_moves_from_scores(
    scores: torch.Tensor,
    *,
    max_moves: int,
) -> list[tuple[int, int, int, float]]:
    best_score, best_idx = scores.max(dim=-1)
    flat_score = best_score.reshape(-1)
    valid = flat_score > 0
    if not bool(valid.any()):
        return []
    k = min(int(max_moves), int(valid.sum().item()))
    selected_scores, selected_flat = torch.topk(flat_score.masked_fill(~valid, -float("inf")), k=k)
    rows, groups = scores.shape[:2]
    moves: list[tuple[int, int, int, float]] = []
    for flat, value in zip(selected_flat.tolist(), selected_scores.tolist(), strict=True):
        row = int(flat // groups)
        group = int(flat % groups)
        candidate = int(best_idx[row, group].item() + 1)
        moves.append((row, group, candidate, float(value)))
    return moves


@torch.no_grad()
def apply_moves(
    current: list[CandidateSwapMaskedLinear],
    moves: list[tuple[int, int, int, float]],
    *,
    margin: float = 8.0,
) -> None:
    wrapper = current[0]
    logits = wrapper.mask_logits.data
    logits.fill_(-float(margin))
    logits[..., 0] = float(margin)
    for row, group, candidate, _score in moves:
        logits[row, group].fill_(-float(margin))
        logits[row, group, int(candidate)] = float(margin)
    wrapper.cleanup_logits(clamp_abs=12.0)


def run_budget_scan(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    current: list[CandidateSwapMaskedLinear],
    fixed_hessians: dict[str, torch.Tensor],
    envelope_cfg: dict[str, Any],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    moves: list[tuple[int, int, int, float]],
    baseline_logits: dict[str, torch.Tensor],
    budgets: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for budget in budgets:
        selected = moves[: min(int(budget), len(moves))]
        restore_candidate_logits(current, baseline_logits)
        apply_moves(current, selected)
        metrics = evaluate_aligned(
            model,
            block_module=block_module,
            current=current,
            fixed_hessians=fixed_hessians,
            envelope_cfg=envelope_cfg,
            val_batches=val_batches,
            tokenizer=tokenizer,
            cfg=cfg,
            device=device,
            max_sequences=int(cfg.get("eval", {}).get("max_sequences", len(val_batches))),
        )
        row = {
            "budget": int(len(selected)),
            "val_hard_local_nmse": float(metrics["val_hard_local_nmse"]),
            "mask_change_rate_vs_init": float(candidate_diagnostics(current, tau=0.08)["mask_change_rate_vs_init"]),
        }
        rows.append(row)
        print(
            f"[oracle] budget={row['budget']} val_nmse={row['val_hard_local_nmse']:.8f} "
            f"change={row['mask_change_rate_vs_init']:.6f}",
            flush=True,
        )
    restore_candidate_logits(current, baseline_logits)
    return rows


def run_greedy_chunks(
    model: torch.nn.Module,
    *,
    block_module: torch.nn.Module,
    current: list[CandidateSwapMaskedLinear],
    fixed_hessians: dict[str, torch.Tensor],
    envelope_cfg: dict[str, Any],
    val_batches: list[dict[str, Any]],
    tokenizer: Any,
    cfg: dict[str, Any],
    device: torch.device,
    moves: list[tuple[int, int, int, float]],
    baseline_nmse: float,
    chunk_size: int,
    max_moves: int,
) -> list[dict[str, Any]]:
    accepted: list[tuple[int, int, int, float]] = []
    best_nmse = float(baseline_nmse)
    rows: list[dict[str, Any]] = []
    for start in range(0, min(int(max_moves), len(moves)), int(chunk_size)):
        chunk = moves[start : start + int(chunk_size)]
        trial = [*accepted, *chunk]
        apply_moves(current, trial)
        metrics = evaluate_aligned(
            model,
            block_module=block_module,
            current=current,
            fixed_hessians=fixed_hessians,
            envelope_cfg=envelope_cfg,
            val_batches=val_batches,
            tokenizer=tokenizer,
            cfg=cfg,
            device=device,
            max_sequences=int(cfg.get("eval", {}).get("max_sequences", len(val_batches))),
        )
        nmse = float(metrics["val_hard_local_nmse"])
        accepted_flag = nmse < best_nmse
        if accepted_flag:
            accepted = trial
            best_nmse = nmse
        else:
            apply_moves(current, accepted)
        row = {
            "start": int(start),
            "chunk_size": int(len(chunk)),
            "accepted": bool(accepted_flag),
            "trial_nmse": nmse,
            "best_nmse": best_nmse,
            "accepted_moves": int(len(accepted)),
        }
        rows.append(row)
        print(
            f"[oracle] chunk={start}:{start + len(chunk)} trial={nmse:.8f} "
            f"best={best_nmse:.8f} accepted={accepted_flag}",
            flush=True,
        )
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
