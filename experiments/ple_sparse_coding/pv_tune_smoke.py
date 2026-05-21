#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ple_sparse_coding.code_book_ple import find_module_with_attr
from experiments.ple_sparse_coding.codec import SparseCodedPLEEmbedding, load_sparse_ple_payload


DEFAULT_MODEL_ID = "google/gemma-4-E2B-it"
DEFAULT_PAYLOAD = (
    "/workspace/logs/gemma4_e2b_it_bf16_ple_sparse_v3_dcttail_"
    "r2_s12top6_km30_seed123_payload_k16k_g1_l2_l2score_idx14_dist_proxy_light/"
    "steps/ple_sparse_v3_dcttail_r2_s12top6_km30_seed123_payload_k16k_g1_l2_l2score_idx14/"
    "sparse_ple.active.pt"
)


def read_jsonl_records(
    paths: list[Path],
    *,
    tokenizer: Any,
    processor: Any,
    limit: int,
    limit_per_file: int,
    offset: int,
    max_length: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    skipped = 0
    for path in paths:
        file_count = 0
        with path.expanduser().open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if skipped < offset:
                    skipped += 1
                    continue
                payload = json.loads(line)
                input_ids = resolve_input_ids(payload, tokenizer=tokenizer, processor=processor)
                if max_length > 0 and len(input_ids) > max_length:
                    input_ids = input_ids[-max_length:]
                if len(input_ids) < 2:
                    continue
                records.append(
                    {
                        "id": payload.get("id", f"record_{len(records)}"),
                        "slice": payload.get("slice", "unknown"),
                        "source_path": str(path),
                        "input_ids": input_ids,
                    }
                )
                file_count += 1
                if limit > 0 and len(records) >= limit:
                    return records
                if limit_per_file > 0 and file_count >= limit_per_file:
                    break
    if not records:
        raise RuntimeError("No prompt records loaded")
    return records


def resolve_input_ids(record: dict[str, Any], *, tokenizer: Any, processor: Any) -> list[int]:
    raw = record.get("input_ids")
    if raw is not None:
        if not isinstance(raw, list) or not all(isinstance(item, int) for item in raw):
            raise ValueError("input_ids must be list[int]")
        return list(raw)
    messages = record.get("messages")
    if messages is None:
        prompt = record.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("record requires input_ids, messages, or prompt")
        messages = [{"role": "user", "content": prompt}]
    template_owner = processor if hasattr(processor, "apply_chat_template") else tokenizer
    encoded = template_owner.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if isinstance(encoded, dict):
        encoded = encoded.get("input_ids")
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    if not isinstance(encoded, list) or not all(isinstance(item, int) for item in encoded):
        raise ValueError("could not resolve input ids")
    return encoded


def make_batch(records: list[dict[str, Any]], *, pad_token_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    max_len = max(len(record["input_ids"]) for record in records)
    input_ids = torch.full((len(records), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(records), max_len), dtype=torch.long)
    for row, record in enumerate(records):
        ids = torch.tensor(record["input_ids"], dtype=torch.long)
        input_ids[row, : ids.numel()] = ids
        attention_mask[row, : ids.numel()] = 1
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
    }


def iter_batches(records: list[dict[str, Any]], *, batch_size: int) -> list[list[dict[str, Any]]]:
    batch_size = max(1, int(batch_size))
    return [records[start : start + batch_size] for start in range(0, len(records), batch_size)]


@torch.no_grad()
def dequantize_all_coefs(module: SparseCodedPLEEmbedding, *, chunk: int = 16384) -> torch.Tensor:
    device = next(module.parameters()).device if any(True for _ in module.parameters()) else module.indices.device
    out = torch.empty(
        module.num_layers,
        module.num_groups,
        module.vocab_size,
        module.num_sparse,
        dtype=module.compute_dtype,
        device=device,
    )
    for layer_idx in range(module.num_layers):
        for group_idx in range(module.num_groups):
            for start in range(0, module.vocab_size, chunk):
                stop = min(start + chunk, module.vocab_size)
                ids = torch.arange(start, stop, dtype=torch.long, device=device)
                out[layer_idx, group_idx, start:stop] = module._gather_coefs(layer_idx, group_idx, ids)
    return out.contiguous()


@torch.no_grad()
def dequantize_all_fixed_coefs(module: SparseCodedPLEEmbedding, *, chunk: int = 16384) -> torch.Tensor | None:
    if not module.fixed_width:
        return None
    device = module.indices.device
    out = torch.empty(
        module.num_layers,
        module.num_groups,
        module.vocab_size,
        module.fixed_width,
        dtype=module.compute_dtype,
        device=device,
    )
    for layer_idx in range(module.num_layers):
        for group_idx in range(module.num_groups):
            for start in range(0, module.vocab_size, chunk):
                stop = min(start + chunk, module.vocab_size)
                ids = torch.arange(start, stop, dtype=torch.long, device=device)
                out[layer_idx, group_idx, start:stop] = module._gather_fixed_coefs(layer_idx, group_idx, ids)
    return out.contiguous()


def build_trainable_sparse_module(
    payload_path: Path,
    *,
    compute_dtype: torch.dtype,
    device: torch.device,
    tune_lowband: bool,
    tune_atom_gains: bool,
) -> SparseCodedPLEEmbedding:
    base = load_sparse_ple_payload(payload_path, compute_dtype=compute_dtype).to(device)
    base.eval()
    coef_fp = dequantize_all_coefs(base)
    fixed_coef_fp = dequantize_all_fixed_coefs(base) if tune_lowband and base.fixed_width else None
    module = SparseCodedPLEEmbedding(
        indices=base.indices.detach().clone(),
        num_layers=base.num_layers,
        num_groups=base.num_groups,
        ple_dim=base.ple_dim,
        subdim=base.subdim,
        atom_dim=base.atom_dim,
        num_atoms=base.num_atoms,
        num_sparse=base.num_sparse,
        vocab_size=base.vocab_size,
        embed_scale=base.embed_scale,
        compute_dtype=compute_dtype,
        support_block_layers=base.support_block_layers,
        num_sparse_by_support_block=(
            base.num_sparse_by_support_block.detach().cpu().tolist()
            if base.num_sparse_by_support_block is not None
            else None
        ),
        row_sparse_counts=base.row_sparse_counts.detach().clone() if base.row_sparse_counts is not None else None,
        index_storage_bits=base.index_storage_bits,
        dict_q4=base.dict_q4.detach().clone() if base.dict_quantized else None,
        dict_scales=base.dict_scales.detach().clone() if base.dict_quantized else None,
        dict_offsets=(
            None
            if (not base.dict_quantized or base.dict_offsets is None)
            else base.dict_offsets.detach().clone()
        ),
        dict_group_size=base.dict_group_size if base.dict_quantized else None,
        dict_fp=base.dict_fp.detach().clone() if not base.dict_quantized else None,
        coef_fp=coef_fp.detach().clone(),
        fixed_basis=base.fixed_basis.detach().clone() if base.fixed_width else None,
        fixed_coef_fp=(
            fixed_coef_fp.detach().clone()
            if fixed_coef_fp is not None
            else None
        ),
        fixed_coef_q4=(
            base.fixed_coef_q4.detach().clone()
            if base.fixed_width and base.fixed_coef_quantized and fixed_coef_fp is None
            else None
        ),
        fixed_coef_scales=(
            base.fixed_coef_scales.detach().clone()
            if base.fixed_width and base.fixed_coef_quantized and fixed_coef_fp is None
            else None
        ),
        fixed_coef_offsets=(
            None
            if (
                not base.fixed_width
                or not base.fixed_coef_quantized
                or fixed_coef_fp is not None
                or base.fixed_coef_offsets is None
            )
            else base.fixed_coef_offsets.detach().clone()
        ),
        fixed_coef_group_size=(
            base.fixed_coef_group_size
            if base.fixed_width and base.fixed_coef_quantized and fixed_coef_fp is None
            else None
        ),
        tail_basis=base.tail_basis.detach().clone() if base.use_tail_basis else None,
        quantization_mode=base.quantization_mode,
        row_mu=base.row_mu.detach().clone() if base.use_prenorm else None,
        row_sigma=base.row_sigma.detach().clone() if base.use_prenorm else None,
    ).to(device)
    module.coef_fp = torch.nn.Parameter(module.coef_fp.detach().float().contiguous(), requires_grad=True)
    if tune_lowband and module.fixed_width:
        if module.fixed_coef_fp is None:
            raise RuntimeError("tune_lowband requested but fixed_coef_fp is unavailable")
        module.fixed_coef_fp = torch.nn.Parameter(
            module.fixed_coef_fp.detach().float().contiguous(),
            requires_grad=True,
        )
    if tune_atom_gains:
        module.atom_gain = torch.nn.Parameter(
            torch.ones(
                module.num_layers,
                module.num_groups,
                module.num_atoms,
                dtype=torch.float32,
                device=device,
            ),
            requires_grad=True,
        )
        base_gather_atoms = module._gather_atoms

        def gather_atoms_with_gain(layer_idx: int, group_idx: int, flat_atom_idx: torch.LongTensor) -> torch.Tensor:
            atoms = base_gather_atoms(layer_idx, group_idx, flat_atom_idx)
            gains = module.atom_gain[layer_idx, group_idx].index_select(0, flat_atom_idx)
            return atoms * gains.to(dtype=atoms.dtype).unsqueeze(-1)

        module._gather_atoms = gather_atoms_with_gain  # type: ignore[method-assign]
    return module


@torch.no_grad()
def zero_inactive_scheduled_slots(module: SparseCodedPLEEmbedding) -> None:
    if module.num_sparse_by_support_block is None:
        return
    if module.coef_fp is None:
        return
    schedule = [int(item) for item in module.num_sparse_by_support_block.detach().cpu().tolist()]
    for layer_idx in range(module.num_layers):
        support_idx = min(layer_idx // module.support_block_layers, len(schedule) - 1)
        active = schedule[support_idx]
        if active < module.num_sparse:
            module.coef_fp.data[layer_idx, :, :, active:] = 0
    if module.row_sparse_counts is not None:
        # Avoid silently turning adaptive-row payloads into a denser format.
        counts = module.row_sparse_counts.to(device=module.coef_fp.device, dtype=torch.long)
        for layer_idx in range(module.num_layers):
            support_idx = min(layer_idx // module.support_block_layers, counts.shape[0] - 1)
            layer_counts = counts[support_idx]
            arange = torch.arange(module.num_sparse, device=module.coef_fp.device).view(1, 1, -1)
            active = arange < layer_counts.unsqueeze(-1)
            module.coef_fp.data[layer_idx].mul_(active.to(module.coef_fp.dtype))


def freeze_except_sparse(
    candidate: torch.nn.Module,
    sparse_module: SparseCodedPLEEmbedding,
    *,
    tune_lowband: bool,
    tune_atom_gains: bool,
) -> None:
    for param in candidate.parameters():
        param.requires_grad_(False)
    sparse_module.coef_fp.requires_grad_(True)
    if tune_lowband and sparse_module.fixed_width and sparse_module.fixed_coef_fp is not None:
        sparse_module.fixed_coef_fp.requires_grad_(True)
    if tune_atom_gains and hasattr(sparse_module, "atom_gain"):
        sparse_module.atom_gain.requires_grad_(True)


def tail_position_mask(attention_mask: torch.Tensor, *, loss_positions: int) -> torch.Tensor:
    mask = attention_mask[:, 1:].bool()
    if loss_positions <= 0:
        return mask
    reverse_rank = torch.flip(torch.cumsum(torch.flip(mask.to(torch.int32), dims=[1]), dim=1), dims=[1])
    return mask & (reverse_rank <= int(loss_positions))


def distill_kl_loss(
    *,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    loss_positions: int,
) -> torch.Tensor:
    with torch.no_grad():
        teacher_logits = teacher(**batch, use_cache=False).logits[:, :-1, :]
    student_logits = student(**batch, use_cache=False).logits[:, :-1, :]
    mask = tail_position_mask(batch["attention_mask"], loss_positions=loss_positions)
    if not bool(mask.any()):
        raise RuntimeError("empty loss mask")
    teacher_sel = teacher_logits[mask].float()
    student_sel = student_logits[mask].float()
    teacher_logp = F.log_softmax(teacher_sel, dim=-1)
    student_logp = F.log_softmax(student_sel, dim=-1)
    teacher_prob = teacher_logp.exp()
    return (teacher_prob * (teacher_logp - student_logp)).sum(dim=-1).mean()


@torch.no_grad()
def evaluate_kl(
    *,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    records: list[dict[str, Any]],
    pad_token_id: int,
    device: torch.device,
    batch_size: int,
    loss_positions: int,
) -> dict[str, float]:
    values = []
    weights = []
    for batch_records in iter_batches(records, batch_size=batch_size):
        batch = make_batch(batch_records, pad_token_id=pad_token_id, device=device)
        with torch.no_grad():
            teacher_logits = teacher(**batch, use_cache=False).logits[:, :-1, :]
            student_logits = student(**batch, use_cache=False).logits[:, :-1, :]
            mask = tail_position_mask(batch["attention_mask"], loss_positions=loss_positions)
            if not bool(mask.any()):
                continue
            teacher_sel = teacher_logits[mask].float()
            student_sel = student_logits[mask].float()
            teacher_logp = F.log_softmax(teacher_sel, dim=-1)
            student_logp = F.log_softmax(student_sel, dim=-1)
            kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1)
            values.append(kl.detach().cpu())
            weights.append(mask.sum().detach().cpu().to(torch.float32))
    if not values:
        raise RuntimeError("evaluation produced no KL values")
    all_values = torch.cat(values).float()
    return {
        "kl_mean": float(all_values.mean().item()),
        "kl_p50": float(all_values.quantile(0.50).item()),
        "kl_p95": float(all_values.quantile(0.95).item()),
        "positions": int(all_values.numel()),
    }


def train(
    *,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    sparse_module: SparseCodedPLEEmbedding,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    pad_token_id: int,
    device: torch.device,
    steps: int,
    batch_size: int,
    loss_positions: int,
    lr: float,
    weight_decay: float,
    eval_every: int,
) -> tuple[list[dict[str, float]], dict[str, float], dict[str, float]]:
    params = [sparse_module.coef_fp]
    if sparse_module.fixed_width and sparse_module.fixed_coef_fp is not None and sparse_module.fixed_coef_fp.requires_grad:
        params.append(sparse_module.fixed_coef_fp)
    if hasattr(sparse_module, "atom_gain") and sparse_module.atom_gain.requires_grad:
        params.append(sparse_module.atom_gain)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    train_batches = iter_batches(train_records, batch_size=batch_size)
    history: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        batch_records = train_batches[(step - 1) % len(train_batches)]
        batch = make_batch(batch_records, pad_token_id=pad_token_id, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = distill_kl_loss(
            teacher=teacher,
            student=student,
            batch=batch,
            loss_positions=loss_positions,
        )
        loss.backward()
        optimizer.step()
        zero_inactive_scheduled_slots(sparse_module)
        if hasattr(sparse_module, "atom_gain"):
            sparse_module.atom_gain.data.clamp_(0.5, 2.0)
        row = {"step": float(step), "train_batch_kl": float(loss.detach().item())}
        if eval_every > 0 and (step == 1 or step % eval_every == 0 or step == steps):
            val = evaluate_kl(
                teacher=teacher,
                student=student,
                records=val_records,
                pad_token_id=pad_token_id,
                device=device,
                batch_size=batch_size,
                loss_positions=loss_positions,
            )
            row.update({f"val_{key}": float(value) for key, value in val.items()})
            print(f"[step {step}] {row}", flush=True)
        history.append(row)
    final_train = evaluate_kl(
        teacher=teacher,
        student=student,
        records=train_records,
        pad_token_id=pad_token_id,
        device=device,
        batch_size=batch_size,
        loss_positions=loss_positions,
    )
    final_val = evaluate_kl(
        teacher=teacher,
        student=student,
        records=val_records,
        pad_token_id=pad_token_id,
        device=device,
        batch_size=batch_size,
        loss_positions=loss_positions,
    )
    return history, final_train, final_val


def write_reports(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    baseline_train: dict[str, float],
    baseline_val: dict[str, float],
    final_train: dict[str, float],
    final_val: dict[str, float],
    history: list[dict[str, float]],
    elapsed: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": vars(args),
        "baseline_train": baseline_train,
        "baseline_val": baseline_val,
        "final_train": final_train,
        "final_val": final_val,
        "history": history,
        "elapsed_seconds": elapsed,
    }
    (out_dir / "pv_tune_smoke.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    train_delta = baseline_train["kl_mean"] - final_train["kl_mean"]
    val_delta = baseline_val["kl_mean"] - final_val["kl_mean"]
    lines = [
        "# PLE Sparse PV Tune Smoke",
        "",
        "Fixed-support functional tuning smoke for current sparse PLE payload.",
        "",
        "## Setup",
        "",
        f"- payload: `{args.payload}`",
        f"- mode: `{args.mode}`",
        f"- steps: `{args.steps}`",
        f"- lr: `{args.lr}`",
        f"- train records: `{args.train_limit}` from `{', '.join(args.train_prompt_file)}`",
        f"- val records: `{args.val_limit}` from `{', '.join(args.val_prompt_file)}`",
        f"- max length: `{args.max_length}`",
        f"- loss positions: `{args.loss_positions}`",
        f"- elapsed seconds: `{elapsed:.1f}`",
        "",
        "## KL On Prompt Tokens",
        "",
        "| split | before KL mean | after KL mean | delta | before p95 | after p95 | positions |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| train | {baseline_train['kl_mean']:.6f} | {final_train['kl_mean']:.6f} | "
            f"{train_delta:.6f} | {baseline_train['kl_p95']:.6f} | {final_train['kl_p95']:.6f} | "
            f"{int(final_train['positions'])} |"
        ),
        (
            f"| val | {baseline_val['kl_mean']:.6f} | {final_val['kl_mean']:.6f} | "
            f"{val_delta:.6f} | {baseline_val['kl_p95']:.6f} | {final_val['kl_p95']:.6f} | "
            f"{int(final_val['positions'])} |"
        ),
        "",
        "## History",
        "",
        "| step | train batch KL | val KL mean | val KL p95 |",
        "|---:|---:|---:|---:|",
    ]
    for row in history:
        if "val_kl_mean" not in row:
            continue
        lines.append(
            f"| {int(row['step'])} | {row['train_batch_kl']:.6f} | "
            f"{row['val_kl_mean']:.6f} | {row['val_kl_p95']:.6f} |"
        )
    lines.append("")
    (out_dir / "pv_tune_smoke.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PV-style fixed-support sparse PLE tuning smoke.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--payload", default=DEFAULT_PAYLOAD)
    parser.add_argument("--train-prompt-file", action="append", default=[])
    parser.add_argument("--val-prompt-file", action="append", default=[])
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--train-limit-per-file", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=32)
    parser.add_argument("--train-offset", type=int, default=0)
    parser.add_argument("--val-offset", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--loss-positions", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument(
        "--mode",
        choices=["coefs", "coefs_lowband", "coefs_atom_gain", "coefs_lowband_atom_gain"],
        default="coefs",
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default="/workspace/logs/ple_sparse_pv_tune_smoke")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.train_prompt_file:
        args.train_prompt_file = ["/workspace/misc/gemma4_dist_proxy/standard.jsonl"]
    if not args.val_prompt_file:
        args.val_prompt_file = ["/workspace/misc/gemma4_dist_proxy_ple_smoke_fixed/random256.jsonl"]

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    from transformers import AutoModelForCausalLM, AutoProcessor

    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(args.model_id, token=token)
    tokenizer = getattr(processor, "tokenizer", processor)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)

    train_records = read_jsonl_records(
        [Path(path) for path in args.train_prompt_file],
        tokenizer=tokenizer,
        processor=processor,
        limit=args.train_limit,
        limit_per_file=args.train_limit_per_file,
        offset=args.train_offset,
        max_length=args.max_length,
    )
    val_records = read_jsonl_records(
        [Path(path) for path in args.val_prompt_file],
        tokenizer=tokenizer,
        processor=processor,
        limit=args.val_limit,
        limit_per_file=0,
        offset=args.val_offset,
        max_length=args.max_length,
    )
    print(f"Loaded train={len(train_records)} val={len(val_records)}", flush=True)

    print(f"Loading teacher {args.model_id}", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        token=token,
        attn_implementation="sdpa",
    ).to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    print(f"Loading student {args.model_id}", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        token=token,
        attn_implementation="sdpa",
    ).to(device)
    student.eval()
    sparse_module = build_trainable_sparse_module(
        Path(args.payload),
        compute_dtype=dtype,
        device=device,
        tune_lowband=args.mode in {"coefs_lowband", "coefs_lowband_atom_gain"},
        tune_atom_gains=args.mode in {"coefs_atom_gain", "coefs_lowband_atom_gain"},
    )
    owner_name, owner = find_module_with_attr(student, "embed_tokens_per_layer")
    owner.embed_tokens_per_layer = sparse_module
    freeze_except_sparse(
        student,
        sparse_module,
        tune_lowband=args.mode in {"coefs_lowband", "coefs_lowband_atom_gain"},
        tune_atom_gains=args.mode in {"coefs_atom_gain", "coefs_lowband_atom_gain"},
    )
    trainable = sum(param.numel() for param in student.parameters() if param.requires_grad)
    print(
        f"Patched {owner_name}.embed_tokens_per_layer with trainable sparse module; "
        f"trainable params={trainable}",
        flush=True,
    )

    t0 = time.time()
    baseline_train = evaluate_kl(
        teacher=teacher,
        student=student,
        records=train_records,
        pad_token_id=pad_token_id,
        device=device,
        batch_size=args.batch_size,
        loss_positions=args.loss_positions,
    )
    baseline_val = evaluate_kl(
        teacher=teacher,
        student=student,
        records=val_records,
        pad_token_id=pad_token_id,
        device=device,
        batch_size=args.batch_size,
        loss_positions=args.loss_positions,
    )
    history, final_train, final_val = train(
        teacher=teacher,
        student=student,
        sparse_module=sparse_module,
        train_records=train_records,
        val_records=val_records,
        pad_token_id=pad_token_id,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        loss_positions=args.loss_positions,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eval_every=args.eval_every,
    )
    elapsed = time.time() - t0
    write_reports(
        Path(args.out_dir),
        args=args,
        baseline_train=baseline_train,
        baseline_val=baseline_val,
        final_train=final_train,
        final_val=final_val,
        history=history,
        elapsed=elapsed,
    )
    print(f"Wrote reports to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
