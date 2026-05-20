from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable

import torch

from experiments.ple_structure_diag.run_ple_structure_diag import (
    DEFAULT_TENSOR_NAME,
    block_ranges,
    infer_ple_shape,
    load_ple_tensor,
    safe_div,
)
from pipeline.quantization.llama_k import quantize_weight_llama_k


DEFAULT_OUTPUT_DIR = "/workspace/logs/ple_diag/gemma4_e2b/llamak_mse"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    bits_list = parse_int_list(args.bits)

    ple_raw = load_ple_tensor(
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_dir=args.checkpoint_dir,
        tensor_name=args.tensor_name,
    )
    shape = infer_ple_shape(ple_raw, layers=args.num_layers, dim=args.ple_dim)
    feature_dim = int(ple_raw.shape[1])

    config_payload = {
        "model_id": args.model_id,
        "revision": args.revision,
        "checkpoint_dir": args.checkpoint_dir,
        "tensor_name": args.tensor_name,
        "shape": list(ple_raw.shape),
        "dtype": str(ple_raw.dtype),
        "bits": bits_list,
        "group_size": args.group_size,
        "symmetric": args.symmetric,
        "n_steps": args.n_steps,
        "scale_quantization": args.scale_quantization,
        "superblock_size": args.superblock_size,
        "row_chunk_size": args.row_chunk_size,
        "weight_mode": args.weight_mode,
        "block_size_rows": args.block_size_rows,
        "device": str(device),
    }
    write_json(output_dir / "config.json", config_payload)

    total_energy = 0.0
    residual_by_bits = {bits: 0.0 for bits in bits_list}
    max_abs_by_bits = {bits: 0.0 for bits in bits_list}

    print(
        "PLE_LLAMA_MSE loaded "
        f"shape={tuple(ple_raw.shape)} dtype={ple_raw.dtype} device={device} bits={bits_list}"
    )
    for start, stop in block_ranges(shape.vocab, args.block_size_rows):
        x = ple_raw[start:stop].to(device=device, dtype=torch.float32)
        total_energy += float(x.square().sum().item())
        for bits in bits_list:
            q = quantize_weight_llama_k(
                x,
                n_bit=bits,
                block_size=args.group_size,
                symmetric=args.symmetric,
                importance=None,
                n_steps=args.n_steps,
                scale_quantization=args.scale_quantization,
                superblock_size=args.superblock_size,
                row_chunk_size=args.row_chunk_size,
                weight_mode=args.weight_mode,
            )
            diff = x - q.to(dtype=torch.float32)
            residual_by_bits[bits] += float(diff.square().sum().item())
            max_abs_by_bits[bits] = max(max_abs_by_bits[bits], float(diff.abs().max().item()))
            del q, diff
        del x
        if (start // args.block_size_rows) % max(1, args.log_every) == 0:
            print(f"PLE_LLAMA_MSE rows {stop}/{shape.vocab}")

    rows: list[dict[str, Any]] = []
    for bits in bits_list:
        estimated_mb = estimate_packed_llama_k_mb(
            rows=shape.vocab,
            cols=feature_dim,
            bits=bits,
            group_size=args.group_size,
            symmetric=args.symmetric,
            scale_quantization=args.scale_quantization,
            superblock_size=args.superblock_size,
        )
        rows.append(
            {
                "bits": bits,
                "group_size": args.group_size,
                "symmetric": bool(args.symmetric),
                "weight_mode": args.weight_mode,
                "n_steps": args.n_steps,
                "scale_quantization": bool(args.scale_quantization),
                "superblock_size": args.superblock_size,
                "rel_mse": safe_div(residual_by_bits[bits], total_energy),
                "mse": residual_by_bits[bits] / float(shape.vocab * feature_dim),
                "rmse": (residual_by_bits[bits] / float(shape.vocab * feature_dim)) ** 0.5,
                "max_abs_error": max_abs_by_bits[bits],
                "estimated_packed_mb": estimated_mb,
            }
        )

    write_csv(output_dir / "llamak_mse.csv", rows)
    write_json(output_dir / "metrics.json", {"total_energy": total_energy, "rows": rows})
    write_summary(output_dir / "summary.md", rows)
    for row in rows:
        print(
            "PLE_LLAMA_MSE result "
            f"bits={row['bits']} rel_mse={row['rel_mse']:.8f} "
            f"mse={row['mse']:.8e} packed_mb={row['estimated_packed_mb']:.1f}"
        )
    print(f"PLE_LLAMA_MSE done output_dir={output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact llama-k PLE relMSE diagnostic.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tensor-name", default=DEFAULT_TENSOR_NAME)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-layers", type=int, default=35)
    parser.add_argument("--ple-dim", type=int, default=256)
    parser.add_argument("--bits", default="2,3,4")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument("--n-steps", type=int, default=16)
    parser.add_argument("--scale-quantization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--superblock-size", type=int, default=256)
    parser.add_argument("--row-chunk-size", type=int, default=128)
    parser.add_argument("--weight-mode", default="llama", choices=["llama", "uniform", "imatrix"])
    parser.add_argument("--block-size-rows", type=int, default=2048)
    parser.add_argument("--log-every", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def parse_int_list(raw: str) -> list[int]:
    return [int(item) for item in raw.split(",") if item.strip()]


def estimate_packed_llama_k_mb(
    *,
    rows: int,
    cols: int,
    bits: int,
    group_size: int,
    symmetric: bool,
    scale_quantization: bool,
    superblock_size: int,
) -> float:
    code_bytes = rows * cols * bits / 8.0
    groups_per_row = (cols + group_size - 1) // group_size
    if not scale_quantization:
        # Dense dequant storage proxy: fp16 scale, and fp16 min for affine mode.
        aux_values_per_group = 1 if symmetric else 2
        aux_bytes = rows * groups_per_row * aux_values_per_group * 2
    else:
        groups_per_super = superblock_size // group_size
        superblocks_per_row = (groups_per_row + groups_per_super - 1) // groups_per_super
        # Approximate qkx/qkx3 packed metadata:
        # - q6 scale code per group plus one fp16 block scale per superblock.
        # - affine stores the same for min.
        aux_values = 1 if symmetric else 2
        aux_bytes = aux_values * (
            rows * groups_per_row * 6 / 8.0
            + rows * superblocks_per_row * 2
        )
    return (code_bytes + aux_bytes) / 1_000_000.0


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# PLE llama-k MSE Diagnostic",
        "",
        "| bits | group size | rel MSE | MSE | RMSE | max abs | packed MB approx |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {bits} | {group_size} | {rel:.8f} | {mse:.8e} | {rmse:.8f} | {max_abs:.8f} | {mb:.1f} |".format(
                bits=row["bits"],
                group_size=row["group_size"],
                rel=row["rel_mse"],
                mse=row["mse"],
                rmse=row["rmse"],
                max_abs=row["max_abs_error"],
                mb=row["estimated_packed_mb"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

