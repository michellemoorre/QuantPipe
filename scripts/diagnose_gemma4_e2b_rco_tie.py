#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.quantization.packed_checkpoint import load_hybrid_checkpoint
from pipeline.rco.gumbel_bank import (
    PackedOptionInterpolatedModel,
    _assignment_one_hot,
    load_option_payloads,
)
from pipeline.rco.option_db import load_option_db_manifest
from pipeline.steps.load import _apply_hybrid_checkpoint
from scripts.optimize_gemma4_e2b_rco_gumbel_assignment import _load_model_and_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose RCO search/materialize tied lm_head behavior.")
    parser.add_argument("--option-db", type=Path, required=True)
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference-option", default="w4_gs16_sideq4")
    parser.add_argument("--sample-rows", type=int, default=8)
    parser.add_argument("--sample-cols", type=int, default=16)
    args = parser.parse_args()

    option_db = load_option_db_manifest(args.option_db)
    option_payloads = load_option_payloads(option_db)
    option_names = [str(entry["name"]) for entry in option_db["options"]]
    dtype = getattr(torch, str(args.dtype))

    model, _tokenizer = _load_model_and_tokenizer(
        model_id=str(args.model),
        dtype=dtype,
        device=str(args.device),
    )
    template = load_hybrid_checkpoint(Path(str(option_db["template_checkpoint"])))
    _apply_hybrid_checkpoint(
        model=model,
        checkpoint=template,
        checkpoint_path=Path(str(option_db["template_checkpoint"])),
        strict=True,
    )
    model.to(str(args.device))
    model.eval()

    reports: list[dict[str, Any]] = []
    reports.append(_tie_report(model, label="after_template_load", args=args))

    interp = PackedOptionInterpolatedModel(
        model=model,
        option_db=option_db,
        option_payloads=option_payloads,
        option_names=option_names,
        reference_option=str(args.reference_option),
        device=str(args.device),
    )
    interp.setup()
    reports.append(_tie_report(model, label="after_rco_setup_no_override", args=args))

    assignment_payload = json.loads(args.assignment.read_text(encoding="utf-8"))
    assignments = assignment_payload.get("assignments")
    if not isinstance(assignments, dict):
        raise SystemExit(f"{args.assignment} does not contain assignments mapping.")
    interp.set_probs_override(_assignment_one_hot(interp=interp, assignments=assignments))
    reports.append(_tie_report(model, label="after_rco_assignment_override", args=args))

    tie_weights = getattr(model, "tie_weights", None)
    if callable(tie_weights):
        try:
            tie_weights()
            reports.append(_tie_report(model, label="after_manual_tie_weights", args=args))
        except Exception as exc:
            reports.append({"label": "after_manual_tie_weights", "error": repr(exc)})

    print(json.dumps(reports, indent=2, sort_keys=True))


def _tie_report(model: Any, *, label: str, args: argparse.Namespace) -> dict[str, Any]:
    input_embeddings = None
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_input_embeddings):
        input_embeddings = get_input_embeddings()
    lm_head = getattr(model, "lm_head", None)
    input_weight = getattr(input_embeddings, "weight", None) if input_embeddings is not None else None
    lm_head_weight = getattr(lm_head, "weight", None) if lm_head is not None else None
    report: dict[str, Any] = {
        "label": label,
        "input_weight_type": type(input_weight).__name__,
        "lm_head_weight_type": type(lm_head_weight).__name__,
        "input_is_parameter": isinstance(input_weight, torch.nn.Parameter),
        "lm_head_is_parameter": isinstance(lm_head_weight, torch.nn.Parameter),
        "same_object": input_weight is lm_head_weight,
    }
    if isinstance(input_weight, torch.Tensor) and isinstance(lm_head_weight, torch.Tensor):
        report.update(
            {
                "input_shape": list(input_weight.shape),
                "lm_head_shape": list(lm_head_weight.shape),
                "data_ptr_equal": input_weight.data_ptr() == lm_head_weight.data_ptr(),
            }
        )
        if tuple(input_weight.shape) == tuple(lm_head_weight.shape):
            rows = min(int(args.sample_rows), int(input_weight.shape[0]))
            cols = min(int(args.sample_cols), int(input_weight.shape[1]))
            diff = (
                input_weight[:rows, :cols].detach().float()
                - lm_head_weight[:rows, :cols].detach().float()
            )
            report["sample_max_abs_diff"] = float(diff.abs().max().item())
            report["sample_rms_diff"] = float(diff.square().mean().sqrt().item())
    return report


if __name__ == "__main__":
    main()
