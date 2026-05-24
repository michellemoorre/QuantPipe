#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline.logging as log
from pipeline.datasets import load_token_batches
from pipeline.quantization.packed_checkpoint import load_hybrid_checkpoint
from pipeline.rco.gumbel_bank import (
    PackedOptionInterpolatedModel,
    RcoGumbelConfig,
    load_dist_proxy_teacher_path_examples,
    load_option_payloads,
    optimize_projected_gumbel_bank,
)
from pipeline.rco.option_db import RCO_ASSIGNMENT_FORMAT, load_option_db_manifest
from pipeline.steps.load import _apply_hybrid_checkpoint, _load_hf_model, _resolve_hf_tokens


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Original RCO-style projected Gumbel assignment over packed checkpoint module options."
    )
    parser.add_argument("--option-db", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference-option", default=None)
    parser.add_argument("--target-total-bytes", type=int)
    parser.add_argument("--target-variable-bytes", type=int)
    parser.add_argument("--target-option")
    parser.add_argument("--train-objective", choices=("plain_kl", "dist_proxy"), default="plain_kl")
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--val-data", type=Path)
    parser.add_argument("--val-samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--train-format", choices=("plain", "chat_template"), default="plain")
    parser.add_argument("--train-chat-role", default="user")
    parser.add_argument("--train-chat-content-format", default="text")
    parser.add_argument("--train-chat-parse-role-prefixes", action="store_true")
    parser.add_argument("--train-chat-add-generation-prompt", action="store_true")
    parser.add_argument("--train-chat-enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-chat-preserve-baked", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--tau-init", type=float, default=1.0)
    parser.add_argument("--tau-min", type=float, default=0.05)
    parser.add_argument("--batches-per-step", type=int, default=1)
    parser.add_argument("--teacher-temperature", type=float, default=1.0)
    parser.add_argument("--train-granularity-bytes", type=int, default=1048576)
    parser.add_argument("--round-granularity-bytes", type=int, default=65536)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--val-interval", type=int, default=50)
    parser.add_argument("--val-max-batches", type=int, default=32)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--dist-proxy-profile", default=None)
    parser.add_argument("--dist-proxy-prompt-dir", type=Path)
    parser.add_argument("--dist-proxy-cache-dir", type=Path)
    parser.add_argument("--dist-proxy-val-profile", default=None)
    parser.add_argument("--dist-proxy-val-prompt-dir", type=Path)
    parser.add_argument("--dist-proxy-val-cache-dir", type=Path)
    parser.add_argument("--dist-proxy-interval", type=int, default=0)
    parser.add_argument("--dist-proxy-limit", type=int, default=0)
    parser.add_argument("--dist-proxy-output-dir", type=Path)
    parser.add_argument("--dist-proxy-train-prompts", type=int, default=64)
    parser.add_argument("--dist-proxy-val-prompts", type=int, default=64)
    parser.add_argument("--init-assignment", type=Path)
    parser.add_argument("--init-strength", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(int(args.seed))
    option_db = load_option_db_manifest(args.option_db)
    option_names = [str(entry["name"]) for entry in option_db["options"]]
    reference_option = args.reference_option or option_names[-1]
    if reference_option not in option_names:
        raise SystemExit(f"reference option {reference_option!r} not found in {option_names}")
    target_variable_bytes = _resolve_target_variable_bytes(
        option_db=option_db,
        target_total_bytes=args.target_total_bytes,
        target_variable_bytes=args.target_variable_bytes,
        target_option=args.target_option,
    )

    log.info("RCO Gumbel: loading option payloads")
    option_payloads = load_option_payloads(option_db)
    dtype = getattr(torch, str(args.dtype))
    model, tokenizer = _load_model_and_tokenizer(
        model_id=str(args.model),
        dtype=dtype,
        device=str(args.device),
    )
    template_checkpoint = load_hybrid_checkpoint(Path(str(option_db["template_checkpoint"])))
    _apply_hybrid_checkpoint(
        model=model,
        checkpoint=template_checkpoint,
        checkpoint_path=Path(str(option_db["template_checkpoint"])),
        strict=True,
    )
    model.to(str(args.device))
    model.eval()

    def build_dist_proxy_config(
        *,
        profile: str,
        prompt_dir: Path | None,
        cache_dir: Path | None,
    ) -> dict[str, object]:
        proxy_data_cfg: dict[str, object] = {
            "enable_thinking": False,
        }
        if prompt_dir is not None:
            proxy_data_cfg["prompt_dir"] = str(prompt_dir)
        if int(args.dist_proxy_limit) > 0:
            proxy_data_cfg["limit"] = int(args.dist_proxy_limit)
        teacher_cache_cfg: dict[str, object] = {
            "enabled": True,
            "require_hit": True,
        }
        if cache_dir is not None:
            teacher_cache_cfg["dir"] = str(cache_dir)
        return {
            "profile": str(profile),
            "data": proxy_data_cfg,
            "teacher_cache": teacher_cache_cfg,
            "teacher": {
                "hf_id": str(args.model),
                "dtype": str(args.dtype),
                "device": str(args.device),
            },
        }

    dist_proxy_config = None
    dist_proxy_val_config = None
    dist_proxy_eval_config = None
    if int(args.dist_proxy_interval) > 0 or str(args.train_objective) == "dist_proxy":
        if args.dist_proxy_profile is None:
            raise SystemExit(
                "--dist-proxy-profile is required when --dist-proxy-interval > 0 "
                "or --train-objective=dist_proxy"
            )
        dist_proxy_config = build_dist_proxy_config(
            profile=str(args.dist_proxy_profile),
            prompt_dir=args.dist_proxy_prompt_dir,
            cache_dir=args.dist_proxy_cache_dir,
        )
        if args.dist_proxy_val_profile is not None:
            dist_proxy_val_config = build_dist_proxy_config(
                profile=str(args.dist_proxy_val_profile),
                prompt_dir=args.dist_proxy_val_prompt_dir or args.dist_proxy_prompt_dir,
                cache_dir=args.dist_proxy_val_cache_dir or args.dist_proxy_cache_dir,
            )
        dist_proxy_eval_config = dist_proxy_val_config or dist_proxy_config
        log.info(
            f"RCO Gumbel: dist-proxy profile={args.dist_proxy_profile} "
            f"val_profile={args.dist_proxy_val_profile or args.dist_proxy_profile} "
            f"interval={args.dist_proxy_interval} limit={args.dist_proxy_limit or 'all'}"
        )

    teacher = None
    train_batches: list[dict] = []
    val_batches = None
    val_snapshot = None
    if str(args.train_objective) == "dist_proxy":
        if dist_proxy_config is None:
            raise AssertionError("dist_proxy_config should have been built for dist_proxy objective.")
        if dist_proxy_val_config is not None:
            train_batches, _unused_train_val, snapshot = load_dist_proxy_teacher_path_examples(
                config=dist_proxy_config,
                tokenizer=tokenizer,
                processor=None,
                seed=int(args.seed),
                train_prompts=int(args.dist_proxy_train_prompts),
                val_prompts=0,
            )
            _unused_val_train, val_proxy_batches, val_snapshot = load_dist_proxy_teacher_path_examples(
                config=dist_proxy_val_config,
                tokenizer=tokenizer,
                processor=None,
                seed=int(args.seed) + 1,
                train_prompts=0,
                val_prompts=int(args.dist_proxy_val_prompts),
            )
        else:
            train_batches, val_proxy_batches, snapshot = load_dist_proxy_teacher_path_examples(
                config=dist_proxy_config,
                tokenizer=tokenizer,
                processor=None,
                seed=int(args.seed),
                train_prompts=int(args.dist_proxy_train_prompts),
                val_prompts=int(args.dist_proxy_val_prompts),
            )
            val_snapshot = snapshot
        val_batches = val_proxy_batches if val_proxy_batches else None
        log.info(
            f"RCO Gumbel: objective=dist_proxy train_prompts={len(train_batches)} "
            f"val_prompts={len(val_proxy_batches)} train_cache={snapshot.get('teacher_cache_path')} "
            f"val_cache={(val_snapshot or {}).get('teacher_cache_path')}"
        )
    else:
        if args.train_data is None:
            raise SystemExit("--train-data is required for --train-objective=plain_kl")
        teacher, _ = _load_model_and_tokenizer(
            model_id=str(args.model),
            dtype=dtype,
            device=str(args.device),
        )
        teacher.eval()
        teacher.requires_grad_(False)
        data_cfg = _build_train_data_cfg(
            data_path=args.train_data,
            n_samples=int(args.train_samples),
            seq_len=int(args.seq_len),
            args=args,
        )
        train_batches, snapshot = load_token_batches(data_cfg=data_cfg, tokenizer=tokenizer, seed=int(args.seed))
        if args.val_data is not None:
            val_cfg = _build_train_data_cfg(
                data_path=args.val_data,
                n_samples=int(args.val_samples),
                seq_len=int(args.seq_len),
                args=args,
            )
            val_batches, val_snapshot = load_token_batches(
                data_cfg=val_cfg,
                tokenizer=tokenizer,
                seed=int(args.seed) + 1,
            )
    log.info(
        f"RCO Gumbel: objective={args.train_objective} data batches={len(train_batches)} "
        f"samples={args.train_samples if args.train_objective == 'plain_kl' else args.dist_proxy_train_prompts} "
        f"seq_len={args.seq_len if args.train_objective == 'plain_kl' else 'teacher_path'}"
    )
    if val_batches is not None:
        log.info(
            f"RCO Gumbel: val batches={len(val_batches)} "
            f"samples={args.val_samples} seq_len={args.seq_len}"
        )
    if str(args.train_objective) == "plain_kl":
        log.info(
            f"RCO Gumbel: train_format={args.train_format} "
            f"parse_role_prefixes={bool(args.train_chat_parse_role_prefixes)} "
            f"add_generation_prompt={bool(args.train_chat_add_generation_prompt)} "
            f"enable_thinking={bool(args.train_chat_enable_thinking)} "
            f"preserve_baked={bool(args.train_chat_preserve_baked)}"
        )
    log.info(
        f"RCO Gumbel: target_variable={target_variable_bytes} "
        f"target_total={int(option_db['fixed_payload_bytes']) + int(target_variable_bytes)} "
        f"reference={reference_option}"
    )

    interp = PackedOptionInterpolatedModel(
        model=model,
        option_db=option_db,
        option_payloads=option_payloads,
        option_names=option_names,
        reference_option=reference_option,
        device=str(args.device),
    )
    interp.setup()
    init_payload = None
    if args.init_assignment is not None:
        init_payload = json.loads(args.init_assignment.read_text(encoding="utf-8"))
        init_assignments = init_payload.get("assignments")
        if not isinstance(init_assignments, dict):
            raise SystemExit(f"--init-assignment {args.init_assignment} does not contain an assignments mapping")
        interp.init_alpha_from_assignments(init_assignments, strength=float(args.init_strength))
        log.info(
            f"RCO Gumbel: initialized alpha from {args.init_assignment} "
            f"strength={args.init_strength} counts={init_payload.get('option_counts')}"
        )
    config = RcoGumbelConfig(
        target_variable_bytes=int(target_variable_bytes),
        train_objective=str(args.train_objective),
        train_granularity_bytes=int(args.train_granularity_bytes),
        round_granularity_bytes=int(args.round_granularity_bytes),
        steps=int(args.steps),
        lr=float(args.lr),
        tau_init=float(args.tau_init),
        tau_min=float(args.tau_min),
        batch_size=int(args.batch_size),
        batches_per_step=int(args.batches_per_step),
        temperature=float(args.teacher_temperature),
        log_interval=int(args.log_interval),
        val_interval=int(args.val_interval),
        val_max_batches=int(args.val_max_batches),
        save_interval=int(args.save_interval),
        seed=int(args.seed),
    )
    checkpoint_callback = None
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        def checkpoint_callback(step: int, payload: dict) -> None:
            checkpoint_output = {
                "format": RCO_ASSIGNMENT_FORMAT,
                "option_db": str(args.option_db),
                "target_total_bytes": int(option_db["fixed_payload_bytes"]) + int(target_variable_bytes),
                "target_variable_bytes": int(target_variable_bytes),
                "score_source": f"projected_gumbel_{args.train_objective}_checkpoint",
                "train_objective": str(args.train_objective),
                "step": int(step),
                "data_snapshot": snapshot,
                "val_data_snapshot": val_snapshot,
                "init_assignment": str(args.init_assignment) if args.init_assignment is not None else None,
                "dist_proxy_train": dist_proxy_config,
                "dist_proxy_eval": dist_proxy_eval_config,
                "dist_proxy_interval": int(args.dist_proxy_interval),
                **payload,
            }
            latest_path = args.checkpoint_dir / "latest_assignment.json"
            step_path = args.checkpoint_dir / f"assignment_step_{step:05d}.json"
            text = json.dumps(checkpoint_output, indent=2, sort_keys=True) + "\n"
            latest_path.write_text(text, encoding="utf-8")
            step_path.write_text(text, encoding="utf-8")
            log.info(f"RCO Gumbel checkpoint: step={step} path={step_path}")

    assignments, payload = optimize_projected_gumbel_bank(
        interp=interp,
        teacher_model=teacher,
        train_batches=train_batches,
        config=config,
        device=str(args.device),
        val_batches=val_batches,
        tokenizer=tokenizer,
        processor=None,
        dist_proxy_config=dist_proxy_eval_config,
        dist_proxy_interval=int(args.dist_proxy_interval),
        dist_proxy_output_dir=args.dist_proxy_output_dir,
        checkpoint_callback=checkpoint_callback,
    )
    output = {
        "format": RCO_ASSIGNMENT_FORMAT,
        "option_db": str(args.option_db),
        "target_total_bytes": int(option_db["fixed_payload_bytes"]) + int(target_variable_bytes),
        "target_variable_bytes": int(target_variable_bytes),
        "score_source": f"projected_gumbel_{args.train_objective}",
        "train_objective": str(args.train_objective),
        "assignments": assignments,
        "data_snapshot": snapshot,
        "val_data_snapshot": val_snapshot,
        "init_assignment": str(args.init_assignment) if args.init_assignment is not None else None,
        "init_option_counts": init_payload.get("option_counts") if isinstance(init_payload, dict) else None,
        "dist_proxy_train": dist_proxy_config,
        "dist_proxy_eval": dist_proxy_eval_config,
        "dist_proxy_interval": int(args.dist_proxy_interval),
        **payload,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log.info(
        f"RCO Gumbel result: variable={output['variable_bytes']} "
        f"counts={output['option_counts']} output={args.output}"
    )


def _load_model_and_tokenizer(*, model_id: str, dtype: torch.dtype, device: str):
    try:
        import transformers
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers and huggingface_hub are required for RCO Gumbel.") from exc
    tokens = _resolve_hf_tokens({}, env=os.environ, cached_token=hf_get_token())
    bundle, model, _ = _load_hf_model(
        hf_id=model_id,
        dtype=dtype,
        tokens=tokens,
        auto_tokenizer_cls=AutoTokenizer,
        auto_processor_cls=getattr(transformers, "AutoProcessor", None),
        processor_mode="none",
        model_loader_cls=AutoModelForCausalLM,
    )
    model.to(device)
    return model, bundle["tokenizer"]


def _build_train_data_cfg(
    *,
    data_path: Path,
    n_samples: int,
    seq_len: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    data_cfg: dict[str, object] = {
        "dataset": "json",
        "split": "train",
        "data_files": [str(data_path)],
        "n_samples": int(n_samples),
        "seq_len": int(seq_len),
        "sample_mode": "row_views",
        "format": str(args.train_format),
    }
    if str(args.train_format) == "chat_template":
        data_cfg["chat_template"] = {
            "role": str(args.train_chat_role),
            "content_format": str(args.train_chat_content_format),
            "parse_role_prefixes": bool(args.train_chat_parse_role_prefixes),
            "add_generation_prompt": bool(args.train_chat_add_generation_prompt),
            "enable_thinking": bool(args.train_chat_enable_thinking),
            "preserve_baked_chat": bool(args.train_chat_preserve_baked),
        }
    return data_cfg


def _resolve_target_variable_bytes(
    *,
    option_db: dict,
    target_total_bytes: int | None,
    target_variable_bytes: int | None,
    target_option: str | None,
) -> int:
    specified = [
        target_total_bytes is not None,
        target_variable_bytes is not None,
        target_option is not None,
    ]
    if sum(specified) > 1:
        raise SystemExit("--target-total-bytes, --target-variable-bytes, and --target-option are mutually exclusive")
    if target_variable_bytes is not None:
        return int(target_variable_bytes)
    if target_total_bytes is not None:
        return int(target_total_bytes) - int(option_db["fixed_payload_bytes"])
    if target_option is not None:
        option_variable_bytes = (option_db.get("summary") or {}).get("option_variable_bytes") or {}
        if target_option not in option_variable_bytes:
            raise SystemExit(f"target option {target_option!r} not in {sorted(option_variable_bytes)}")
        return int(option_variable_bytes[target_option])
    return int(option_db["target_variable_bytes"])


if __name__ == "__main__":
    main()
