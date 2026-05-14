#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import yaml


ALL_LAYER_PROJECTION_PATTERNS = [
    "model.language_model.layers.*.self_attn.k_proj",
    "model.language_model.layers.*.self_attn.v_proj",
    "model.language_model.layers.*.self_attn.q_proj",
    "model.language_model.layers.*.self_attn.o_proj",
    "model.language_model.layers.*.mlp.gate_proj",
    "model.language_model.layers.*.mlp.up_proj",
    "model.language_model.layers.*.mlp.down_proj",
]

PLE_PROTECTED_PATTERNS = [
    "model.language_model.per_layer_model_projection",
    "model.language_model.per_layer_projection_norm",
    "model.language_model.layers.*.per_layer_input_gate",
    "model.language_model.layers.*.per_layer_projection",
    "model.language_model.layers.*.post_per_layer_input_norm",
]

EMBED_PATTERNS = [
    "model.language_model.embed_tokens",
    "model.language_model.embed_tokens_per_layer",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Gemma4 checkpoint-farm configs for schedule-selector inputs."
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--view-dir",
        type=Path,
        default=Path("/workspace/logs/calibration-data/gemma4_ultimate_v0/views"),
    )
    parser.add_argument("--variant", default="U_random256_5120")
    parser.add_argument("--ctx-len", type=int, default=5120)
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--sparse-patterns", nargs="+", default=["2:8", "4:8", "6:8"])
    args = parser.parse_args()

    output_root = args.output_root
    data_dir = output_root / "data"
    config_dir = output_root / "configs"
    runs_root = output_root / "runs"
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    variant_manifest_path = args.view_dir / "variant_manifest.json"
    variant = _load_variant(variant_manifest_path, args.variant)
    source_view = args.view_dir / str(variant["view_file"])
    if not source_view.is_file():
        raise FileNotFoundError(f"Calibration view does not exist: {source_view}")

    copied_view = data_dir / source_view.name
    shutil.copy2(source_view, copied_view)
    shutil.copy2(variant_manifest_path, data_dir / "variant_manifest.json")

    data_manifest = {
        "variant": variant,
        "source_view": str(source_view),
        "copied_view": str(copied_view),
        "sha256": _sha256(copied_view),
    }
    (data_dir / "data_manifest.json").write_text(
        json.dumps(data_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    entries: list[dict[str, Any]] = []
    for bit in args.bits:
        cfg = _quant_only_config(bit=bit, data_file=copied_view, variant=variant, ctx_len=args.ctx_len)
        entries.append(_write_config(config_dir=config_dir, runs_root=runs_root, cfg=cfg, family="quant_only", bit=bit))

    for pattern in args.sparse_patterns:
        n, m = _parse_pattern(pattern)
        cfg = _sparse_only_config(n=n, m=m, data_file=copied_view, variant=variant, ctx_len=args.ctx_len)
        entries.append(
            _write_config(
                config_dir=config_dir,
                runs_root=runs_root,
                cfg=cfg,
                family="sparse_only",
                sparse_pattern=f"{n}:{m}",
            )
        )

    for bit in args.bits:
        cfg = _obr_qep_config(bit=bit, data_file=copied_view, variant=variant, ctx_len=args.ctx_len)
        entries.append(
            _write_config(
                config_dir=config_dir,
                runs_root=runs_root,
                cfg=cfg,
                family="obr_qep_wanda_4x8",
                bit=bit,
                sparse_pattern="4:8",
            )
        )

    manifest = {
        "output_root": str(output_root),
        "runs_root": str(runs_root),
        "data": data_manifest,
        "entries": entries,
    }
    manifest_path = output_root / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(manifest_path)


def _load_variant(path: Path, requested: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    rows = loaded.get("variants", loaded) if isinstance(loaded, dict) else loaded
    if not isinstance(rows, list):
        raise ValueError(f"Expected variant list in {path}")
    requested_l = requested.lower()
    for row in rows:
        if not isinstance(row, dict):
            continue
        names = {str(row.get("variant") or "").lower(), str(row.get("slug") or "").lower()}
        if requested_l in names:
            return dict(row)
    raise ValueError(f"Unknown variant {requested!r} in {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_config(*, data_file: Path, variant: dict[str, Any], ctx_len: int) -> dict[str, Any]:
    view_count = variant.get("view_count")
    return {
        "dataset": "json",
        "split": "train",
        "data_files": str(data_file),
        "n_samples": int(view_count) if view_count is not None else variant.get("n_samples"),
        "seq_len": ctx_len,
        "sample_mode": "row_views",
        "format": "plain",
    }


def _load_step() -> dict[str, Any]:
    return {
        "gemma4_e4b_it_bf16": {
            "kind": "hf_causal_lm",
            "hf_id": "google/gemma-4-E4B-it",
            "dtype": "bfloat16",
            "device": "cuda",
            "processor": "auto",
        }
    }


def _materialize_step() -> dict[str, Any]:
    return {"save_checkpoint": {"save_model_state": True}}


def _common_metadata(*, variant: dict[str, Any]) -> dict[str, Any]:
    return {
        "purpose": "gemma4_schedule_selector_checkpoint_farm",
        "calibration_view_variant": variant.get("variant"),
        "calibration_view_slug": variant.get("slug"),
        "calibration_view_file": variant.get("view_file"),
        "protected_policy": "PLE modules are excluded; token embeddings are handled only by llama-k fallback where quantized.",
    }


def _quant_only_config(*, bit: int, data_file: Path, variant: dict[str, Any], ctx_len: int) -> dict[str, Any]:
    run_name = f"gemma4_schedsel_v0_quant_gptq_qep_w{bit}_{variant['slug']}"
    quant_key = f"gptq_qep_w{bit}_{variant['slug']}"
    return {
        "run": {"name": run_name, "seed": 42},
        "metadata": {
            **_common_metadata(variant=variant),
            "family": "quant_only",
            "bit": bit,
            "method": "GPTQ+QEP",
            "embedding_quantization": "llama_k_rtn_fallback",
        },
        "pipeline": [
            {"step": "load", "name": "load_model", "use": "gemma4_e4b_it_bf16"},
            {"step": "quantize", "name": quant_key, "use": quant_key},
            {"step": "materialize", "name": "save_checkpoint", "use": "save_checkpoint"},
        ],
        "load": _load_step(),
        "quantize": {
            quant_key: {
                "backend": "torch",
                "method": "gptq",
                "exclude_lm_head": True,
                "include_module_patterns": ["model.language_model.*"],
                "extra_weight_module_patterns": list(EMBED_PATTERNS),
                "exclude_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "protected_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "require_protected_module_match": True,
                "weights": _weights(bit),
                "gptq": _gptq(bit=bit, qep=True),
                "k_quant": _k_quant(),
                "data": _data_config(data_file=data_file, variant=variant, ctx_len=ctx_len),
            }
        },
        "materialize": _materialize_step(),
    }


def _sparse_only_config(*, n: int, m: int, data_file: Path, variant: dict[str, Any], ctx_len: int) -> dict[str, Any]:
    run_name = f"gemma4_schedsel_v0_sparse_wanda_{n}x{m}_{variant['slug']}"
    sparse_key = f"wanda_{n}x{m}_{variant['slug']}"
    return {
        "run": {"name": run_name, "seed": 42},
        "metadata": {
            **_common_metadata(variant=variant),
            "family": "sparse_only",
            "method": "Wanda",
            "sparse_pattern": f"{n}:{m}",
        },
        "pipeline": [
            {"step": "load", "name": "load_model", "use": "gemma4_e4b_it_bf16"},
            {"step": "sparsify", "name": sparse_key, "use": sparse_key},
            {"step": "materialize", "name": "save_checkpoint", "use": "save_checkpoint"},
        ],
        "load": _load_step(),
        "sparsify": {
            sparse_key: {
                "method": "wanda",
                "pruning_type": "semi-structured",
                "n": n,
                "m": m,
                "exclude_lm_head": True,
                "include_module_patterns": list(ALL_LAYER_PROJECTION_PATTERNS),
                "exclude_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "protected_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "require_protected_module_match": True,
                "calibration_iterations": int(variant.get("view_count") or variant.get("n_samples") or 256),
                "calibration": "parallel",
                "data": _data_config(data_file=data_file, variant=variant, ctx_len=ctx_len),
            }
        },
        "materialize": _materialize_step(),
    }


def _obr_qep_config(*, bit: int, data_file: Path, variant: dict[str, Any], ctx_len: int) -> dict[str, Any]:
    run_name = f"gemma4_schedsel_v0_obr_qep_wanda_4x8_w{bit}_{variant['slug']}"
    obr_key = f"obr_qep_wanda_4x8_w{bit}_{variant['slug']}"
    embed_key = f"llama_k_embed_w{bit}_{variant['slug']}"
    return {
        "run": {"name": run_name, "seed": 42},
        "metadata": {
            **_common_metadata(variant=variant),
            "family": "obr_qep_wanda_4x8",
            "bit": bit,
            "method": "OBR+QEP",
            "prune_score": "wanda",
            "sparse_pattern": "4:8",
            "obr_backend": "experimental_sparse_quantopt",
            "embedding_quantization": "llama_k_no_imatrix",
        },
        "pipeline": [
            {"step": "load", "name": "load_model", "use": "gemma4_e4b_it_bf16"},
            {"step": "obr", "name": obr_key, "use": obr_key},
            {"step": "quantize", "name": embed_key, "use": embed_key},
            {"step": "materialize", "name": "save_checkpoint", "use": "save_checkpoint"},
        ],
        "load": _load_step(),
        "obr": {
            obr_key: {
                "include_module_patterns": list(ALL_LAYER_PROJECTION_PATTERNS),
                "exclude_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "protected_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "require_protected_module_match": True,
                "data": _data_config(data_file=data_file, variant=variant, ctx_len=ctx_len),
                "compression": {
                    "w_bits": bit,
                    "w_groupsize": 64,
                    "w_symmetric": False,
                    "w_clip": True,
                    "prune_n": 4,
                    "prune_m": 8,
                    "percdamp": 0.01,
                    "obr_alpha": 0.5,
                    "qep_alpha": 0.5,
                    "quant_fit_mode": "post_prune_comp",
                    "gptq_quant_mode": "full",
                    "prune_score": "wanda",
                    "max_obr_layers": 42,
                    "profile_stdout": True,
                },
                "backend": {"name": "experimental_sparse_quantopt"},
                "execution": {"groups": [0, 1, 2, 3], "cache_device": "cpu", "profile_stdout": True},
            }
        },
        "quantize": {
            embed_key: {
                "backend": "torch",
                "method": "llama_k",
                "exclude_lm_head": True,
                "include_module_patterns": list(EMBED_PATTERNS),
                "extra_weight_module_patterns": list(EMBED_PATTERNS),
                "exclude_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "protected_module_patterns": list(PLE_PROTECTED_PATTERNS),
                "require_protected_module_match": True,
                "weights": _weights(bit),
                "imatrix": {"enabled": False},
                "k_quant": _k_quant(),
            }
        },
        "materialize": _materialize_step(),
    }


def _weights(bit: int) -> dict[str, Any]:
    return {
        "type": "int",
        "n_bit": int(bit),
        "symmetric": False,
        "granularity": {"type": "block", "axis": 0, "block_size": 64},
    }


def _gptq(*, bit: int, qep: bool) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "blocksize": 128,
        "percdamp": 0.01,
        "mse": False,
        "hessian_device": "module",
        "cache_device": "cpu",
        "rtn_row_chunk_size": 128,
        "sequential_groups": True,
        "fallback_rtn_backend": "llama_k",
        "hessian_aggregation": "token",
    }
    if qep:
        cfg["qep"] = {"alpha": 0.5, "reference": "layer_fp"}
    if bit == 8:
        cfg["rtn_row_chunk_size"] = 256
    return cfg


def _k_quant() -> dict[str, Any]:
    return {
        "weight_mode": "llama",
        "n_steps": 16,
        "scale_quantization": True,
        "superblock_size": 256,
        "row_chunk_size": 128,
    }


def _parse_pattern(value: str) -> tuple[int, int]:
    left, right = str(value).split(":", maxsplit=1)
    return int(left), int(right)


def _write_config(
    *,
    config_dir: Path,
    runs_root: Path,
    cfg: dict[str, Any],
    family: str,
    bit: int | None = None,
    sparse_pattern: str | None = None,
) -> dict[str, Any]:
    run_name = str(cfg["run"]["name"])
    config_path = config_dir / f"{run_name}.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    checkpoint_path = runs_root / run_name / "steps" / "save_checkpoint" / "model_state_dict.pt"
    entry = {
        "id": run_name,
        "family": family,
        "config_path": str(config_path),
        "run_dir": str(runs_root / run_name),
        "checkpoint_path": str(checkpoint_path),
    }
    if bit is not None:
        entry["bit"] = int(bit)
    if sparse_pattern is not None:
        entry["sparse_pattern"] = sparse_pattern
    return entry


if __name__ == "__main__":
    main()
