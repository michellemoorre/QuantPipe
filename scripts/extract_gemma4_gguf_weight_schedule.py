#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


QUANTIZED_TYPE_RE = re.compile(r"^(?:GGMLQuantizationType\.)?(I?Q)(\d)")

GGUF_NUMERIC_TYPE_BITS = {
    # GGMLQuantizationType enum values used by gguf-python. Float types
    # 0/1/28/30 are intentionally absent because they are not schedule bits.
    "2": 4,   # Q4_0
    "3": 4,   # Q4_1
    "6": 5,   # Q5_0
    "7": 5,   # Q5_1
    "8": 8,   # Q8_0
    "9": 8,   # Q8_1
    "10": 2,  # Q2_K
    "11": 3,  # Q3_K
    "12": 4,  # Q4_K
    "13": 5,  # Q5_K
    "14": 6,  # Q6_K
    "15": 8,  # Q8_K
    "16": 2,  # IQ2_XXS
    "17": 2,  # IQ2_XS
    "18": 3,  # IQ3_XXS
    "19": 1,  # IQ1_S
    "20": 4,  # IQ4_NL
    "21": 3,  # IQ3_S
    "22": 2,  # IQ2_S
    "23": 4,  # IQ4_XS
    "29": 1,  # IQ1_M
}

SCHEDULED_MODULE_SUFFIXES = (
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.q_proj",
    ".self_attn.o_proj",
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
)

SCHEDULED_EXACT_MODULES = {
    "model.language_model.embed_tokens",
    "model.language_model.embed_tokens_per_layer",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a Gemma4 module weight schedule from the metadata sidecar "
            "written by convert_gemma4_gguf_to_hf_checkpoint.py."
        )
    )
    parser.add_argument("--metadata-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--doc-json", type=Path, default=None)
    parser.add_argument("--schedule-name", default=None)
    parser.add_argument("--source-repo", default=None)
    parser.add_argument("--source-revision", default=None)
    parser.add_argument("--source-file", default=None)
    parser.add_argument(
        "--policy",
        choices=["native", "q5_to_q4_keep_q6", "q5q6_to_q4"],
        default="q5_to_q4_keep_q6",
    )
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    metadata = _load_json(args.metadata_json)
    schedule_name = _slugify(args.schedule_name or args.output.stem)
    source_file = args.source_file or Path(str(metadata.get("source_gguf") or "")).name

    modules: dict[str, dict[str, Any]] = {}
    skipped = Counter()
    original_type_counts = Counter()
    effective_bit_counts = Counter()

    for row in metadata.get("converted") or []:
        if not isinstance(row, dict):
            skipped["invalid_row"] += 1
            continue
        hf_name = str(row.get("hf_name") or "")
        module_name = _module_name_from_hf_weight(hf_name)
        if not module_name:
            skipped["not_weight"] += 1
            continue
        if not _is_scheduled_module(module_name):
            skipped["not_scheduled_module"] += 1
            continue

        tensor_type = str(row.get("gguf_tensor_type") or "")
        original_n_bit = _parse_quantized_n_bit(tensor_type)
        if original_n_bit is None:
            skipped["non_quantized_tensor_type"] += 1
            continue

        n_bit = _apply_policy(original_n_bit, args.policy)
        original_type_counts[tensor_type] += 1
        effective_bit_counts[f"w{n_bit}"] += 1
        modules[module_name] = {
            "n_bit": n_bit,
            "symmetric": bool(args.symmetric),
            "group_size": int(args.group_size),
            "source_type": tensor_type,
            "source_n_bit": original_n_bit,
            "policy": args.policy,
        }

    if not modules:
        raise RuntimeError(f"No scheduled quantized modules were extracted from {args.metadata_json}")

    payload = {
        "model": metadata.get("hf_id"),
        "source_repo": args.source_repo or metadata.get("source_repo"),
        "source_revision": args.source_revision or metadata.get("source_revision"),
        "source_file": source_file,
        "source_metadata": str(args.metadata_json),
        "schedule_name": schedule_name,
        "policy": args.policy,
        "default": {
            "n_bit": 4,
            "symmetric": bool(args.symmetric),
            "group_size": int(args.group_size),
        },
        "modules": dict(sorted(modules.items())),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schedule_name": schedule_name,
        "file": source_file,
        "metadata_json": str(args.metadata_json),
        "output": str(args.output),
        "policy": args.policy,
        "group_size": int(args.group_size),
        "symmetric": bool(args.symmetric),
        "module_count": len(modules),
        "source_type_counts": dict(sorted(original_type_counts.items())),
        "effective_bit_counts": dict(sorted(effective_bit_counts.items())),
        "skipped": dict(sorted(skipped.items())),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.doc_json is not None:
        _update_doc_json(
            args.doc_json,
            metadata=metadata,
            source_repo=args.source_repo,
            source_revision=args.source_revision,
            schedule_name=schedule_name,
            summary=summary,
        )

    return 0


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _module_name_from_hf_weight(hf_name: str) -> str | None:
    if not hf_name.endswith(".weight"):
        return None
    if hf_name == "lm_head.weight":
        return None
    return hf_name[: -len(".weight")]


def _is_scheduled_module(module_name: str) -> bool:
    if module_name in SCHEDULED_EXACT_MODULES:
        return True
    return any(module_name.endswith(suffix) for suffix in SCHEDULED_MODULE_SUFFIXES)


def _parse_quantized_n_bit(tensor_type: str) -> int | None:
    if tensor_type in GGUF_NUMERIC_TYPE_BITS:
        return GGUF_NUMERIC_TYPE_BITS[tensor_type]
    match = QUANTIZED_TYPE_RE.match(tensor_type)
    if match is None:
        return None
    return int(match.group(2))


def _apply_policy(source_n_bit: int, policy: str) -> int:
    if policy == "native":
        return source_n_bit
    if policy == "q5_to_q4_keep_q6":
        if source_n_bit <= 5:
            return 4
        return source_n_bit
    if policy == "q5q6_to_q4":
        if source_n_bit <= 6:
            return 4
        return source_n_bit
    raise ValueError(f"Unsupported policy: {policy}")


def _update_doc_json(
    path: Path,
    *,
    metadata: dict[str, Any],
    source_repo: str | None,
    source_revision: str | None,
    schedule_name: str,
    summary: dict[str, Any],
) -> None:
    if path.exists():
        doc = _load_json(path)
    else:
        doc = {
            "model": metadata.get("hf_id"),
            "source_repo": source_repo or metadata.get("source_repo"),
            "source_revision": source_revision or metadata.get("source_revision"),
            "notes": [
                "Extracted from Gemma4 GGUF conversion metadata.",
                "This records bit allocation only; it is not bit-exact GGUF K-quant math.",
            ],
            "schedules": {},
        }
    schedules = doc.setdefault("schedules", {})
    if not isinstance(schedules, dict):
        raise ValueError(f"Expected schedules mapping in {path}")
    schedules[schedule_name] = summary
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _slugify(value: str) -> str:
    result: list[str] = []
    for char in value.lower():
        if char.isalnum():
            result.append(char)
        elif result and result[-1] != "_":
            result.append("_")
    return "".join(result).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
