#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.rco.option_db import build_option_db_manifest


FORBIDDEN_VARIABLE_PREFIXES = (
    "model.audio_tower.",
    "model.vision_tower.",
    "model.embed_audio.",
    "model.embed_vision.",
)
FORBIDDEN_VARIABLE_MODULES = {
    "model.language_model.embed_tokens_per_layer",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Gemma E2B RCO packed-option manifest.")
    parser.add_argument(
        "--option",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Packed hybrid checkpoint option. Repeat for W2/K2/K3/W4 anchors.",
    )
    parser.add_argument("--template-option", required=True)
    parser.add_argument(
        "--template-checkpoint",
        type=Path,
        help="Checkpoint whose dense/PLE/fixed payload is preserved during materialization.",
    )
    parser.add_argument("--target-total-bytes", type=int)
    parser.add_argument(
        "--exclude-module",
        action="append",
        default=[],
        help="Quantized module to keep fixed from the template checkpoint instead of exposing to RCO.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    options = _parse_options(args.option)
    manifest = build_option_db_manifest(
        options=options,
        template_option=str(args.template_option),
        template_checkpoint=args.template_checkpoint,
        target_total_bytes=args.target_total_bytes,
        exclude_module_names=set(str(name) for name in args.exclude_module),
        output_path=args.output,
    )
    _validate_gemma4_e2b_rco_manifest(manifest)
    print(json.dumps(manifest["summary"], indent=2, sort_keys=True))
    print(f"wrote: {args.output}")


def _parse_options(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--option must be NAME=PATH, got {value!r}")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        path = Path(raw_path.strip())
        if not name:
            raise SystemExit(f"--option has empty name: {value!r}")
        if name in parsed:
            raise SystemExit(f"duplicate option name: {name}")
        parsed[name] = path
    return parsed


def _validate_gemma4_e2b_rco_manifest(manifest: dict[str, object]) -> None:
    modules = manifest.get("modules") or []
    bad: list[str] = []
    for module in modules:
        if not isinstance(module, dict):
            continue
        name = str(module.get("name") or "")
        if name in FORBIDDEN_VARIABLE_MODULES or any(
            name.startswith(prefix) for prefix in FORBIDDEN_VARIABLE_PREFIXES
        ):
            bad.append(name)
    if bad:
        formatted = ", ".join(sorted(bad)[:20])
        raise SystemExit(
            "RCO option DB tried to expose protected Gemma4 E2B modules as "
            f"variable choices: {formatted}. Keep audio/vision out of the "
            "text checkpoint and keep PLE fixed in the template payload."
        )


if __name__ == "__main__":
    main()
