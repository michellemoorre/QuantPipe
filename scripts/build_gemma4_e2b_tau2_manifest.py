#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_TAGS = [
    "plew2_tokw3_downw4",
    "plew2_tokw4_downw4",
    "plew2_tokw2_downw4",
    "plew2_tokw2_downw4_sparsew3",
    "plew2_tokw2_downw3_sparsew3",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a tau2 manifest for E2B size-push checkpoints.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-root", action="append", default=["/mount/mikhail/logs", "/workspace/logs"])
    parser.add_argument("--tag", action="append", default=None)
    parser.add_argument("--slug", default="u_random256_5120")
    parser.add_argument(
        "--fuzzy",
        action="store_true",
        help="If the exact generated run name is absent, search runs roots for matching tag checkpoint paths.",
    )
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    rows: list[tuple[str, Path]] = []
    missing: list[Path] = []
    tags = args.tag if args.tag is not None else DEFAULT_TAGS
    for tag in tags:
        run_name = (
            f"gemma4_e2b_it_bf16_{tag}_{tag}_sym_"
            f"schur_token_calib_{args.slug}_dist_proxy_light"
        )
        candidates = [
            Path(root) / run_name / "steps" / "save_checkpoint" / "model_state_dict.pt"
            for root in args.runs_root
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None and args.fuzzy:
            fuzzy = find_fuzzy_checkpoint(args.runs_root, tag)
            if fuzzy is not None:
                path = fuzzy
        if path is None:
            missing.extend(candidates)
            if args.allow_missing:
                path = candidates[0]
            else:
                continue
        rows.append((tag, path))

    if missing and not args.allow_missing:
        print("missing checkpoint candidates:")
        for path in missing:
            print(path)
    if not rows:
        raise SystemExit("no checkpoint rows resolved")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{name}\t{path}\n" for name, path in rows), encoding="utf-8")
    print(args.output)
    for name, path in rows:
        print(f"{name}\t{path}")


def find_fuzzy_checkpoint(runs_roots: list[str], tag: str) -> Path | None:
    matches: list[Path] = []
    for root_text in runs_roots:
        root = Path(root_text)
        if not root.exists():
            continue
        for path in root.glob(f"*{tag}*/steps/save_checkpoint/model_state_dict.pt"):
            run_name = path.parents[2].name
            expected_fragment = f"_{tag}_{tag}_"
            if path.exists() and expected_fragment in run_name:
                matches.append(path)
    if not matches:
        return None
    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0]


if __name__ == "__main__":
    main()
