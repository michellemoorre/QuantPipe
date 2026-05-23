#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.rco.option_db import load_option_db_manifest, materialize_assignment


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize a packed Gemma E2B checkpoint from an RCO assignment.")
    parser.add_argument("--option-db", type=Path, required=True)
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    args = parser.parse_args()

    option_db = load_option_db_manifest(args.option_db)
    assignment_payload = json.loads(args.assignment.read_text(encoding="utf-8"))
    summary = materialize_assignment(
        option_db=option_db,
        assignment_payload=assignment_payload,
        output_path=args.output,
        summary_path=args.summary_json,
    )
    printable = {
        "output": summary["output"],
        "output_file_mib": summary["output_file_bytes"] / 1024 / 1024,
        "payload_tensor_mib": summary["payload_tensor_bytes"] / 1024 / 1024,
        "selected_variable_mib": summary["selected_variable_bytes"] / 1024 / 1024,
        "option_counts": summary["option_counts"],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
