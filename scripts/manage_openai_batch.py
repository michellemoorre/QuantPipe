#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_ENV_FILE = Path(".agents/.env")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Submit, inspect, and download OpenAI Batch jobs for generated JSONL requests."
    )
    parser.add_argument(
        "command",
        choices=["submit", "status", "download", "cancel", "run-one"],
        help=(
            "submit uploads a JSONL and creates a Batch; status retrieves a Batch; "
            "download fetches output/error files; cancel requests Batch cancellation; "
            "run-one executes one JSONL request synchronously for canary inspection."
        ),
    )
    parser.add_argument("--input-jsonl", type=Path, help="Batch input JSONL file for submit.")
    parser.add_argument("--batch-id", help="Batch id for status/download.")
    parser.add_argument(
        "--line-index",
        type=int,
        default=0,
        help="Zero-based JSONL request index for run-one. Default: 0.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--endpoint", default="/v1/responses")
    parser.add_argument("--completion-window", default="24h")
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Default: only validate inputs and write a plan. Use --no-dry-run to call the OpenAI API.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "submit":
        if args.input_jsonl is None:
            raise ValueError("submit requires --input-jsonl.")
        result = submit_batch(
            input_jsonl=args.input_jsonl,
            output_dir=args.output_dir,
            env_file=args.env_file,
            api_base=args.api_base,
            endpoint=args.endpoint,
            completion_window=args.completion_window,
            dry_run=args.dry_run,
        )
    elif args.command == "status":
        if not args.batch_id:
            raise ValueError("status requires --batch-id.")
        result = retrieve_status(
            batch_id=args.batch_id,
            output_dir=args.output_dir,
            env_file=args.env_file,
            api_base=args.api_base,
            dry_run=args.dry_run,
        )
    elif args.command == "download":
        if not args.batch_id:
            raise ValueError("download requires --batch-id.")
        result = download_outputs(
            batch_id=args.batch_id,
            output_dir=args.output_dir,
            env_file=args.env_file,
            api_base=args.api_base,
            dry_run=args.dry_run,
        )
    elif args.command == "cancel":
        if not args.batch_id:
            raise ValueError("cancel requires --batch-id.")
        result = cancel_batch(
            batch_id=args.batch_id,
            output_dir=args.output_dir,
            env_file=args.env_file,
            api_base=args.api_base,
            dry_run=args.dry_run,
        )
    else:
        if args.input_jsonl is None:
            raise ValueError("run-one requires --input-jsonl.")
        result = run_one_request(
            input_jsonl=args.input_jsonl,
            line_index=args.line_index,
            output_dir=args.output_dir,
            env_file=args.env_file,
            api_base=args.api_base,
            dry_run=args.dry_run,
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def submit_batch(
    *,
    input_jsonl: Path,
    output_dir: Path,
    env_file: Path,
    api_base: str,
    endpoint: str,
    completion_window: str,
    dry_run: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    line_count = count_jsonl_lines(input_jsonl)
    payload = {
        "command": "submit",
        "dry_run": dry_run,
        "generated_at": utc_now(),
        "input_jsonl": str(input_jsonl),
        "input_jsonl_sha256": sha256_file(input_jsonl),
        "request_count": line_count,
        "api_base": api_base,
        "endpoint": endpoint,
        "completion_window": completion_window,
        "env_file": str(env_file),
    }
    if dry_run:
        payload["next_step"] = (
            "Rerun with --no-dry-run to upload the JSONL and create the OpenAI Batch."
        )
        write_json(output_dir / "openai_batch_submit_plan.json", payload)
        return payload

    client = OpenAIBatchClient(api_base=api_base, api_key=resolve_api_key(env_file))
    file_payload = client.upload_file(input_jsonl, purpose="batch")
    batch_payload = client.create_batch(
        input_file_id=str(file_payload["id"]),
        endpoint=endpoint,
        completion_window=completion_window,
    )
    payload.update(
        {
            "uploaded_file": redact_object(file_payload),
            "batch": redact_object(batch_payload),
            "batch_id": batch_payload.get("id"),
        }
    )
    write_json(output_dir / "openai_batch_submit_result.json", payload)
    return payload


def retrieve_status(
    *,
    batch_id: str,
    output_dir: Path,
    env_file: Path,
    api_base: str,
    dry_run: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": "status",
        "dry_run": dry_run,
        "generated_at": utc_now(),
        "batch_id": batch_id,
        "api_base": api_base,
        "env_file": str(env_file),
    }
    if dry_run:
        payload["next_step"] = "Rerun with --no-dry-run to retrieve live Batch status."
        write_json(output_dir / f"{batch_id}_status_plan.json", payload)
        return payload

    client = OpenAIBatchClient(api_base=api_base, api_key=resolve_api_key(env_file))
    batch_payload = client.retrieve_batch(batch_id)
    payload["batch"] = redact_object(batch_payload)
    write_json(output_dir / f"{batch_id}_status.json", payload)
    return payload


def download_outputs(
    *,
    batch_id: str,
    output_dir: Path,
    env_file: Path,
    api_base: str,
    dry_run: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": "download",
        "dry_run": dry_run,
        "generated_at": utc_now(),
        "batch_id": batch_id,
        "api_base": api_base,
        "env_file": str(env_file),
    }
    if dry_run:
        payload["next_step"] = "Rerun with --no-dry-run to retrieve status and download output/error files."
        write_json(output_dir / f"{batch_id}_download_plan.json", payload)
        return payload

    client = OpenAIBatchClient(api_base=api_base, api_key=resolve_api_key(env_file))
    batch_payload = client.retrieve_batch(batch_id)
    payload["batch"] = redact_object(batch_payload)
    downloaded: dict[str, str] = {}
    for key, suffix in [("output_file_id", "output"), ("error_file_id", "errors")]:
        file_id = batch_payload.get(key)
        if not file_id:
            continue
        path = output_dir / f"{batch_id}_{suffix}.jsonl"
        path.write_bytes(client.download_file_content(str(file_id)))
        downloaded[key] = str(path)
    payload["downloaded"] = downloaded
    write_json(output_dir / f"{batch_id}_download_result.json", payload)
    return payload


def cancel_batch(
    *,
    batch_id: str,
    output_dir: Path,
    env_file: Path,
    api_base: str,
    dry_run: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": "cancel",
        "dry_run": dry_run,
        "generated_at": utc_now(),
        "batch_id": batch_id,
        "api_base": api_base,
        "env_file": str(env_file),
    }
    if dry_run:
        payload["next_step"] = "Rerun with --no-dry-run to request Batch cancellation."
        write_json(output_dir / f"{batch_id}_cancel_plan.json", payload)
        return payload

    client = OpenAIBatchClient(api_base=api_base, api_key=resolve_api_key(env_file))
    batch_payload = client.cancel_batch(batch_id)
    payload["batch"] = redact_object(batch_payload)
    write_json(output_dir / f"{batch_id}_cancel_result.json", payload)
    return payload


def run_one_request(
    *,
    input_jsonl: Path,
    line_index: int,
    output_dir: Path,
    env_file: Path,
    api_base: str,
    dry_run: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    request_row = read_jsonl_request(input_jsonl, line_index=line_index)
    custom_id = str(request_row.get("custom_id") or f"line_{line_index:06d}")
    payload = {
        "command": "run-one",
        "dry_run": dry_run,
        "generated_at": utc_now(),
        "input_jsonl": str(input_jsonl),
        "input_jsonl_sha256": sha256_file(input_jsonl),
        "line_index": line_index,
        "custom_id": custom_id,
        "api_base": api_base,
        "env_file": str(env_file),
    }
    if dry_run:
        payload["next_step"] = "Rerun with --no-dry-run to execute this request synchronously."
        write_json(output_dir / f"{custom_id}_sync_plan.json", payload)
        return payload

    method = request_row.get("method")
    url = request_row.get("url")
    body = request_row.get("body")
    if method != "POST":
        raise ValueError(f"run-one only supports POST rows, got {method!r}.")
    if not isinstance(url, str) or not url.startswith("/"):
        raise ValueError(f"run-one expected a relative API url, got {url!r}.")
    if not isinstance(body, dict):
        raise ValueError("run-one expected request row body to be a JSON object.")

    client = OpenAIBatchClient(api_base=api_base, api_key=resolve_api_key(env_file))
    response_body = client.request_json(
        "POST",
        normalize_batch_row_url(url),
        body=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    output_jsonl = output_dir / f"{custom_id}_sync_output.jsonl"
    wrapped_row = {
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "body": response_body,
        },
    }
    output_jsonl.write_text(json.dumps(wrapped_row, ensure_ascii=False) + "\n", encoding="utf-8")
    payload.update(
        {
            "model": response_body.get("model"),
            "usage": response_body.get("usage"),
            "output_jsonl": str(output_jsonl),
        }
    )
    write_json(output_dir / f"{custom_id}_sync_result.json", payload)
    return payload


class OpenAIBatchClient:
    def __init__(self, *, api_base: str, api_key: str) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key

    def upload_file(self, path: Path, *, purpose: str) -> dict[str, Any]:
        fields = {"purpose": purpose}
        files = {"file": path}
        body, content_type = encode_multipart_form(fields=fields, files=files)
        return self.request_json(
            "POST",
            "/files",
            body=body,
            headers={"Content-Type": content_type},
        )

    def create_batch(
        self,
        *,
        input_file_id: str,
        endpoint: str,
        completion_window: str,
    ) -> dict[str, Any]:
        body = json.dumps(
            {
                "input_file_id": input_file_id,
                "endpoint": endpoint,
                "completion_window": completion_window,
            }
        ).encode("utf-8")
        return self.request_json(
            "POST",
            "/batches",
            body=body,
            headers={"Content-Type": "application/json"},
        )

    def retrieve_batch(self, batch_id: str) -> dict[str, Any]:
        return self.request_json("GET", f"/batches/{urllib.parse.quote(batch_id)}")

    def cancel_batch(self, batch_id: str) -> dict[str, Any]:
        return self.request_json("POST", f"/batches/{urllib.parse.quote(batch_id)}/cancel")

    def download_file_content(self, file_id: str) -> bytes:
        return self.request_bytes("GET", f"/files/{urllib.parse.quote(file_id)}/content")

    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        data = self.request_bytes(method, path, body=body, headers=headers)
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object from {path}, got {type(parsed).__name__}.")
        return parsed

    def request_bytes(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        request_headers = {
            "Authorization": f"Bearer {self.api_key}",
            **(headers or {}),
        }
        request = urllib.request.Request(
            self.api_base + path,
            data=body,
            headers=request_headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI API HTTP {exc.code} for {method} {path}: {detail}") from exc


def encode_multipart_form(
    *,
    fields: dict[str, str],
    files: dict[str, Path],
) -> tuple[bytes, str]:
    boundary = f"----torsionquant-{secrets.token_hex(16)}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
                str(value).encode("utf-8"),
                b"\r\n",
            ]
        )
    for name, path in files.items():
        filename = path.name
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                (
                    f'Content-Disposition: form-data; name="{name}"; '
                    f'filename="{filename}"\r\n'
                ).encode("utf-8"),
                f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
                path.read_bytes(),
                b"\r\n",
            ]
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def resolve_api_key(env_file: Path) -> str:
    value = os.environ.get("OPENAI_API_KEY")
    if value:
        return value
    env = read_dotenv(env_file)
    value = env.get("OPENAI_API_KEY")
    if value:
        return value
    raise RuntimeError(
        f"OPENAI_API_KEY was not found in the environment or {env_file}. "
        "The key is only required with --no-dry-run."
    )


def read_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = strip_dotenv_value(value.strip())
            if key:
                values[key] = value
    return values


def strip_dotenv_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        raise FileNotFoundError(path)
    line_count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            json.loads(line)
            line_count += 1
    if line_count == 0:
        raise ValueError(f"{path} contains no JSONL requests.")
    return line_count


def read_jsonl_request(path: Path, *, line_index: int) -> dict[str, Any]:
    if line_index < 0:
        raise ValueError("--line-index must be non-negative.")
    if not path.exists():
        raise FileNotFoundError(path)
    current_index = 0
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            parsed = json.loads(raw_line)
            if current_index == line_index:
                if not isinstance(parsed, dict):
                    raise TypeError(
                        f"Expected JSON object on non-empty line {line_index}, "
                        f"got {type(parsed).__name__}."
                    )
                return parsed
            current_index += 1
    raise IndexError(f"{path} has only {current_index} non-empty JSONL rows.")


def normalize_batch_row_url(url: str) -> str:
    if url.startswith("/v1/"):
        return url[len("/v1") :]
    return url


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def redact_object(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            str(key): ("<redacted>" if "key" in str(key).lower() else redact_object(value))
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [redact_object(item) for item in payload]
    return payload


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
