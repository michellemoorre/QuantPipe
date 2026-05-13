from __future__ import annotations

import json
from pathlib import Path

from scripts.build_calibration_view_eval_configs import _build_config, _select_variants
from scripts.build_gemma4_trace_calibration_views import annotate_trace_views, render_trace_atom
from scripts.build_gemma4_trace_prompt_batch import build_batch_requests, build_trace_cards
from scripts.manage_openai_batch import (
    cancel_batch,
    count_jsonl_lines,
    encode_multipart_form,
    normalize_batch_row_url,
    read_jsonl_request,
    read_dotenv,
    run_one_request,
    submit_batch,
)
from scripts.parse_gemma4_trace_prompt_batch import parse_batch_output, read_expected_trace_cards
from pipeline.data.views import build_calibration_views


class FakeTraceCodec:
    def count(self, text: str) -> int:
        return len(text.split())

    def slice_text(self, text: str, start: int, end: int) -> str:
        return " ".join(text.split()[start:end])

    def render_user_prompt(self, prompt: str) -> str:
        return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def test_trace_prompt_batch_requests_use_responses_batch_shape() -> None:
    cards = build_trace_cards(n_prompts=9, seed=7)
    requests = build_batch_requests(
        trace_cards=cards,
        model="gpt-5.5",
        prompts_per_request=4,
        reasoning_effort="none",
        max_output_tokens=2048,
        temperature=None,
    )

    assert len(requests) == 3
    assert len({request["custom_id"] for request in requests}) == 3
    first = requests[0]
    assert first["method"] == "POST"
    assert first["url"] == "/v1/responses"
    assert first["body"]["model"] == "gpt-5.5"
    assert first["body"]["reasoning"] == {"effort": "none"}
    assert "temperature" not in first["body"]
    text_format = first["body"]["text"]["format"]
    assert text_format["type"] == "json_schema"
    assert text_format["strict"] is True
    item_schema = text_format["schema"]["properties"]["items"]
    assert "maxItems" not in item_schema
    assert "minItems" not in item_schema
    assert item_schema["items"]["properties"]["user_prompt"] == {"type": "string"}


def test_parse_batch_output_writes_atomic_trace_rows(tmp_path: Path) -> None:
    body = {
        "model": "gpt-5.5",
        "usage": {"input_tokens": 10, "output_tokens": 20},
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps(
                            {
                                "items": [
                                    {
                                        "trace_id": "trace_000000",
                                        "trace_card": {
                                            "primary_bucket": "json",
                                            "constraints_count": 3,
                                            "topic": "JSON API contract",
                                            "difficulty": "medium",
                                            "length_target": "short",
                                            "response_format": "json",
                                        },
                                        "user_prompt": (
                                            "Draft a strict JSON response with exactly three keys: "
                                            "summary, risks, and owner. Use no markdown."
                                        ),
                                    }
                                ]
                            }
                        ),
                    }
                ],
            }
        ],
    }
    path = tmp_path / "batch_output.jsonl"
    path.write_text(
        json.dumps(
            {
                "custom_id": "gpt55_ifeval_prompt_only_v0_000000",
                "response": {"status_code": 200, "body": body},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    atoms, report = parse_batch_output(path, allow_errors=False)

    assert report["valid_atomic_count"] == 1
    assert report["usage_totals"] == {"input_tokens": 10, "output_tokens": 20}
    assert atoms[0]["source"] == "gpt55_ifeval_prompt_only_v0"
    assert atoms[0]["trace_card"]["primary_bucket"] == "json"
    assert atoms[0]["text"].startswith("Draft a strict JSON response")


def test_parse_batch_output_validates_expected_trace_cards(tmp_path: Path) -> None:
    trace_cards_path = tmp_path / "trace_cards.jsonl"
    trace_cards_path.write_text(
        json.dumps(
            {
                "trace_id": "trace_000000",
                "primary_bucket": "keywords",
                "constraints_count": 2,
                "topic": "release note",
                "difficulty": "easy",
                "length_target": "short",
                "response_format": "bullets",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    batch_output = tmp_path / "batch_output.jsonl"
    batch_output.write_text(
        json.dumps(
            {
                "custom_id": "gpt55_ifeval_prompt_only_v0_000000",
                "response": {
                    "status_code": 200,
                    "body": {
                        "model": "gpt-5.5",
                        "output_text": json.dumps(
                            {
                                "items": [
                                    {
                                        "trace_id": "trace_000000",
                                        "trace_card": {
                                            "primary_bucket": "keywords",
                                            "constraints_count": 2,
                                            "topic": "release note",
                                            "difficulty": "easy",
                                            "length_target": "short",
                                            "response_format": "bullets",
                                        },
                                        "user_prompt": (
                                            "Write two bullet points about a release note and include "
                                            "the word delta exactly once."
                                        ),
                                    }
                                ]
                            }
                        ),
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    atoms, report = parse_batch_output(
        batch_output,
        allow_errors=False,
        expected_cards=read_expected_trace_cards(trace_cards_path),
    )

    assert report["expected_trace_id_count"] == 1
    assert report["missing_expected_trace_id_count"] == 0
    assert atoms[0]["trace_card"]["topic"] == "release note"


def test_trace_variants_are_registered_for_config_builder() -> None:
    selected = _select_variants(["T0", "T1"])

    assert selected == [
        "T0_gpt55_ifeval_prompt_only_5120",
        "T1_a4_plus_gpt55_ifeval_prompt_only_5120",
    ]


def test_trace_variant_config_uses_row_views_plain_format() -> None:
    base = {
        "run": {"name": "base", "seed": 42},
        "pipeline": [
            {"step": "load", "name": "load_model", "use": "model"},
            {"step": "quantize", "name": "old_quant", "use": "old_quant"},
            {"step": "eval", "name": "eval", "use": "old_eval"},
        ],
        "quantize": {"old_quant": {"data": {"dataset": "text"}, "gptq": {}}},
        "eval": {"old_eval": {"method": "distribution_proxy", "profile": "standard"}},
    }
    variant = {
        "slug": "t1_a4_plus_gpt55_ifeval_prompt22",
        "description": "mixed trace test",
        "view_file": "T1_a4_plus_gpt55_ifeval_prompt_only_5120.jsonl",
    }

    cfg = _build_config(
        base=base,
        variant_id="T1_a4_plus_gpt55_ifeval_prompt_only_5120",
        variant=variant,
        view_dir=Path("/workspace/logs/calibration-data/gpt55_ifeval_prompt_only/views"),
        n_samples=22,
        ctx_len=5120,
        eval_profile="ultrafast",
        run_prefix="gemma4",
        quant_key_prefix="gptq",
        hessian_aggregation=None,
    )
    data = cfg["quantize"]["gptq_calib_t1_a4_plus_gpt55_ifeval_prompt22"]["data"]

    assert data == {
        "dataset": "json",
        "split": "train",
        "data_files": "/workspace/logs/calibration-data/gpt55_ifeval_prompt_only/views/T1_a4_plus_gpt55_ifeval_prompt_only_5120.jsonl",
        "n_samples": 22,
        "seq_len": 5120,
        "sample_mode": "row_views",
        "format": "plain",
    }


def test_trace_view_builder_renders_before_packing() -> None:
    codec = FakeTraceCodec()
    atom = {
        "id": "gpt55_ifeval_prompt_only_v0_000000",
        "source": "gpt55_ifeval_prompt_only_v0",
        "text": "Write two bullets and include the word delta exactly once.",
        "trace_id": "trace_000000",
        "trace_card": {
            "primary_bucket": "keywords",
            "constraints_count": 2,
            "topic": "release note",
            "difficulty": "easy",
            "length_target": "short",
            "response_format": "bullets",
        },
    }

    rendered_atom = render_trace_atom(atom, codec=codec)
    result = build_calibration_views(
        [rendered_atom],
        view_prefix="T0_gpt55_ifeval_prompt_only_5120",
        ctx_len=32,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        max_windows=1,
    )
    views = annotate_trace_views(result.views, atoms_by_id={rendered_atom["id"]: rendered_atom})

    assert views[0].text.startswith("<start_of_turn>user")
    assert views[0].metadata["trace_bucket_counts"] == {"keywords": 1}
    assert views[0].source_counts == {"gpt55_ifeval_prompt_only_v0": 1}


def test_openai_batch_dotenv_parser_handles_export_and_quotes(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment",
                "export OPENAI_API_KEY='sk-test'",
                'OTHER_KEY="value"',
                "IGNORED",
            ]
        ),
        encoding="utf-8",
    )

    assert read_dotenv(env_file) == {
        "OPENAI_API_KEY": "sk-test",
        "OTHER_KEY": "value",
    }


def test_openai_batch_submit_dry_run_writes_plan_without_api_key(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "requests.jsonl"
    input_jsonl.write_text(json.dumps({"custom_id": "a", "body": {}}) + "\n", encoding="utf-8")
    output_dir = tmp_path / "out"

    result = submit_batch(
        input_jsonl=input_jsonl,
        output_dir=output_dir,
        env_file=tmp_path / "missing.env",
        api_base="https://api.openai.com/v1",
        endpoint="/v1/responses",
        completion_window="24h",
        dry_run=True,
    )

    assert result["dry_run"] is True
    assert result["request_count"] == 1
    assert "input_jsonl_sha256" in result
    assert (output_dir / "openai_batch_submit_plan.json").exists()


def test_openai_batch_cancel_dry_run_writes_plan_without_api_key(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"

    result = cancel_batch(
        batch_id="batch_test",
        output_dir=output_dir,
        env_file=tmp_path / "missing.env",
        api_base="https://api.openai.com/v1",
        dry_run=True,
    )

    assert result["dry_run"] is True
    assert result["batch_id"] == "batch_test"
    assert (output_dir / "batch_test_cancel_plan.json").exists()


def test_openai_batch_run_one_dry_run_selects_jsonl_request(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "requests.jsonl"
    rows = [
        {"custom_id": "a", "method": "POST", "url": "/v1/responses", "body": {"model": "x"}},
        {"custom_id": "b", "method": "POST", "url": "/v1/responses", "body": {"model": "y"}},
    ]
    input_jsonl.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"

    assert read_jsonl_request(input_jsonl, line_index=1)["custom_id"] == "b"
    result = run_one_request(
        input_jsonl=input_jsonl,
        line_index=1,
        output_dir=output_dir,
        env_file=tmp_path / "missing.env",
        api_base="https://api.openai.com/v1",
        dry_run=True,
    )

    assert result["dry_run"] is True
    assert result["custom_id"] == "b"
    assert (output_dir / "b_sync_plan.json").exists()


def test_openai_batch_run_one_normalizes_batch_url_for_sync_client() -> None:
    assert normalize_batch_row_url("/v1/responses") == "/responses"
    assert normalize_batch_row_url("/responses") == "/responses"


def test_openai_batch_jsonl_validation_and_multipart_encoding(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "requests.jsonl"
    input_jsonl.write_text(
        json.dumps({"custom_id": "a", "body": {}}) + "\n\n",
        encoding="utf-8",
    )
    assert count_jsonl_lines(input_jsonl) == 1

    body, content_type = encode_multipart_form(
        fields={"purpose": "batch"},
        files={"file": input_jsonl},
    )
    assert content_type.startswith("multipart/form-data; boundary=")
    assert b'name="purpose"' in body
    assert b'filename="requests.jsonl"' in body
    assert b'"custom_id": "a"' in body
