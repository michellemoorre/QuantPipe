from __future__ import annotations

import json

import torch

from pipeline.quantization.packed_checkpoint import save_hybrid_checkpoint
from pipeline.rco.gumbel_bank import round_probabilities_with_budget
from pipeline.rco.knapsack import solve_assignment_dp
from pipeline.rco.option_db import (
    build_option_db_manifest,
    materialize_assignment,
)


def test_rco_option_db_materializes_selected_modules(tmp_path):
    w2 = tmp_path / "w2.pt"
    w3 = tmp_path / "w3.pt"
    template = tmp_path / "template.pt"
    _write_fake_checkpoint(w2, n_bit=2, scale=0.25)
    _write_fake_checkpoint(w3, n_bit=3, scale=0.5)
    _write_fake_checkpoint(template, n_bit=3, scale=0.5, dense_value=3.0)

    manifest = build_option_db_manifest(
        options={"w2": w2, "w3": w3},
        template_option="w3",
        template_checkpoint=template,
    )
    assignment = {
        "assignments": {
            "model.layers.0.mlp.down_proj": "w2",
            "model.layers.0.self_attn.q_proj": "w3",
        }
    }
    output = tmp_path / "rco.pt"
    summary = materialize_assignment(
        option_db=manifest,
        assignment_payload=assignment,
        output_path=output,
    )

    assert output.exists()
    assert summary["option_counts"] == {"w2": 1, "w3": 1}
    assert summary["breakdown"]["dense_state_bytes"] > 0


def test_rco_option_db_excludes_fixed_quantized_modules_from_bank(tmp_path):
    w2 = tmp_path / "w2.pt"
    w3 = tmp_path / "w3.pt"
    template = tmp_path / "template.pt"
    _write_fake_checkpoint(w2, n_bit=2, scale=0.25, include_embed=True)
    _write_fake_checkpoint(w3, n_bit=3, scale=0.5, include_embed=True)
    _write_fake_checkpoint(template, n_bit=3, scale=0.5, dense_value=3.0, include_embed=True)

    manifest = build_option_db_manifest(
        options={"w2": w2, "w3": w3},
        template_option="w3",
        template_checkpoint=template,
        exclude_module_names={"model.language_model.embed_tokens"},
    )

    assert "model.language_model.embed_tokens" not in {module["name"] for module in manifest["modules"]}
    assert manifest["excluded_quantized_modules"] == ["model.language_model.embed_tokens"]

    assignment = {
        "assignments": {
            "model.layers.0.mlp.down_proj": "w2",
            "model.layers.0.self_attn.q_proj": "w3",
        }
    }
    output = tmp_path / "rco.pt"
    summary = materialize_assignment(
        option_db=manifest,
        assignment_payload=assignment,
        output_path=output,
    )

    payload = torch.load(output, map_location="cpu", weights_only=False)
    assert "model.language_model.embed_tokens" in payload["quantized_modules"]
    assert summary["fixed_quantized_module_count"] == 1
    assert summary["option_counts"] == {"w2": 1, "w3": 1}


def test_rco_assignment_dp_respects_actual_byte_budget():
    modules = [
        {"name": "a", "costs": {"cheap": 10, "good": 20}},
        {"name": "b", "costs": {"cheap": 10, "good": 20}},
    ]
    scores = {
        "a": {"cheap": 1.0, "good": 0.0},
        "b": {"cheap": 1.0, "good": 0.0},
    }

    solution = solve_assignment_dp(
        modules=modules,
        option_names=["cheap", "good"],
        scores=scores,
        target_variable_bytes=30,
        byte_granularity=16,
    )

    assert solution["variable_bytes"] <= 30
    assert sorted(solution["assignments"].values()) == ["cheap", "good"]


def test_rco_probability_rounding_respects_budget():
    option_db = {
        "modules": [
            {"name": "a", "costs": {"cheap": 10, "good": 20}},
            {"name": "b", "costs": {"cheap": 10, "good": 20}},
        ],
    }
    probabilities = {
        "a": {"cheap": 0.1, "good": 0.9},
        "b": {"cheap": 0.1, "good": 0.9},
    }

    solution = round_probabilities_with_budget(
        option_db=option_db,
        probabilities=probabilities,
        option_names=["cheap", "good"],
        target_variable_bytes=30,
        byte_granularity=1,
    )

    assert solution["variable_bytes"] <= 30
    assert sorted(solution["assignments"].values()) == ["cheap", "good"]


def _write_fake_checkpoint(
    path,
    *,
    n_bit: int,
    scale: float,
    dense_value: float = 1.0,
    include_embed: bool = False,
) -> None:
    modules = {
        "model.layers.0.mlp.down_proj": _fake_module_payload(n_bit=n_bit, scale=scale),
        "model.layers.0.self_attn.q_proj": _fake_module_payload(n_bit=n_bit, scale=scale * 2.0),
    }
    if include_embed:
        modules["model.language_model.embed_tokens"] = _fake_module_payload(n_bit=n_bit, scale=scale * 3.0)
    payload = {
        "format": "torsionquant_hybrid_checkpoint_v1",
        "model_id": "fake",
        "dense_state_dict": {
            "model.norm.weight": torch.full((4,), dense_value, dtype=torch.bfloat16),
        },
        "quantized_modules": modules,
        "ple_payloads": {},
        "metadata": {"test": json.dumps({"n_bit": n_bit})},
        "excluded_dense_state_keys": [],
    }
    save_hybrid_checkpoint(path, payload)


def _fake_module_payload(*, n_bit: int, scale: float) -> dict:
    codes = torch.zeros((2, 1, 4), dtype=torch.int8)
    return {
        "format": "torsionquant_llama_k_weight_v1",
        "shape": (2, 4),
        "padded_in_features": 4,
        "n_bit": n_bit,
        "block_size": 4,
        "symmetric": True,
        "scale_quantization": False,
        "superblock_size": 4,
        "weight_mode": "llama",
        "codes": codes,
        "group_scales": torch.full((2, 1), scale, dtype=torch.float32),
    }
