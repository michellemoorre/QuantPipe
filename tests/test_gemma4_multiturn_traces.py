from __future__ import annotations

from collections import Counter
from pathlib import Path

from pipeline.data.views import build_calibration_views
from scripts.build_calibration_view_eval_configs import _build_config, _select_variants
from scripts.build_gemma4_multiturn_trace_calibration_views import (
    annotate_views,
    build_trace_views,
    render_multiturn_trace,
)
from scripts.build_gemma4_multiturn_trace_cards import build_multiturn_trace_cards
from scripts.run_gemma4_multiturn_trace_farm import score_trace_quality
from scripts.select_gemma4_multiturn_traces import rejection_reasons, select_traces


class FakeMultiTurnCodec:
    def count(self, text: str) -> int:
        return len(text.split())

    def slice_text(self, text: str, start: int, end: int) -> str:
        return " ".join(text.split()[start:end])

    def render_trace_messages(self, messages: list[dict], *, enable_thinking: bool) -> str:
        parts = [f"thinking={str(enable_thinking).lower()}"]
        for row in messages:
            parts.append(f"{row['role']}:{row['content']}")
        return "\n".join(parts)


def test_multiturn_trace_cards_use_balanced_bucket_and_thinking_quotas() -> None:
    cards = build_multiturn_trace_cards(n_candidates=48, seed=11)

    assert len(cards) == 48
    assert set(Counter(card["primary_bucket"] for card in cards).values()) == {6}
    assert Counter(card["thinking"] for card in cards) == {False: 32, True: 16}
    assert all(card["turn_count"] == 2 for card in cards)


def test_rich_multiturn_trace_cards_are_longer_and_three_turn_ready() -> None:
    cards = build_multiturn_trace_cards(
        n_candidates=72,
        seed=11,
        candidates_per_bucket=6,
        profile="rich",
        trace_id_prefix="mt_rich_v2",
        conversation_turns=3,
    )

    assert len(cards) == 72
    assert len(Counter(card["primary_bucket"] for card in cards)) == 12
    assert set(Counter(card["primary_bucket"] for card in cards).values()) == {6}
    assert Counter(card["thinking"] for card in cards) == {False: 48, True: 24}
    assert all(card["turn_count"] == 3 for card in cards)
    assert all(card["profile"] == "rich_v2" for card in cards)
    assert all(card["constraints_count"] >= 4 for card in cards)
    assert all(card["trace_id"].startswith("mt_rich_v2_") for card in cards)


def test_multiturn_selection_keeps_four_per_bucket_with_one_thinking() -> None:
    cards = build_multiturn_trace_cards(n_candidates=48, seed=11)
    candidates = [synthetic_trace(card) for card in cards]

    selected, rejected, report = select_traces(candidates, per_bucket=4, thinking_per_bucket=1)

    assert len(selected) == 32
    assert set(report["bucket_counts"].values()) == {4}
    assert report["thinking_counts"] == {"false": 24, "true": 8}
    assert all(row["reasons"] == ["not_selected"] for row in rejected)


def test_multiturn_selection_accepts_three_turn_traces() -> None:
    cards = build_multiturn_trace_cards(
        n_candidates=72,
        seed=11,
        candidates_per_bucket=6,
        profile="rich",
        conversation_turns=3,
    )
    candidates = [synthetic_trace(card) for card in cards]

    selected, _rejected, report = select_traces(candidates, per_bucket=5, thinking_per_bucket=1)

    assert len(selected) == 60
    assert set(report["bucket_counts"].values()) == {5}
    assert report["thinking_counts"] == {"false": 48, "true": 12}
    assert all(len(trace["messages"]) == 6 for trace in selected)


def test_multiturn_selection_rejects_truncated_assistant() -> None:
    card = build_multiturn_trace_cards(n_candidates=48, seed=11)[0]
    trace = synthetic_trace(card)
    trace["messages"][1]["generation"] = {"truncated": True}

    assert "truncated_assistant_2" in rejection_reasons(trace)


def test_multiturn_view_builder_renders_full_transcript_before_packing() -> None:
    codec = FakeMultiTurnCodec()
    trace = synthetic_trace(
        {
            "trace_id": "mt_trace_000000",
            "source": "gpt55_gemma4_multiturn_v0",
            "primary_bucket": "json",
            "constraints_count": 4,
            "topic": "finance memo",
            "difficulty": "medium",
            "length_target": "short",
            "response_format": "json",
            "thinking": True,
            "turn_count": 2,
            "followup_intent": "tighten one constraint",
        }
    )

    atom = render_multiturn_trace(trace, codec=codec)
    result = build_calibration_views(
        [atom],
        view_prefix="M0_gpt55_gemma4_multiturn_trace_only_5120",
        ctx_len=128,
        token_counter=codec.count,
        token_slicer=codec.slice_text,
        max_windows=1,
    )
    views = annotate_views(result.views, component="gpt55_gemma4_multiturn", atoms_by_id={atom["id"]: atom})

    assert views[0].text.startswith("thinking=true")
    assert "assistant:" in views[0].text
    assert views[0].metadata["trace_bucket_counts"] == {"json": 1}
    assert views[0].metadata["trace_thinking_counts"] == {"true": 1}


def test_unpacked_multiturn_trace_views_keep_traces_separate() -> None:
    codec = FakeMultiTurnCodec()
    cards = build_multiturn_trace_cards(n_candidates=48, seed=11)
    atoms = [render_multiturn_trace(synthetic_trace(card), codec=codec) for card in cards[:2]]

    result = build_trace_views(
        atoms,
        view_prefix="M0_gpt55_gemma4_multiturn_trace_only_5120",
        ctx_len=128,
        codec=codec,
        separator="\n\n",
        max_windows=None,
        trace_packing_policy="unpacked",
    )

    assert len(result.views) == 2
    assert all(view.view_type == "atomic_full" for view in result.views)
    assert all(len(view.atomic_ids) == 1 for view in result.views)


def test_multiturn_variants_are_registered_for_config_builder() -> None:
    assert _select_variants(["M0", "M1"]) == [
        "M0_gpt55_gemma4_multiturn_trace_only_5120",
        "M1_a4_plus_gpt55_gemma4_multiturn_5120",
    ]


def test_multiturn_mixed_variant_config_uses_row_views_plain_format() -> None:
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
        "slug": "m1_a4_plus_gpt55_gemma4_multiturn22",
        "description": "mixed multiturn test",
        "view_file": "M1_a4_plus_gpt55_gemma4_multiturn_5120.jsonl",
    }

    cfg = _build_config(
        base=base,
        variant_id="M1_a4_plus_gpt55_gemma4_multiturn_5120",
        variant=variant,
        view_dir=Path("/workspace/logs/calibration-data/gpt55_gemma4_multiturn/views"),
        n_samples=22,
        ctx_len=5120,
        eval_profile="standard",
        run_prefix="gemma4",
        quant_key_prefix="gptq",
        hessian_aggregation="token",
        fisher_clip_quantile=None,
        fisher_mix_with_token=None,
        fisher_mc_samples=None,
        fisher_seed=None,
        fisher_pareto_diagnostics=False,
    )
    quant_cfg = cfg["quantize"]["gptq_calib_m1_a4_plus_gpt55_gemma4_multiturn22_token"]

    assert quant_cfg["data"] == {
        "dataset": "json",
        "split": "train",
        "data_files": "/workspace/logs/calibration-data/gpt55_gemma4_multiturn/views/M1_a4_plus_gpt55_gemma4_multiturn_5120.jsonl",
        "n_samples": 22,
        "seq_len": 5120,
        "sample_mode": "row_views",
        "format": "plain",
    }
    assert quant_cfg["gptq"]["hessian_aggregation"] == "token"


def synthetic_trace(card: dict) -> dict:
    messages = []
    for turn in range(1, int(card.get("turn_count") or 2) + 1):
        if turn == 1:
            user_content = (
                "Draft a constrained response with exact formatting rules, required phrases, "
                "and a clear ban on one common word."
            )
            assistant_content = (
                "Here is a structured answer that follows the requested formatting rules "
                "and keeps each listed constraint visible."
            )
        else:
            user_content = (
                "Revise that answer while preserving the same structure and add one extra "
                f"constraint about turn {turn} and the final line."
            )
            assistant_content = (
                "Here is the revised structured answer with the added final-line constraint "
                f"for turn {turn} while preserving the original format."
            )
        messages.extend(
            [
                {
                    "role": "user",
                    "turn": turn,
                    "content": user_content,
                    "generator": "gpt_user_simulator",
                },
                {
                    "role": "assistant",
                    "turn": turn,
                    "content": assistant_content,
                    "generator": "gemma4_bf16",
                    "generation": {"truncated": False},
                },
            ]
        )
    trace = {
        "schema_version": "gemma4_multiturn_trace_candidates_v0",
        "id": card["trace_id"],
        "source": "gpt55_gemma4_multiturn_v0",
        "trace_id": card["trace_id"],
        "trace_card": dict(card),
        "thinking": bool(card["thinking"]),
        "messages": messages,
    }
    trace["quality"] = score_trace_quality(trace)
    trace["text_hash"] = f"hash_{card['trace_id']}"
    return trace
