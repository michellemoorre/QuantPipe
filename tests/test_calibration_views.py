from __future__ import annotations

from pipeline.data.views import (
    build_calibration_views,
    build_joint_multiscale_packed_calibration_views,
    build_source_balanced_views,
)


def _count_tokens(text: str) -> int:
    return len(text.split())


def _slice_tokens(text: str, start: int, end: int) -> str:
    return " ".join(text.split()[start:end])


def _atom(
    atom_id: str,
    source: str,
    token_len: int,
    text: str | None = None,
) -> dict[str, object]:
    return {
        "id": atom_id,
        "source": source,
        "region": "full",
        "token_len": token_len,
        "text": text or " ".join([atom_id] * token_len),
    }


def test_build_calibration_views_packs_short_atoms_first_fit() -> None:
    result = build_calibration_views(
        [
            _atom("a1", "bartowski_v5", 6),
            _atom("a2", "bartowski_v5", 5),
            _atom("a3", "bartowski_v5", 4),
            _atom("a4", "bartowski_v5", 3),
        ],
        view_prefix="A1_bartowski_atomic_5120",
        ctx_len=10,
        token_counter=_count_tokens,
        token_slicer=_slice_tokens,
        max_windows=None,
    )

    assert len(result.views) == 2
    assert result.views[0].view_type == "packed"
    assert result.views[0].ctx_len == 10
    assert result.views[0].token_len <= 10
    assert result.views[0].source_counts == {"bartowski_v5": 2}
    assert sorted(
        tuple(view.atomic_ids)
        for view in result.views
    ) == [("a1", "a4"), ("a2", "a3")]


def test_build_calibration_views_slices_long_atoms() -> None:
    result = build_calibration_views(
        [
            _atom("long", "mlx_v5", 12, text=" ".join(f"t{i}" for i in range(12))),
        ],
        view_prefix="A2_mlx_atomic_5120",
        ctx_len=5,
        token_counter=_count_tokens,
        token_slicer=_slice_tokens,
        max_windows=None,
    )

    assert [view.view_type for view in result.views] == ["prefix", "middle", "suffix"]
    assert [view.token_len for view in result.views] == [5, 5, 5]
    assert [view.text for view in result.views] == [
        "t0 t1 t2 t3 t4",
        "t3 t4 t5 t6 t7",
        "t7 t8 t9 t10 t11",
    ]


def test_source_balanced_views_do_not_mix_sources() -> None:
    atoms = [
        *[_atom(f"b{index}", "bartowski_v5", 4) for index in range(8)],
        *[_atom(f"m{index}", "mlx_v5", 4) for index in range(3)],
    ]

    result = build_source_balanced_views(
        atoms,
        view_prefix="A4_merged_source_balanced_5120",
        ctx_len=10,
        token_counter=_count_tokens,
        token_slicer=_slice_tokens,
        max_windows=4,
    )

    assert len(result.views) == 4
    assert result.summary["source_targets"] == {"bartowski_v5": 2, "mlx_v5": 2}
    assert all(len(view.source_counts) == 1 for view in result.views)
    assert sum(1 for view in result.views if "bartowski_v5" in view.source_counts) == 2
    assert sum(1 for view in result.views if "mlx_v5" in view.source_counts) == 2


def test_source_balanced_views_keeps_odd_budget_remainder() -> None:
    atoms = [
        *[_atom(f"b{index}", "bartowski_v5", 4) for index in range(8)],
        *[_atom(f"m{index}", "mlx_v5", 4) for index in range(8)],
    ]

    result = build_source_balanced_views(
        atoms,
        view_prefix="A4_merged_source_balanced_5120",
        ctx_len=10,
        token_counter=_count_tokens,
        token_slicer=_slice_tokens,
        max_windows=1,
    )

    assert len(result.views) == 1
    assert sum(result.summary["source_targets"].values()) == 1


def test_joint_multiscale_accepts_uncapped_scale() -> None:
    atoms = [
        _atom("a1", "bartowski_v5", 6),
        _atom("a2", "bartowski_v5", 5),
        _atom("a3", "mlx_v5", 4),
        _atom("a4", "mlx_v5", 3),
    ]

    result = build_joint_multiscale_packed_calibration_views(
        atoms,
        view_prefix="A5_merged_exact_all_joint_multiscale",
        scales=[(10, None), (5, 2)],
        token_counter=_count_tokens,
        token_slicer=_slice_tokens,
    )

    assert result.summary["scales_requested"] == {"10": None, "5": 2}
    assert result.summary["scale_counts"]["10"] == 2
    assert result.summary["scale_counts"]["5"] == 2
