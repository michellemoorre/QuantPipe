from __future__ import annotations

from pipeline.data.atomic import (
    build_bartowski_atomic_samples,
    build_mlx_atomic_samples,
)
from pipeline.data.calibration import (
    build_calibration_documents,
    join_document_texts,
    merge_calibration_documents,
    profile_calibration_documents,
)


def test_blank_blocks_preserve_multiline_documents() -> None:
    documents = build_calibration_documents(
        "Title\nbody line 1\nbody line 2\n\nnext document\n",
        source="toy",
        mode="blank_blocks",
    )

    assert [document.text for document in documents] == [
        "Title\nbody line 1\nbody line 2",
        "next document",
    ]
    assert [document.boundary for document in documents] == ["blank_block", "blank_block"]


def test_v5_hybrid_splits_only_large_blank_blocks_into_lines() -> None:
    text = "\n\n".join(
        [
            "short paragraph\nwith two physical lines",
            "\n".join(f"line document {index}" for index in range(10)),
        ]
    )
    documents = build_calibration_documents(
        text,
        source="bartowski",
        mode="v5_hybrid",
        large_block_line_split_bytes=64,
    )

    assert documents[0].text == "short paragraph\nwith two physical lines"
    assert documents[0].boundary == "blank_block"
    assert [document.text for document in documents[1:]] == [
        f"line document {index}" for index in range(10)
    ]
    assert {document.boundary for document in documents[1:]} == {"large_block_line"}


def test_merge_calibration_documents_dedupes_exact_text() -> None:
    mlx = build_calibration_documents("alpha\n\nshared", source="mlx", mode="blank_blocks")
    bartowski = build_calibration_documents(
        "shared\n\nbeta",
        source="bartowski",
        mode="blank_blocks",
    )

    merged = merge_calibration_documents([mlx, bartowski])

    assert [document.text for document in merged] == ["alpha", "shared", "beta"]
    assert [document.source for document in merged] == ["mlx", "mlx", "bartowski"]
    assert merged[-1].source_index == 1
    assert merged[-1].metadata["merged_index"] == 2


def test_profile_and_join_documents() -> None:
    documents = build_calibration_documents(
        "alpha\n\nbeta gamma",
        source="toy",
        mode="blank_blocks",
    )

    profile = profile_calibration_documents(documents)

    assert profile.document_count == 2
    assert profile.source_counts == {"toy": 2}
    assert profile.boundary_counts == {"blank_block": 2}
    assert join_document_texts(documents) == "alpha\n\nbeta gamma"


def test_bartowski_atomic_uses_head_blocks_and_tail_lines() -> None:
    text = (
        "head title\n\n"
        "```python\n"
        "print('a')\n"
        "\n"
        "print('b')\n"
        "```\n\n"
        "tail one independent record that is long enough to keep\n"
        "tail two independent record that is long enough to keep\n"
    )

    result = build_bartowski_atomic_samples(
        text,
        head_end_line=6,
        tail_start_line=8,
        min_chars=1,
        tiny_chars=1,
    )

    assert [sample.region for sample in result.samples] == ["head", "head", "tail", "tail"]
    assert result.samples[1].line_start == 2
    assert result.samples[1].line_end == 6
    assert "\n\nprint('b')" in result.samples[1].text


def test_mlx_atomic_splits_independent_lines_inside_coarse_block() -> None:
    text = "\n".join(
        [
            "Record one is long enough to look like a standalone row.",
            "Record two is long enough to look like a standalone row.",
            "Record three is long enough to look like a standalone row.",
            "Record four is long enough to look like a standalone row.",
            "Record five is long enough to look like a standalone row.",
            "Record six is long enough to look like a standalone row.",
        ]
    )

    result = build_mlx_atomic_samples(text, min_chars=1, tiny_chars=1)

    assert len(result.samples) == 6
    assert {sample.split_strategy for sample in result.samples} == {"hybrid"}
    assert [sample.line_start for sample in result.samples] == [0, 1, 2, 3, 4, 5]


def test_inline_fence_does_not_swallow_following_blank_blocks() -> None:
    result = build_mlx_atomic_samples(
        "```python print('x') ``` explanation of this one-line snippet\n\n"
        "A separate article paragraph that must stay separate.",
        min_chars=1,
        tiny_chars=1,
    )

    assert len(result.samples) == 2
    assert result.samples[0].line_start == 0
    assert result.samples[0].line_end == 0
    assert result.samples[1].line_start == 2


def test_bartowski_default_leaves_boundary_gap_between_head_and_tail() -> None:
    lines = [f"head line {index}" for index in range(2481)]
    lines.append("boundary glue line that should not become an atomic sample")
    lines.append("tail record long enough to survive the length filter")

    result = build_bartowski_atomic_samples(
        "\n".join(lines),
        min_chars=1,
        tiny_chars=1,
    )

    assert all(sample.line_start != 2481 for sample in result.samples)
    assert result.samples[-1].region == "tail"
    assert result.samples[-1].line_start == 2482
