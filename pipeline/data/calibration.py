from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal


DocumentMode = Literal["whole", "nonempty_lines", "blank_blocks", "v5_hybrid"]


@dataclass(frozen=True)
class CalibrationDocument:
    source: str
    source_index: int
    text: str
    boundary: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CalibrationProfile:
    document_count: int
    total_chars: int
    total_utf8_bytes: int
    max_chars: int
    source_counts: dict[str, int]
    boundary_counts: dict[str, int]


def build_calibration_documents(
    text: str,
    *,
    source: str,
    mode: DocumentMode,
    min_chars: int = 1,
    large_block_line_split_bytes: int = 100_000,
) -> list[CalibrationDocument]:
    normalized = _normalize_text(text)
    if mode == "whole":
        stripped = normalized.strip()
        return _document_list(
            source=source,
            texts=[stripped] if _keep_text(stripped, min_chars=min_chars) else [],
            boundary="whole",
        )
    if mode == "nonempty_lines":
        return _document_list(
            source=source,
            texts=[
                line.strip()
                for line in normalized.splitlines()
                if _keep_text(line, min_chars=min_chars)
            ],
            boundary="line",
        )
    if mode == "blank_blocks":
        return _document_list(
            source=source,
            texts=list(_iter_blank_blocks(normalized, min_chars=min_chars)),
            boundary="blank_block",
        )
    if mode == "v5_hybrid":
        return _build_v5_hybrid_documents(
            normalized,
            source=source,
            min_chars=min_chars,
            large_block_line_split_bytes=large_block_line_split_bytes,
        )
    raise ValueError(f"Unsupported calibration document mode: {mode!r}")


def merge_calibration_documents(
    document_groups: Iterable[Iterable[CalibrationDocument]],
    *,
    dedupe: bool = True,
) -> list[CalibrationDocument]:
    merged: list[CalibrationDocument] = []
    seen_hashes: set[str] = set()
    for documents in document_groups:
        for document in documents:
            text_hash = document.text_sha256
            duplicate = text_hash in seen_hashes
            if dedupe and duplicate:
                continue
            seen_hashes.add(text_hash)
            merged.append(
                CalibrationDocument(
                    source=document.source,
                    source_index=document.source_index,
                    text=document.text,
                    boundary=document.boundary,
                    metadata={
                        **document.metadata,
                        "merged_index": len(merged),
                    },
                )
            )
    return merged


def profile_calibration_documents(
    documents: Iterable[CalibrationDocument],
) -> CalibrationProfile:
    materialized = list(documents)
    source_counts = Counter(document.source for document in materialized)
    boundary_counts = Counter(document.boundary for document in materialized)
    total_chars = sum(len(document.text) for document in materialized)
    total_utf8_bytes = sum(len(document.text.encode("utf-8")) for document in materialized)
    max_chars = max((len(document.text) for document in materialized), default=0)
    return CalibrationProfile(
        document_count=len(materialized),
        total_chars=total_chars,
        total_utf8_bytes=total_utf8_bytes,
        max_chars=max_chars,
        source_counts=dict(sorted(source_counts.items())),
        boundary_counts=dict(sorted(boundary_counts.items())),
    )


def join_document_texts(
    documents: Iterable[CalibrationDocument],
    *,
    separator: str = "\n\n",
) -> str:
    return separator.join(document.text for document in documents if document.text)


def _build_v5_hybrid_documents(
    text: str,
    *,
    source: str,
    min_chars: int,
    large_block_line_split_bytes: int,
) -> list[CalibrationDocument]:
    documents: list[CalibrationDocument] = []
    for block_index, block in enumerate(_iter_blank_blocks(text, min_chars=min_chars)):
        if len(block.encode("utf-8")) < large_block_line_split_bytes:
            documents.append(
                CalibrationDocument(
                    source=source,
                    source_index=len(documents),
                    text=block,
                    boundary="blank_block",
                    metadata={"block_index": block_index},
                )
            )
            continue

        line_count = 0
        for line_index, line in enumerate(block.splitlines()):
            stripped = line.strip()
            if not _keep_text(stripped, min_chars=min_chars):
                continue
            documents.append(
                CalibrationDocument(
                    source=source,
                    source_index=len(documents),
                    text=stripped,
                    boundary="large_block_line",
                    metadata={
                        "block_index": block_index,
                        "line_index": line_index,
                    },
                )
            )
            line_count += 1
        if line_count == 0:
            documents.append(
                CalibrationDocument(
                    source=source,
                    source_index=len(documents),
                    text=block,
                    boundary="blank_block",
                    metadata={"block_index": block_index},
                )
            )
    return documents


def _document_list(
    *,
    source: str,
    texts: Iterable[str],
    boundary: str,
) -> list[CalibrationDocument]:
    return [
        CalibrationDocument(
            source=source,
            source_index=index,
            text=text,
            boundary=boundary,
        )
        for index, text in enumerate(texts)
    ]


def _iter_blank_blocks(text: str, *, min_chars: int) -> Iterable[str]:
    block_lines: list[str] = []
    for line in text.splitlines():
        if line.strip():
            block_lines.append(line.rstrip())
            continue
        yield from _flush_block(block_lines, min_chars=min_chars)
        block_lines = []
    yield from _flush_block(block_lines, min_chars=min_chars)


def _flush_block(lines: list[str], *, min_chars: int) -> Iterable[str]:
    if not lines:
        return
    block = "\n".join(lines).strip()
    if _keep_text(block, min_chars=min_chars):
        yield block


def _keep_text(text: str, *, min_chars: int) -> bool:
    return len(text.strip()) >= min_chars


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
