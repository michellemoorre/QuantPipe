from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal


Region = Literal["head", "tail", "full"]
SplitStrategy = Literal["blank_block", "line_record", "hybrid"]
TokenCounter = Callable[[str], int]

_FENCE_RE = re.compile(r"^\s*```")
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\S+")
_CANON_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_PROMPT_RE = re.compile(
    r"\b(write|explain|summarize|translate|solve|calculate|derive|"
    r"implement|generate|classify|compare|convert)\b",
    flags=re.IGNORECASE,
)
_PROMPT_START_RE = re.compile(
    r"^(Simplify|Solve|Compute|Calculate|Evaluate|Expand|Factor|Find|"
    r"Differentiate|Integrate|Derive|Prove|Question:|Q:)\b",
    flags=re.IGNORECASE,
)
_CSS_BLOCK_START_RE = re.compile(r"^\s*[.#][A-Za-z_-][\w-]*\s*\{")
_SOURCE_MAP_MARKER = "sourceMappingURL=data:application/json;base64"
_LONG_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{512,}={0,2}")
_ROLE_LABEL_RE = re.compile(r"^(Q|A|User|Assistant|System):$", flags=re.IGNORECASE)
_SEPARATOR_ONLY_RE = re.compile(r"^[#=_*~`-]{8,}$")
_SHORT_NAV_RE = re.compile(
    r"(Prev\s*\|\s*Contents\s*\|\s*Next|"
    r"Atom\)|exported from|coment[aá]rios|こちら\s*>>)",
    flags=re.IGNORECASE,
)
_WIKI_EDIT_HEADING_RE = re.compile(
    r"\[(editar|عدل|modifier\s*\|\s*modifier le code)\]",
    flags=re.IGNORECASE,
)
_PANDOC_IMAGE_ONLY_RE = re.compile(r"^!\[\]\([^)]*\)\{#[^}]+\}$")
_CODE_RE = re.compile(
    r"(```|\b(def|class|import|from|return|function|const|let|var|"
    r"SELECT|CREATE|INSERT|UPDATE|DELETE|BEGIN|END)\b|"
    r"^\s*(Q|A|User|Assistant|System):)",
    flags=re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class AtomicSample:
    id: str
    source: str
    region: Region
    split_strategy: SplitStrategy
    line_start: int
    line_end: int
    char_len: int
    word_len: int
    token_len: int | None
    hash: str
    text: str

    def to_json_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AtomizationResult:
    samples: list[AtomicSample]
    dropped: dict[str, int]
    raw_span_count: int
    repaired: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class TextSpan:
    region: Region
    split_strategy: SplitStrategy
    line_start: int
    line_end: int
    text: str


def build_bartowski_atomic_samples(
    text: str,
    *,
    token_counter: TokenCounter | None = None,
    head_end_line: int = 2480,
    tail_start_line: int = 2482,
    min_chars: int = 60,
    tiny_chars: int = 120,
) -> AtomizationResult:
    lines = _normalize_newlines(text).splitlines()
    head_lines = lines[: head_end_line + 1]
    tail_lines = lines[tail_start_line:]

    head_spans = _merge_tiny_spans(
        list(
            _iter_markdown_blank_blocks(
                head_lines,
                start_line=0,
                region="head",
                split_strategy="blank_block",
            )
        ),
        tiny_chars=tiny_chars,
        separator="\n\n",
    )
    head_spans, repaired = _repair_long_spans(head_spans, tiny_chars=tiny_chars)
    tail_spans = list(
        _iter_line_records(
            tail_lines,
            start_line=tail_start_line,
            region="tail",
            split_strategy="line_record",
        )
    )
    return _spans_to_samples(
        [*head_spans, *tail_spans],
        source="bartowski_v5",
        id_prefix="bartowski_v5",
        token_counter=token_counter,
        min_chars=min_chars,
        repaired=repaired,
    )


def build_mlx_atomic_samples(
    text: str,
    *,
    token_counter: TokenCounter | None = None,
    min_chars: int = 60,
    tiny_chars: int = 120,
) -> AtomizationResult:
    lines = _normalize_newlines(text).splitlines()
    spans: list[TextSpan] = []
    coarse_blocks = list(
        _iter_markdown_blank_blocks(
            lines,
            start_line=0,
            region="full",
            split_strategy="hybrid",
        )
    )
    for block in coarse_blocks:
        if _should_split_mlx_block(block):
            line_spans = [
                TextSpan(
                    region="full",
                    split_strategy="hybrid",
                    line_start=block.line_start + offset,
                    line_end=block.line_start + offset,
                    text=line.strip(),
                )
                for offset, line in enumerate(block.text.splitlines())
                if line.strip()
            ]
            spans.extend(
                _merge_tiny_spans(line_spans, tiny_chars=tiny_chars, separator="\n")
            )
            continue
        spans.append(block)

    spans, repaired = _repair_long_spans(spans, tiny_chars=tiny_chars)

    return _spans_to_samples(
        spans,
        source="mlx_v5",
        id_prefix="mlx_v5",
        token_counter=token_counter,
        min_chars=min_chars,
        repaired=repaired,
    )


def canonical_text(text: str) -> str:
    lowered = text.lower()
    chars = [
        " " if unicodedata.category(char).startswith("P") else char
        for char in lowered
    ]
    return _SPACE_RE.sub(" ", "".join(chars)).strip()


def canonical_hash(text: str) -> str:
    return hashlib.sha1(canonical_text(text).encode("utf-8")).hexdigest()


def canonical_tokens(text: str) -> list[str]:
    return _CANON_WORD_RE.findall(canonical_text(text))


def is_code_math_prompt_like(text: str) -> bool:
    if _CODE_RE.search(text) or _PROMPT_RE.search(text):
        return True
    symbol_count = sum(1 for char in text if char in "{}[]();=<>$\\|")
    if symbol_count >= 2:
        return True
    return bool(re.search(r"(\$[^$]+\$|\\\(|\\\[|->|=>|:=|==|!=|<=|>=)", text))


def _spans_to_samples(
    spans: list[TextSpan],
    *,
    source: str,
    id_prefix: str,
    token_counter: TokenCounter | None,
    min_chars: int,
    repaired: dict[str, int] | None = None,
) -> AtomizationResult:
    dropped: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    samples: list[AtomicSample] = []

    for span in spans:
        text = span.text.strip()
        reject_reason = _drop_reason(text, min_chars=min_chars)
        if reject_reason is not None:
            dropped[reject_reason] += 1
            continue

        text_hash = canonical_hash(text)
        if text_hash in seen_hashes:
            dropped["exact_duplicate"] += 1
            continue
        seen_hashes.add(text_hash)

        sample_id = f"{id_prefix}_{len(samples):06d}"
        samples.append(
            AtomicSample(
                id=sample_id,
                source=source,
                region=span.region,
                split_strategy=span.split_strategy,
                line_start=span.line_start,
                line_end=span.line_end,
                char_len=len(text),
                word_len=len(_WORD_RE.findall(text)),
                token_len=token_counter(text) if token_counter is not None else None,
                hash=text_hash,
                text=text,
            )
        )

    return AtomizationResult(
        samples=samples,
        dropped=dict(sorted(dropped.items())),
        raw_span_count=len(spans),
        repaired=dict(sorted((repaired or {}).items())),
    )


def _iter_markdown_blank_blocks(
    lines: list[str],
    *,
    start_line: int,
    region: Region,
    split_strategy: SplitStrategy,
) -> list[TextSpan]:
    spans: list[TextSpan] = []
    block_lines: list[str] = []
    block_start: int | None = None
    block_end: int | None = None
    in_fence = False

    for offset, raw_line in enumerate(lines):
        line_no = start_line + offset
        line = raw_line.rstrip()
        in_fence = _next_fence_state(line, in_fence=in_fence)

        if not in_fence and not line.strip():
            _flush_block(
                spans,
                block_lines,
                block_start,
                block_end,
                region=region,
                split_strategy=split_strategy,
            )
            block_lines = []
            block_start = None
            block_end = None
            continue

        if block_start is None:
            block_start = line_no
        block_end = line_no
        block_lines.append(line)

    _flush_block(
        spans,
        block_lines,
        block_start,
        block_end,
        region=region,
        split_strategy=split_strategy,
    )
    return spans


def _next_fence_state(line: str, *, in_fence: bool) -> bool:
    stripped = line.strip()
    for marker in ("```", "~~~"):
        if not stripped.startswith(marker):
            continue
        if marker in stripped[len(marker) :]:
            return in_fence
        return not in_fence
    return in_fence


def _flush_block(
    spans: list[TextSpan],
    lines: list[str],
    line_start: int | None,
    line_end: int | None,
    *,
    region: Region,
    split_strategy: SplitStrategy,
) -> None:
    if line_start is None or line_end is None:
        return
    text = "\n".join(lines).strip()
    if not text:
        return
    spans.append(
        TextSpan(
            region=region,
            split_strategy=split_strategy,
            line_start=line_start,
            line_end=line_end,
            text=text,
        )
    )


def _iter_line_records(
    lines: list[str],
    *,
    start_line: int,
    region: Region,
    split_strategy: SplitStrategy,
) -> list[TextSpan]:
    spans: list[TextSpan] = []
    for offset, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        line_no = start_line + offset
        spans.append(
            TextSpan(
                region=region,
                split_strategy=split_strategy,
                line_start=line_no,
                line_end=line_no,
                text=stripped,
            )
        )
    return spans


def _merge_tiny_spans(
    spans: list[TextSpan],
    *,
    tiny_chars: int,
    separator: str,
) -> list[TextSpan]:
    merged: list[TextSpan] = []
    index = 0
    while index < len(spans):
        current = spans[index]
        index += 1
        while len(current.text) < tiny_chars and index < len(spans):
            current = _merge_span(current, spans[index], separator=separator)
            index += 1
        if len(current.text) < tiny_chars and merged:
            merged[-1] = _merge_span(merged[-1], current, separator=separator)
            continue
        merged.append(current)
    return merged


def _merge_span(left: TextSpan, right: TextSpan, *, separator: str) -> TextSpan:
    return TextSpan(
        region=left.region,
        split_strategy=left.split_strategy,
        line_start=min(left.line_start, right.line_start),
        line_end=max(left.line_end, right.line_end),
        text=f"{left.text.rstrip()}{separator}{right.text.lstrip()}",
    )


def _repair_long_spans(
    spans: list[TextSpan],
    *,
    tiny_chars: int,
) -> tuple[list[TextSpan], dict[str, int]]:
    repaired_spans: list[TextSpan] = []
    repair_counts: Counter[str] = Counter()
    for span in spans:
        split_spans = _split_prompt_answer_lines(span, tiny_chars=tiny_chars)
        if split_spans is not None:
            repaired_spans.extend(split_spans)
            repair_counts["prompt_answer_lines"] += 1
            repair_counts["prompt_answer_line_samples"] += len(split_spans)
            continue

        split_spans = _split_css_tail(span)
        if split_spans is not None:
            repaired_spans.extend(split_spans)
            repair_counts["css_tail_blocks"] += 1
            repair_counts["css_tail_samples"] += len(split_spans)
            continue

        split_spans = _split_long_multiline_records(span, tiny_chars=tiny_chars)
        if split_spans is not None:
            repaired_spans.extend(split_spans)
            repair_counts["long_multiline_records"] += 1
            repair_counts["long_multiline_record_samples"] += len(split_spans)
            continue

        repaired_spans.append(span)
    return repaired_spans, dict(repair_counts)


def _split_prompt_answer_lines(
    span: TextSpan,
    *,
    tiny_chars: int,
) -> list[TextSpan] | None:
    if span.split_strategy == "line_record" or "```" in span.text:
        return None
    raw_lines = span.text.splitlines()
    indexed_lines = [
        (index, line.strip())
        for index, line in enumerate(raw_lines)
        if line.strip()
    ]
    if len(indexed_lines) < 12 or len(span.text) < 1500:
        return None

    prompt_positions = [
        position
        for position, (_, line) in enumerate(indexed_lines)
        if _is_prompt_answer_start(line)
    ]
    if len(prompt_positions) < 4 or len(prompt_positions) / len(indexed_lines) < 0.20:
        return None

    groups: list[list[tuple[int, str]]] = []
    if prompt_positions[0] > 0:
        groups.append(indexed_lines[: prompt_positions[0]])
    for index, start_position in enumerate(prompt_positions):
        end_position = (
            prompt_positions[index + 1]
            if index + 1 < len(prompt_positions)
            else len(indexed_lines)
        )
        groups.append(indexed_lines[start_position:end_position])

    split_spans: list[TextSpan] = []
    for group in groups:
        if not group:
            continue
        text = "\n".join(line for _, line in group).strip()
        if not text:
            continue
        line_start = span.line_start + group[0][0]
        line_end = span.line_start + group[-1][0]
        split_spans.append(
            TextSpan(
                region=span.region,
                split_strategy="hybrid",
                line_start=line_start,
                line_end=line_end,
                text=text,
            )
        )
    return _merge_tiny_spans(
        split_spans,
        tiny_chars=tiny_chars,
        separator="\n",
    )


def _is_prompt_answer_start(line: str) -> bool:
    return bool(_PROMPT_START_RE.match(line))


def _split_css_tail(span: TextSpan) -> list[TextSpan] | None:
    if span.split_strategy == "line_record" or "```" in span.text:
        return None
    if len(span.text) < 800:
        return None

    raw_lines = span.text.splitlines()
    for index, line in enumerate(raw_lines):
        if index == 0 or not _CSS_BLOCK_START_RE.match(line):
            continue

        prose = "\n".join(raw_lines[:index]).strip()
        css = "\n".join(raw_lines[index:]).strip()
        if len(prose) < 300 or len(css) < 30:
            return None

        return [
            TextSpan(
                region=span.region,
                split_strategy="hybrid",
                line_start=span.line_start,
                line_end=span.line_start + index - 1,
                text=prose,
            ),
            TextSpan(
                region=span.region,
                split_strategy="hybrid",
                line_start=span.line_start + index,
                line_end=span.line_end,
                text=css,
            ),
        ]
    return None


def _split_long_multiline_records(
    span: TextSpan,
    *,
    tiny_chars: int,
) -> list[TextSpan] | None:
    if span.split_strategy == "line_record" or "```" in span.text:
        return None
    raw_lines = span.text.splitlines()
    indexed_lines = [
        (index, line.strip())
        for index, line in enumerate(raw_lines)
        if line.strip()
    ]
    if len(indexed_lines) < 5 or len(span.text) < 2500:
        return None

    line_spans = [
        TextSpan(
            region=span.region,
            split_strategy="hybrid",
            line_start=span.line_start + index,
            line_end=span.line_start + index,
            text=line,
        )
        for index, line in indexed_lines
    ]
    return _merge_tiny_spans(
        line_spans,
        tiny_chars=tiny_chars,
        separator="\n",
    )


def _should_split_mlx_block(span: TextSpan) -> bool:
    if "```" in span.text:
        return False
    lines = [line.strip() for line in span.text.splitlines() if line.strip()]
    if len(lines) < 4:
        return False
    if len(lines) >= 12:
        return True

    avg_len = sum(len(line) for line in lines) / len(lines)
    long_lines = sum(1 for line in lines if len(line) >= 70)
    terminal_lines = sum(1 for line in lines if line[-1:] in ".?!:;")
    independent_ratio = (long_lines + terminal_lines) / (2 * len(lines))
    if len(lines) >= 6 and avg_len >= 50:
        return True
    return len(lines) >= 4 and len(span.text) >= 2000 and independent_ratio >= 0.35


def _drop_reason(text: str, *, min_chars: int) -> str | None:
    if not text:
        return "empty"
    if _has_mojibake(text):
        return "mojibake"
    if _has_whitespace_garbage(text):
        return "whitespace_garbage"
    if _has_repeated_line_garbage(text):
        return "repeated_line_garbage"
    if _is_standalone_role_label(text):
        return "standalone_role_label"
    if _is_separator_only(text):
        return "separator_only"
    if _is_short_navigation_fragment(text):
        return "short_navigation_fragment"
    if _is_short_wiki_edit_heading(text):
        return "wiki_edit_heading"
    if _is_short_pandoc_fragment(text):
        return "pandoc_fragment"
    if _has_boundary_glue(text):
        return "boundary_glue"
    if _has_source_map_base64_garbage(text):
        return "source_map_base64"
    if len(text) < min_chars and not is_code_math_prompt_like(text):
        return "too_short"
    return None


def _has_mojibake(text: str) -> bool:
    bad = text.count("\ufffd")
    return bad > max(3, int(len(text) * 0.005))


def _has_whitespace_garbage(text: str) -> bool:
    if re.search(r"\s{500,}", text):
        return True
    return len(text) >= 120 and (sum(char.isspace() for char in text) / len(text)) > 0.65


def _has_repeated_line_garbage(text: str) -> bool:
    lines = [canonical_text(line) for line in text.splitlines() if line.strip()]
    if len(lines) < 6:
        return False
    counts = Counter(lines)
    max_count = max(counts.values(), default=0)
    if max_count / len(lines) >= 0.55:
        return True
    return len(counts) / len(lines) <= 0.25


def _is_standalone_role_label(text: str) -> bool:
    return bool(_ROLE_LABEL_RE.fullmatch(text.strip()))


def _is_separator_only(text: str) -> bool:
    return bool(_SEPARATOR_ONLY_RE.fullmatch(text.strip()))


def _is_short_navigation_fragment(text: str) -> bool:
    return len(text) < 80 and bool(_SHORT_NAV_RE.search(text))


def _is_short_wiki_edit_heading(text: str) -> bool:
    return len(text) < 80 and bool(_WIKI_EDIT_HEADING_RE.search(text))


def _is_short_pandoc_fragment(text: str) -> bool:
    if len(text) >= 90:
        return False
    stripped = text.strip()
    if _PANDOC_IMAGE_ONLY_RE.fullmatch(stripped):
        return True
    if "{#" in stripped and re.search(r"(?:^|\s)[=-]{3,}\s*$", stripped):
        return True
    return "\n" in stripped and bool(re.search(r"\n[=-]{3,}\s*$", stripped))


def _has_boundary_glue(text: str) -> bool:
    if len(text) < 5000:
        return False
    return (
        "Hand in hand, ship and breeze blew on" in text
        and "CORSO RESCUE DIVER" in text
    )


def _has_source_map_base64_garbage(text: str) -> bool:
    if _SOURCE_MAP_MARKER not in text or len(text) < 1000:
        return False
    return bool(_LONG_BASE64_RE.search(text))


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
