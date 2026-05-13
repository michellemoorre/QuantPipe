from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


TokenCounter = Callable[[str], int]
TokenSlicer = Callable[[str, int, int], str]


@dataclass(frozen=True)
class CalibrationView:
    view_id: str
    view_type: str
    ctx_len: int
    atomic_ids: list[str]
    source_counts: dict[str, int]
    token_len: int
    char_len: int
    text_hash: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ViewBuildResult:
    views: list[CalibrationView]
    total_atoms: int
    packed_atoms: int
    sliced_atoms: int
    omitted_windows: int
    summary: dict[str, Any]


@dataclass
class _PackBin:
    atoms: list[dict[str, Any]]
    estimated_tokens: int


def build_calibration_views(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    ctx_len: int,
    token_counter: TokenCounter,
    token_slicer: TokenSlicer | None = None,
    separator: str = "\n\n",
    max_windows: int | None = None,
    packing_policy: str = "first_fit_decreasing",
    selection_policy: str = "highest_fill",
) -> ViewBuildResult:
    if ctx_len <= 0:
        raise ValueError("ctx_len must be positive.")
    if packing_policy != "first_fit_decreasing":
        raise ValueError(f"Unsupported packing_policy: {packing_policy!r}")
    if selection_policy not in {"highest_fill", "packed_order"}:
        raise ValueError(f"Unsupported selection_policy: {selection_policy!r}")

    normalized = [_normalize_atom(atom, token_counter=token_counter) for atom in atoms]
    short_atoms = [atom for atom in normalized if int(atom["token_len"]) <= ctx_len]
    long_atoms = [atom for atom in normalized if int(atom["token_len"]) > ctx_len]

    sliced_views = _slice_long_atoms(
        long_atoms,
        view_prefix=view_prefix,
        ctx_len=ctx_len,
        token_counter=token_counter,
        token_slicer=token_slicer,
    )
    packed_views = _pack_short_atoms(
        short_atoms,
        view_prefix=view_prefix,
        ctx_len=ctx_len,
        token_counter=token_counter,
        separator=separator,
    )

    views = [*sliced_views, *packed_views]
    if selection_policy == "highest_fill":
        views = [
            view
            for _, view in sorted(
                enumerate(views),
                key=lambda item: (-item[1].token_len, item[0]),
            )
        ]

    omitted_windows = 0
    if max_windows is not None:
        if max_windows < 0:
            raise ValueError("max_windows must be non-negative.")
        omitted_windows = max(0, len(views) - max_windows)
        views = views[:max_windows]

    views = _reindex_views(views, view_prefix=view_prefix)
    return ViewBuildResult(
        views=views,
        total_atoms=len(normalized),
        packed_atoms=len(short_atoms),
        sliced_atoms=len(long_atoms),
        omitted_windows=omitted_windows,
        summary=_summarize_views(
            views,
            total_atoms=len(normalized),
            packed_atoms=len(short_atoms),
            sliced_atoms=len(long_atoms),
            omitted_windows=omitted_windows,
            ctx_len=ctx_len,
            max_windows=max_windows,
        ),
    )


def build_unpacked_calibration_views(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    ctx_len: int,
    token_counter: TokenCounter,
    token_slicer: TokenSlicer | None = None,
    max_windows: int | None = None,
    selection_policy: str = "even_spread",
) -> ViewBuildResult:
    if ctx_len <= 0:
        raise ValueError("ctx_len must be positive.")
    if selection_policy not in {"even_spread", "source_order", "longest"}:
        raise ValueError(f"Unsupported selection_policy: {selection_policy!r}")

    normalized = [_normalize_atom(atom, token_counter=token_counter) for atom in atoms]
    short_atoms = [atom for atom in normalized if int(atom["token_len"]) <= ctx_len]
    long_atoms = [atom for atom in normalized if int(atom["token_len"]) > ctx_len]

    views: list[CalibrationView] = []
    for atom in normalized:
        if int(atom["token_len"]) <= ctx_len:
            text = str(atom["text"]).strip()
            if not text:
                continue
            token_len = token_counter(text)
            if token_len <= 0:
                continue
            views.append(
                _make_view(
                    view_id=f"{view_prefix}_{len(views):06d}",
                    view_type="atomic_full",
                    ctx_len=ctx_len,
                    atoms=[atom],
                    text=text,
                    token_len=token_len,
                    metadata={
                        "packing_policy": "none",
                        "source_atomic_token_len": int(atom["token_len"]),
                    },
                )
            )
            continue
        views.extend(
            _slice_long_atoms(
                [atom],
                view_prefix=view_prefix,
                ctx_len=ctx_len,
                token_counter=token_counter,
                token_slicer=token_slicer,
            )
        )

    selected = _select_unpacked_views(
        views,
        max_windows=max_windows,
        selection_policy=selection_policy,
    )
    omitted_windows = max(0, len(views) - len(selected))
    selected = _reindex_views(selected, view_prefix=view_prefix)
    return ViewBuildResult(
        views=selected,
        total_atoms=len(normalized),
        packed_atoms=0,
        sliced_atoms=len(long_atoms),
        omitted_windows=omitted_windows,
        summary={
            **_summarize_views(
                selected,
                total_atoms=len(normalized),
                packed_atoms=0,
                sliced_atoms=len(long_atoms),
                omitted_windows=omitted_windows,
                ctx_len=ctx_len,
                max_windows=max_windows,
            ),
            "unpacked": True,
            "unpacked_short_atoms": len(short_atoms),
            "candidate_views": len(views),
            "selection_policy": selection_policy,
        },
    )


def build_joint_multiscale_unpacked_calibration_views(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    scales: list[tuple[int, int | None]],
    token_counter: TokenCounter,
    token_slicer: TokenSlicer | None = None,
    selection_policy: str = "even_spread",
    dedupe_atomic_ids: bool = True,
    dedupe_text_hash: bool = True,
) -> ViewBuildResult:
    if not scales:
        raise ValueError("At least one scale is required.")
    if selection_policy not in {"even_spread", "source_order", "longest"}:
        raise ValueError(f"Unsupported selection_policy: {selection_policy!r}")

    normalized = [_normalize_atom(atom, token_counter=token_counter) for atom in atoms]
    selected: list[CalibrationView] = []
    used_atomic_ids: set[str] = set()
    used_text_hashes: set[str] = set()
    scale_summaries: dict[str, Any] = {}
    sliced_atomic_ids: set[str] = set()
    omitted_windows = 0

    for scale_index, (ctx_len, max_windows) in enumerate(scales):
        if ctx_len <= 0 or (max_windows is not None and max_windows < 0):
            raise ValueError(f"Invalid scale spec: {(ctx_len, max_windows)!r}")
        candidates = build_unpacked_calibration_views(
            normalized,
            view_prefix=f"{view_prefix}_ctx{ctx_len}",
            ctx_len=ctx_len,
            token_counter=token_counter,
            token_slicer=token_slicer,
            max_windows=None,
            selection_policy=selection_policy,
        ).views
        filtered: list[CalibrationView] = []
        for view in candidates:
            atomic_ids = set(view.atomic_ids)
            if dedupe_atomic_ids and atomic_ids & used_atomic_ids:
                continue
            if dedupe_text_hash and view.text_hash in used_text_hashes:
                continue
            filtered.append(view)

        scale_selected = _select_unpacked_views(
            filtered,
            max_windows=max_windows,
            selection_policy=selection_policy,
        )
        scale_sliced_atomic_ids = {
            atomic_id
            for view in scale_selected
            if view.view_type != "atomic_full"
            for atomic_id in view.atomic_ids
        }
        omitted_windows += max(0, len(filtered) - len(scale_selected))
        for view in scale_selected:
            used_atomic_ids.update(view.atomic_ids)
            used_text_hashes.add(view.text_hash)
            if view.view_type != "atomic_full":
                sliced_atomic_ids.update(view.atomic_ids)
            selected.append(
                _with_metadata(
                    view,
                    {
                        "joint_multiscale": True,
                        "scale_index": scale_index,
                        "scale_ctx_len": ctx_len,
                        "scale_requested_windows": max_windows,
                        "scale_selection_policy": selection_policy,
                    },
                )
            )

        scale_summaries[str(ctx_len)] = {
            **_summarize_views(
                scale_selected,
                total_atoms=len(normalized),
                packed_atoms=0,
                sliced_atoms=len(scale_sliced_atomic_ids),
                omitted_windows=max(0, len(filtered) - len(scale_selected)),
                ctx_len=ctx_len,
                max_windows=max_windows,
            ),
            "candidate_views": len(candidates),
            "available_after_dedupe": len(filtered),
        }

    selected = _reindex_views(selected, view_prefix=view_prefix)
    return ViewBuildResult(
        views=selected,
        total_atoms=len(normalized),
        packed_atoms=0,
        sliced_atoms=len(sliced_atomic_ids),
        omitted_windows=omitted_windows,
        summary={
            **_summarize_joint_views(
                selected,
                total_atoms=len(normalized),
                packed_atoms=0,
                sliced_atoms=len(sliced_atomic_ids),
                omitted_windows=omitted_windows,
                scales=scales,
            ),
            "joint_multiscale": True,
            "unpacked": True,
            "selection_policy": selection_policy,
            "dedupe_atomic_ids": dedupe_atomic_ids,
            "dedupe_text_hash": dedupe_text_hash,
            "scales": scale_summaries,
        },
    )


def build_joint_multiscale_packed_calibration_views(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    scales: list[tuple[int, int | None]],
    token_counter: TokenCounter,
    token_slicer: TokenSlicer | None = None,
    separator: str = "\n\n",
    selection_policy: str = "highest_fill",
    reuse_atoms_across_scales: bool = True,
) -> ViewBuildResult:
    if not scales:
        raise ValueError("At least one scale is required.")
    if selection_policy not in {"highest_fill", "packed_order"}:
        raise ValueError(f"Unsupported selection_policy: {selection_policy!r}")

    normalized = [_normalize_atom(atom, token_counter=token_counter) for atom in atoms]
    remaining_atoms = list(normalized)
    selected: list[CalibrationView] = []
    scale_summaries: dict[str, Any] = {}
    omitted_windows = 0
    packed_atoms = 0
    sliced_atomic_ids: set[str] = set()

    for scale_index, (ctx_len, max_windows) in enumerate(scales):
        if ctx_len <= 0 or (max_windows is not None and max_windows < 0):
            raise ValueError(f"Invalid scale spec: {(ctx_len, max_windows)!r}")
        scale_atoms = normalized if reuse_atoms_across_scales else remaining_atoms
        result = build_calibration_views(
            scale_atoms,
            view_prefix=f"{view_prefix}_ctx{ctx_len}",
            ctx_len=ctx_len,
            token_counter=token_counter,
            token_slicer=token_slicer,
            separator=separator,
            max_windows=max_windows,
            selection_policy=selection_policy,
        )
        scale_selected = result.views
        used_atomic_ids = {atomic_id for view in scale_selected for atomic_id in view.atomic_ids}
        if not reuse_atoms_across_scales:
            remaining_atoms = [
                atom for atom in remaining_atoms if str(atom.get("id")) not in used_atomic_ids
            ]
        packed_atoms += sum(
            int(view.metadata.get("atomic_count") or len(view.atomic_ids))
            for view in scale_selected
            if view.view_type == "packed"
        )
        sliced_atomic_ids.update(
            atomic_id
            for view in scale_selected
            if view.view_type != "packed"
            for atomic_id in view.atomic_ids
        )
        omitted_windows += result.omitted_windows
        for view in scale_selected:
            selected.append(
                _with_metadata(
                    view,
                    {
                        "joint_multiscale": True,
                        "scale_index": scale_index,
                        "scale_ctx_len": ctx_len,
                        "scale_requested_windows": max_windows,
                        "scale_selection_policy": selection_policy,
                        "reuse_atoms_across_scales": reuse_atoms_across_scales,
                    },
                )
            )
        scale_summaries[str(ctx_len)] = {
            **result.summary,
            "reuse_atoms_across_scales": reuse_atoms_across_scales,
        }
        if not reuse_atoms_across_scales:
            scale_summaries[str(ctx_len)]["remaining_atoms_after_scale"] = len(remaining_atoms)

    selected = _reindex_views(selected, view_prefix=view_prefix)
    total_atoms = len(normalized)
    return ViewBuildResult(
        views=selected,
        total_atoms=total_atoms,
        packed_atoms=packed_atoms,
        sliced_atoms=len(sliced_atomic_ids),
        omitted_windows=omitted_windows,
        summary={
            **_summarize_joint_views(
                selected,
                total_atoms=total_atoms,
                packed_atoms=packed_atoms,
                sliced_atoms=len(sliced_atomic_ids),
                omitted_windows=omitted_windows,
                scales=scales,
            ),
            "joint_multiscale": True,
            "packed": True,
            "separator": separator,
            "selection_policy": selection_policy,
            "reuse_atoms_across_scales": reuse_atoms_across_scales,
            "remaining_atoms": None if reuse_atoms_across_scales else len(remaining_atoms),
            "scales": scale_summaries,
        },
    )


def build_source_balanced_views(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    ctx_len: int,
    token_counter: TokenCounter,
    token_slicer: TokenSlicer | None = None,
    separator: str = "\n\n",
    max_windows: int | None = None,
    source_ratio: dict[str, float] | None = None,
) -> ViewBuildResult:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for atom in atoms:
        grouped.setdefault(str(atom.get("source") or "unknown"), []).append(atom)

    if not grouped:
        return ViewBuildResult(
            views=[],
            total_atoms=0,
            packed_atoms=0,
            sliced_atoms=0,
            omitted_windows=0,
            summary={},
        )

    ratios = source_ratio or {source: 1.0 for source in grouped}
    per_source_results: dict[str, ViewBuildResult] = {}
    for source, source_atoms in sorted(grouped.items()):
        per_source_results[source] = build_calibration_views(
            source_atoms,
            view_prefix=f"{view_prefix}_{source}",
            ctx_len=ctx_len,
            token_counter=token_counter,
            token_slicer=token_slicer,
            separator=separator,
            max_windows=None,
            selection_policy="highest_fill",
        )

    targets = _balanced_source_targets(
        {source: len(result.views) for source, result in per_source_results.items()},
        max_windows=max_windows,
        ratios=ratios,
    )

    selected: list[CalibrationView] = []
    omitted_windows = 0
    for source, result in per_source_results.items():
        target = targets.get(source, 0)
        selected.extend(result.views[:target])
        omitted_windows += max(0, len(result.views) - target)

    selected = sorted(
        selected,
        key=lambda view: (
            str(view.metadata.get("source_bucket") or _dominant_source(view)),
            -view.token_len,
            view.view_id,
        ),
    )
    selected = _reindex_views(selected, view_prefix=view_prefix)
    total_atoms = sum(result.total_atoms for result in per_source_results.values())
    packed_atoms = sum(result.packed_atoms for result in per_source_results.values())
    sliced_atoms = sum(result.sliced_atoms for result in per_source_results.values())
    return ViewBuildResult(
        views=selected,
        total_atoms=total_atoms,
        packed_atoms=packed_atoms,
        sliced_atoms=sliced_atoms,
        omitted_windows=omitted_windows,
        summary={
            **_summarize_views(
                selected,
                total_atoms=total_atoms,
                packed_atoms=packed_atoms,
                sliced_atoms=sliced_atoms,
                omitted_windows=omitted_windows,
                ctx_len=ctx_len,
                max_windows=max_windows,
            ),
            "source_balanced": True,
            "source_targets": targets,
            "source_available_windows": {
                source: len(result.views) for source, result in per_source_results.items()
            },
        },
    )


def _select_unpacked_views(
    views: list[CalibrationView],
    *,
    max_windows: int | None,
    selection_policy: str,
) -> list[CalibrationView]:
    if max_windows is None or len(views) <= max_windows:
        return list(views)
    if max_windows < 0:
        raise ValueError("max_windows must be non-negative.")
    if max_windows == 0:
        return []
    if selection_policy == "source_order":
        return list(views[:max_windows])
    if selection_policy == "longest":
        return [
            view
            for _, view in sorted(
                enumerate(views),
                key=lambda item: (-item[1].token_len, item[0]),
            )[:max_windows]
        ]
    if selection_policy != "even_spread":
        raise ValueError(f"Unsupported selection_policy: {selection_policy!r}")

    if max_windows == 1:
        return [views[len(views) // 2]]

    selected: list[CalibrationView] = []
    seen: set[int] = set()
    last = len(views) - 1
    for slot in range(max_windows):
        index = round(slot * last / (max_windows - 1))
        while index in seen and index < last:
            index += 1
        while index in seen and index > 0:
            index -= 1
        if index in seen:
            continue
        seen.add(index)
        selected.append(views[index])
    return selected


def _slice_long_atoms(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    ctx_len: int,
    token_counter: TokenCounter,
    token_slicer: TokenSlicer | None,
) -> list[CalibrationView]:
    if not atoms:
        return []
    if token_slicer is None:
        raise ValueError("token_slicer is required when an atomic sample exceeds ctx_len.")

    views: list[CalibrationView] = []
    for atom in atoms:
        token_len = int(atom["token_len"])
        starts = {
            "prefix": 0,
            "middle": max(0, (token_len - ctx_len) // 2),
            "suffix": max(0, token_len - ctx_len),
        }
        seen_starts: set[int] = set()
        for slice_kind, start in starts.items():
            if start in seen_starts:
                continue
            seen_starts.add(start)
            text = token_slicer(str(atom["text"]), start, start + ctx_len).strip()
            if not text:
                continue
            actual_tokens = token_counter(text)
            views.append(
                _make_view(
                    view_id=f"{view_prefix}_{len(views):06d}",
                    view_type=slice_kind,
                    ctx_len=ctx_len,
                    atoms=[atom],
                    text=text,
                    token_len=actual_tokens,
                    metadata={
                        "slice_kind": slice_kind,
                        "token_start": start,
                        "token_end": min(start + ctx_len, token_len),
                        "source_atomic_token_len": token_len,
                    },
                )
            )
    return views


def _pack_short_atoms(
    atoms: list[dict[str, Any]],
    *,
    view_prefix: str,
    ctx_len: int,
    token_counter: TokenCounter,
    separator: str,
) -> list[CalibrationView]:
    separator_tokens = max(1, token_counter(separator))
    bins: list[_PackBin] = []
    for atom in sorted(atoms, key=lambda item: int(item["token_len"]), reverse=True):
        token_len = int(atom["token_len"])
        placed = False
        for pack_bin in bins:
            extra_separator = separator_tokens if pack_bin.atoms else 0
            if pack_bin.estimated_tokens + extra_separator + token_len <= ctx_len:
                pack_bin.atoms.append(atom)
                pack_bin.estimated_tokens += extra_separator + token_len
                placed = True
                break
        if not placed:
            bins.append(_PackBin(atoms=[atom], estimated_tokens=token_len))

    views: list[CalibrationView] = []
    for pack_index, pack_bin in enumerate(bins):
        text = separator.join(str(atom["text"]).strip() for atom in pack_bin.atoms)
        token_len = token_counter(text)
        if token_len > ctx_len:
            for split_bin in _split_overfull_bin(
                pack_bin,
                ctx_len=ctx_len,
                token_counter=token_counter,
                separator=separator,
            ):
                views.append(
                    _make_packed_view(
                        view_prefix=view_prefix,
                        ctx_len=ctx_len,
                        token_counter=token_counter,
                        separator=separator,
                        pack_index=pack_index,
                        pack_bin=split_bin,
                    )
                )
            continue
        views.append(
            _make_view(
                view_id=f"{view_prefix}_{len(views):06d}",
                view_type="packed",
                ctx_len=ctx_len,
                atoms=pack_bin.atoms,
                text=text,
                token_len=token_len,
                metadata={
                    "pack_index": pack_index,
                    "packing_policy": "first_fit_decreasing",
                    "estimated_token_len": pack_bin.estimated_tokens,
                    "separator": separator,
                },
            )
        )
    return views


def _make_packed_view(
    *,
    view_prefix: str,
    ctx_len: int,
    token_counter: TokenCounter,
    separator: str,
    pack_index: int,
    pack_bin: _PackBin,
) -> CalibrationView:
    text = separator.join(str(atom["text"]).strip() for atom in pack_bin.atoms)
    return _make_view(
        view_id=f"{view_prefix}_overflow_{pack_index:06d}",
        view_type="packed",
        ctx_len=ctx_len,
        atoms=pack_bin.atoms,
        text=text,
        token_len=token_counter(text),
        metadata={
            "pack_index": pack_index,
            "packing_policy": "first_fit_decreasing",
            "estimated_token_len": pack_bin.estimated_tokens,
            "separator": separator,
            "repacked_after_exact_overflow": True,
        },
    )


def _split_overfull_bin(
    pack_bin: _PackBin,
    *,
    ctx_len: int,
    token_counter: TokenCounter,
    separator: str,
) -> list[_PackBin]:
    bins: list[_PackBin] = []
    for atom in pack_bin.atoms:
        placed = False
        for candidate_bin in bins:
            candidate_text = separator.join(
                [
                    *(str(item["text"]).strip() for item in candidate_bin.atoms),
                    str(atom["text"]).strip(),
                ]
            )
            if token_counter(candidate_text) <= ctx_len:
                candidate_bin.atoms.append(atom)
                candidate_bin.estimated_tokens = token_counter(candidate_text)
                placed = True
                break
        if not placed:
            bins.append(_PackBin(atoms=[atom], estimated_tokens=int(atom["token_len"])))
    return bins


def _make_view(
    *,
    view_id: str,
    view_type: str,
    ctx_len: int,
    atoms: list[dict[str, Any]],
    text: str,
    token_len: int,
    metadata: dict[str, Any],
) -> CalibrationView:
    source_counts = dict(Counter(str(atom.get("source") or "unknown") for atom in atoms))
    region_counts = dict(Counter(str(atom.get("region") or "unknown") for atom in atoms))
    return CalibrationView(
        view_id=view_id,
        view_type=view_type,
        ctx_len=ctx_len,
        atomic_ids=[str(atom["id"]) for atom in atoms],
        source_counts=source_counts,
        token_len=token_len,
        char_len=len(text),
        text_hash=hashlib.sha1(text.encode("utf-8")).hexdigest(),
        text=text,
        metadata={
            **metadata,
            "region_counts": region_counts,
            "fill_ratio": round(token_len / ctx_len, 6),
            "atomic_count": len(atoms),
        },
    )


def _with_metadata(view: CalibrationView, extra_metadata: dict[str, Any]) -> CalibrationView:
    payload = view.to_json_dict()
    payload["metadata"] = {**dict(payload.get("metadata") or {}), **extra_metadata}
    return CalibrationView(**payload)


def _normalize_atom(atom: dict[str, Any], *, token_counter: TokenCounter) -> dict[str, Any]:
    normalized = dict(atom)
    token_len = normalized.get("token_len")
    if token_len is None:
        token_len = token_counter(str(normalized["text"]))
    normalized["token_len"] = int(token_len)
    return normalized


def _reindex_views(
    views: list[CalibrationView],
    *,
    view_prefix: str,
) -> list[CalibrationView]:
    reindexed: list[CalibrationView] = []
    for index, view in enumerate(views):
        payload = view.to_json_dict()
        payload["view_id"] = f"{view_prefix}_{index:06d}"
        reindexed.append(CalibrationView(**payload))
    return reindexed


def _balanced_source_targets(
    available: dict[str, int],
    *,
    max_windows: int | None,
    ratios: dict[str, float],
) -> dict[str, int]:
    total_ratio = sum(max(float(ratios.get(source, 1.0)), 0.0) for source in available)
    if total_ratio <= 0:
        total_ratio = float(len(available))
        ratios = {source: 1.0 for source in available}

    max_scale = (
        float("inf")
        if max_windows is None
        else max_windows / max(total_ratio, 1e-12)
    )
    source_scale = min(
        available[source] / max(float(ratios.get(source, 1.0)), 1e-12)
        for source in available
    )
    scale = min(max_scale, source_scale)
    raw_targets = {
        source: min(
            float(available[source]),
            scale * max(float(ratios.get(source, 1.0)), 0.0),
        )
        for source in available
    }
    targets = {
        source: min(available[source], int(raw_targets[source]))
        for source in available
    }
    if max_windows is None:
        return targets

    budget = min(int(max_windows), sum(available.values()))
    remaining = max(0, budget - sum(targets.values()))
    fractional_order = sorted(
        available,
        key=lambda source: (-(raw_targets[source] - int(raw_targets[source])), source),
    )
    while remaining > 0:
        progressed = False
        for source in fractional_order:
            if targets[source] >= available[source]:
                continue
            targets[source] += 1
            remaining -= 1
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            break
    return targets


def _dominant_source(view: CalibrationView) -> str:
    if not view.source_counts:
        return "unknown"
    return max(view.source_counts.items(), key=lambda item: item[1])[0]


def _summarize_views(
    views: list[CalibrationView],
    *,
    total_atoms: int,
    packed_atoms: int,
    sliced_atoms: int,
    omitted_windows: int,
    ctx_len: int,
    max_windows: int | None,
) -> dict[str, Any]:
    token_lens = sorted(view.token_len for view in views)
    fill_ratios = [view.token_len / ctx_len for view in views] if views else []
    source_counts: Counter[str] = Counter()
    atomic_refs = 0
    for view in views:
        source_counts.update(view.source_counts)
        atomic_refs += len(view.atomic_ids)
    return {
        "view_count": len(views),
        "ctx_len": ctx_len,
        "max_windows": max_windows,
        "total_atoms": total_atoms,
        "packed_atoms": packed_atoms,
        "sliced_atoms": sliced_atoms,
        "omitted_windows": omitted_windows,
        "atomic_refs": atomic_refs,
        "source_counts": dict(sorted(source_counts.items())),
        "token_min": token_lens[0] if token_lens else 0,
        "token_p50": _percentile(token_lens, 50),
        "token_p90": _percentile(token_lens, 90),
        "token_max": token_lens[-1] if token_lens else 0,
        "fill_min": round(min(fill_ratios), 6) if fill_ratios else 0,
        "fill_p50": round(_percentile_float(fill_ratios, 50), 6),
        "fill_p90": round(_percentile_float(fill_ratios, 90), 6),
        "fill_below_0_85": sum(1 for ratio in fill_ratios if ratio < 0.85),
    }


def _summarize_joint_views(
    views: list[CalibrationView],
    *,
    total_atoms: int,
    packed_atoms: int,
    sliced_atoms: int,
    omitted_windows: int,
    scales: list[tuple[int, int | None]],
) -> dict[str, Any]:
    token_lens = sorted(view.token_len for view in views)
    fill_ratios = [view.token_len / max(view.ctx_len, 1) for view in views]
    source_counts: Counter[str] = Counter()
    scale_counts: Counter[str] = Counter()
    atomic_refs = 0
    for view in views:
        source_counts.update(view.source_counts)
        scale_counts[str(view.ctx_len)] += 1
        atomic_refs += len(view.atomic_ids)
    return {
        "view_count": len(views),
        "max_ctx_len": max(ctx_len for ctx_len, _ in scales),
        "scales_requested": {str(ctx_len): count for ctx_len, count in scales},
        "scale_counts": dict(sorted(scale_counts.items(), key=lambda item: int(item[0]))),
        "total_atoms": total_atoms,
        "packed_atoms": packed_atoms,
        "sliced_atoms": sliced_atoms,
        "omitted_windows": omitted_windows,
        "atomic_refs": atomic_refs,
        "source_counts": dict(sorted(source_counts.items())),
        "token_min": token_lens[0] if token_lens else 0,
        "token_p50": _percentile(token_lens, 50),
        "token_p90": _percentile(token_lens, 90),
        "token_max": token_lens[-1] if token_lens else 0,
        "fill_min": round(min(fill_ratios), 6) if fill_ratios else 0,
        "fill_p50": round(_percentile_float(fill_ratios, 50), 6),
        "fill_p90": round(_percentile_float(fill_ratios, 90), 6),
        "fill_below_0_85": sum(1 for ratio in fill_ratios if ratio < 0.85),
    }


def _percentile(values: list[int], percentile: int) -> int:
    if not values:
        return 0
    index = min(len(values) - 1, max(0, round((percentile / 100) * (len(values) - 1))))
    return values[index]


def _percentile_float(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = min(
        len(sorted_values) - 1,
        max(0, round((percentile / 100) * (len(sorted_values) - 1))),
    )
    return sorted_values[index]
