from __future__ import annotations

import csv
import heapq
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.datasets import load_token_batches
from pipeline.quantization.gptq import (
    _capture_decoder_inputs,
    _cleanup_memory,
    _forward_decoder_tail_loss,
    _labels_from_batch,
    _resolve_decoder_layers,
    _resolve_decoder_parent,
    _restore_model_use_cache,
    _set_model_use_cache,
)


DEFAULT_LAYERS = [0, 1, 8, 19, 22, 23, 33, 36, 41]
DEFAULT_MODULE_SUFFIXES = ["self_attn.q_proj", "self_attn.o_proj"]
PSIS_GOOD = 0.5
PSIS_USABLE = 0.7


def run_fisher_tail_diagnostics(
    *,
    model: Any,
    tokenizer: Any,
    processor: Any | None,
    config: dict[str, Any],
    device: str,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    import numpy as np
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(str(config.get("report_dir") or output_dir))
    report_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    batches, data_snapshot = load_token_batches(
        data_cfg=dict(config["data"]),
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    if not batches:
        raise ValueError("Fisher tail diagnostics got no calibration batches.")
    _write_json(output_dir / "data_snapshot.json", data_snapshot)
    if report_dir != output_dir:
        _write_json(report_dir / "data_snapshot.json", data_snapshot)

    layers_prefix, decoder_layers = _resolve_decoder_layers(model)
    decoder_parent = _resolve_decoder_parent(model, layers_prefix)
    requested_layers = _parse_int_list(config.get("layers"), default=DEFAULT_LAYERS)
    suffixes = _parse_str_list(config.get("module_suffixes"), default=DEFAULT_MODULE_SUFFIXES)
    selected_modules = _resolve_selected_modules(
        model=model,
        layers_prefix=layers_prefix,
        decoder_layers=decoder_layers,
        layer_indices=requested_layers,
        suffixes=suffixes,
    )
    if not selected_modules:
        raise ValueError("Fisher tail diagnostics selected no modules.")

    cache_device = str(config.get("cache_device") or "cpu")
    top_k = max(1, int(config.get("top_k") or 20))
    hist_bins = max(8, int(config.get("hist_bins") or 80))

    log.info(
        "fisher tail data: "
        f"{data_snapshot.get('actual_n_samples', len(batches))} samples, "
        f"{data_snapshot.get('seq_len')} seq_len, "
        f"{data_snapshot.get('total_token_count', 'unknown')} joined tokens"
    )
    log.info(
        "fisher tail modules: "
        f"{len(selected_modules)} modules across layers {requested_layers}"
    )

    previous_use_cache = _set_model_use_cache(model, False)
    try:
        layer_samples = _capture_decoder_inputs(
            model=model,
            decoder_parent=decoder_parent,
            first_layer=decoder_layers[0],
            calibration_batches=batches,
            device=device,
            cache_device=cache_device,
        )
    finally:
        _restore_model_use_cache(model, previous_use_cache)

    weights_by_name: dict[str, list[np.ndarray]] = {name: [] for name in selected_modules}
    true_scalar_chunks: list[np.ndarray] = []
    top_heaps: dict[str, list[tuple[float, int, dict[str, Any]]]] = {
        name: [] for name in selected_modules
    }
    top_heaps["empirical_global"] = []
    top_heaps["true_scalar"] = []
    heap_counter = 0
    output_by_name: dict[str, torch.Tensor] = {}
    handles = []
    parameter_requires_grad = [(param, bool(param.requires_grad)) for param in model.parameters()]
    model.requires_grad_(False)

    def _make_output_hook(module_name: str):
        def _hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if not isinstance(output, torch.Tensor) or not torch.is_floating_point(output):
                return output
            tracked = output
            if not tracked.requires_grad:
                tracked = output.detach().requires_grad_(True)
            tracked.retain_grad()
            output_by_name[module_name] = tracked
            return tracked

        return _hook

    for name, module in selected_modules.items():
        handles.append(module.register_forward_hook(_make_output_hook(name)))

    try:
        previous_use_cache = _set_model_use_cache(model, False)
        try:
            iterator = log.progress(
                enumerate(zip(layer_samples, batches)),
                "fisher tail backward passes",
                total=len(batches),
            )
            with torch.enable_grad():
                for sample_index, (sample, batch) in iterator:
                    output_by_name.clear()
                    labels = _labels_from_batch(batch, device=device)
                    valid_mask = _next_token_valid_mask(labels).detach().cpu()
                    input_ids = batch["input_ids"].detach().cpu()
                    true_scalar_sink: dict[str, torch.Tensor] = {}
                    model.zero_grad(set_to_none=True)
                    loss = _forward_decoder_tail_loss(
                        model=model,
                        decoder_parent=decoder_parent,
                        layers=decoder_layers,
                        start_layer_index=0,
                        sample=sample,
                        labels=labels,
                        device=device,
                        loss_reduction="sum",
                        true_scalar_sink=true_scalar_sink,
                    )
                    loss.backward()

                    true_weights = true_scalar_sink.get("value")
                    if true_weights is None:
                        raise RuntimeError("Fisher tail diagnostics did not collect true scalar weights.")
                    true_array = _valid_weight_array(true_weights, valid_mask)
                    true_scalar_chunks.append(true_array)
                    heap_counter = _update_top_heap(
                        heap=top_heaps["true_scalar"],
                        counter=heap_counter,
                        weights=true_weights.detach().float().cpu(),
                        valid_mask=valid_mask,
                        input_ids=input_ids,
                        tokenizer=tokenizer,
                        sample_index=sample_index,
                        kind="true_scalar",
                        module_name="true_scalar",
                        layer=None,
                        suffix=None,
                        top_k=top_k,
                    )

                    for name, module in selected_modules.items():
                        output = output_by_name.get(name)
                        if output is None or output.grad is None:
                            raise RuntimeError(
                                f"Fisher tail diagnostics did not collect output grad for {name}."
                            )
                        grad = output.grad.detach().reshape(-1, output.grad.shape[-1])
                        token_weights = grad.square().sum(dim=1) / max(int(grad.shape[-1]), 1)
                        weights_by_name[name].append(_valid_weight_array(token_weights, valid_mask))
                        module_meta = _module_meta(name, layers_prefix)
                        heap_counter = _update_top_heap(
                            heap=top_heaps[name],
                            counter=heap_counter,
                            weights=token_weights.detach().float().cpu(),
                            valid_mask=valid_mask,
                            input_ids=input_ids,
                            tokenizer=tokenizer,
                            sample_index=sample_index,
                            kind="empirical_output_grad",
                            module_name=name,
                            layer=module_meta["layer"],
                            suffix=module_meta["suffix"],
                            top_k=top_k,
                        )
                        heap_counter = _update_top_heap(
                            heap=top_heaps["empirical_global"],
                            counter=heap_counter,
                            weights=token_weights.detach().float().cpu(),
                            valid_mask=valid_mask,
                            input_ids=input_ids,
                            tokenizer=tokenizer,
                            sample_index=sample_index,
                            kind="empirical_global",
                            module_name=name,
                            layer=module_meta["layer"],
                            suffix=module_meta["suffix"],
                            top_k=top_k,
                        )
                    del loss, labels, true_scalar_sink
                    _cleanup_memory()
        finally:
            _restore_model_use_cache(model, previous_use_cache)
    finally:
        for handle in handles:
            handle.remove()
        for param, requires_grad in parameter_requires_grad:
            param.requires_grad_(requires_grad)

    rows: list[dict[str, Any]] = []
    psis_rows: list[dict[str, Any]] = []
    empirical_arrays: dict[str, np.ndarray] = {}
    true_scalar = _concat_arrays(true_scalar_chunks)
    true_summary = _summarize_weight_array(
        name="true_scalar",
        kind="true_scalar",
        weights=true_scalar,
    )
    rows.append(true_summary)
    psis_rows.append(_psis_row(true_summary))

    for name in selected_modules:
        weights = _concat_arrays(weights_by_name[name])
        empirical_arrays[name] = weights
        meta = _module_meta(name, layers_prefix)
        summary = _summarize_weight_array(
            name=name,
            kind="empirical_output_grad",
            weights=weights,
            layer=meta["layer"],
            suffix=meta["suffix"],
        )
        rows.append(summary)
        psis_rows.append(_psis_row(summary))

    weights_summary_path = report_dir / "weights_summary.csv"
    psis_summary_path = report_dir / "psis_summary.csv"
    top20_tokens_path = report_dir / "top20_tokens.csv"
    report_path = report_dir / "fisher_tail_report.md"
    hist_log_g2_svg = report_dir / "hist_log_g2.svg"
    hist_true_svg = report_dir / "hist_true_scalar.svg"

    _write_csv(weights_summary_path, rows)
    _write_csv(psis_summary_path, psis_rows)
    _write_csv(top20_tokens_path, _top_rows_from_heaps(top_heaps, top_k=top_k))
    _write_svg_histograms(
        hist_log_g2_svg,
        [(name, weights) for name, weights in empirical_arrays.items()],
        title="Empirical Fisher log ||g_t||^2 / d_out",
        bins=hist_bins,
    )
    _write_svg_histograms(
        hist_true_svg,
        [("true_scalar", true_scalar)],
        title="True scalar Fisher log(1 - sum p_t^2)",
        bins=hist_bins,
    )
    hist_log_g2_png = _try_write_png_histograms(
        report_dir / "hist_log_g2.png",
        [(name, weights) for name, weights in empirical_arrays.items()],
        title="Empirical Fisher log ||g_t||^2 / d_out",
        bins=hist_bins,
        enabled=bool(config.get("plot_png", True)),
    )
    hist_true_png = _try_write_png_histograms(
        report_dir / "hist_true_scalar.png",
        [("true_scalar", true_scalar)],
        title="True scalar Fisher log(1 - sum p_t^2)",
        bins=hist_bins,
        enabled=bool(config.get("plot_png", True)),
    )
    _write_report(
        report_path,
        rows=rows,
        psis_rows=psis_rows,
        top_rows=_top_rows_from_heaps(top_heaps, top_k=top_k),
        data_snapshot=data_snapshot,
        requested_layers=requested_layers,
        suffixes=suffixes,
        artifacts={
            "weights_summary": weights_summary_path.name,
            "psis_summary": psis_summary_path.name,
            "top20_tokens": top20_tokens_path.name,
            "hist_log_g2_svg": hist_log_g2_svg.name,
            "hist_true_scalar_svg": hist_true_svg.name,
            "hist_log_g2_png": hist_log_g2_png.name if hist_log_g2_png is not None else None,
            "hist_true_scalar_png": hist_true_png.name if hist_true_png is not None else None,
        },
    )

    empirical_rows = [row for row in rows if row["kind"] == "empirical_output_grad"]
    max_pareto_k = _nanmax([row["pareto_k"] for row in empirical_rows])
    min_neff_ratio = _nanmin([row["neff_ratio"] for row in empirical_rows])

    return {
        "metrics": {
            "fisher_tail_samples": float(len(batches)),
            "fisher_tail_modules": float(len(selected_modules)),
            "fisher_tail_tokens": float(max(row["n"] for row in rows) if rows else 0),
            "fisher_tail_max_pareto_k": float(max_pareto_k),
            "fisher_tail_min_neff_ratio": float(min_neff_ratio),
        },
        "artifacts": {
            "report_dir": str(report_dir),
            "report": str(report_path),
            "weights_summary": str(weights_summary_path),
            "psis_summary": str(psis_summary_path),
            "top20_tokens": str(top20_tokens_path),
            "hist_log_g2_svg": str(hist_log_g2_svg),
            "hist_true_scalar_svg": str(hist_true_svg),
            "hist_log_g2_png": str(hist_log_g2_png) if hist_log_g2_png is not None else None,
            "hist_true_scalar_png": str(hist_true_png) if hist_true_png is not None else None,
        },
    }


def _resolve_selected_modules(
    *,
    model: Any,
    layers_prefix: str,
    decoder_layers: list[Any],
    layer_indices: list[int],
    suffixes: list[str],
) -> dict[str, Any]:
    import torch

    modules = dict(model.named_modules())
    selected: dict[str, Any] = {}
    for layer_index in layer_indices:
        if layer_index < 0 or layer_index >= len(decoder_layers):
            raise ValueError(
                f"Requested layer {layer_index} but model has {len(decoder_layers)} decoder layers."
            )
        for suffix in suffixes:
            name = f"{layers_prefix}.{layer_index}.{suffix}"
            module = modules.get(name)
            if module is None:
                raise AttributeError(f"Could not find requested Fisher module: {name}")
            if not isinstance(module, torch.nn.Linear):
                raise TypeError(
                    f"Fisher tail diagnostics expected torch.nn.Linear at {name}, "
                    f"got {type(module).__name__}."
                )
            selected[name] = module
    return selected


def _parse_int_list(value: Any, *, default: list[int]) -> list[int]:
    if value is None:
        return list(default)
    return [int(item) for item in value]


def _parse_str_list(value: Any, *, default: list[str]) -> list[str]:
    if value is None:
        return list(default)
    return [str(item) for item in value]


def _next_token_valid_mask(labels: Any) -> Any:
    import torch

    if labels.ndim < 2:
        valid = labels != -100
        if valid.numel() > 0:
            valid[-1] = False
        return valid.reshape(-1)
    valid = torch.zeros_like(labels, dtype=torch.bool)
    if labels.shape[-1] > 1:
        valid[..., :-1] = (labels[..., :-1] != -100) & (labels[..., 1:] != -100)
    return valid.reshape(-1)


def _valid_weight_array(weights: Any, valid_mask: Any) -> Any:
    import numpy as np

    flat = weights.detach().float().cpu().reshape(-1)
    valid = valid_mask.reshape(-1)
    if flat.numel() != valid.numel():
        limit = min(int(flat.numel()), int(valid.numel()))
        flat = flat[:limit]
        valid = valid[:limit]
    return flat[valid].numpy().astype(np.float64, copy=False)


def _concat_arrays(chunks: list[Any]) -> Any:
    import numpy as np

    if not chunks:
        return np.asarray([], dtype=np.float64)
    chunks = [chunk for chunk in chunks if int(chunk.size) > 0]
    if not chunks:
        return np.asarray([], dtype=np.float64)
    return np.concatenate(chunks).astype(np.float64, copy=False)


def _summarize_weight_array(
    *,
    name: str,
    kind: str,
    weights: Any,
    layer: int | None = None,
    suffix: str | None = None,
) -> dict[str, Any]:
    import numpy as np

    finite = weights[np.isfinite(weights)]
    positive = finite[finite > 0]
    n = int(finite.size)
    positive_n = int(positive.size)
    sum_w = float(finite.sum()) if n else 0.0
    sum_w2 = float(np.square(finite).sum()) if n else 0.0
    neff = float((sum_w * sum_w) / sum_w2) if sum_w2 > 0 else 0.0
    top = np.sort(finite)[::-1] if n else finite
    top1_share = float(top[0] / sum_w) if n and sum_w > 0 else float("nan")
    top20_share = float(top[:20].sum() / sum_w) if n and sum_w > 0 else float("nan")
    pareto = _psis_diagnostic(positive)
    log_values = np.log(np.maximum(positive, np.finfo(np.float64).tiny))

    row = {
        "kind": kind,
        "name": name,
        "layer": "" if layer is None else int(layer),
        "suffix": "" if suffix is None else suffix,
        "n": n,
        "positive_n": positive_n,
        "sum": sum_w,
        "mean": float(finite.mean()) if n else float("nan"),
        "std": float(finite.std()) if n else float("nan"),
        "min": float(finite.min()) if n else float("nan"),
        "p50": _percentile(finite, 50),
        "p90": _percentile(finite, 90),
        "p99": _percentile(finite, 99),
        "max": float(finite.max()) if n else float("nan"),
        "log_p50": _percentile(log_values, 50),
        "log_p90": _percentile(log_values, 90),
        "log_p99": _percentile(log_values, 99),
        "log_max": float(log_values.max()) if positive_n else float("nan"),
        "neff": neff,
        "neff_ratio": neff / max(float(n), 1.0),
        "top1_weight_share": top1_share,
        "top20_weight_share": top20_share,
        "tail_m": pareto["tail_m"],
        "pareto_k": pareto["pareto_k"],
        "pareto_method": pareto["pareto_method"],
        "psis_status": _psis_status(pareto["pareto_k"]),
    }
    return row


def _psis_diagnostic(positive_weights: Any) -> dict[str, Any]:
    import numpy as np

    n = int(positive_weights.size)
    tail_m = int(min(0.2 * n, 3.0 * math.sqrt(n))) if n else 0
    if n < 8 or tail_m < 4:
        return {"tail_m": tail_m, "pareto_k": float("nan"), "pareto_method": "insufficient_tail"}

    log_weights = np.log(np.maximum(positive_weights.astype(np.float64), np.finfo(np.float64).tiny))
    try:
        import arviz as az  # type: ignore

        _smoothed, khat = az.psislw(log_weights)
        khat_array = np.asarray(khat, dtype=np.float64).reshape(-1)
        if khat_array.size:
            return {
                "tail_m": tail_m,
                "pareto_k": float(khat_array[0]),
                "pareto_method": "arviz.psislw",
            }
    except Exception:
        pass

    tail = np.partition(positive_weights.astype(np.float64), -tail_m)[-tail_m:]
    threshold = float(tail.min())
    excess = tail - threshold
    excess = excess[excess > 0]
    if int(excess.size) < 4:
        return {"tail_m": tail_m, "pareto_k": float("nan"), "pareto_method": "flat_tail"}
    try:
        from scipy.stats import genpareto  # type: ignore

        shape, _loc, _scale = genpareto.fit(excess, floc=0)
        return {"tail_m": tail_m, "pareto_k": float(shape), "pareto_method": "scipy.genpareto"}
    except Exception:
        return {"tail_m": tail_m, "pareto_k": float("nan"), "pareto_method": "unavailable"}


def _psis_status(khat: Any) -> str:
    try:
        value = float(khat)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(value):
        return "unknown"
    if value < PSIS_GOOD:
        return "good"
    if value < PSIS_USABLE:
        return "usable"
    return "broken_or_heavy_tail"


def _percentile(values: Any, q: float) -> float:
    import numpy as np

    if int(values.size) == 0:
        return float("nan")
    return float(np.percentile(values, q))


def _module_meta(name: str, layers_prefix: str) -> dict[str, Any]:
    rest = name.removeprefix(layers_prefix + ".")
    if rest == name:
        return {"layer": None, "suffix": name}
    parts = rest.split(".", 1)
    if len(parts) != 2:
        return {"layer": None, "suffix": rest}
    try:
        layer = int(parts[0])
    except ValueError:
        layer = None
    return {"layer": layer, "suffix": parts[1]}


def _update_top_heap(
    *,
    heap: list[tuple[float, int, dict[str, Any]]],
    counter: int,
    weights: Any,
    valid_mask: Any,
    input_ids: Any,
    tokenizer: Any,
    sample_index: int,
    kind: str,
    module_name: str,
    layer: int | None,
    suffix: str | None,
    top_k: int,
) -> int:
    import torch

    flat_weights = weights.reshape(-1)
    valid = valid_mask.reshape(-1)
    if int(flat_weights.numel()) != int(valid.numel()):
        limit = min(int(flat_weights.numel()), int(valid.numel()))
        flat_weights = flat_weights[:limit]
        valid = valid[:limit]
    valid_positions = torch.nonzero(valid, as_tuple=False).reshape(-1)
    if int(valid_positions.numel()) == 0:
        return counter
    valid_weights = flat_weights[valid_positions]
    k = min(top_k, int(valid_weights.numel()))
    values, local_indices = torch.topk(valid_weights, k=k, largest=True, sorted=False)
    positions = valid_positions[local_indices]
    for value, flat_position in zip(values.tolist(), positions.tolist(), strict=False):
        weight = float(value)
        if not math.isfinite(weight):
            continue
        record = _token_record(
            weight=weight,
            sample_index=sample_index,
            flat_position=int(flat_position),
            input_ids=input_ids,
            tokenizer=tokenizer,
            kind=kind,
            module_name=module_name,
            layer=layer,
            suffix=suffix,
        )
        counter += 1
        item = (weight, counter, record)
        if len(heap) < top_k:
            heapq.heappush(heap, item)
        elif weight > heap[0][0]:
            heapq.heapreplace(heap, item)
    return counter


def _token_record(
    *,
    weight: float,
    sample_index: int,
    flat_position: int,
    input_ids: Any,
    tokenizer: Any,
    kind: str,
    module_name: str,
    layer: int | None,
    suffix: str | None,
) -> dict[str, Any]:
    ids = input_ids.reshape(input_ids.shape[0], -1)
    seq_len = int(ids.shape[1])
    seq_index = int(flat_position // max(seq_len, 1))
    position = int(flat_position % max(seq_len, 1))
    seq_index = min(seq_index, int(ids.shape[0]) - 1)
    row = ids[seq_index]
    current_token_id = int(row[position].item())
    target_token_id = int(row[position + 1].item()) if position + 1 < seq_len else None
    prev_ids = row[max(0, position - 16) : position].tolist()
    next_ids = row[position + 1 : min(seq_len, position + 17)].tolist()
    return {
        "kind": kind,
        "module_name": module_name,
        "layer": "" if layer is None else int(layer),
        "suffix": "" if suffix is None else suffix,
        "weight": weight,
        "log_weight": math.log(max(weight, 1.0e-300)),
        "sample_index": sample_index,
        "sequence_index": seq_index,
        "position": position,
        "flat_position": flat_position,
        "current_token_id": current_token_id,
        "current_token_text": _decode_ids(tokenizer, [current_token_id]),
        "target_token_id": "" if target_token_id is None else target_token_id,
        "target_token_text": "" if target_token_id is None else _decode_ids(tokenizer, [target_token_id]),
        "prev_16_tokens": _decode_ids(tokenizer, prev_ids),
        "next_16_tokens": _decode_ids(tokenizer, next_ids),
    }


def _decode_ids(tokenizer: Any, ids: list[int]) -> str:
    if not ids:
        return ""
    try:
        return str(tokenizer.decode(ids))
    except Exception:
        return " ".join(str(item) for item in ids)


def _top_rows_from_heaps(
    top_heaps: dict[str, list[tuple[float, int, dict[str, Any]]]],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in sorted(top_heaps):
        records = [item[2] for item in sorted(top_heaps[name], reverse=True)]
        for rank, record in enumerate(records[:top_k], 1):
            rows.append({"rank": rank, **record})
    return rows


def _psis_row(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": summary["kind"],
        "name": summary["name"],
        "layer": summary["layer"],
        "suffix": summary["suffix"],
        "n": summary["n"],
        "positive_n": summary["positive_n"],
        "neff": summary["neff"],
        "neff_ratio": summary["neff_ratio"],
        "tail_m": summary["tail_m"],
        "pareto_k": summary["pareto_k"],
        "pareto_method": summary["pareto_method"],
        "psis_status": summary["psis_status"],
        "top1_weight_share": summary["top1_weight_share"],
        "top20_weight_share": summary["top20_weight_share"],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_svg_histograms(
    path: Path,
    panels: list[tuple[str, Any]],
    *,
    title: str,
    bins: int,
) -> None:
    import numpy as np

    prepared: list[tuple[str, Any, Any]] = []
    for name, weights in panels:
        positive = weights[np.isfinite(weights) & (weights > 0)]
        if int(positive.size) == 0:
            continue
        logs = np.log(np.maximum(positive, np.finfo(np.float64).tiny))
        counts, edges = np.histogram(logs, bins=bins)
        prepared.append((name, counts, edges))
    if not prepared:
        path.write_text("<svg xmlns=\"http://www.w3.org/2000/svg\" />\n", encoding="utf-8")
        return

    panel_w = 360
    panel_h = 190
    plot_x = 46
    plot_y = 38
    plot_w = 292
    plot_h = 112
    cols = 3 if len(prepared) > 1 else 1
    rows = int(math.ceil(len(prepared) / cols))
    width = cols * panel_w
    height = 64 + rows * panel_h
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="20" y="34" font-family="sans-serif" font-size="22" '
        f'font-weight="700">{html.escape(title)}</text>',
    ]
    for idx, (name, counts, edges) in enumerate(prepared):
        col = idx % cols
        row = idx // cols
        x0 = col * panel_w
        y0 = 54 + row * panel_h
        max_count = max(int(counts.max()), 1)
        parts.append(
            f'<text x="{x0 + 16}" y="{y0 + 20}" font-family="sans-serif" '
            f'font-size="13" font-weight="700">{html.escape(name)}</text>'
        )
        parts.append(
            f'<rect x="{x0 + plot_x}" y="{y0 + plot_y}" width="{plot_w}" height="{plot_h}" '
            f'fill="#f7f7f7" stroke="#d0d0d0"/>'
        )
        bar_w = plot_w / max(len(counts), 1)
        for bin_index, count in enumerate(counts):
            bar_h = plot_h * (float(count) / max_count)
            bx = x0 + plot_x + bin_index * bar_w
            by = y0 + plot_y + plot_h - bar_h
            parts.append(
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{max(bar_w - 1.0, 0.5):.2f}" '
                f'height="{bar_h:.2f}" fill="#3465a4"/>'
            )
        parts.append(
            f'<text x="{x0 + plot_x}" y="{y0 + plot_y + plot_h + 18}" '
            f'font-family="monospace" font-size="10">{edges[0]:.2f}</text>'
        )
        parts.append(
            f'<text x="{x0 + plot_x + plot_w - 58}" y="{y0 + plot_y + plot_h + 18}" '
            f'font-family="monospace" font-size="10">{edges[-1]:.2f}</text>'
        )
        parts.append(
            f'<text x="{x0 + plot_x}" y="{y0 + plot_y + plot_h + 34}" '
            f'font-family="sans-serif" font-size="10">max bin {max_count}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _try_write_png_histograms(
    path: Path,
    panels: list[tuple[str, Any]],
    *,
    title: str,
    bins: int,
    enabled: bool,
) -> Path | None:
    if not enabled:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None

    prepared: list[tuple[str, Any]] = []
    for name, weights in panels:
        positive = weights[np.isfinite(weights) & (weights > 0)]
        if int(positive.size) == 0:
            continue
        prepared.append((name, np.log(np.maximum(positive, np.finfo(np.float64).tiny))))
    if not prepared:
        return None
    cols = 3 if len(prepared) > 1 else 1
    rows = int(math.ceil(len(prepared) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 2.35), squeeze=False)
    fig.suptitle(title)
    flat_axes = [axis for row_axes in axes for axis in row_axes]
    for axis, (name, logs) in zip(flat_axes, prepared, strict=False):
        axis.hist(logs, bins=bins, color="#3465a4", alpha=0.9)
        axis.set_title(name, fontsize=8)
        axis.tick_params(axis="both", labelsize=7)
    for axis in flat_axes[len(prepared) :]:
        axis.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _write_report(
    path: Path,
    *,
    rows: list[dict[str, Any]],
    psis_rows: list[dict[str, Any]],
    top_rows: list[dict[str, Any]],
    data_snapshot: dict[str, Any],
    requested_layers: list[int],
    suffixes: list[str],
    artifacts: dict[str, Any],
) -> None:
    empirical = [row for row in psis_rows if row["kind"] == "empirical_output_grad"]
    worst = sorted(
        empirical,
        key=lambda row: float(row["pareto_k"]) if _is_finite(row["pareto_k"]) else -float("inf"),
        reverse=True,
    )[:8]
    low_neff = sorted(
        empirical,
        key=lambda row: float(row["neff_ratio"]) if _is_finite(row["neff_ratio"]) else float("inf"),
    )[:8]
    lines = [
        "# Fisher Tail Diagnostics",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Setup",
        "",
        f"- Dataset: `{data_snapshot.get('dataset')}` / `{data_snapshot.get('sample_mode')}`",
        f"- Actual samples: `{data_snapshot.get('actual_n_samples')}`",
        f"- Seq len: `{data_snapshot.get('seq_len')}`",
        f"- Total joined tokens: `{data_snapshot.get('total_token_count', 'unknown')}`",
        f"- Available chunks: `{data_snapshot.get('available_chunks', 'unknown')}`",
        f"- Layers: `{requested_layers}`",
        f"- Module suffixes: `{suffixes}`",
        "",
        "Empirical weights are `||grad_t(module_output)||^2 / d_out` per valid next-token position. "
        "The true-scalar control is `1 - sum_vocab p_t^2` at the same positions.",
        "",
        "PSIS interpretation: `k < 0.5` good, `0.5 <= k < 0.7` usable, `k >= 0.7` heavy-tail risk.",
        "",
        "## Artifacts",
        "",
    ]
    for key, value in artifacts.items():
        if value is not None:
            lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Worst PSIS k", "", _markdown_table(worst, _compact_psis_columns())])
    lines.extend(["", "## Lowest N_eff", "", _markdown_table(low_neff, _compact_psis_columns())])
    lines.extend(
        [
            "",
            "## True Scalar Summary",
            "",
            _markdown_table([row for row in rows if row["kind"] == "true_scalar"], _summary_columns()),
            "",
            "## Top Empirical Tokens",
            "",
            _markdown_table(
                [row for row in top_rows if row["kind"] == "empirical_global"][:20],
                [
                    "rank",
                    "module_name",
                    "weight",
                    "log_weight",
                    "sample_index",
                    "position",
                    "current_token_text",
                    "target_token_text",
                ],
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compact_psis_columns() -> list[str]:
    return [
        "name",
        "n",
        "neff_ratio",
        "pareto_k",
        "psis_status",
        "top1_weight_share",
        "top20_weight_share",
    ]


def _summary_columns() -> list[str]:
    return ["name", "n", "mean", "p50", "p90", "p99", "max", "neff_ratio", "pareto_k"]


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = [_format_md_value(row.get(column)) for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _format_md_value(value: Any) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan"
        if abs(value) >= 1000 or (abs(value) < 0.001 and value != 0):
            return f"{value:.4e}"
        return f"{value:.4f}"
    text = str(value).replace("\n", "\\n").replace("|", "\\|")
    if len(text) > 48:
        text = text[:45] + "..."
    return text


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _nanmax(values: list[Any]) -> float:
    finite = [float(value) for value in values if _is_finite(value)]
    return max(finite) if finite else float("nan")


def _nanmin(values: list[Any]) -> float:
    finite = [float(value) for value in values if _is_finite(value)]
    return min(finite) if finite else float("nan")
