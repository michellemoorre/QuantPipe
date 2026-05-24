from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from collections import defaultdict
from pathlib import Path
from typing import Any

import pipeline.logging as log
from pipeline.evaluation.perplexity import _model_supports_argument


DEFAULT_STOP_TOKENS = ("<end_of_turn>", "<turn|>", "<eos>")
LCP_THRESHOLDS = (1, 4, 8, 16, 32, 64)
MARGIN_THRESHOLDS = (0.5, 1.0, 2.0)
EPS = 1e-30
DEFAULT_PROMPT_DIR = "/workspace/misc/gemma4_dist_proxy"
DEFAULT_E2B_PROMPT_DIR = "/workspace/logs/calibration-data/gemma4_e2b_data_v2/dist_proxy"
DEFAULT_TEACHER_CACHE_DIR = f"{DEFAULT_PROMPT_DIR}/teacher_cache"
TEACHER_CACHE_SCHEMA_VERSION = 1
DIST_PROXY_PROFILES: dict[str, dict[str, Any]] = {
    "ultrafast": {
        "prompt_set": "ultrafast",
        "path_length": 16,
        "top_k": 32,
        "compute_lcp": False,
    },
    "fast": {
        "prompt_set": "fast",
        "path_length": 32,
        "top_k": 64,
        "compute_lcp": True,
    },
    "standard": {
        "prompt_set": "standard",
        "path_length": 64,
        "top_k": 64,
        "compute_lcp": True,
    },
    "light": {
        "prompt_set": "standard",
        "path_length": 64,
        "top_k": 64,
        "compute_lcp": False,
    },
    "e2b_smoke": {
        "prompt_dir": DEFAULT_E2B_PROMPT_DIR,
        "prompt_set": "smoke",
        "path_length": 64,
        "top_k": 64,
        "compute_lcp": False,
    },
    "e2b_standard": {
        "prompt_dir": DEFAULT_E2B_PROMPT_DIR,
        "prompt_set": "standard",
        "path_length": 64,
        "top_k": 64,
        "compute_lcp": False,
    },
    "e2b_prod": {
        "prompt_dir": DEFAULT_E2B_PROMPT_DIR,
        "prompt_set": "prod",
        "path_length": 64,
        "top_k": 64,
        "compute_lcp": True,
    },
    "e2b_rco_train": {
        "prompt_dir": DEFAULT_E2B_PROMPT_DIR,
        "prompt_set": "rco_train",
        "path_length": 64,
        "top_k": 64,
        "compute_lcp": False,
    },
    "e2b_rco_heldout": {
        "prompt_dir": DEFAULT_E2B_PROMPT_DIR,
        "prompt_set": "rco_heldout",
        "path_length": 64,
        "top_k": 64,
        "compute_lcp": False,
    },
}
HEADLINE_PROXY_METRICS = (
    "kl_mean",
    "kl_p95",
    "ear_mean",
    "top1_agree",
    "confident_flip_rate",
    "bf16_path_nll_gap",
    "lcp_mean",
)


def run_distribution_proxy_eval(
    *,
    candidate_model: Any,
    tokenizer: Any,
    processor: Any | None,
    config: dict[str, Any],
    device: str,
    seed: int,
) -> dict[str, Any]:
    try:
        import torch
        import transformers
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "torch, transformers, and huggingface_hub are required for distribution_proxy eval."
        ) from exc
    from pipeline.steps.load import (
        _describe_model_loader_class,
        _describe_token_source,
        _load_hf_model,
        _resolve_hf_tokens,
        _resolve_model_loader_class,
    )

    config = resolve_distribution_proxy_config(config)
    teacher_cfg = dict(config["teacher"])
    teacher_hf_id = teacher_cfg["hf_id"]
    teacher_dtype_name = str(teacher_cfg.get("dtype", config.get("dtype", "bfloat16")))
    teacher_device = str(teacher_cfg.get("device", device))
    data_cfg = dict(config["data"])
    generation_cfg = dict(config.get("generation") or {})
    metric_cfg = dict(config.get("metrics") or {})
    top_k = int(metric_cfg["top_k"])
    compute_lcp = bool(metric_cfg["compute_lcp"])
    path_length = int(generation_cfg["path_length"])
    if top_k <= 0:
        raise ValueError("distribution_proxy top_k must be positive.")
    if path_length <= 0:
        raise ValueError("distribution_proxy path_length must be positive.")

    prompt_records, data_snapshot = load_distribution_prompt_records(
        data_cfg=data_cfg,
        tokenizer=tokenizer,
        processor=processor,
        seed=seed,
    )
    stop_token_ids = _resolve_stop_token_ids(tokenizer=tokenizer, generation_cfg=generation_cfg)
    teacher_cache_cfg = _resolve_teacher_cache_config(config.get("teacher_cache"))
    teacher_cache_key = _teacher_cache_key(
        teacher_cfg=teacher_cfg,
        teacher_dtype_name=teacher_dtype_name,
        prompt_records=prompt_records,
        top_k=top_k,
        path_length=path_length,
        stop_token_ids=stop_token_ids,
    )
    teacher_cache_path = _teacher_cache_path(
        cache_cfg=teacher_cache_cfg,
        cache_key=teacher_cache_key,
    )
    teacher_cache_payload = (
        _load_teacher_cache(path=teacher_cache_path, cache_key=teacher_cache_key)
        if teacher_cache_path is not None
        else None
    )
    teacher_entries = None
    teacher_cache_hit = False
    if teacher_cache_payload is not None:
        entries = teacher_cache_payload.get("entries")
        if isinstance(entries, list) and len(entries) == len(prompt_records):
            teacher_entries = entries
            teacher_cache_hit = True
        else:
            log.info("dist proxy teacher cache ignored: prompt count mismatch")

    if not teacher_cache_hit and bool(teacher_cache_cfg.get("require_hit", False)):
        raise RuntimeError(
            "distribution_proxy teacher cache miss with teacher_cache.require_hit=true: "
            f"path={teacher_cache_path}"
        )

    teacher_loader_cls = None
    teacher_model = None
    used_token = None
    if teacher_cache_hit:
        log.info(f"teacher: {teacher_hf_id}  [{teacher_dtype_name} -> {teacher_device}] cache-hit")
    else:
        teacher_dtype = getattr(torch, teacher_dtype_name)
        teacher_loader_cls = _resolve_model_loader_class(
            transformers_module=transformers,
            model_class_name=teacher_cfg.get("model_class"),
            default_class=AutoModelForCausalLM,
        )
        tokens = _resolve_hf_tokens(teacher_cfg, env=os.environ, cached_token=hf_get_token())

        log.info(f"teacher: {teacher_hf_id}  [{teacher_dtype_name} -> {teacher_device}]")
        teacher_bundle, teacher_model, used_token = _load_hf_model(
            hf_id=teacher_hf_id,
            dtype=teacher_dtype,
            tokens=tokens,
            auto_tokenizer_cls=AutoTokenizer,
            auto_processor_cls=getattr(transformers, "AutoProcessor", None),
            processor_mode="none",
            model_loader_cls=teacher_loader_cls,
        )
        del teacher_bundle
        teacher_model.eval()
        teacher_model.to(teacher_device)

    log.info(f"dist prompts: {len(prompt_records)} from {data_snapshot['prompt_file']}")
    log.info(f"dist proxy:   top_k={top_k}  path_length={path_length}  compute_lcp={compute_lcp}")
    log.info(f"dist proxy eval start: prompts={len(prompt_records)}")

    was_training = bool(candidate_model.training)
    candidate_model.eval()
    accumulators: dict[str, _ProxyAccumulator] = defaultdict(_ProxyAccumulator)
    per_prompt: list[dict[str, Any]] = []
    new_teacher_entries: list[dict[str, Any]] = []

    with torch.inference_mode():
        for index, record in enumerate(prompt_records):
            if teacher_entries is not None:
                teacher_entry = teacher_entries[index]
            else:
                if teacher_model is None:
                    raise RuntimeError("Teacher cache miss without a loaded teacher model.")
                teacher_entry = _compute_teacher_proxy_entry(
                    record=record,
                    teacher_model=teacher_model,
                    teacher_device=teacher_device,
                    top_k=top_k,
                    path_length=path_length,
                    stop_token_ids=stop_token_ids,
                )
                new_teacher_entries.append(teacher_entry)
            prompt_result = _evaluate_prompt_from_teacher_entry(
                record=record,
                teacher_entry=teacher_entry,
                candidate_model=candidate_model,
                candidate_device=device,
                top_k=top_k,
                stop_token_ids=stop_token_ids,
                compute_lcp=compute_lcp,
            )
            slice_name = str(record.get("slice") or "unknown")
            accumulators["all"].add(prompt_result)
            accumulators[slice_name].add(prompt_result)
            per_prompt.append(prompt_result["summary"])

    if was_training:
        candidate_model.train()

    if not teacher_cache_hit and teacher_cache_path is not None:
        _save_teacher_cache(
            path=teacher_cache_path,
            cache_key=teacher_cache_key,
            entries=new_teacher_entries,
            meta={
                "teacher_hf_id": teacher_hf_id,
                "teacher_dtype": teacher_dtype_name,
                "n_prompts": len(new_teacher_entries),
                "top_k": top_k,
                "path_length": path_length,
                "stop_token_ids": sorted(stop_token_ids),
            },
        )

    by_slice = {
        name: accumulator.finalize(slice_name=name)
        for name, accumulator in sorted(accumulators.items())
    }
    overall = by_slice.pop("all")
    results = {
        "overall": overall,
        "by_slice": by_slice,
        "config": {
            "profile": config.get("profile"),
            "top_k": top_k,
            "path_length": path_length,
            "stop_token_ids": sorted(stop_token_ids),
            "compute_lcp": compute_lcp,
            "teacher_cache": _teacher_cache_result_meta(
                cache_cfg=teacher_cache_cfg,
                cache_path=teacher_cache_path,
                cache_key=teacher_cache_key,
                hit=teacher_cache_hit,
            ),
        },
    }
    return {
        "teacher": {
            "hf_id": teacher_hf_id,
            "model_class": (
                _describe_model_loader_class(teacher_loader_cls)
                if teacher_loader_cls is not None
                else str(teacher_cfg.get("model_class") or "AutoModelForCausalLM")
            ),
            "dtype": teacher_dtype_name,
            "device": teacher_device,
            "hf_token_source": (
                _describe_token_source(used_token) if used_token is not None else "not_loaded_cache_hit"
            ),
            "cache_hit": teacher_cache_hit,
        },
        "data_snapshot": data_snapshot,
        "results": results,
        "per_prompt": per_prompt,
        "metrics": _flatten_proxy_metrics(overall=overall, by_slice=by_slice),
    }


def resolve_distribution_proxy_config(config: dict[str, Any]) -> dict[str, Any]:
    resolved = dict(config)
    profile_name = config.get("profile")
    data_cfg = dict(config.get("data") or {})
    generation_cfg = dict(config.get("generation") or {})
    metric_cfg = dict(config.get("metrics") or {})

    if profile_name is not None:
        profile_name = str(profile_name)
        profile = DIST_PROXY_PROFILES.get(profile_name)
        if profile is None:
            supported = ", ".join(sorted(DIST_PROXY_PROFILES))
            raise ValueError(f"Unsupported distribution_proxy profile: {profile_name}. Supported: {supported}")
        prompt_set = str(data_cfg.get("prompt_set") or profile["prompt_set"])
        prompt_dir = str(data_cfg.get("prompt_dir") or profile.get("prompt_dir") or DEFAULT_PROMPT_DIR)
        data_cfg.setdefault("prompt_file", f"{prompt_dir}/{prompt_set}.jsonl")
        data_cfg.setdefault("meta_file", f"{prompt_dir}/{prompt_set}.meta.json")
        data_cfg["prompt_set"] = prompt_set
        generation_cfg.setdefault("path_length", profile["path_length"])
        metric_cfg.setdefault("top_k", profile["top_k"])
        metric_cfg.setdefault("compute_lcp", profile["compute_lcp"])
        resolved["profile"] = profile_name

    generation_cfg.setdefault("path_length", config.get("path_length", 32))
    metric_cfg.setdefault("top_k", config.get("top_k", 64))
    metric_cfg.setdefault("compute_lcp", config.get("compute_lcp", True))
    if "data" not in config and "prompt_file" in config:
        data_cfg["prompt_file"] = config["prompt_file"]
    resolved["data"] = data_cfg
    resolved["generation"] = generation_cfg
    resolved["metrics"] = metric_cfg
    return resolved


def _resolve_teacher_cache_config(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if isinstance(raw, bool):
        raw = {"enabled": raw}
    if not isinstance(raw, dict):
        raise ValueError("distribution_proxy teacher_cache must be a mapping or bool.")
    known = {"enabled", "dir", "require_hit"}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown distribution_proxy teacher_cache keys: {unknown}")
    return {
        "enabled": bool(raw.get("enabled", True)),
        "dir": str(raw.get("dir") or DEFAULT_TEACHER_CACHE_DIR),
        "require_hit": bool(raw.get("require_hit", False)),
    }


def _teacher_cache_key(
    *,
    teacher_cfg: dict[str, Any],
    teacher_dtype_name: str,
    prompt_records: list[dict[str, Any]],
    top_k: int,
    path_length: int,
    stop_token_ids: set[int],
) -> str:
    payload = {
        "schema": TEACHER_CACHE_SCHEMA_VERSION,
        "teacher_hf_id": str(teacher_cfg["hf_id"]),
        "teacher_model_class": str(teacher_cfg.get("model_class") or "AutoModelForCausalLM"),
        "teacher_dtype": teacher_dtype_name,
        "prompt_fingerprint": _prompt_records_fingerprint(prompt_records),
        "top_k": int(top_k),
        "path_length": int(path_length),
        "stop_token_ids": sorted(int(item) for item in stop_token_ids),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prompt_records_fingerprint(prompt_records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in prompt_records:
        payload = {
            "id": record.get("id"),
            "slice": record.get("slice"),
            "source": record.get("source"),
            "source_id": record.get("source_id"),
            "input_ids": list(record["input_ids"]),
        }
        digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _teacher_cache_path(*, cache_cfg: dict[str, Any], cache_key: str) -> Path | None:
    if not bool(cache_cfg.get("enabled", True)):
        return None
    cache_dir = Path(str(cache_cfg["dir"])).expanduser()
    return cache_dir / f"{cache_key}.pt"


def _load_teacher_cache(*, path: Path, cache_key: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        import torch

        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # pragma: no cover - older torch compatibility.
            payload = torch.load(path, map_location="cpu")
    except Exception as exc:  # pragma: no cover - corrupt caches are runtime-only.
        log.info(f"dist proxy teacher cache load failed, ignoring {path}: {exc}")
        return None
    if not isinstance(payload, dict) or payload.get("key") != cache_key:
        log.info(f"dist proxy teacher cache ignored: key mismatch at {path}")
        return None
    return payload


def _save_teacher_cache(
    *,
    path: Path,
    cache_key: str,
    entries: list[dict[str, Any]],
    meta: dict[str, Any],
) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = {
        "schema": TEACHER_CACHE_SCHEMA_VERSION,
        "key": cache_key,
        "entries": entries,
        "meta": meta,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _teacher_cache_result_meta(
    *,
    cache_cfg: dict[str, Any],
    cache_path: Path | None,
    cache_key: str,
    hit: bool,
) -> dict[str, Any]:
    return {
        "enabled": bool(cache_cfg.get("enabled", True)),
        "require_hit": bool(cache_cfg.get("require_hit", False)),
        "hit": bool(hit),
        "path": str(cache_path) if cache_path is not None else None,
        "key": cache_key,
    }


def load_distribution_prompt_records(
    *,
    data_cfg: dict[str, Any],
    tokenizer: Any,
    processor: Any | None,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    del seed
    prompt_file = Path(str(data_cfg["prompt_file"])).expanduser()
    if not prompt_file.is_absolute():
        prompt_file = Path.cwd() / prompt_file
    if not prompt_file.exists():
        raise FileNotFoundError(f"Distribution proxy prompt_file does not exist: {prompt_file}")

    meta_file = data_cfg.get("meta_file")
    meta: dict[str, Any] = {}
    if meta_file is not None:
        meta_path = Path(str(meta_file)).expanduser()
        if not meta_path.is_absolute():
            meta_path = Path.cwd() / meta_path
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as handle:
                meta = json.load(handle)
        else:
            raise FileNotFoundError(f"Distribution proxy meta_file does not exist: {meta_path}")

    limit = data_cfg.get("limit")
    limit_int = int(limit) if limit is not None else None
    records: list[dict[str, Any]] = []
    with prompt_file.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{prompt_file}:{line_number} is not a JSON object.")
            record = dict(payload)
            record["input_ids"] = _resolve_record_input_ids(
                record=record,
                tokenizer=tokenizer,
                processor=processor,
                line_number=line_number,
                data_cfg=data_cfg,
                meta=meta,
            )
            records.append(record)
            if limit_int is not None and len(records) >= limit_int:
                break

    if not records:
        raise ValueError(f"Distribution proxy prompt_file has no records: {prompt_file}")

    slice_counts: dict[str, int] = {}
    for record in records:
        slice_name = str(record.get("slice") or "unknown")
        slice_counts[slice_name] = slice_counts.get(slice_name, 0) + 1

    snapshot = {
        "prompt_file": str(prompt_file),
        "meta_file": str(meta_file) if meta_file is not None else None,
        "n_prompts": len(records),
        "slice_counts": slice_counts,
        "meta": meta,
    }
    return records, snapshot


def _resolve_record_input_ids(
    *,
    record: dict[str, Any],
    tokenizer: Any,
    processor: Any | None,
    line_number: int,
    data_cfg: dict[str, Any],
    meta: dict[str, Any],
) -> list[int]:
    input_ids = record.get("input_ids")
    if input_ids is not None:
        _validate_baked_input_ids_compatibility(
            record=record,
            tokenizer=tokenizer,
            processor=processor,
            line_number=line_number,
            data_cfg=data_cfg,
            meta=meta,
        )
        if not isinstance(input_ids, list) or not all(isinstance(item, int) for item in input_ids):
            raise ValueError(f"Prompt record {line_number} input_ids must be a list[int].")
        if len(input_ids) < 1:
            raise ValueError(f"Prompt record {line_number} input_ids must not be empty.")
        return list(input_ids)

    messages = record.get("messages")
    if messages is None:
        prompt = record.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(
                f"Prompt record {line_number} must include input_ids or prompt/messages."
            )
        messages = [{"role": "user", "content": prompt}]
    template_owner = processor if processor is not None and hasattr(processor, "apply_chat_template") else tokenizer
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": bool(record.get("add_generation_prompt", data_cfg.get("add_generation_prompt", True))),
    }
    if "enable_thinking" in record:
        kwargs["enable_thinking"] = bool(record["enable_thinking"])
    elif "enable_thinking" in data_cfg:
        kwargs["enable_thinking"] = bool(data_cfg["enable_thinking"])
    try:
        rendered = template_owner.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            rendered = template_owner.apply_chat_template(messages, **kwargs)
        except TypeError:
            rendered = template_owner.apply_chat_template(_multimodal_text_messages(messages), **kwargs)
    if isinstance(rendered, Mapping):
        rendered = rendered.get("input_ids")
    if hasattr(rendered, "tolist"):
        rendered = rendered.tolist()
    if rendered and isinstance(rendered[0], list):
        if len(rendered) != 1:
            raise ValueError(f"Prompt record {line_number} rendered to multiple sequences.")
        rendered = rendered[0]
    if not isinstance(rendered, list) or not all(isinstance(item, int) for item in rendered):
        raise ValueError(f"Prompt record {line_number} rendered input_ids are not list[int].")
    return rendered


def _multimodal_text_messages(messages: Any) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            converted.append({"role": "user", "content": [{"type": "text", "text": str(message)}]})
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        converted.append({**dict(message), "content": content})
    return converted


def _validate_baked_input_ids_compatibility(
    *,
    record: dict[str, Any],
    tokenizer: Any,
    processor: Any | None,
    line_number: int,
    data_cfg: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    if bool(data_cfg.get("allow_legacy_input_ids", False)):
        return

    expected_ids = [
        record.get("tokenizer_model_id"),
        record.get("tokenizer_id"),
        record.get("model_id"),
        meta.get("tokenizer_model_id"),
        meta.get("tokenizer_id"),
        meta.get("model_id"),
        meta.get("bf16_model_id"),
    ]
    current_ids = _current_tokenizer_ids(tokenizer=tokenizer, processor=processor)
    expected = [str(item) for item in expected_ids if item]
    if expected and current_ids:
        expected_norm = {_normalize_model_id(item) for item in expected}
        current_norm = {_normalize_model_id(item) for item in current_ids}
        if expected_norm.isdisjoint(current_norm):
            raise ValueError(
                f"Prompt record {line_number} has baked input_ids for {sorted(expected_norm)}, "
                f"but current tokenizer/model appears to be {sorted(current_norm)}. "
                "Regenerate the prompt pack for this model or set "
                "data.allow_legacy_input_ids=true explicitly."
            )

    expected_hash = (
        record.get("tokenizer_chat_template_sha256")
        or record.get("chat_template_sha256")
        or meta.get("tokenizer_chat_template_sha256")
        or meta.get("chat_template_sha256")
    )
    current_hash = _current_chat_template_hash(tokenizer=tokenizer, processor=processor)
    if expected_hash and current_hash and str(expected_hash) != current_hash:
        raise ValueError(
            f"Prompt record {line_number} chat template hash mismatch: "
            f"pack={expected_hash}, current={current_hash}. "
            "Regenerate the prompt pack or set data.allow_legacy_input_ids=true explicitly."
        )


def _current_tokenizer_ids(*, tokenizer: Any, processor: Any | None) -> list[str]:
    ids: list[str] = []
    for owner in (processor, tokenizer, getattr(processor, "tokenizer", None) if processor is not None else None):
        if owner is None:
            continue
        for attr in ("name_or_path", "_name_or_path"):
            value = getattr(owner, attr, None)
            if value:
                ids.append(str(value))
    deduped: list[str] = []
    seen: set[str] = set()
    for item in ids:
        normalized = _normalize_model_id(item)
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(item)
    return deduped


def _current_chat_template_hash(*, tokenizer: Any, processor: Any | None) -> str | None:
    owners = [processor, tokenizer, getattr(processor, "tokenizer", None) if processor is not None else None]
    for owner in owners:
        if owner is None:
            continue
        template = getattr(owner, "chat_template", None)
        if template is not None:
            return hashlib.sha256(str(template).encode("utf-8")).hexdigest()
    return None


def _normalize_model_id(value: str) -> str:
    value = str(value).strip().rstrip("/")
    return value.split("models--")[-1].replace("--", "/")


def _evaluate_prompt(
    *,
    record: dict[str, Any],
    teacher_model: Any,
    candidate_model: Any,
    teacher_device: str,
    candidate_device: str,
    top_k: int,
    path_length: int,
    stop_token_ids: set[int],
    compute_lcp: bool,
) -> dict[str, Any]:
    teacher_entry = _compute_teacher_proxy_entry(
        record=record,
        teacher_model=teacher_model,
        teacher_device=teacher_device,
        top_k=top_k,
        path_length=path_length,
        stop_token_ids=stop_token_ids,
    )
    return _evaluate_prompt_from_teacher_entry(
        record=record,
        teacher_entry=teacher_entry,
        candidate_model=candidate_model,
        candidate_device=candidate_device,
        top_k=top_k,
        stop_token_ids=stop_token_ids,
        compute_lcp=compute_lcp,
    )


def _compute_teacher_proxy_entry(
    *,
    record: dict[str, Any],
    teacher_model: Any,
    teacher_device: str,
    top_k: int,
    path_length: int,
    stop_token_ids: set[int],
) -> dict[str, Any]:
    import torch

    prompt_ids = torch.tensor([record["input_ids"]], dtype=torch.long)
    teacher_prompt = prompt_ids.to(teacher_device)
    bf16_tokens = _greedy_tokens(
        model=teacher_model,
        input_ids=teacher_prompt,
        max_new_tokens=path_length,
        stop_token_ids=stop_token_ids,
        device=teacher_device,
    )
    if not bf16_tokens:
        raise RuntimeError(f"Prompt {record.get('id')} produced an empty BF16 greedy path.")

    teacher_context = _append_tokens(teacher_prompt, bf16_tokens, device=teacher_device)
    teacher_logits = _forward_logits(
        model=teacher_model,
        input_ids=teacher_context,
        device=teacher_device,
    ).to(dtype=torch.float32)
    prompt_len = int(prompt_ids.shape[1])
    start = prompt_len - 1
    end = start + len(bf16_tokens)
    teacher_path_logits = teacher_logits[0, start:end, :]
    targets = torch.tensor(bf16_tokens, dtype=torch.long, device=teacher_path_logits.device)
    vocab_size = int(teacher_path_logits.shape[-1])
    k = min(int(top_k), vocab_size)
    teacher_logz = torch.logsumexp(teacher_path_logits, dim=-1, keepdim=True)
    top_values, top_indices = torch.topk(teacher_path_logits, k=k, dim=-1)
    top_logp = top_values - teacher_logz
    top_p = top_logp.exp()
    p_tail = torch.clamp(1.0 - top_p.sum(dim=-1), min=EPS)
    teacher_top = torch.topk(teacher_path_logits, k=min(2, vocab_size), dim=-1)
    teacher_top1 = teacher_path_logits.argmax(dim=-1)
    if vocab_size > 1:
        margin = teacher_top.values[:, 0] - teacher_top.values[:, 1]
    else:
        margin = torch.zeros_like(teacher_top.values[:, 0])
    teacher_top1_logp = (
        teacher_path_logits.gather(-1, teacher_top1[:, None]) - teacher_logz
    ).squeeze(-1)
    target_logp = (
        teacher_path_logits.gather(-1, targets[:, None]) - teacher_logz
    ).squeeze(-1)
    return {
        "prompt_len": prompt_len,
        "requested_path_length": int(path_length),
        "bf16_tokens": [int(token) for token in bf16_tokens],
        "vocab_size": vocab_size,
        "top_indices": top_indices.detach().cpu(),
        "top_logp": top_logp.detach().cpu(),
        "p_tail": p_tail.detach().cpu(),
        "teacher_top1": teacher_top1.detach().cpu(),
        "teacher_top1_logp": teacher_top1_logp.detach().cpu(),
        "target_logp": target_logp.detach().cpu(),
        "margin": margin.detach().cpu(),
    }


def _evaluate_prompt_from_teacher_entry(
    *,
    record: dict[str, Any],
    teacher_entry: dict[str, Any],
    candidate_model: Any,
    candidate_device: str,
    top_k: int,
    stop_token_ids: set[int],
    compute_lcp: bool,
) -> dict[str, Any]:
    import torch

    del top_k
    prompt_ids = torch.tensor([record["input_ids"]], dtype=torch.long)
    candidate_prompt = prompt_ids.to(candidate_device)
    bf16_tokens = [int(token) for token in teacher_entry["bf16_tokens"]]
    candidate_tokens = (
        _greedy_tokens(
            model=candidate_model,
            input_ids=candidate_prompt,
            max_new_tokens=int(teacher_entry.get("requested_path_length", len(bf16_tokens))),
            stop_token_ids=stop_token_ids,
            device=candidate_device,
        )
        if compute_lcp
        else None
    )
    candidate_context = _append_tokens(candidate_prompt, bf16_tokens, device=candidate_device)
    candidate_logits = _forward_logits(
        model=candidate_model,
        input_ids=candidate_context,
        device=candidate_device,
    ).to(torch.float32)
    if int(candidate_logits.shape[-1]) != int(teacher_entry["vocab_size"]):
        raise RuntimeError(
            "Cached teacher and candidate logits have different vocab sizes: "
            f"teacher={teacher_entry['vocab_size']}, candidate={int(candidate_logits.shape[-1])}"
        )

    prompt_len = int(prompt_ids.shape[1])
    start = prompt_len - 1
    end = start + len(bf16_tokens)
    candidate_path_logits = candidate_logits[0, start:end, :]
    targets = torch.tensor(bf16_tokens, dtype=torch.long, device=candidate_device)
    position_stats = compute_position_metrics_from_teacher_entry(
        teacher_entry=teacher_entry,
        candidate_logits=candidate_path_logits,
        targets=targets,
    )
    weights = [_position_weight(index) for index in range(len(bf16_tokens))]
    lcp = (
        _longest_common_prefix(bf16_tokens, candidate_tokens)
        if candidate_tokens is not None
        else None
    )
    summary = _prompt_summary(
        record=record,
        position_stats=position_stats,
        lcp=lcp,
        path_length=len(bf16_tokens),
        candidate_path_length=len(candidate_tokens) if candidate_tokens is not None else None,
    )
    return {
        "slice": str(record.get("slice") or "unknown"),
        "weights": weights,
        "position_stats": position_stats,
        "lcp": lcp,
        "summary": summary,
    }


def compute_position_metrics_from_teacher_entry(
    *,
    teacher_entry: dict[str, Any],
    candidate_logits: Any,
    targets: Any,
) -> dict[str, list[float]]:
    import torch

    if candidate_logits.ndim != 2:
        raise ValueError("compute_position_metrics_from_teacher_entry expects [positions, vocab].")
    if targets.shape[0] != candidate_logits.shape[0]:
        raise ValueError("targets length must match number of positions.")

    device = candidate_logits.device
    vocab_size = int(teacher_entry["vocab_size"])
    if int(candidate_logits.shape[-1]) != vocab_size:
        raise ValueError("candidate logits vocab size must match cached teacher entry.")

    top_indices = teacher_entry["top_indices"].to(device=device, dtype=torch.long)
    top_logp = teacher_entry["top_logp"].to(device=device, dtype=torch.float32)
    p_tail = teacher_entry["p_tail"].to(device=device, dtype=torch.float32)
    teacher_top1 = teacher_entry["teacher_top1"].to(device=device, dtype=torch.long)
    teacher_top1_logp = teacher_entry["teacher_top1_logp"].to(device=device, dtype=torch.float32)
    target_logp = teacher_entry["target_logp"].to(device=device, dtype=torch.float32)
    margin = teacher_entry["margin"].to(device=device, dtype=torch.float32)

    k = int(top_indices.shape[-1])
    candidate_logz = torch.logsumexp(candidate_logits, dim=-1, keepdim=True)
    top_p = top_logp.exp()
    top_logq = candidate_logits.gather(-1, top_indices) - candidate_logz
    top_q = top_logq.exp()
    kl = (top_p * (top_logp - top_logq)).sum(dim=-1)
    ear = torch.minimum(top_p, top_q).sum(dim=-1)
    if k < vocab_size:
        q_tail = torch.clamp(1.0 - top_q.sum(dim=-1), min=EPS)
        kl = kl + p_tail * (torch.log(p_tail) - torch.log(q_tail))
        ear = ear + torch.minimum(p_tail, q_tail)

    candidate_top1 = candidate_logits.argmax(dim=-1)
    top1_agree = teacher_top1.eq(candidate_top1).to(torch.float32)
    candidate_teacher_top1_logq = (
        candidate_logits.gather(-1, teacher_top1[:, None]) - candidate_logz
    ).squeeze(-1)
    top1_logprob_drop = teacher_top1_logp - candidate_teacher_top1_logq
    q_rank_bf16_top1 = _candidate_rank(candidate_logits, teacher_top1).to(torch.float32)

    target_logq = (candidate_logits.gather(-1, targets[:, None]) - candidate_logz).squeeze(-1)
    target_rank = _candidate_rank(candidate_logits, targets).to(torch.float32)

    return {
        "kl": _tensor_to_float_list(kl),
        "ear": _tensor_to_float_list(ear),
        "top1_agree": _tensor_to_float_list(top1_agree),
        "margin": _tensor_to_float_list(margin),
        "q_rank_of_bf16_top1": _tensor_to_float_list(q_rank_bf16_top1),
        "logprob_drop_bf16_top1": _tensor_to_float_list(top1_logprob_drop),
        "bf16_path_nll_gap": _tensor_to_float_list(target_logp - target_logq),
        "bf16_path_token_rank": _tensor_to_float_list(target_rank),
    }


def compute_position_metrics(
    *,
    teacher_logits: Any,
    candidate_logits: Any,
    targets: Any,
    top_k: int,
) -> dict[str, list[float]]:
    import torch

    if teacher_logits.ndim != 2 or candidate_logits.ndim != 2:
        raise ValueError("compute_position_metrics expects [positions, vocab] logits.")
    if teacher_logits.shape != candidate_logits.shape:
        raise ValueError("teacher_logits and candidate_logits shapes must match.")
    if targets.shape[0] != teacher_logits.shape[0]:
        raise ValueError("targets length must match number of positions.")

    vocab_size = int(teacher_logits.shape[-1])
    k = min(int(top_k), vocab_size)
    teacher_logz = torch.logsumexp(teacher_logits, dim=-1, keepdim=True)
    candidate_logz = torch.logsumexp(candidate_logits, dim=-1, keepdim=True)
    top_values, top_indices = torch.topk(teacher_logits, k=k, dim=-1)
    top_logp = top_values - teacher_logz
    top_p = top_logp.exp()
    top_logq = candidate_logits.gather(-1, top_indices) - candidate_logz
    top_q = top_logq.exp()
    kl = (top_p * (top_logp - top_logq)).sum(dim=-1)
    ear = torch.minimum(top_p, top_q).sum(dim=-1)
    if k < vocab_size:
        p_tail = torch.clamp(1.0 - top_p.sum(dim=-1), min=EPS)
        q_tail = torch.clamp(1.0 - top_q.sum(dim=-1), min=EPS)
        kl = kl + p_tail * (torch.log(p_tail) - torch.log(q_tail))
        ear = ear + torch.minimum(p_tail, q_tail)

    teacher_top = torch.topk(teacher_logits, k=min(2, vocab_size), dim=-1)
    teacher_top1 = teacher_logits.argmax(dim=-1)
    if vocab_size > 1:
        margin = teacher_top.values[:, 0] - teacher_top.values[:, 1]
    else:
        margin = torch.zeros_like(teacher_top.values[:, 0])
    candidate_top1 = candidate_logits.argmax(dim=-1)
    top1_agree = teacher_top1.eq(candidate_top1).to(torch.float32)
    teacher_top1_logp = (
        teacher_logits.gather(-1, teacher_top1[:, None]) - teacher_logz
    ).squeeze(-1)
    candidate_teacher_top1_logq = (
        candidate_logits.gather(-1, teacher_top1[:, None]) - candidate_logz
    ).squeeze(-1)
    top1_logprob_drop = teacher_top1_logp - candidate_teacher_top1_logq
    q_rank_bf16_top1 = _candidate_rank(candidate_logits, teacher_top1).to(torch.float32)

    target_logp = (teacher_logits.gather(-1, targets[:, None]) - teacher_logz).squeeze(-1)
    target_logq = (candidate_logits.gather(-1, targets[:, None]) - candidate_logz).squeeze(-1)
    target_rank = _candidate_rank(candidate_logits, targets).to(torch.float32)

    return {
        "kl": _tensor_to_float_list(kl),
        "ear": _tensor_to_float_list(ear),
        "top1_agree": _tensor_to_float_list(top1_agree),
        "margin": _tensor_to_float_list(margin),
        "q_rank_of_bf16_top1": _tensor_to_float_list(q_rank_bf16_top1),
        "logprob_drop_bf16_top1": _tensor_to_float_list(top1_logprob_drop),
        "bf16_path_nll_gap": _tensor_to_float_list(target_logp - target_logq),
        "bf16_path_token_rank": _tensor_to_float_list(target_rank),
    }


def _candidate_rank(candidate_logits: Any, token_ids: Any) -> Any:
    target_logits = candidate_logits.gather(-1, token_ids[:, None])
    return candidate_logits.gt(target_logits).sum(dim=-1) + 1


def _greedy_tokens(
    *,
    model: Any,
    input_ids: Any,
    max_new_tokens: int,
    stop_token_ids: set[int],
    device: str,
) -> list[int]:
    generated = _greedy_tokens_generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_token_ids,
        device=device,
    )
    if generated is not None:
        return generated

    return _greedy_tokens_recompute(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        stop_token_ids=stop_token_ids,
        device=device,
    )


def _greedy_tokens_generate(
    *,
    model: Any,
    input_ids: Any,
    max_new_tokens: int,
    stop_token_ids: set[int],
    device: str,
) -> list[int] | None:
    import torch

    generate = getattr(model, "generate", None)
    if generate is None:
        return None

    attention_mask = input_ids.new_ones(input_ids.shape)
    generation_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
    }
    if stop_token_ids:
        generation_kwargs["eos_token_id"] = sorted(stop_token_ids)
    generation_config = getattr(model, "generation_config", None)
    pad_token_id = getattr(generation_config, "pad_token_id", None)
    eos_token_id = getattr(generation_config, "eos_token_id", None)
    if pad_token_id is None:
        if isinstance(eos_token_id, list):
            pad_token_id = eos_token_id[0] if eos_token_id else None
        else:
            pad_token_id = eos_token_id
    if pad_token_id is not None:
        generation_kwargs["pad_token_id"] = int(pad_token_id)

    try:
        output = generate(**generation_kwargs)
    except Exception as exc:  # pragma: no cover - compatibility fallback for custom wrappers.
        log.info(f"cached greedy generation failed; falling back to recompute loop: {exc}")
        return None

    if hasattr(output, "sequences"):
        output = output.sequences
    if not isinstance(output, torch.Tensor) or output.ndim != 2:
        log.info("cached greedy generation returned unexpected output; falling back to recompute loop")
        return None

    prompt_len = int(input_ids.shape[1])
    tokens = [int(token) for token in output[0, prompt_len:].detach().cpu().tolist()]
    for index, token in enumerate(tokens):
        if token in stop_token_ids:
            return tokens[: index + 1]
    return tokens


def _greedy_tokens_recompute(
    *,
    model: Any,
    input_ids: Any,
    max_new_tokens: int,
    stop_token_ids: set[int],
    device: str,
) -> list[int]:
    import torch

    current = input_ids
    tokens: list[int] = []
    for _ in range(max_new_tokens):
        logits = _forward_logits(model=model, input_ids=current, device=device)
        next_token = int(torch.argmax(logits[0, -1, :]).item())
        tokens.append(next_token)
        current = _append_tokens(current, [next_token], device=device)
        if next_token in stop_token_ids:
            break
    return tokens


def _forward_logits(*, model: Any, input_ids: Any, device: str) -> Any:
    attention_mask = input_ids.new_ones(input_ids.shape)
    forward_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if _model_supports_argument(model, "use_cache"):
        forward_kwargs["use_cache"] = False
    outputs = model(**forward_kwargs)
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Model output did not include logits.")
    return logits.to(device)


def _append_tokens(input_ids: Any, tokens: list[int], device: str) -> Any:
    import torch

    if not tokens:
        return input_ids
    tail = torch.tensor([tokens], dtype=input_ids.dtype, device=device)
    return torch.cat([input_ids, tail], dim=1)


def _resolve_stop_token_ids(*, tokenizer: Any, generation_cfg: dict[str, Any]) -> set[int]:
    stop_ids = {int(item) for item in generation_cfg.get("stop_token_ids") or []}
    for token in generation_cfg.get("stop_tokens") or DEFAULT_STOP_TOKENS:
        token_id = None
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
            encoded = tokenizer.encode(token, add_special_tokens=False)
            if len(encoded) == 1:
                token_id = encoded[0]
        if token_id is not None and token_id != getattr(tokenizer, "unk_token_id", None):
            stop_ids.add(int(token_id))
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None:
        stop_ids.add(int(eos_token_id))
    return stop_ids


def _position_weight(index: int) -> float:
    position = index + 1
    if position <= 4:
        return 4.0
    if position <= 16:
        return 2.0
    return 1.0


def _longest_common_prefix(left: list[int], right: list[int]) -> int:
    count = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        count += 1
    return count


def _prompt_summary(
    *,
    record: dict[str, Any],
    position_stats: dict[str, list[float]],
    lcp: int | None,
    path_length: int,
    candidate_path_length: int | None,
) -> dict[str, Any]:
    summary = {
        "id": record.get("id"),
        "slice": record.get("slice", "unknown"),
        "source": record.get("source"),
        "source_id": record.get("source_id"),
        "prompt_token_count": len(record["input_ids"]),
        "path_length": path_length,
        "kl_mean": _mean(position_stats["kl"]),
        "ear_mean": _mean(position_stats["ear"]),
        "top1_agree_mean": _mean(position_stats["top1_agree"]),
        "bf16_path_nll_gap_mean": _mean(position_stats["bf16_path_nll_gap"]),
    }
    if candidate_path_length is not None:
        summary["candidate_path_length"] = candidate_path_length
    if lcp is not None:
        summary["lcp"] = lcp
    return summary


class _ProxyAccumulator:
    def __init__(self) -> None:
        self.n_prompts = 0
        self.n_positions = 0
        self.weights: list[float] = []
        self.path_values: dict[str, list[float]] = defaultdict(list)
        self.frontier_values: dict[str, list[float]] = defaultdict(list)
        self.lcp_values: list[int] = []

    def add(self, prompt_result: dict[str, Any]) -> None:
        self.n_prompts += 1
        weights = list(prompt_result["weights"])
        position_stats = prompt_result["position_stats"]
        self.n_positions += len(weights)
        self.weights.extend(weights)
        for key, values in position_stats.items():
            self.path_values[key].extend(values)
            if values:
                self.frontier_values[key].append(values[0])
        lcp = prompt_result.get("lcp")
        if lcp is not None:
            self.lcp_values.append(int(lcp))

    def finalize(self, *, slice_name: str) -> dict[str, Any]:
        metrics: dict[str, Any] = {
            "slice": slice_name,
            "n_prompts": self.n_prompts,
            "n_positions": self.n_positions,
            "weighted_n_positions": float(sum(self.weights)),
            "kl_mean": _weighted_mean(self.path_values["kl"], self.weights),
            "kl_p95": _weighted_quantile(self.path_values["kl"], self.weights, 0.95),
            "kl_frontier_mean": _mean(self.frontier_values["kl"]),
            "kl_path_mean": _weighted_mean(self.path_values["kl"], self.weights),
            "ear_mean": _weighted_mean(self.path_values["ear"], self.weights),
            "ear_p05": _weighted_quantile(self.path_values["ear"], self.weights, 0.05),
            "ear_frontier_mean": _mean(self.frontier_values["ear"]),
            "ear_path_mean": _weighted_mean(self.path_values["ear"], self.weights),
            "top1_agree": _weighted_mean(self.path_values["top1_agree"], self.weights),
            "confident_flip_rate": _confident_flip_rate(
                agree=self.path_values["top1_agree"],
                margins=self.path_values["margin"],
                weights=self.weights,
                threshold=1.0,
            ),
            "q_rank_of_bf16_top1_mean": _weighted_mean(
                self.path_values["q_rank_of_bf16_top1"],
                self.weights,
            ),
            "q_rank_of_bf16_top1_p95": _weighted_quantile(
                self.path_values["q_rank_of_bf16_top1"],
                self.weights,
                0.95,
            ),
            "logprob_drop_bf16_top1": _weighted_mean(
                self.path_values["logprob_drop_bf16_top1"],
                self.weights,
            ),
            "bf16_path_top1_agree": _weighted_mean(self.path_values["top1_agree"], self.weights),
            "bf16_path_nll_gap": _weighted_mean(
                self.path_values["bf16_path_nll_gap"],
                self.weights,
            ),
            "bf16_path_token_rank_mean": _weighted_mean(
                self.path_values["bf16_path_token_rank"],
                self.weights,
            ),
            "bf16_path_token_rank_p95": _weighted_quantile(
                self.path_values["bf16_path_token_rank"],
                self.weights,
                0.95,
            ),
        }
        if self.lcp_values:
            metrics["lcp_mean"] = _mean(self.lcp_values)
            metrics["lcp_median"] = _median(self.lcp_values)
        metrics["ear_drop"] = (
            1.0 - metrics["ear_mean"] if metrics["ear_mean"] is not None else None
        )
        for threshold in MARGIN_THRESHOLDS:
            key = str(threshold).replace(".", "_")
            metrics[f"top1_agree_margin_gt_{key}"] = _margin_filtered_agree(
                agree=self.path_values["top1_agree"],
                margins=self.path_values["margin"],
                weights=self.weights,
                threshold=threshold,
            )
        if self.lcp_values:
            for threshold in LCP_THRESHOLDS:
                metrics[f"p_lcp_ge_{threshold}"] = _rate_at_least(self.lcp_values, threshold)
        return metrics


def _flatten_proxy_metrics(*, overall: dict[str, Any], by_slice: dict[str, dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key in HEADLINE_PROXY_METRICS:
        value = overall.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            metrics[f"dist_proxy_{key}"] = value
    for slice_name, slice_metrics in by_slice.items():
        safe_slice = str(slice_name).replace("-", "_").replace("/", "_")
        for key in HEADLINE_PROXY_METRICS:
            value = slice_metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"dist_proxy_{safe_slice}_{key}"] = value
    return metrics


def _tensor_to_float_list(tensor: Any) -> list[float]:
    return [float(item) for item in tensor.detach().cpu().tolist()]


def _mean(values: list[float] | list[int]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _median(values: list[int]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return float(sorted_values[mid])
    return float((sorted_values[mid - 1] + sorted_values[mid]) / 2.0)


def _weighted_mean(values: list[float], weights: list[float]) -> float | None:
    if not values:
        return None
    total = sum(weights)
    if total <= 0:
        return None
    return float(sum(value * weight for value, weight in zip(values, weights)) / total)


def _weighted_quantile(values: list[float], weights: list[float], quantile: float) -> float | None:
    if not values:
        return None
    pairs = sorted(zip(values, weights), key=lambda item: item[0])
    threshold = quantile * sum(weights)
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += weight
        if cumulative >= threshold:
            return float(value)
    return float(pairs[-1][0])


def _margin_filtered_agree(
    *,
    agree: list[float],
    margins: list[float],
    weights: list[float],
    threshold: float,
) -> float | None:
    values: list[float] = []
    filtered_weights: list[float] = []
    for value, margin, weight in zip(agree, margins, weights):
        if margin > threshold:
            values.append(value)
            filtered_weights.append(weight)
    return _weighted_mean(values, filtered_weights)


def _confident_flip_rate(
    *,
    agree: list[float],
    margins: list[float],
    weights: list[float],
    threshold: float,
) -> float | None:
    if not agree:
        return None
    values = [
        1.0 if value < 0.5 and margin > threshold else 0.0
        for value, margin in zip(agree, margins)
    ]
    return _weighted_mean(values, weights)


def _rate_at_least(values: list[int], threshold: int) -> float | None:
    if not values:
        return None
    return float(sum(1 for value in values if value >= threshold) / len(values))
