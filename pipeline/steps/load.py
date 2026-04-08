from __future__ import annotations

import os
from typing import Any

import pipeline.logging as log
from pipeline.context import RunContext, StepArtifacts


def load_step(context: RunContext, config: dict[str, Any], artifacts: StepArtifacts) -> None:
    if config.get("kind") != "hf_causal_lm":
        raise ValueError(f"Unsupported load.kind: {config.get('kind')}")

    try:
        import torch
        import torch.nn as nn
        import transformers
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers and torch are required for the load step.") from exc

    dtype = getattr(torch, config.get("dtype", "float16"))
    device = config.get("device", "cuda")
    hf_id = config["hf_id"]
    model_class_name = config.get("model_class")
    hf_tokens = _resolve_hf_tokens(config, env=os.environ, cached_token=hf_get_token())
    model_loader_cls = _resolve_model_loader_class(
        transformers_module=transformers,
        model_class_name=model_class_name,
        default_class=AutoModelForCausalLM,
    )

    log.info(f"model:  {hf_id}  [{config.get('dtype', 'float16')} → {device}]")
    tokenizer, model, used_token = _load_hf_model(
        hf_id=hf_id,
        dtype=dtype,
        tokens=hf_tokens,
        auto_tokenizer_cls=AutoTokenizer,
        model_loader_cls=model_loader_cls,
    )
    if used_token:
        log.info("loaded with explicit HF token")
    else:
        log.info("loaded with default Hugging Face auth state")
    # Match SpinQuant's benchmark setup: no implicit BOS/EOS injection.
    if hasattr(tokenizer, "add_bos_token"):
        tokenizer.add_bos_token = False
    if hasattr(tokenizer, "add_eos_token"):
        tokenizer.add_eos_token = False
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # SpinQuant clones tied Llama v3.2 embeddings before PTQ/RTN so lm_head can be handled separately.
    if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "lm_head"):
        input_embeddings = model.get_input_embeddings()
        if input_embeddings is not None and getattr(input_embeddings, "weight", None) is not None:
            model.lm_head.weight = nn.Parameter(input_embeddings.weight.detach().clone())
            model.config.tie_word_embeddings = False
    model.eval()
    model.to(device)
    log.info(f"model on {device}")

    context.state["model"] = model
    context.state["tokenizer"] = tokenizer
    context.state["device"] = device
    context.state["model_id"] = hf_id
    context.write_json(
        artifacts.step_dir / "meta.json",
        {
            "step_kind": "load",
            "kind": config.get("kind"),
            "model": hf_id,
            "model_class": _describe_model_loader_class(model_loader_cls),
            "dtype": config.get("dtype", "float16"),
            "device": device,
            "hf_token_source": _describe_token_source(used_token),
        },
    )

    artifacts.metrics.update({
        "model": hf_id,
        "model_class": _describe_model_loader_class(model_loader_cls),
        "dtype": config.get("dtype", "float16"),
        "device": device,
    })


def _resolve_hf_tokens(
    config: dict[str, Any],
    *,
    env: dict[str, str],
    cached_token: str | None,
) -> list[str | None]:
    tokens: list[str | None] = []

    config_token = config.get("hf_token")
    if config_token:
        tokens.append(str(config_token))

    primary_token = env.get("HF_TOKEN")
    if primary_token:
        tokens.append(primary_token)

    fallback_index = 1
    while True:
        fallback_token = env.get(f"HF_TOKEN_FALLBACK_{fallback_index}")
        if not fallback_token:
            break
        tokens.append(fallback_token)
        fallback_index += 1

    for legacy_name in ("HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        legacy_token = env.get(legacy_name)
        if legacy_token:
            tokens.append(legacy_token)

    if cached_token:
        tokens.append(cached_token)

    deduped: list[str | None] = []
    seen: set[str | None] = set()
    for token in tokens or [None]:
        if token in seen:
            continue
        seen.add(token)
        deduped.append(token)
    return deduped


def _load_hf_model(
    *,
    hf_id: str,
    dtype: Any,
    tokens: list[str | None],
    auto_tokenizer_cls: Any,
    model_loader_cls: Any,
) -> tuple[Any, Any, str | None]:
    last_error: Exception | None = None

    for token in tokens:
        try:
            log.info("loading tokenizer ...")
            tokenizer = _load_tokenizer(auto_tokenizer_cls, hf_id=hf_id, token=token)
            log.info("loading model weights ...")
            model = model_loader_cls.from_pretrained(hf_id, torch_dtype=dtype, token=token)
            return tokenizer, model, token
        except Exception as exc:
            last_error = exc
            if not _is_hf_auth_error(exc):
                raise
            log.info("HF auth failed for one token candidate, trying fallback ...")

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Could not load Hugging Face model {hf_id}: no token candidates available.")


def _load_tokenizer(auto_tokenizer_cls: Any, *, hf_id: str, token: str | None) -> Any:
    try:
        return auto_tokenizer_cls.from_pretrained(hf_id, token=token)
    except Exception as exc:
        if "PyPreTokenizerTypeWrapper" not in str(exc):
            raise
        return auto_tokenizer_cls.from_pretrained(hf_id, token=token, use_fast=False)


def _is_hf_auth_error(exc: Exception) -> bool:
    text = str(exc).lower()
    auth_markers = (
        "403",
        "401",
        "gatedrepoerror",
        "repository not found",
        "repositorynotfounderror",
        "access to model",
        "authentication",
        "authorization",
        "invalid username or password",
        "cannot access gated repo",
        "you are trying to access a gated repo",
    )
    return any(marker in text for marker in auth_markers)


def _describe_token_source(token: str | None) -> str:
    return "explicit_or_env" if token else "default_auth"


def _describe_model_loader_class(model_loader_cls: Any) -> str:
    return getattr(model_loader_cls, "__name__", model_loader_cls.__class__.__name__)


def _resolve_model_loader_class(
    *,
    transformers_module: Any,
    model_class_name: Any,
    default_class: Any,
) -> Any:
    if not model_class_name:
        return default_class
    try:
        return getattr(transformers_module, str(model_class_name))
    except AttributeError as exc:
        raise ValueError(f"Unknown transformers model_class: {model_class_name}") from exc
