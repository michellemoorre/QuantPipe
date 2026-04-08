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
        from huggingface_hub import get_token as hf_get_token
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers and torch are required for the load step.") from exc

    dtype = getattr(torch, config.get("dtype", "float16"))
    device = config.get("device", "cuda")
    hf_id = config["hf_id"]
    hf_token = (
        config.get("hf_token")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or hf_get_token()
    )

    log.info(f"model:  {hf_id}  [{config.get('dtype', 'float16')} → {device}]")
    log.info("loading tokenizer ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_id, token=hf_token)
    except Exception as exc:
        if "PyPreTokenizerTypeWrapper" not in str(exc):
            raise
        tokenizer = AutoTokenizer.from_pretrained(hf_id, token=hf_token, use_fast=False)
    # Match SpinQuant's benchmark setup: no implicit BOS/EOS injection.
    if hasattr(tokenizer, "add_bos_token"):
        tokenizer.add_bos_token = False
    if hasattr(tokenizer, "add_eos_token"):
        tokenizer.add_eos_token = False
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info("loading model weights ...")
    model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype, token=hf_token)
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
            "dtype": config.get("dtype", "float16"),
            "device": device,
        },
    )

    artifacts.metrics.update({
        "model": hf_id,
        "dtype": config.get("dtype", "float16"),
        "device": device,
    })
