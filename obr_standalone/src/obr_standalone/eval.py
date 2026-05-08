"""Standalone evaluation helpers."""

from __future__ import annotations

import os
import time

import torch

from .data import get_wikitext2_eval_tokens, load_tokenizer
from .runtime import hf_token


@torch.no_grad()
def eval_wikitext2_ppl(
    model: torch.nn.Module,
    *,
    model_name: str,
    seqlen: int,
    device: torch.device,
    batch_size: int = 1,
    max_samples: int | None = None,
) -> dict[str, float]:
    tokenizer = load_tokenizer(
        model_name,
        token=hf_token(),
        cache_dir=os.environ.get("HF_HOME"),
        model_max_length=seqlen,
        use_fast=True,
    )
    testenc = get_wikitext2_eval_tokens(tokenizer, cache_dir=os.environ.get("HF_HOME")).input_ids
    nsamples = testenc.numel() // seqlen
    if max_samples is not None:
        nsamples = min(nsamples, max_samples)
    if nsamples <= 0:
        raise ValueError("No WikiText2 eval samples available")

    model.eval()
    model.to(device)
    batch_size = max(1, batch_size)
    nlls = []
    start = time.perf_counter()
    for begin in range(0, nsamples, batch_size):
        end = min(begin + batch_size, nsamples)
        inputs = testenc[:, begin * seqlen : end * seqlen].to(device)
        inputs = inputs.reshape(end - begin, seqlen)
        logits = model(inputs).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        nlls.append(loss.float() * seqlen * (end - begin))

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return {
        "dataset": "wikitext2",
        "samples": float(nsamples),
        "batch_size": float(batch_size),
        "ppl": float(ppl.item()),
        "seconds": time.perf_counter() - start,
    }
