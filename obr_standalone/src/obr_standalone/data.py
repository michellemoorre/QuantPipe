"""Dataset helpers for standalone OBR calibration and PPL eval."""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any

import torch
import transformers


class TokenizerWrapper:
    def __init__(self, input_ids: torch.Tensor):
        self.input_ids = input_ids


def load_tokenizer(
    model_name: str,
    *,
    token: str | None,
    cache_dir: str | None,
    model_max_length: int | None = None,
    use_fast: bool = False,
) -> transformers.PreTrainedTokenizerBase:
    kwargs: dict[str, object] = {
        "pretrained_model_name_or_path": model_name,
        "use_fast": use_fast,
        "token": token,
        "cache_dir": cache_dir,
    }
    if model_max_length is not None:
        kwargs["model_max_length"] = model_max_length
    return transformers.AutoTokenizer.from_pretrained(**kwargs)


def get_calibration_loader(
    name: str,
    *,
    nsamples: int,
    seed: int,
    seqlen: int,
    model: str,
    token: str | None,
    cache_dir: str | None,
    tokenizer: transformers.PreTrainedTokenizerBase | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if tokenizer is None:
        tokenizer = load_tokenizer(model, token=token, cache_dir=cache_dir, use_fast=False)

    normalized = name.lower().replace("-", "_")
    if normalized in {"wikitext2", "wikitext"}:
        return get_wikitext2_calibration(
            nsamples=nsamples,
            seed=seed,
            seqlen=seqlen,
            tokenizer=tokenizer,
            cache_dir=cache_dir,
        )
    if normalized == "c4":
        return get_c4_calibration(
            nsamples=nsamples,
            seed=seed,
            seqlen=seqlen,
            tokenizer=tokenizer,
            token=token,
            cache_dir=cache_dir,
        )
    if normalized in {"slim_pajama", "slimpajama"}:
        return get_streaming_text_calibration(
            "cerebras/SlimPajama-627B",
            fallback_dataset_path="DKYoon/SlimPajama-6B",
            nsamples=nsamples,
            seed=seed,
            seqlen=seqlen,
            tokenizer=tokenizer,
            token=token,
            cache_dir=cache_dir,
        )
    if normalized == "pile":
        return get_streaming_text_calibration(
            "ola13/small-the_pile",
            nsamples=nsamples,
            seed=seed,
            seqlen=seqlen,
            tokenizer=tokenizer,
            token=token,
            cache_dir=cache_dir,
        )
    raise ValueError(f"Unsupported calibration dataset: {name}")


def get_wikitext2_calibration(
    *,
    nsamples: int,
    seed: int,
    seqlen: int,
    tokenizer: transformers.PreTrainedTokenizerBase,
    cache_dir: str | None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    import datasets

    traindata = datasets.load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        cache_dir=cache_dir,
    )["train"]
    trainenc = tokenizer("\n\n".join(traindata["text"]), return_tensors="pt")

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader


def get_wikitext2_eval_tokens(
    tokenizer: transformers.PreTrainedTokenizerBase,
    *,
    cache_dir: str | None,
) -> TokenizerWrapper:
    import datasets

    testdata = datasets.load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        cache_dir=cache_dir,
    )["test"]
    old_model_max_length = tokenizer.model_max_length
    tokenizer.model_max_length = max(int(old_model_max_length), 10**12)
    try:
        testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")
    finally:
        tokenizer.model_max_length = old_model_max_length
    return TokenizerWrapper(testenc.input_ids)


def get_c4_calibration(
    *,
    nsamples: int,
    seed: int,
    seqlen: int,
    tokenizer: transformers.PreTrainedTokenizerBase,
    token: str | None,
    cache_dir: str | None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    candidates = [
        (("allenai/c4", "en"), None),
        (
            ("allenai/c4", "allenai--c4"),
            {"train": "en/c4-train.00000-of-01024.json.gz"},
        ),
    ]
    dataset = _load_dataset_with_fallback(
        candidates,
        split="train",
        cache_dir=cache_dir,
        token=token,
        streaming=True,
    )
    dataset = dataset.shuffle(seed=seed, buffer_size=10000)
    return _blocks_from_texts(_iter_text(dataset), tokenizer, nsamples, seqlen)


def get_streaming_text_calibration(
    dataset_path: str,
    *,
    fallback_dataset_path: str | None = None,
    nsamples: int,
    seed: int,
    seqlen: int,
    tokenizer: transformers.PreTrainedTokenizerBase,
    token: str | None,
    cache_dir: str | None,
    trust_remote_code: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    candidates = [((dataset_path,), None)]
    if fallback_dataset_path is not None:
        candidates.append(((fallback_dataset_path,), None))
    dataset = _load_dataset_with_fallback(
        candidates,
        split="train",
        cache_dir=cache_dir,
        token=token,
        streaming=True,
        trust_remote_code=trust_remote_code,
    )
    dataset = dataset.shuffle(seed=seed, buffer_size=10000)
    return _blocks_from_texts(_iter_text(dataset), tokenizer, nsamples, seqlen)


def _load_dataset_with_fallback(
    candidates: list[tuple[tuple[str, ...], dict[str, str] | None]],
    *,
    split: str,
    cache_dir: str | None,
    token: str | None,
    streaming: bool,
    trust_remote_code: bool = False,
):
    import datasets

    last_error: Exception | None = None
    for args, data_files in candidates:
        try:
            kwargs: dict[str, object] = {
                "split": split,
                "cache_dir": cache_dir,
                "token": token,
                "streaming": streaming,
            }
            if trust_remote_code:
                kwargs["trust_remote_code"] = True
            if data_files is not None:
                kwargs["data_files"] = data_files
            return datasets.load_dataset(*args, **kwargs)
        except Exception as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _iter_text(dataset: Iterable[dict[str, Any]], text_field: str = "text"):
    for row in dataset:
        text = row.get(text_field)
        if isinstance(text, str) and text.strip():
            yield text


def _blocks_from_texts(
    texts: Iterable[str],
    tokenizer: transformers.PreTrainedTokenizerBase,
    nsamples: int,
    seqlen: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    trainloader = []
    token_buffer: list[int] = []
    for text in texts:
        token_ids = tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        if not token_ids:
            continue
        token_buffer.extend(token_ids)
        while len(token_buffer) >= seqlen and len(trainloader) < nsamples:
            inp = torch.tensor(token_buffer[:seqlen], dtype=torch.long).unsqueeze(0)
            token_buffer = token_buffer[seqlen:]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        if len(trainloader) >= nsamples:
            return trainloader
    raise ValueError(f"Only built {len(trainloader)} calibration samples, requested {nsamples}")
