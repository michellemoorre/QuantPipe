from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F

from pipeline.quantization.packed_checkpoint import (
    _decode_codes,
    _groups_per_superblock,
    _payload_group_count,
)


class TrainablePackedWeightCore(torch.nn.Module):
    """Packed weight with frozen codes and trainable superblock side-channel scales."""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        train_scale_d: bool = True,
        train_min_d: bool = False,
        storage_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if not bool(payload.get("scale_quantization", False)):
            raise ValueError("Trainable packed scales require a payload with scale_quantization=true.")
        if "scale_q" not in payload or "scale_d" not in payload:
            raise ValueError("Trainable packed scales require scale_q and scale_d side channels.")

        self.payload_template = {
            key: value.detach().cpu().contiguous() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
            for key, value in payload.items()
            if key not in {"scale_d", "min_d", "group_scales", "group_mins"}
        }
        self.storage_dtype = storage_dtype
        self.rows, self.columns = [int(value) for value in payload["shape"]]
        self.block_size = int(payload["block_size"])
        self.symmetric = bool(payload.get("symmetric", True))
        self.groups_per_super = _groups_per_superblock(payload)
        self.groups = _payload_group_count(payload)

        codes = _decode_codes(payload).detach().cpu().contiguous()
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scale_q", payload["scale_q"].detach().cpu().contiguous(), persistent=False)

        scale_d = payload["scale_d"].detach().float().cpu().contiguous()
        self.scale_d = torch.nn.Parameter(scale_d, requires_grad=bool(train_scale_d))

        if not self.symmetric:
            if "min_q" not in payload or "min_d" not in payload:
                raise ValueError("Asymmetric trainable packed scales require min_q and min_d side channels.")
            self.register_buffer("min_q", payload["min_q"].detach().cpu().contiguous(), persistent=False)
            min_d = payload["min_d"].detach().float().cpu().contiguous()
            self.min_d = torch.nn.Parameter(min_d, requires_grad=bool(train_min_d))
        else:
            self.min_q = None
            self.min_d = None

    def weight(self, *, dtype: torch.dtype | None = None, device: torch.device | str | None = None) -> torch.Tensor:
        target_device = torch.device(device) if device is not None else self.scale_d.device
        target_dtype = dtype or self.scale_d.dtype
        codes = self.codes.to(device=target_device)
        scale_q = self.scale_q.to(device=target_device)
        scale_d = self.scale_d.to(device=target_device, dtype=torch.float32)
        scales = (
            scale_q.float().reshape(self.rows, self.groups // self.groups_per_super, self.groups_per_super)
            * scale_d.reshape(self.rows, self.groups // self.groups_per_super, 1)
        ).reshape(self.rows, self.groups)
        dequant = codes.float() * scales.unsqueeze(-1)
        if not self.symmetric:
            if self.min_q is None or self.min_d is None:
                raise AssertionError("asymmetric packed core is missing min side channels")
            min_q = self.min_q.to(device=target_device)
            min_d = self.min_d.to(device=target_device, dtype=torch.float32)
            mins = (
                min_q.float().reshape(self.rows, self.groups // self.groups_per_super, self.groups_per_super)
                * min_d.reshape(self.rows, self.groups // self.groups_per_super, 1)
            ).reshape(self.rows, self.groups)
            dequant = dequant - mins.unsqueeze(-1)
        return dequant.reshape(self.rows, -1)[:, : self.columns].to(dtype=target_dtype).contiguous()

    def to_packed_payload(self) -> dict[str, Any]:
        payload = {
            key: value.detach().cpu().contiguous() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
            for key, value in self.payload_template.items()
        }
        payload["scale_d"] = self.scale_d.detach().cpu().to(self.storage_dtype).contiguous()
        if not self.symmetric:
            if self.min_d is None:
                raise AssertionError("asymmetric packed core is missing min_d")
            payload["min_d"] = self.min_d.detach().cpu().to(self.storage_dtype).contiguous()
        return payload


class TrainablePackedEmbedding(torch.nn.Module):
    def __init__(self, core: TrainablePackedWeightCore, reference: torch.nn.Embedding) -> None:
        super().__init__()
        self.core = core
        self.compute_dtype = reference.weight.dtype
        self.num_embeddings = int(reference.num_embeddings)
        self.embedding_dim = int(reference.embedding_dim)
        self.padding_idx = reference.padding_idx
        self.max_norm = reference.max_norm
        self.norm_type = reference.norm_type
        self.scale_grad_by_freq = reference.scale_grad_by_freq
        self.sparse = reference.sparse

    @property
    def weight(self) -> torch.Tensor:
        return self.core.weight(dtype=self.compute_dtype, device=self.core.scale_d.device)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.embedding(
            input,
            self.core.weight(dtype=self.compute_dtype, device=input.device),
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )


class TrainablePackedLinear(torch.nn.Module):
    def __init__(self, core: TrainablePackedWeightCore, reference: torch.nn.Linear) -> None:
        super().__init__()
        self.core = core
        self.compute_dtype = reference.weight.dtype
        self.in_features = int(reference.in_features)
        self.out_features = int(reference.out_features)
        if reference.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = torch.nn.Parameter(reference.bias.detach().clone(), requires_grad=False)

    @property
    def weight(self) -> torch.Tensor:
        return self.core.weight(dtype=self.compute_dtype, device=self.core.scale_d.device)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.core.weight(dtype=self.compute_dtype, device=input.device), self.bias)
