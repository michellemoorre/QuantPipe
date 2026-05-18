"""Standalone OBR wrapper state and activation statistics."""

from __future__ import annotations

import math

import torch


class OBRWrapper:
    """Collect Hessian-like OBR statistics for one linear layer."""

    def __init__(self, layer: torch.nn.Module):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.qep_cross = None
        self.nsamples = 0
        self.scaler_row = torch.zeros((self.columns,), device=self.dev)
        self.name = None
        self.quantizer = None

    def add_batch(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        target_inp: torch.Tensor | None = None,
        sample_count: int | None = None,
    ) -> None:
        del out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        if target_inp is not None and len(target_inp.shape) == 2:
            target_inp = target_inp.unsqueeze(0)
        tmp = int(sample_count) if sample_count is not None else int(inp.shape[0])
        if tmp < 1:
            raise ValueError(f"sample_count must be >= 1, got {tmp}")
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        if target_inp is not None and len(target_inp.shape) == 3:
            target_inp = target_inp.reshape((-1, target_inp.shape[-1]))
        if target_inp is not None and target_inp.shape != inp.shape:
            raise ValueError(
                f"QEP target/input shape mismatch: target={tuple(target_inp.shape)} "
                f"input={tuple(inp.shape)}"
            )

        inp = inp.t()
        if target_inp is not None:
            target_inp = target_inp.t().to(inp.device)

        ratio = self.nsamples / (self.nsamples + tmp)
        self.scaler_row *= ratio
        self.H *= ratio
        if self.qep_cross is not None:
            self.qep_cross *= ratio
        self.nsamples += tmp

        self.scaler_row += torch.norm(inp.float(), p=2, dim=-1) ** 2 / self.nsamples
        scaled_inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += scaled_inp.matmul(scaled_inp.t())
        if target_inp is not None:
            if self.qep_cross is None:
                self.qep_cross = torch.zeros_like(self.H)
            scaled_drift = math.sqrt(2 / self.nsamples) * (target_inp.float() - inp.float())
            self.qep_cross += scaled_drift.matmul(scaled_inp.t())

    def free(self) -> None:
        self.H = None
        self.qep_cross = None
        self.scaler_row = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
