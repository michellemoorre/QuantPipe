from __future__ import annotations

import math
from typing import Any

import torch


def _flatten_feature_rows(inp: torch.Tensor) -> torch.Tensor:
    if inp.ndim == 2:
        inp = inp.unsqueeze(0)

    if inp.ndim == 3:
        return inp.reshape((-1, inp.shape[-1]))
    return inp.reshape(-1, inp.shape[-1])


class ActivationXTXCollector:
    def __init__(self, named_modules: list[tuple[str, Any]]) -> None:
        self._stats = {
            name: ModuleSecondOrderStats(module)
            for name, module in named_modules
        }
        self._handles: list[Any] = []

    def register(self) -> None:
        if self._handles:
            return
        for name, module in self._stats.items():
            self._handles.append(module.layer.register_forward_hook(self._make_hook(name)))

    def remove(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {
            name: module.xtx.detach().to(dtype=torch.float32).cpu().clone()
            for name, module in self._stats.items()
        }

    def _make_hook(self, name: str) -> Any:
        def _hook(_module: Any, inputs: tuple[Any, ...], _output: Any) -> None:
            if not inputs:
                return
            inp = inputs[0]
            if not isinstance(inp, torch.Tensor):
                return
            self._stats[name].add_batch(inp.detach())

        return _hook


class ActivationNormCollector:
    def __init__(self, named_modules: list[tuple[str, Any]]) -> None:
        self._stats = {
            name: ModuleActivationNormStats(module)
            for name, module in named_modules
        }
        self._handles: list[Any] = []

    def register(self) -> None:
        if self._handles:
            return
        for name, module in self._stats.items():
            self._handles.append(module.layer.register_forward_hook(self._make_hook(name)))

    def remove(self) -> None:
        while self._handles:
            self._handles.pop().remove()

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {
            name: module.activation_norms.detach().to(dtype=torch.float32).cpu().clone()
            for name, module in self._stats.items()
        }

    def _make_hook(self, name: str) -> Any:
        def _hook(_module: Any, inputs: tuple[Any, ...], _output: Any) -> None:
            if not inputs:
                return
            inp = inputs[0]
            if not isinstance(inp, torch.Tensor):
                return
            self._stats[name].add_batch(inp.detach())

        return _hook


class ModuleSecondOrderStats:
    def __init__(self, layer: Any) -> None:
        self.layer = layer
        self.device = layer.weight.device
        columns = int(layer.weight.shape[1])
        self.xtx = torch.zeros((columns, columns), device=self.device, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp: torch.Tensor) -> None:
        inp = _flatten_feature_rows(inp)
        sample_count = int(inp.shape[0])
        inp = inp.t().to(dtype=torch.float32, device=self.device)
        if sample_count <= 0:
            return

        self.xtx *= self.nsamples / (self.nsamples + sample_count)
        self.nsamples += sample_count
        inp = math.sqrt(2.0 / self.nsamples) * inp
        self.xtx += inp.matmul(inp.t())


class ModuleActivationNormStats:
    def __init__(self, layer: Any) -> None:
        self.layer = layer
        self.device = layer.weight.device
        columns = int(layer.weight.shape[1])
        self.sum_sq = torch.zeros((columns,), device=self.device, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp: torch.Tensor) -> None:
        inp = _flatten_feature_rows(inp).to(dtype=torch.float32, device=self.device)
        sample_count = int(inp.shape[0])
        if sample_count <= 0:
            return

        self.sum_sq += inp.pow(2).sum(dim=0)
        self.nsamples += sample_count

    @property
    def activation_norms(self) -> torch.Tensor:
        if self.nsamples <= 0:
            return torch.zeros_like(self.sum_sq)
        return (self.sum_sq / self.nsamples).sqrt()
