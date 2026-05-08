# coding=utf-8
"""No-host-sync quantizer helpers for the standalone exact OBR backend."""

from __future__ import annotations

from contextlib import contextmanager
import types

import torch

from obr_standalone.quantization import asym_quant_dequant, sym_quant_dequant


def _infer_ready_without_sync(quantizer) -> bool:
    return bool(
        getattr(quantizer, "bits", 16) < 16
        and torch.is_tensor(getattr(quantizer, "scale", None))
        and quantizer.scale.numel() > 1
    )


def _ready_no_sync(self) -> bool:
    return bool(getattr(self, "_quantopt_ready", _infer_ready_without_sync(self)))


def _maxq_on_device(quantizer, device):
    maxq = quantizer.maxq
    return maxq.to(device) if torch.is_tensor(maxq) else maxq


def _find_params_weight_groupwise_no_sync(self, x) -> None:
    init_shape = x.shape
    x = x.reshape(
        x.shape[-2],
        x.shape[-1] // self.weight_groupsize,
        self.weight_groupsize,
    )

    xmax = torch.amax(x, dim=-1, keepdim=True)
    xmin = torch.amin(x, dim=-1, keepdim=True)

    if self.sym:
        xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
        self.scale = xmax / self.maxq
        self.zero = torch.zeros_like(self.scale)
    else:
        tmp = (xmin == 0) & (xmax == 0)
        xmin[tmp] = -1
        xmax[tmp] = +1
        self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
        self.zero = torch.round(-xmin / self.scale)

    self.scale = self.scale.repeat(1, 1, self.weight_groupsize)
    self.zero = self.zero.repeat(1, 1, self.weight_groupsize)

    if self.mse:
        best = torch.full([x.shape[0], x.shape[1]], float("inf"), device=x.device).type_as(x)
        for i in range(int(self.maxshrink * self.grid)):
            p = 1 - i / self.grid
            xmin1 = p * xmin
            xmax1 = p * xmax

            if self.sym:
                scale1 = xmax1 / self.maxq
                zero1 = torch.zeros_like(scale1)
                scale1 = scale1.repeat(1, 1, self.weight_groupsize)
                zero1 = zero1.repeat(1, 1, self.weight_groupsize)
                q = sym_quant_dequant(x, scale1, self.maxq)
            else:
                scale1 = (xmax1 - xmin1) / self.maxq
                zero1 = torch.round(-xmin1 / scale1)
                scale1 = scale1.repeat(1, 1, self.weight_groupsize)
                zero1 = zero1.repeat(1, 1, self.weight_groupsize)
                q = asym_quant_dequant(x, scale1, zero1, self.maxq)

            q -= x
            q.abs_()
            q.pow_(self.norm)
            err = torch.sum(q, -1)
            improved = err < best
            best = torch.where(improved, err, best)
            improved = improved.unsqueeze(-1)
            self.scale = torch.where(improved, scale1, self.scale)
            self.zero = torch.where(improved, zero1, self.zero)

    self.scale = self.scale.reshape(init_shape)
    self.zero = self.zero.reshape(init_shape)


def _find_params_no_sync(self, x) -> None:
    if self.bits == 16:
        self._quantopt_ready = False
        return

    dev = x.device
    self.maxq = self.maxq.to(dev)
    shape = x.shape

    if self.weight_groupsize > 0:
        _find_params_weight_groupwise_no_sync(self, x)
        self._quantopt_ready = True
        return

    if self.perchannel:
        x = x.flatten(1)
    else:
        x = x.flatten().unsqueeze(0)

    tmp = torch.zeros(x.shape[0], device=dev)
    xmin = torch.minimum(x.min(1)[0], tmp)
    xmax = torch.maximum(x.max(1)[0], tmp)

    if self.sym:
        xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
        self.scale = xmax / self.maxq
        self.zero = torch.zeros_like(self.scale)
    else:
        tmp = (xmin == 0) & (xmax == 0)
        xmin[tmp] = -1
        xmax[tmp] = +1
        self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
        self.zero = torch.round(-xmin / self.scale)

    if self.mse:
        best = torch.full([x.shape[0]], float("inf"), device=dev)
        for i in range(int(self.maxshrink * self.grid)):
            p = 1 - i / self.grid
            xmin1 = p * xmin
            xmax1 = p * xmax

            if self.sym:
                scale1 = xmax1 / self.maxq
                zero1 = torch.zeros_like(scale1)
                q = sym_quant_dequant(x, scale1.unsqueeze(1), self.maxq)
            else:
                scale1 = (xmax1 - xmin1) / self.maxq
                zero1 = torch.round(-xmin1 / scale1)
                q = asym_quant_dequant(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)

            q -= x
            q.abs_()
            q.pow_(self.norm)
            err = torch.sum(q, 1)
            improved = err < best
            best = torch.where(improved, err, best)
            self.scale = torch.where(improved, scale1, self.scale)
            self.zero = torch.where(improved, zero1, self.zero)

    if not self.perchannel:
        self.scale = self.scale.repeat(shape[0])
        self.zero = self.zero.repeat(shape[0])

    shape = [-1] + [1] * (len(shape) - 1)
    self.scale = self.scale.reshape(shape)
    self.zero = self.zero.reshape(shape)
    self._quantopt_ready = True


def fake_quantize_ready(quantizer) -> bool:
    return bool(getattr(quantizer, "bits", 16) < 16 and quantizer.ready())


def fake_quantize_cols_no_sync(quantizer, x, col_idx):
    x_dtype = x.dtype
    if not fake_quantize_ready(quantizer):
        return None, None, None

    scale, zero = quantizer._expand_scale_zero_for_columns(x, col_idx)
    maxq = _maxq_on_device(quantizer, x.device)
    if quantizer.sym:
        q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
        return (scale * q).to(x_dtype), q, scale

    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return (scale * (q - zero)).to(x_dtype), q, scale


def fake_quantize_no_sync(quantizer, x):
    x_dtype = x.dtype
    if not fake_quantize_ready(quantizer):
        return None, None, None

    scale = quantizer.scale.to(x.device)
    maxq = _maxq_on_device(quantizer, x.device)
    if quantizer.sym:
        q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
        return (scale * q).to(x_dtype), q, scale

    zero = quantizer.zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return (scale * (q - zero)).to(x_dtype), q, scale


def _fake_quantize_cols_method(self, x, col_idx):
    return fake_quantize_cols_no_sync(self, x, col_idx)


def _fake_quantize_method(self, x):
    return fake_quantize_no_sync(self, x)


def _quantize_row_subset_method(self, x, row_idx, col_idx):
    x_dtype = x.dtype
    if not fake_quantize_ready(self):
        return x

    if not torch.is_tensor(col_idx):
        col_idx = torch.tensor(col_idx, device=x.device, dtype=torch.long)
    else:
        col_idx = col_idx.to(device=x.device, dtype=torch.long)

    x = x.reshape(-1)
    if col_idx.numel() != x.numel():
        raise ValueError(
            f"Subset column count mismatch: got {col_idx.numel()} indices "
            f"for row subset with {x.numel()} values"
        )

    scale = self.scale[row_idx].to(x.device).reshape(-1)
    zero = self.zero[row_idx].to(x.device).reshape(-1)
    if scale.numel() == 1:
        scale = scale.expand_as(x)
        zero = zero.expand_as(x)
    else:
        scale = scale[col_idx]
        zero = zero[col_idx]

    maxq = _maxq_on_device(self, x.device)
    if self.sym:
        q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
        return (scale * q).to(x_dtype)

    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return (scale * (q - zero)).to(x_dtype)


@contextmanager
def install_no_sync_quantizer_methods(quantizer):
    originals = {}

    def replace(name, func):
        originals[name] = getattr(quantizer, name)
        setattr(quantizer, name, types.MethodType(func, quantizer))

    quantizer._quantopt_ready = _infer_ready_without_sync(quantizer)
    replace("ready", _ready_no_sync)
    replace("find_params", _find_params_no_sync)
    replace("find_params_weight_groupwise", _find_params_weight_groupwise_no_sync)
    replace("fake_quantize", _fake_quantize_method)
    replace("fake_quantize_cols", _fake_quantize_cols_method)
    replace("quantize_row_subset", _quantize_row_subset_method)

    try:
        yield quantizer
    finally:
        for name, original in originals.items():
            setattr(quantizer, name, original)
