# coding=utf-8
"""Weight-only quantization API used by standalone OBR backends."""

from __future__ import annotations

import torch


def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero


def asym_dequant(q, scale, zero):
    return scale * (q - zero)


def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))


def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
    return q, scale


def sym_dequant(q, scale):
    return scale * q


def sym_quant_dequant(x, scale, maxq):
    return sym_dequant(*sym_quant(x, scale, maxq))


class STEQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, maxq):
        scale = scale.to(x.device)
        q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
        return scale * q

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


class AsymSTEQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, zero, maxq):
        scale = scale.to(x.device)
        zero = zero.to(x.device)
        q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
        return scale * (q - zero)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


class WeightQuantizer(torch.nn.Module):
    """Minimal SpinQuant-compatible weight quantizer for OBR."""

    def __init__(self, shape: int = 1) -> None:
        super().__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(
        self,
        bits,
        perchannel: bool = False,
        sym: bool = True,
        mse: bool = False,
        norm: float = 2.4,
        grid: int = 100,
        maxshrink: float = 0.8,
        weight_groupsize: int = -1,
    ) -> None:
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.weight_groupsize = weight_groupsize
        if sym:
            self.maxq = torch.tensor(2 ** (bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

    def find_params_weight_groupwise(self, x) -> None:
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
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]

        self.scale = self.scale.reshape(init_shape)
        self.zero = self.zero.reshape(init_shape)

    def find_params(self, x) -> None:
        if self.bits == 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape

        if self.weight_groupsize > 0:
            self.find_params_weight_groupwise(x)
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
                    q = asym_quant_dequant(
                        x,
                        scale1.unsqueeze(1),
                        zero1.unsqueeze(1),
                        self.maxq,
                    )

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
        if not self.perchannel:
            tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)

    def quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            if self.sym:
                return STEQuantize.apply(x, self.scale, self.maxq).to(x_dtype)
            return AsymSTEQuantize.apply(x, self.scale, self.zero, self.maxq).to(x_dtype)
        return x

    def fake_quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            scale = self.scale.to(x.device)
            if self.sym:
                q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
                return (scale * q).to(x_dtype), q, scale
            zero = self.zero.to(x.device)
            q = torch.clamp(torch.round(x / scale) + zero, 0, self.maxq)
            return (scale * (q - zero)).to(x_dtype), q, scale
        return None, None, None

    def _expand_scale_zero_for_columns(self, x, col_idx):
        if col_idx is None:
            raise ValueError("col_idx must be provided for subset quantization")
        if x.ndim != 2:
            raise ValueError(f"Expected 2D tensor for subset quantization, got shape {tuple(x.shape)}")

        if not torch.is_tensor(col_idx):
            col_idx = torch.tensor(col_idx, device=x.device, dtype=torch.long)
        else:
            col_idx = col_idx.to(device=x.device, dtype=torch.long)

        if col_idx.numel() != x.shape[1]:
            raise ValueError(
                f"Subset column count mismatch: got {col_idx.numel()} indices "
                f"for tensor with {x.shape[1]} columns"
            )

        scale = self.scale.to(x.device)
        zero = self.zero.to(x.device)

        if self.weight_groupsize > 0:
            scale = scale[:, col_idx]
            zero = zero[:, col_idx]
        elif self.perchannel:
            scale = scale.expand(x.shape[0], x.shape[1])
            zero = zero.expand(x.shape[0], x.shape[1])
        else:
            scale = scale.expand(x.shape[0], x.shape[1])
            zero = zero.expand(x.shape[0], x.shape[1])

        return scale, zero

    def fake_quantize_cols(self, x, col_idx):
        x_dtype = x.dtype
        if not (self.ready() and self.bits < 16):
            return None, None, None

        scale, zero = self._expand_scale_zero_for_columns(x, col_idx)
        if self.sym:
            q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
            return (scale * q).to(x_dtype), q, scale

        q = torch.clamp(torch.round(x / scale) + zero, 0, self.maxq)
        return (scale * (q - zero)).to(x_dtype), q, scale

    def quantize_one_row(self, x, row_idx):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            if self.sym:
                scale = self.scale[row_idx].to(x.device)
                q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
                q = scale * q
                return q.to(x_dtype)
            raise NotImplementedError
        return x

    def quantize_row_subset(self, x, row_idx, col_idx):
        x_dtype = x.dtype
        if not (self.ready() and self.bits < 16):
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

        if self.sym:
            q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
            return (scale * q).to(x_dtype)

        q = torch.clamp(torch.round(x / scale) + zero, 0, self.maxq)
        return (scale * (q - zero)).to(x_dtype)

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)
