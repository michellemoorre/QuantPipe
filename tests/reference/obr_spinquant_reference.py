from __future__ import annotations

import math

import torch


def wanda_pruning(
    weight: torch.Tensor,
    scaler_row: torch.Tensor,
    *,
    sparsity_ratio: float,
    prune_n: int = 0,
    prune_m: int = 0,
) -> torch.Tensor:
    weight = torch.abs(weight.data)
    activation = torch.sqrt(scaler_row.reshape((1, -1)))

    weight_metric = weight * activation
    weight_mask = torch.zeros_like(weight_metric) == 1
    if prune_n != 0:
        for start in range(weight_metric.shape[1]):
            if start % prune_m == 0:
                block = weight_metric[:, start : (start + prune_m)].float()
                weight_mask.scatter_(
                    1,
                    start + torch.topk(block, prune_n, dim=1, largest=False)[1],
                    True,
                )
    else:
        sorted_res = torch.sort(weight_metric, dim=-1, stable=True)
        indices = sorted_res[1][:, : int(weight_metric.shape[1] * sparsity_ratio)]
        weight_mask.scatter_(1, indices, True)

    return (~weight_mask).to(weight)


def sym_quant_dequant(x: torch.Tensor, scale: torch.Tensor, maxq: torch.Tensor) -> torch.Tensor:
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
    return scale * q


class ReferenceWeightQuantizer(torch.nn.Module):
    def __init__(self, shape: int = 1) -> None:
        super().__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(
        self,
        bits: int,
        *,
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

    def find_params_weight_groupwise(self, x: torch.Tensor) -> None:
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
        self.scale = self.scale.reshape(init_shape)
        self.zero = self.zero.reshape(init_shape)

    def find_params(self, x: torch.Tensor) -> None:
        if self.bits == 16:
            return
        self.maxq = self.maxq.to(x.device)

        shape = x.shape

        if self.weight_groupsize > 0:
            self.find_params_weight_groupwise(x)
            return
        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=x.device)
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

        if not self.perchannel:
            repeats = shape[0]
            self.scale = self.scale.repeat(repeats)
            self.zero = self.zero.repeat(repeats)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        if self.ready() and self.bits < 16:
            if self.sym:
                return sym_quant_dequant(x, self.scale, self.maxq).to(x.dtype)
            raise NotImplementedError("Reference helper only supports symmetric quantization.")
        return x

    def fake_quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ready() and self.bits < 16:
            scale = self.scale.to(x.device)
            q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
            return (scale * q).to(x.dtype), q, scale
        return None, None, None

    def quantize_one_row(self, x: torch.Tensor, row_idx: int) -> torch.Tensor:
        if self.ready() and self.bits < 16:
            scale = self.scale[row_idx].to(x.device)
            q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
            return (scale * q).to(x.dtype)
        return x

    def ready(self) -> bool:
        return torch.all(self.scale != 0)


class ReferenceObrStats:
    def __init__(self, columns: int, *, device: torch.device | str = "cpu") -> None:
        self.H = torch.zeros((columns, columns), device=device)
        self.nsamples = 0
        self.scaler_row = torch.zeros((columns,), device=device)

    def add_batch(self, inp: torch.Tensor) -> None:
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        batch_count = inp.shape[0]
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
        self.scaler_row *= self.nsamples / (self.nsamples + batch_count)
        self.H *= self.nsamples / (self.nsamples + batch_count)
        self.nsamples += batch_count
        self.scaler_row += torch.norm(inp.float(), p=2, dim=-1) ** 2 / self.nsamples
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())


def obr_rtn_quantization(weight: torch.Tensor, quantizer: ReferenceWeightQuantizer) -> torch.Tensor:
    q, _q_int, _q_scale = quantizer.fake_quantize(weight)
    return q


def obr_gptq_quantization(
    weight: torch.Tensor,
    quantizer: ReferenceWeightQuantizer,
    xtx: torch.Tensor,
    *,
    blocksize: int,
    weight_mask: torch.Tensor,
    obr_alpha: float,
) -> torch.Tensor:
    columns = weight.shape[1]
    q_out = torch.zeros_like(weight)
    h = torch.linalg.cholesky(xtx)
    h = torch.cholesky_inverse(h)
    hinv = torch.linalg.cholesky(h, upper=True)

    for start in range(0, columns, blocksize):
        if start < obr_alpha * columns:
            continue
        stop = min(start + blocksize, columns)
        count = stop - start

        work_block = weight[:, start:stop].clone()
        quantized_block = torch.zeros_like(work_block)
        err_block = torch.zeros_like(work_block)
        hinv_block = hinv[start:stop, start:stop]

        for inner in range(count):
            col_idx = start + inner
            column = work_block[:, inner]
            d = hinv_block[inner, inner]
            quantized_col, _int_weight, _scale = quantizer.fake_quantize(column.unsqueeze(1))
            quantized_col = quantized_col.flatten()
            quantized_col = quantized_col * weight_mask[:, col_idx]

            quantized_block[:, inner] = quantized_col
            err = (column - quantized_col) / d
            work_block[:, inner:] -= err.unsqueeze(1).matmul(hinv_block[inner, inner:].unsqueeze(0))
            err_block[:, inner] = err

        q_out[:, start:stop] = quantized_block
        if stop < columns:
            weight[:, stop:] -= err_block.matmul(hinv[start:stop, stop:])

    return q_out[:, int(obr_alpha * columns) :]


def reference_optimal_brain_restoration(
    *,
    weight: torch.Tensor,
    xtx: torch.Tensor,
    scaler_row: torch.Tensor,
    quantizer: ReferenceWeightQuantizer,
    percdamp: float = 0.01,
    sparsity_ratio: float = 0.5,
    prune_n: int = 0,
    prune_m: int = 0,
    obr_rtn: bool = False,
    obr_alpha: float = 0.5,
    blocksize: int = 128,
) -> dict[str, torch.Tensor]:
    weight = weight.clone().float()
    if not quantizer.ready():
        quantizer.find_params(weight)

    xtx = xtx.clone().float()
    dead = torch.diag(xtx) == 0
    xtx[dead, dead] = 1
    weight[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(xtx))
    xtx += damp * torch.eye(xtx.size(0), device=xtx.device)

    weight_mask = wanda_pruning(
        weight=weight,
        scaler_row=scaler_row,
        sparsity_ratio=sparsity_ratio,
        prune_n=prune_n,
        prune_m=prune_m,
    )
    sparse_weight = weight * weight_mask
    delta = torch.zeros_like(weight)

    split_index = int(weight.shape[1] * obr_alpha)

    for row_idx in range(weight.shape[0]):
        mask_row = weight_mask[row_idx].bool()
        retained = torch.nonzero(mask_row, as_tuple=False).squeeze(1)
        evicted = torch.nonzero(~mask_row, as_tuple=False).squeeze(1)
        if retained.numel() == 0 or evicted.numel() == 0:
            continue

        h_ii = xtx[retained][:, retained]
        h_iz = xtx[retained][:, evicted]
        w_z = weight[row_idx, evicted]
        b = h_iz.matmul(w_z)

        chol = torch.linalg.cholesky(h_ii)
        delta_row = torch.cholesky_solve(b.unsqueeze(-1), chol).squeeze(-1)

        retained_weight = sparse_weight[row_idx, retained].clone() + delta_row
        quantized = quantizer.quantize_one_row(retained_weight, row_idx)
        quant_error = retained_weight - quantized

        partition_point = torch.searchsorted(retained, split_index, right=False)
        left = torch.arange(0, partition_point, device=retained.device)
        right = torch.arange(partition_point, retained.shape[0], device=retained.device)
        if left.numel() > 0 and right.numel() > 0:
            h_comp_left = h_ii[right][:, left]
            h_comp_right = h_ii[right][:, right]
            b2 = h_comp_left.matmul(quant_error[left])
            chol2 = torch.linalg.cholesky(h_comp_right)
            comp_delta = torch.cholesky_solve(b2.unsqueeze(-1), chol2).squeeze(-1)
            delta_row[right] += comp_delta

        delta[row_idx, retained] = delta_row

    restored = sparse_weight + delta
    if obr_rtn:
        quantized = obr_rtn_quantization(restored, quantizer)
    else:
        quantized_left = quantizer.fake_quantize(restored[:, :split_index])[0]
        quantized_right = obr_gptq_quantization(
            restored.clone(),
            quantizer,
            xtx,
            blocksize=blocksize,
            weight_mask=weight_mask,
            obr_alpha=obr_alpha,
        )
        quantized = torch.cat((quantized_left, quantized_right), dim=1)

    return {
        "mask": weight_mask,
        "sparse_weight": sparse_weight,
        "delta": delta,
        "restored": restored,
        "quantized": quantized,
        "xtx_damped": xtx,
    }
