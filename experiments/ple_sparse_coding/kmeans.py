from __future__ import annotations

from typing import Optional

import torch


@torch.no_grad()
def assign_labels_gpu(x: torch.Tensor, centers: torch.Tensor, chunk: int) -> torch.Tensor:
    """Assign rows of ``x`` to nearest centers under squared Euclidean distance."""
    labels = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    center_norms = centers.square().sum(dim=1)
    for start in range(0, x.shape[0], int(chunk)):
        stop = min(start + int(chunk), x.shape[0])
        xb = x[start:stop]
        distances = center_norms.unsqueeze(0) - 2.0 * (xb @ centers.T)
        labels[start:stop] = distances.argmin(dim=1)
    return labels


@torch.no_grad()
def gpu_kmeans(
    x: torch.Tensor,
    num_codes: int,
    n_iter: int,
    chunk: int,
    seed: int,
    sample_weight: Optional[torch.Tensor] = None,
    verbose: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain Lloyd k-means on rows of ``x``. Returns centers and final labels."""
    if x.ndim != 2:
        raise ValueError(f"x must be a 2D matrix, got shape={tuple(x.shape)}")
    if x.shape[0] < int(num_codes):
        raise ValueError(f"Need at least {num_codes} rows for k-means, got {x.shape[0]}")

    generator = torch.Generator(device=x.device).manual_seed(int(seed))
    if sample_weight is not None:
        sample_weight = sample_weight.to(device=x.device, dtype=x.dtype).flatten()
        if sample_weight.numel() != x.shape[0]:
            raise ValueError(f"sample_weight has {sample_weight.numel()} rows, expected {x.shape[0]}")
        sample_weight = sample_weight.clamp_min(1.0e-8)
        init_idx = torch.multinomial(sample_weight, int(num_codes), replacement=False, generator=generator)
    else:
        init_idx = torch.randperm(x.shape[0], generator=generator, device=x.device)[: int(num_codes)]

    centers = x[init_idx].clone()
    prev_labels = None
    row_weight = None if sample_weight is None else sample_weight

    for iteration in range(int(n_iter)):
        labels = assign_labels_gpu(x, centers, int(chunk))
        new_centers = torch.zeros_like(centers)
        counts = torch.zeros(int(num_codes), dtype=x.dtype, device=x.device)
        if row_weight is None:
            new_centers.index_add_(0, labels, x)
            counts.index_add_(0, labels, torch.ones(x.shape[0], dtype=x.dtype, device=x.device))
        else:
            new_centers.index_add_(0, labels, x * row_weight.unsqueeze(1))
            counts.index_add_(0, labels, row_weight)

        nonempty = counts > 0
        new_centers[nonempty] = new_centers[nonempty] / counts[nonempty].unsqueeze(1)
        n_empty = int((~nonempty).sum().item())
        if n_empty:
            if row_weight is None:
                repl = torch.randperm(x.shape[0], generator=generator, device=x.device)[:n_empty]
            else:
                repl = torch.multinomial(row_weight, n_empty, replacement=False, generator=generator)
            new_centers[~nonempty] = x[repl]

        changed = (labels != prev_labels).float().mean().item() if prev_labels is not None else 1.0
        shift = (new_centers - centers).pow(2).sum().sqrt().item()
        if verbose:
            print(f"  iter {iteration + 1:02d}/{int(n_iter)}: shift={shift:.4f} changed={changed:.4f}")
        centers = new_centers
        prev_labels = labels
        if iteration > 0 and changed < 1.0e-4:
            break

    return centers, assign_labels_gpu(x, centers, int(chunk))
