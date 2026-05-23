from __future__ import annotations

from typing import Any

import torch


def _costs_for_alpha(alpha: torch.Tensor, costs: torch.Tensor) -> torch.Tensor:
    costs = costs.to(device=alpha.device, dtype=alpha.dtype)
    if costs.shape == alpha.shape:
        return costs
    if costs.ndim == 1 and costs.shape[0] == alpha.shape[-1]:
        return costs.reshape(1, -1).expand_as(alpha)
    raise ValueError(f"costs shape {tuple(costs.shape)} is incompatible with alpha {tuple(alpha.shape)}")


def expected_budget(
    alpha: torch.Tensor,
    costs: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    local_costs = _costs_for_alpha(alpha, costs)
    probs = torch.softmax(alpha, dim=-1)
    row_budget = (probs * local_costs).sum(dim=-1)
    if weights is not None:
        row_budget = row_budget * weights.to(device=alpha.device, dtype=alpha.dtype)
    return row_budget.sum()


def budget_normal(
    alpha: torch.Tensor,
    costs: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    local_costs = _costs_for_alpha(alpha, costs)
    probs = torch.softmax(alpha, dim=-1)
    expected = (probs * local_costs).sum(dim=-1, keepdim=True)
    normal = probs * (local_costs - expected)
    if weights is not None:
        normal = normal * weights.to(device=alpha.device, dtype=alpha.dtype).unsqueeze(-1)
    return normal


def project_gradient(
    alpha: torch.Tensor,
    costs: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> dict[str, float]:
    if alpha.grad is None:
        raise ValueError("alpha.grad is None")
    with torch.no_grad():
        normal = budget_normal(alpha, costs, weights)
        normal_flat = normal.reshape(-1)
        grad_flat = alpha.grad.reshape(-1)
        raw_norm = float(grad_flat.norm().item())
        coeff = (grad_flat @ normal_flat) / (normal_flat @ normal_flat + 1e-12)
        alpha.grad.sub_(coeff * normal)
        projected_norm = float(alpha.grad.norm().item())
    return {
        "projection_coeff": float(coeff.item()),
        "raw_grad_norm": raw_norm,
        "projected_grad_norm": projected_norm,
    }


def retraction(
    alpha: torch.Tensor,
    costs: torch.Tensor,
    target: float,
    weights: torch.Tensor | None = None,
    *,
    max_iter: int = 80,
    tol: float = 1.0,
) -> float:
    local_costs = _costs_for_alpha(alpha, costs)

    def budget_at(shift: float) -> float:
        with torch.no_grad():
            shifted = alpha + float(shift) * local_costs
            return float(expected_budget(shifted, local_costs, weights).item())

    current = budget_at(0.0)
    if abs(current - float(target)) <= float(tol):
        return current

    lo, hi = -1.0, 1.0
    for _ in range(80):
        if budget_at(lo) <= target <= budget_at(hi):
            break
        if budget_at(hi) < target:
            hi *= 2.0
        if budget_at(lo) > target:
            lo *= 2.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        value = budget_at(mid)
        if abs(value - float(target)) <= float(tol):
            lo = hi = mid
            break
        if value > target:
            hi = mid
        else:
            lo = mid

    shift = 0.5 * (lo + hi)
    with torch.no_grad():
        alpha.add_(shift * local_costs)
    return budget_at(0.0)


def vector_transport(
    optimizer: Any,
    alpha: torch.Tensor,
    costs: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> None:
    with torch.no_grad():
        normal = budget_normal(alpha, costs, weights)
        normal_flat = normal.reshape(-1)
        denom = normal_flat @ normal_flat + 1e-12
        for group in optimizer.param_groups:
            for param in group["params"]:
                state = optimizer.state.get(param)
                if not state or "exp_avg" not in state:
                    continue
                moment = state["exp_avg"]
                coeff = (moment.reshape(-1) @ normal_flat) / denom
                moment.sub_(coeff * normal)
