#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.ple_sparse_coding.codec import (
    _refresh_dictionary_from_residuals,
    batched_omp,
    batched_shared_support_omp,
)


def _reconstruct(x: torch.Tensor, dictionary: torch.Tensor, idx: torch.Tensor, coefs: torch.Tensor) -> torch.Tensor:
    atoms = dictionary[idx]
    return (coefs.unsqueeze(-1) * atoms).sum(dim=1)


def _mse(x: torch.Tensor, recon: torch.Tensor) -> float:
    return float((x - recon).square().mean().item())


def _check_independent() -> None:
    gen = torch.Generator(device="cpu").manual_seed(0)
    dictionary = torch.randn(128, 24, generator=gen)
    dictionary = dictionary / dictionary.norm(dim=1, keepdim=True).clamp_min(1e-6)
    x = torch.randn(96, 24, generator=gen)

    idx1, coef1 = batched_omp(x, dictionary, num_sparse=5, batch_size=17, candidate_top_m=1)
    idx8, coef8 = batched_omp(x, dictionary, num_sparse=5, batch_size=17, candidate_top_m=8)

    err1 = _mse(x, _reconstruct(x, dictionary, idx1, coef1))
    err8 = _mse(x, _reconstruct(x, dictionary, idx8, coef8))
    if err8 > err1 + 1e-5:
        raise AssertionError(f"independent topM refit worsened MSE: top1={err1} top8={err8}")

    weight = torch.linspace(0.5, 2.0, dictionary.shape[1])
    idx_w, coef_w = batched_omp(
        x,
        dictionary,
        num_sparse=5,
        batch_size=17,
        candidate_top_m=4,
        objective_weight=weight,
    )
    if idx_w.shape != idx1.shape or coef_w.shape != coef1.shape:
        raise AssertionError("weighted independent OMP returned unexpected shapes")

    idx_ols, coef_ols = batched_omp(
        x,
        dictionary,
        num_sparse=5,
        batch_size=17,
        support_search_method="ols",
        ols_candidate_chunk=19,
    )
    err_ols = _mse(x, _reconstruct(x, dictionary, idx_ols, coef_ols))
    if err_ols > err1 + 1e-5:
        raise AssertionError(f"independent OLS support worsened MSE: top1={err1} ols={err_ols}")

    refreshed, stats = _refresh_dictionary_from_residuals(
        x,
        dictionary,
        idx1,
        coef1,
        replace_fraction=0.05,
        batch_size=17,
    )
    if refreshed.shape != dictionary.shape or not stats.get("enabled"):
        raise AssertionError("residual refresh returned unexpected output")
    refreshed_km, stats_km = _refresh_dictionary_from_residuals(
        x,
        dictionary,
        idx1,
        coef1,
        replace_fraction=0.05,
        batch_size=17,
        method="residual_kmeans",
        oversample=4,
        kmeans_iters=2,
        kmeans_chunk=23,
        seed=2,
    )
    if (
        refreshed_km.shape != dictionary.shape
        or stats_km.get("method") != "residual_kmeans"
        or stats_km.get("source_pool_size", 0) <= stats_km.get("num_replaced", 0)
    ):
        raise AssertionError("residual k-means refresh returned unexpected output")
    refreshed_diverse, stats_diverse = _refresh_dictionary_from_residuals(
        x,
        dictionary,
        idx1,
        coef1,
        replace_fraction=0.05,
        batch_size=17,
        method="diverse_top_residual",
        oversample=4,
        diversity_strength=0.5,
        seed=3,
    )
    if (
        refreshed_diverse.shape != dictionary.shape
        or stats_diverse.get("method") != "diverse_top_residual"
        or stats_diverse.get("source_pool_size", 0) <= stats_diverse.get("num_replaced", 0)
    ):
        raise AssertionError("diverse residual refresh returned unexpected output")
    idx_r, coef_r = batched_omp(x, refreshed, num_sparse=5, batch_size=17, candidate_top_m=1)
    if idx_r.shape != idx1.shape or coef_r.shape != coef1.shape:
        raise AssertionError("residual-refresh independent OMP returned unexpected shapes")


def _check_shared() -> None:
    gen = torch.Generator(device="cpu").manual_seed(1)
    dictionaries = []
    xs = []
    for _ in range(2):
        dictionary = torch.randn(96, 20, generator=gen)
        dictionary = dictionary / dictionary.norm(dim=1, keepdim=True).clamp_min(1e-6)
        dictionaries.append(dictionary)
        xs.append(torch.randn(80, 20, generator=gen))

    idx1, coef1 = batched_shared_support_omp(
        xs,
        dictionaries,
        num_sparse=4,
        batch_size=13,
        score_mode="l2",
        candidate_top_m=1,
    )
    idx8, coef8 = batched_shared_support_omp(
        xs,
        dictionaries,
        num_sparse=4,
        batch_size=13,
        score_mode="l2",
        candidate_top_m=8,
    )

    err1 = 0.0
    err8 = 0.0
    for layer_idx, (x, dictionary) in enumerate(zip(xs, dictionaries)):
        err1 += _mse(x, _reconstruct(x, dictionary, idx1, coef1[layer_idx]))
        err8 += _mse(x, _reconstruct(x, dictionary, idx8, coef8[layer_idx]))
    if err8 > err1 + 1e-5:
        raise AssertionError(f"shared topM refit worsened MSE: top1={err1} top8={err8}")

    weights = [torch.linspace(0.5, 2.0, dictionary.shape[1]) for dictionary in dictionaries]
    idx_w, coef_w = batched_shared_support_omp(
        xs,
        dictionaries,
        num_sparse=4,
        batch_size=13,
        score_mode="l2",
        candidate_top_m=4,
        objective_weights=weights,
    )
    if idx_w.shape != idx1.shape or coef_w.shape != coef1.shape:
        raise AssertionError("weighted shared OMP returned unexpected shapes")

    idx_ols, coef_ols = batched_shared_support_omp(
        xs,
        dictionaries,
        num_sparse=4,
        batch_size=13,
        score_mode="l2",
        support_search_method="summed_schur",
        ols_candidate_chunk=17,
    )
    err_ols = 0.0
    for layer_idx, (x, dictionary) in enumerate(zip(xs, dictionaries)):
        err_ols += _mse(x, _reconstruct(x, dictionary, idx_ols, coef_ols[layer_idx]))
    if err_ols > err1 + 1e-5:
        raise AssertionError(f"shared OLS support worsened MSE: top1={err1} ols={err_ols}")


def main() -> None:
    _check_independent()
    _check_shared()
    print("PLE support topM validation passed")


if __name__ == "__main__":
    main()
