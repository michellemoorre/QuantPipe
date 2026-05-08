import itertools
from typing import Literal

import torch
from einops import rearrange


@torch.no_grad()
def _keep_masks(n: int, m: int, device, dtype=torch.float32) -> torch.Tensor:
    """[C, m] keep masks, 1=keep, 0=prune. C = C(m, n)."""
    combos = torch.tensor(list(itertools.combinations(range(m), n)), device=device)
    masks = torch.zeros(len(combos), m, device=device, dtype=dtype)
    masks.scatter_(1, combos, 1.0)
    return masks


@torch.no_grad()
def _group_blocks(A: torch.Tensor, m: int) -> torch.Tensor:
    """[I, I] -> [G, m, m] diagonal blocks."""
    G = A.shape[0] // m
    A4 = rearrange(A, "(g1 m1) (g2 m2) -> g1 g2 m1 m2", m1=m, m2=m)
    return A4[torch.arange(G, device=A.device), torch.arange(G, device=A.device)]


@torch.no_grad()
def select_nm_mask(
    W: torch.Tensor,
    H: torch.Tensor,
    *,
    method: Literal["wanda", "no_comp", "schur", "maxdet"] = "schur",
    n: int = 4,
    m: int = 8,
    row_chunk: int = 512,
    damp: float = 1e-4,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Returns dense bool keep-mask [O, I] for N:M sparsity.

        wanda    : per-element |w| * sqrt(diag(H)), top-(m-n) per group. Per-row.
        no_comp  : exhaustive min over w_Q^T H_QQ w_Q. Per-row.
        schur    : exhaustive min over w_Q^T S(Q) w_Q,
                   S(Q) = H_QQ - H_QR H_RR^{-1} H_RQ. OBS with compensation. Per-row.
        maxdet   : exhaustive max det(H_RR). D-optimal, weight-independent.
                   Single mask per group (broadcast across rows).
    """
    O, I = W.shape
    assert I % m == 0
    G, K = I // m, m - n
    device = W.device

    W_ = W.to(dtype)
    H_ = H.to(dtype)
    Hgg = _group_blocks(H_, m)  # [G, m, m]
    Hgg = 0.5 * (Hgg + Hgg.transpose(-1, -2))
    Wg = rearrange(W_, "o (g m) -> o g m", m=m)  # [O, G, m]

    keep = _keep_masks(n, m, device)  # [C, m]
    C = keep.shape[0]
    keep_idx = keep.bool()  # [C, m]
    prune_idx = ~keep_idx  # [C, m]

    # ------- maxdet: weight-independent, one mask per group -------
    if method == "maxdet":
        eye = torch.eye(K, device=device, dtype=dtype)
        # gather H_RR for every candidate: [C, G, K, K]
        R_ix = keep_idx.nonzero(as_tuple=False)[:, 1].view(C, K)  # [C, K]
        H_RR = Hgg[:, R_ix, :][:, :, :, R_ix]  # awkward; do it explicitly:
        H_RR = torch.stack([Hgg[:, r][:, :, r] for r in R_ix])  # [C, G, K, K]
        H_RR = H_RR + damp * eye
        # log-det избегает overflow; argmax эквивалентен
        logdet = torch.linalg.slogdet(H_RR).logabsdet  # [C, G]
        best_c = logdet.argmax(0)  # [G]
        chosen = keep[best_c]  # [G, m]
        return rearrange(chosen.bool().expand(O, -1, -1), "o g m -> o (g m)")

    # ------- wanda: closed form, no exhaustive search -------
    if method == "wanda":
        diagH = torch.diagonal(Hgg, dim1=-2, dim2=-1).clamp_min(0).sqrt()  # [G, m]
        score = Wg.abs() * diagH  # [O, G, m]
        topk = score.topk(K, dim=-1).indices  # [O, G, K]
        mask = torch.zeros_like(Wg, dtype=torch.bool)
        mask.scatter_(-1, topk, True)
        return rearrange(mask, "o g m -> o (g m)")

    # ------- no_comp / schur: exhaustive, per-row -------
    # Precompute per-candidate quadratic kernel K_c[g] of shape [n, n]:
    #   no_comp: K_c = H_QQ
    #   schur  : K_c = H_QQ - H_QR H_RR^{-1} H_RQ
    # Then score(o, g, c) = w_Q^T K_c[g] w_Q.
    Q_ix = prune_idx.nonzero(as_tuple=False)[:, 1].view(C, n)  # [C, n]
    R_ix = keep_idx.nonzero(as_tuple=False)[:, 1].view(C, K)  # [C, K]

    H_QQ = torch.stack([Hgg[:, q][:, :, q] for q in Q_ix])  # [C, G, n, n]

    if method == "schur":
        H_RR = torch.stack([Hgg[:, r][:, :, r] for r in R_ix])  # [C, G, K, K]
        H_QR = torch.stack(
            [Hgg[:, q][:, :, r] for q, r in zip(Q_ix, R_ix)]
        )  # [C, G, n, K]
        eye = torch.eye(K, device=device, dtype=dtype)
        H_RR = H_RR + damp * eye
        # solve: X = H_RR^{-1} H_RQ  =>  shape [C, G, K, n]
        X = torch.linalg.solve(H_RR, H_QR.transpose(-1, -2))
        Kc = H_QQ - H_QR @ X  # [C, G, n, n]
    else:
        Kc = H_QQ

    Kc = 0.5 * (Kc + Kc.transpose(-1, -2))  # numerical hygiene

    out = torch.empty(O, G, dtype=torch.long, device=device)
    for o0 in range(0, O, row_chunk):
        o1 = min(o0 + row_chunk, O)
        # gather w_Q per candidate: [C, B, G, n]
        Wq = Wg[o0:o1].unsqueeze(0).expand(C, -1, -1, -1)  # [C, B, G, m]
        Wq = torch.gather(Wq, -1, Q_ix[:, None, None, :].expand(-1, o1 - o0, G, -1))
        # score = w^T Kc w, broadcast over batch:  [C, B, G]
        score = torch.einsum("cbgi,cgij,cbgj->cbg", Wq, Kc, Wq)
        out[o0:o1] = score.argmin(0)  # [B, G]

    chosen = keep[out]  # [O, G, m]
    return rearrange(chosen.bool(), "o g m -> o (g m)")
