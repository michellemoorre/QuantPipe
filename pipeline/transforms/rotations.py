"""SpinQuant rotation utilities implemented in pure PyTorch."""

from __future__ import annotations

import typing
import weakref
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

ResidualRotationMode = typing.Literal["weights", "runtime_hooks"]


# ---------------------------------------------------------------------------
# Hadamard utilities
# ---------------------------------------------------------------------------


def is_pow2(n: int) -> bool:
    return (n & (n - 1) == 0) and (n > 0)


# --- Literal Hadamard matrices for non-power-of-2 dimensions ---------------
# Source: http://www.neilsloane.com/hadamard/index.html
# Compact encoding: each row is a list of ±1 ints.


def _had12() -> torch.Tensor:
    return torch.tensor([
        [+1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
        [+1,+1,-1,+1,-1,-1,-1,+1,+1,+1,-1,+1],
        [+1,+1,+1,-1,+1,-1,-1,-1,+1,+1,+1,-1],
        [+1,-1,+1,+1,-1,+1,-1,-1,-1,+1,+1,+1],
        [+1,+1,-1,+1,+1,-1,+1,-1,-1,-1,+1,+1],
        [+1,+1,+1,-1,+1,+1,-1,+1,-1,-1,-1,+1],
        [+1,+1,+1,+1,-1,+1,+1,-1,+1,-1,-1,-1],
        [+1,-1,+1,+1,+1,-1,+1,+1,-1,+1,-1,-1],
        [+1,-1,-1,+1,+1,+1,-1,+1,+1,-1,+1,-1],
        [+1,-1,-1,-1,+1,+1,+1,-1,+1,+1,-1,+1],
        [+1,+1,-1,-1,-1,+1,+1,+1,-1,+1,+1,-1],
        [+1,-1,+1,-1,-1,-1,+1,+1,+1,-1,+1,+1],
    ], dtype=torch.float32)


def _had20() -> torch.Tensor:
    # 20×20 Hadamard — Paley construction
    rows = [
        [+1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
        [+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,+1,+1,-1],
        [+1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,+1,-1],
        [+1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,+1],
        [+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1],
        [+1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1],
        [+1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1],
        [+1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1],
        [+1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1],
        [+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1,+1],
        [+1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1,-1],
        [+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1,+1],
        [+1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1,-1],
        [+1,-1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1,-1],
        [+1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1,-1],
        [+1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1,-1],
        [+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1,+1],
        [+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1,+1],
        [+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,+1,-1],
        [+1,+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,+1,-1,-1,+1,-1],
    ]
    return torch.tensor(rows, dtype=torch.float32)


def _had28() -> torch.Tensor:
    rows = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1],
        [1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1],
        [1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1],
        [1, 1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1],
        [1, 1, 1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1],
        [1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1],
        [1, -1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1],
        [1, -1, -1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1],
        [1, -1, -1, -1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1],
        [1, 1, -1, -1, -1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1],
        [1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1],
        [1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1],
        [1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1],
        [-1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, -1, -1, 1, -1],
        [1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, -1, -1, 1],
        [1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, -1, -1],
        [1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, -1],
        [1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1],
        [1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1],
        [1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1],
        [1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, 1, -1, -1, 1],
        [1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, 1, 1, 1, 1, -1, -1, 1, -1, -1, -1, 1, -1, -1],
        [1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1, 1, 1, -1, -1, 1, -1, -1, -1, 1, -1],
        [1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, -1, -1, -1, 1],
        [1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1, 1, 1, -1, -1, 1, -1, -1, -1],
        [1, 1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, 1, 1, 1, 1, -1, -1, 1, -1, -1],
    ]
    return torch.tensor(rows, dtype=torch.float32)


# Dispatch table: dimension → (matrix_fn, K)
# Additional kernels (36, 40, 44, 52, 60, 108, 140, 156, 172) can be added
# from Sloane's database when needed for models with non-power-of-2 dimensions.
_HAD_KERNELS: dict[int, tuple[typing.Callable[[], torch.Tensor], int]] = {
    12: (_had12, 12),
    20: (_had20, 20),
    28: (_had28, 28),
}


def get_hadK(n: int, transpose: bool = False) -> tuple[torch.Tensor | None, int]:
    """Return (hadK, K) for the Hadamard decomposition of dimension *n*.

    For power-of-2 *n*, returns (None, 1) — pure butterfly is sufficient.
    For composite *n = K * 2^m*, returns a K×K Hadamard kernel.
    """
    for K in sorted(_HAD_KERNELS, reverse=True):
        if n % K == 0 and is_pow2(n // K):
            mat_fn, _ = _HAD_KERNELS[K]
            hadK = mat_fn()
            if transpose:
                hadK = hadK.T.contiguous()
            return hadK, K
    assert is_pow2(n), (
        f"Dimension {n} is not supported: not a power of 2 and no matching "
        f"Hadamard kernel found. Supported kernels: {sorted(_HAD_KERNELS)}"
    )
    return None, 1


def matmul_hadU(X: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Multiply *X* by an (unnormalized) Hadamard matrix via butterfly decomposition.

    Pure PyTorch — no CUDA kernel dependency.
    Returns X @ H / sqrt(n) where H is the Hadamard matrix.
    """
    n = X.shape[-1]
    hadK, K = get_hadK(n, transpose)
    inp = X.clone().view(-1, n, 1)
    out = inp.clone()
    while inp.shape[1] > K:
        inp = inp.view(inp.shape[0], inp.shape[1] // 2, 2, inp.shape[2])
        out = out.view(inp.shape)
        out[:, :, 0, :] = inp[:, :, 0, :] + inp[:, :, 1, :]
        out[:, :, 1, :] = inp[:, :, 0, :] - inp[:, :, 1, :]
        out = out.view(inp.shape[0], inp.shape[1], -1)
        (inp, out) = (out, inp)
    del out

    if K > 1:
        assert hadK is not None
        inp = hadK.view(1, K, K).to(inp) @ inp

    return inp.view(X.shape) / torch.tensor(n, dtype=X.dtype, device=X.device).sqrt()


def random_hadamard_matrix(size: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Generate a random orthogonal Hadamard matrix of the given *size*.

    Uses randomized sign flips on a structured Hadamard matrix.
    Returns a float64 tensor for numerical precision.
    """
    Q = torch.randint(low=0, high=2, size=(size,)).to(torch.float64)
    Q = Q * 2 - 1
    Q = torch.diag(Q)
    return matmul_hadU(Q).to(device)


def hadamard_matrix(size: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Generate a deterministic (non-randomized) Hadamard matrix."""
    Q = torch.eye(size, dtype=torch.float64)
    return matmul_hadU(Q).to(device)


def random_orthogonal_matrix(size: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Generate a random orthogonal matrix via QR decomposition.

    Returns a float64 tensor.
    """
    random_matrix = torch.randn(size, size, dtype=torch.float64)
    q, r = torch.linalg.qr(random_matrix)
    q *= torch.sign(torch.diag(r)).unsqueeze(0)
    return q.to(device)


def generate_orthogonal_matrix(
    size: int,
    mode: str,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Generate an orthogonal matrix. *mode* is ``"hadamard"`` or ``"random"``."""
    if mode == "hadamard":
        return random_hadamard_matrix(size, device)
    elif mode == "random":
        return random_orthogonal_matrix(size, device)
    else:
        raise ValueError(f"Unknown rotation mode: {mode!r}")


# ---------------------------------------------------------------------------
# Hadamard on linear-layer weights
# ---------------------------------------------------------------------------


def apply_hadamard_to_linear(
    module: nn.Linear,
    had_dim: int = -1,
    output: bool = False,
    R2: torch.Tensor | None = None,
) -> None:
    """Apply a Hadamard (or R2) transform to a Linear layer's weights in-place.

    When *had_dim* == -1, applies a full Hadamard across the entire in/out dimension.
    When *had_dim* > 0, applies block-wise Hadamard of that dimension.
    *output*: if True, transform the output dimension; otherwise the input dimension.
    *R2*: optional learned rotation to use instead of the deterministic Hadamard.
    """
    assert isinstance(module, nn.Linear)
    W_ = module.weight.data
    dtype = W_.dtype
    dev = W_.device
    W_ = W_.float()

    if had_dim == -1:
        if output:
            hadK, K = get_hadK(module.out_features)
            W_ = _matmul_hadU_cuda(W_.t(), hadK, K).t()
        else:
            hadK, K = get_hadK(module.in_features)
            W_ = _matmul_hadU_cuda(W_, hadK, K)
    else:
        assert is_pow2(had_dim), "Hadamard dimension must be a power of 2!"
        hadK = hadamard_matrix(had_dim, dev).to(torch.float64)
        if R2 is not None:
            hadK = R2.to(device=dev, dtype=torch.float64)
        if output:
            W_ = W_.t()
            transposed_shape = W_.shape
            temp = W_.reshape(-1, transposed_shape[-1] // had_dim, had_dim)
            temp = temp.to(torch.float64) @ hadK
            W_ = temp.reshape(transposed_shape).t()
        else:
            init_shape = W_.shape
            temp = W_.reshape(-1, init_shape[-1] // had_dim, had_dim)
            temp = temp.to(torch.float64) @ hadK
            W_ = temp.reshape(init_shape)

    module.weight.data = W_.to(device=dev, dtype=dtype)


def _matmul_hadU_cuda(
    X: torch.Tensor,
    hadK: torch.Tensor | None,
    K: int,
) -> torch.Tensor:
    """Hadamard multiply using butterfly decomposition (same device as X).

    For K > 1: applies butterfly Hadamard on sub-blocks of size n//K,
    then multiplies by the K×K kernel. Normalization is by sqrt(n) (full dim),
    matching the original SpinQuant implementation.
    """
    n = X.shape[-1]
    if K == 1 or hadK is None:
        return matmul_hadU(X)
    # matmul_hadU normalizes by sqrt(n//K), but we need sqrt(n).
    # Correct by multiplying by sqrt(n//K) / sqrt(n) = 1 / sqrt(K).
    sub_n = n // K
    inp = X.view(-1, K, sub_n)
    inp = matmul_hadU(inp.contiguous())  # normalized by sqrt(sub_n)
    inp = inp * (sub_n ** 0.5 / n ** 0.5)  # re-normalize to sqrt(n)
    inp = hadK.to(inp.device).to(inp.dtype) @ inp
    return inp.reshape(X.shape)


# ---------------------------------------------------------------------------
# Norm fusion
# ---------------------------------------------------------------------------


def fuse_ln_linear(
    layernorm: nn.Module,
    linear_layers: typing.Iterable[nn.Linear],
) -> None:
    """Absorb LayerNorm/RMSNorm weights into adjacent linear layers."""
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype
        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)

        if hasattr(layernorm, "bias") and layernorm.bias is not None:
            if linear.bias is None:
                linear.bias = nn.Parameter(
                    torch.zeros(linear.out_features, dtype=torch.float64,
                                device=linear.weight.device)
                )
            linear.bias.data = linear.bias.data.double() + torch.matmul(
                W_, layernorm.bias.double()
            )
            linear.bias.data = linear.bias.data.to(linear_dtype)


@torch.inference_mode()
def fuse_layer_norms(model: nn.Module) -> None:
    """Fuse all LayerNorm/RMSNorm weights into adjacent linear layers.

    After fusion, all norm weights are set to ones. This is a prerequisite
    for R1 rotation to be algebraically equivalent.
    """
    # Embedding mean-centering
    for W in [model.model.embed_tokens]:
        W_ = W.weight.data.double()
        W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)

    layers = list(model.model.layers)

    for layer in layers:
        # Fuse input_layernorm → Q, K, V projections
        fuse_ln_linear(
            layer.input_layernorm,
            [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj],
        )
        # Fuse post_attention_layernorm → gate_proj, up_proj
        fuse_ln_linear(
            layer.post_attention_layernorm,
            [layer.mlp.up_proj, layer.mlp.gate_proj],
        )
        # Set norm weights to ones
        layer.input_layernorm.weight.data = torch.ones_like(
            layer.input_layernorm.weight.data
        )
        layer.post_attention_layernorm.weight.data = torch.ones_like(
            layer.post_attention_layernorm.weight.data
        )

    # Fuse final model.norm → lm_head
    fuse_ln_linear(model.model.norm, [model.lm_head])
    model.model.norm.weight.data = torch.ones_like(model.model.norm.weight.data)


# ---------------------------------------------------------------------------
# R1 weight rotation
# ---------------------------------------------------------------------------


def rotate_embeddings(model: nn.Module, R1: torch.Tensor) -> None:
    """Rotate embedding weights: W_embed = W_embed @ R1."""
    W = model.model.embed_tokens
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(W_, R1).to(dtype=dtype)


def rotate_head(model: nn.Module, R1: torch.Tensor) -> None:
    """Rotate LM head weights: W_head = W_head @ R1."""
    W = model.lm_head
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(W_, R1).to(dtype=dtype)


def ensure_detached_lm_head(model: nn.Module) -> bool:
    if not getattr(model.config, "tie_word_embeddings", False):
        return False
    if not hasattr(model, "lm_head"):
        return False

    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None or getattr(input_embeddings, "weight", None) is None:
        return False

    model.lm_head.weight = nn.Parameter(input_embeddings.weight.detach().clone())
    model.config.tie_word_embeddings = False
    return True


class RotationHooksManager:
    """Owns forward hooks that rotate residual-stream basis at runtime."""

    def __init__(self, handles: list[typing.Any]) -> None:
        self._handles = handles

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def register_residual_rotation_hooks(
    model: nn.Module,
    R1: torch.Tensor,
) -> RotationHooksManager:
    """Rotate embeddings into R1 basis and unrotate final hidden states back.

    This mirrors the original train/QAT-style path more closely than baking
    the same dense transform into embedding and lm_head weights.
    """
    R1_t = R1.T.contiguous()

    def _embed_hook(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        dtype = output.dtype
        return torch.matmul(output.to(torch.float64), R1).to(dtype)

    def _final_norm_hook(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        dtype = output.dtype
        return torch.matmul(output.to(torch.float64), R1_t).to(dtype)

    handles = [
        model.model.embed_tokens.register_forward_hook(_embed_hook),
        model.model.norm.register_forward_hook(_final_norm_hook),
    ]
    manager = RotationHooksManager(handles)
    setattr(model, "_spinquant_residual_rotation_hooks", manager)
    return manager


def apply_residual_rotation(
    model: nn.Module,
    R1: torch.Tensor,
    residual_mode: ResidualRotationMode,
) -> dict[str, bool]:
    """Apply residual-stream R1 using either rotated weights or runtime hooks.

    `weights` matches the original SpinQuant eval/PTQ flow, where embedding and
    lm_head weights are rotated offline. `runtime_hooks` matches the original
    train/QAT flow, where activations are rotated at runtime instead.
    """
    if residual_mode == "weights":
        detached_lm_head = ensure_detached_lm_head(model)
        rotate_embeddings(model, R1)
        rotate_head(model, R1)
        return {"runtime_hooks": False, "detached_lm_head": detached_lm_head}
    if residual_mode == "runtime_hooks":
        register_residual_rotation_hooks(model, R1)
        return {"runtime_hooks": True, "detached_lm_head": False}
    raise ValueError(f"Unsupported residual rotation mode: {residual_mode!r}")


class _RightMultiplyR1Parametrization(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        *,
        R2: torch.Tensor | None = None,
        r2_name: str | None = None,
    ) -> None:
        super().__init__()
        self._model_ref = weakref.ref(model)
        self._r2_name = r2_name
        if R2 is not None:
            self.register_buffer("R2", R2.to(torch.float64))
        else:
            self.R2 = None

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        dtype = weight.dtype
        model = self._model_ref()
        assert model is not None
        rotated = torch.matmul(weight.to(torch.float64), model._sq_R1.to(torch.float64))
        r2 = getattr(model, self._r2_name).to(torch.float64) if self._r2_name else self.R2
        if r2 is not None:
            had_dim = r2.shape[0]
            transposed_shape = rotated.t().shape
            temp = rotated.t().reshape(-1, transposed_shape[-1] // had_dim, had_dim)
            rotated = (temp @ r2).reshape(transposed_shape).t()
        return rotated.to(dtype)


class _LeftMultiplyR1TransposeParametrization(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        *,
        R2: torch.Tensor | None = None,
        r2_name: str | None = None,
    ) -> None:
        super().__init__()
        self._model_ref = weakref.ref(model)
        self._r2_name = r2_name
        if R2 is not None:
            self.register_buffer("R2", R2.to(torch.float64))
        else:
            self.R2 = None

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        dtype = weight.dtype
        model = self._model_ref()
        assert model is not None
        rotated = torch.matmul(
            model._sq_R1.T.to(torch.float64),
            weight.to(torch.float64),
        )
        r2 = getattr(model, self._r2_name).to(torch.float64) if self._r2_name else self.R2
        if r2 is not None:
            had_dim = r2.shape[0]
            init_shape = rotated.shape
            temp = rotated.reshape(-1, init_shape[-1] // had_dim, had_dim)
            rotated = (temp @ r2).reshape(init_shape)
        return rotated.to(dtype)


def register_trainable_r1(
    model: nn.Module,
    R1_init: torch.Tensor,
    *,
    r2_rotations: typing.Sequence[torch.Tensor] | None = None,
    r2_names: typing.Sequence[str] | None = None,
    apply_r2: bool = True,
    apply_r4: bool = True,
) -> RotationHooksManager:
    """Register train-time SpinQuant R1 without baking it into model weights.

    This matches the original training path more closely than offline weight
    baking: the learnable orthogonal matrix lives as the rotation itself and is
    applied dynamically through residual-stream hooks plus weight
    parametrizations. QLIP fake-quant then observes the rotated weights.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    if hasattr(model, "_spinquant_trainable_r1_hooks"):
        manager = getattr(model, "_spinquant_trainable_r1_hooks")
        if manager is not None:
            return manager

    if not hasattr(model, "_sq_R1"):
        model.register_parameter(
            "_sq_R1",
            nn.Parameter(R1_init.to(device=R1_init.device, dtype=torch.float32).clone()),
        )
    model._sq_R1.requires_grad_(True)
    if r2_names is not None:
        for r2_name in r2_names:
            if r2_name is None:
                continue
            getattr(model, r2_name).requires_grad_(True)

    handles: list[typing.Any] = []

    def _post_embed(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        dtype = output.dtype
        return torch.matmul(output.to(torch.float64), model._sq_R1.to(torch.float64)).to(dtype)

    def _post_final_norm(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        dtype = output.dtype
        return torch.matmul(
            output.to(torch.float64),
            model._sq_R1.T.to(torch.float64),
        ).to(dtype)

    handles.append(model.model.embed_tokens.register_forward_hook(_post_embed))
    handles.append(model.model.norm.register_forward_hook(_post_final_norm))

    layers = list(model.model.layers)
    if apply_r2 and r2_rotations is None:
        r2_rotations = build_r2_rotations(model, mode="hadamard")
    if not apply_r2:
        r2_rotations = [None] * len(layers)
    assert r2_rotations is not None
    if r2_names is None:
        r2_names = [None] * len(layers)
    if len(r2_names) != len(layers):
        raise ValueError(f"Expected {len(layers)} R2 parameter names, got {len(r2_names)}.")

    if apply_r4:
        for layer in model.model.layers:
            # Match SpinQuant train-time semantics: bake R4 into the base
            # down_proj weights first, then apply dynamic R1 via parametrization.
            apply_hadamard_to_linear(layer.mlp.down_proj, had_dim=-1, output=False)

    for layer, R2, r2_name in zip(layers, r2_rotations, r2_names):
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
        ):
            parametrize.register_parametrization(
                proj,
                "weight",
                _RightMultiplyR1Parametrization(model),
                unsafe=True,
            )

        parametrize.register_parametrization(
            layer.self_attn.v_proj,
            "weight",
            _RightMultiplyR1Parametrization(model, R2=R2, r2_name=r2_name),
            unsafe=True,
        )

        parametrize.register_parametrization(
            layer.self_attn.o_proj,
            "weight",
            _LeftMultiplyR1TransposeParametrization(model, R2=R2, r2_name=r2_name),
            unsafe=True,
        )
        parametrize.register_parametrization(
            layer.mlp.down_proj,
            "weight",
            _LeftMultiplyR1TransposeParametrization(model),
            unsafe=True,
        )

    if apply_r4:
        setattr(model, "_spinquant_down_proj_hadamard_hooks", register_down_proj_hadamard_hooks(model))
    else:
        setattr(model, "_spinquant_down_proj_hadamard_hooks", None)

    manager = RotationHooksManager(handles)
    setattr(model, "_spinquant_trainable_r1_hooks", manager)
    return manager


def rotate_attention_inputs(layer: nn.Module, R1: torch.Tensor) -> None:
    """Rotate Q, K, V projection weights: W = W @ R1."""
    for proj in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]:
        dtype = proj.weight.dtype
        W_ = proj.weight.to(dtype=torch.float64)
        proj.weight.data = torch.matmul(W_, R1).to(dtype=dtype)


def rotate_attention_output(layer: nn.Module, R1: torch.Tensor) -> None:
    """Rotate O projection weights: W = R1^T @ W."""
    W = layer.self_attn.o_proj
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(R1.T, W_).to(dtype=dtype)
    if W.bias is not None:
        b = W.bias.data.to(dtype=torch.float64)
        W.bias.data = torch.matmul(R1.T, b).to(dtype=dtype)


def rotate_mlp_input(layer: nn.Module, R1: torch.Tensor) -> None:
    """Rotate gate_proj and up_proj weights: W = W @ R1."""
    for proj in [layer.mlp.up_proj, layer.mlp.gate_proj]:
        dtype = proj.weight.dtype
        W_ = proj.weight.data.to(dtype=torch.float64)
        proj.weight.data = torch.matmul(W_, R1).to(dtype=dtype)


def rotate_mlp_output(layer: nn.Module, R1: torch.Tensor) -> None:
    """Rotate down_proj: W = R1^T @ W, optionally followed by Hadamard."""
    rotate_mlp_output_with_hadamard(layer, R1, apply_hadamard=True)


def rotate_mlp_output_with_hadamard(
    layer: nn.Module,
    R1: torch.Tensor,
    *,
    apply_hadamard: bool,
) -> None:
    """Rotate down_proj and optionally apply the SpinQuant R4 Hadamard."""
    W = layer.mlp.down_proj
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(R1.T, W_).to(dtype=dtype)
    if apply_hadamard:
        # Apply exact (inverse) Hadamard on the input side of down_proj.
        # This is compensated by the online Hadamard adapter at inference time.
        apply_hadamard_to_linear(W, had_dim=-1, output=False)
    if W.bias is not None:
        b = W.bias.data.to(dtype=torch.float64)
        W.bias.data = torch.matmul(R1.T, b).to(dtype=dtype)


def rotate_ov_proj(layer: nn.Module, head_dim: int, R2: torch.Tensor | None = None) -> None:
    """Apply per-head Hadamard (or R2) rotation to V and O projections."""
    apply_hadamard_to_linear(layer.self_attn.v_proj, had_dim=head_dim, output=True, R2=R2)
    apply_hadamard_to_linear(layer.self_attn.o_proj, had_dim=head_dim, output=False, R2=R2)


def build_r2_rotations(
    model: nn.Module,
    mode: str = "hadamard",
) -> list[torch.Tensor]:
    """Build per-layer R2 rotations for V/O projections."""
    config = model.config
    head_dim = config.hidden_size // config.num_attention_heads
    rotations: list[torch.Tensor] = []
    for layer in model.model.layers:
        device = layer.self_attn.q_proj.weight.device
        rotations.append(generate_orthogonal_matrix(head_dim, mode, device=device))
    return rotations


@torch.inference_mode()
def apply_r1_rotation(
    model: nn.Module,
    R1: torch.Tensor,
    *,
    r2_rotations: typing.Sequence[torch.Tensor] | None = None,
    r2_mode: str = "hadamard",
    residual_mode: ResidualRotationMode = "weights",
    apply_r2: bool = True,
    apply_r4: bool = True,
) -> dict[str, typing.Any]:
    """Apply R1 rotation to all model weights. Returns metadata dict.

    This modifies weights in-place. The model is algebraically equivalent
    after rotation + registering online Hadamard hooks on down_proj.
    """
    config = model.config
    num_heads = config.num_attention_heads
    head_dim = config.hidden_size // num_heads

    residual_rotation = apply_residual_rotation(model, R1, residual_mode)

    layers = list(model.model.layers)
    if apply_r2 and r2_rotations is None:
        r2_rotations = build_r2_rotations(model, mode=r2_mode)
    if not apply_r2:
        r2_rotations = [None] * len(layers)
    if len(r2_rotations) != len(layers):
        raise ValueError(
            f"Expected {len(layers)} R2 rotations, got {len(r2_rotations)}."
        )

    for layer, R2 in zip(layers, r2_rotations):
        rotate_attention_inputs(layer, R1)
        rotate_attention_output(layer, R1)
        rotate_mlp_input(layer, R1)
        rotate_mlp_output_with_hadamard(layer, R1, apply_hadamard=apply_r4)
        if apply_r2:
            rotate_ov_proj(layer, head_dim, R2=R2)

    return {
        "hidden_size": config.hidden_size,
        "num_layers": len(layers),
        "num_heads": num_heads,
        "head_dim": head_dim,
        "r2_mode": r2_mode,
        "apply_r2": apply_r2,
        "apply_r4": apply_r4,
        "residual_mode": residual_mode,
        "runtime_r1_hooks": residual_rotation["runtime_hooks"],
        "detached_lm_head": residual_rotation["detached_lm_head"],
    }


# ---------------------------------------------------------------------------
# Online Hadamard adapter
# ---------------------------------------------------------------------------


class HadamardHookManager:
    """Owns forward pre-hooks that apply Hadamard to module inputs."""

    def __init__(self) -> None:
        self._handles: list[typing.Any] = []

    def setup_modules(self, modules: typing.Iterable[nn.Module]) -> None:
        for module in modules:
            handle = module.register_forward_pre_hook(self._make_hook())
            self._handles.append(handle)

    @staticmethod
    def _make_hook():
        def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            if not inputs:
                return inputs
            x = inputs[0]
            return (matmul_hadU(x), *inputs[1:])

        return _hook

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def register_down_proj_hadamard_hooks(model: nn.Module) -> HadamardHookManager:
    """Register online Hadamard pre-hooks on all down_proj layers.

    The hooks apply Hadamard to the input of each down_proj, compensating
    for the Hadamard baked into down_proj weights by ``rotate_mlp_output``.
    """
    down_proj_modules = [layer.mlp.down_proj for layer in model.model.layers]

    manager = HadamardHookManager()
    manager.setup_modules(down_proj_modules)
    setattr(model, "_spinquant_down_proj_hadamard_hooks", manager)
    return manager


def register_online_hadamard(model: nn.Module) -> HadamardHookManager:
    """Backward-compatible alias for down_proj Hadamard hooks."""
    return register_down_proj_hadamard_hooks(model)


def materialize_spinquant(
    model: nn.Module,
    *,
    rotations: dict[str, typing.Any] | None = None,
    apply_r4: bool | None = None,
) -> dict[str, typing.Any]:
    """Bake active SpinQuant runtime state into plain model weights.

    Supports both:
    - inference/runtime-hook SpinQuant (`_spinquant_residual_rotation_hooks`)
    - train-time parametrized SpinQuant (`_spinquant_trainable_r1_hooks`, `_sq_R1`, `_sq_R2_*`)
    """
    train_runtime_hooks = getattr(model, "_spinquant_trainable_r1_hooks", None)
    residual_runtime_hooks = getattr(model, "_spinquant_residual_rotation_hooks", None)
    hadamard_hooks = getattr(model, "_spinquant_down_proj_hadamard_hooks", None)

    if rotations is None:
        rotations = {}

    if hasattr(model, "_sq_R1"):
        r1 = model._sq_R1.detach().to(torch.float64)
        r2_tensors = [
            getattr(model, name).detach().to(torch.float64)
            for name in _spinquant_r2_parameter_names(model)
        ]
    else:
        raw_r1 = rotations.get("R1")
        r1 = raw_r1.detach().to(torch.float64) if raw_r1 is not None else None
        raw_r2 = rotations.get("R2") or []
        r2_tensors = [tensor.detach().to(torch.float64) for tensor in raw_r2]

    if apply_r4 is None:
        apply_r4 = hadamard_hooks is not None

    residual_baked = False
    if r1 is not None and (train_runtime_hooks is not None or residual_runtime_hooks is not None):
        detached_lm_head = ensure_detached_lm_head(model)
        rotate_embeddings(model, r1)
        rotate_head(model, r1)
        residual_baked = True
    else:
        detached_lm_head = False

    parametrized_modules = 0
    for layer in model.model.layers:
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
                parametrized_modules += 1

    train_runtime_removed = _remove_spinquant_manager(model, "_spinquant_trainable_r1_hooks")
    residual_runtime_removed = _remove_spinquant_manager(model, "_spinquant_residual_rotation_hooks")

    hadamard_unbaked = False
    if apply_r4:
        _remove_spinquant_manager(model, "_spinquant_down_proj_hadamard_hooks")
        for layer in model.model.layers:
            apply_hadamard_to_linear(layer.mlp.down_proj, had_dim=-1, output=False)
        hadamard_unbaked = True

    removed_parameter_names = _drop_spinquant_parameters(model)

    return {
        "materialized": bool(
            residual_baked
            or parametrized_modules
            or train_runtime_removed
            or residual_runtime_removed
            or hadamard_unbaked
            or removed_parameter_names
        ),
        "residual_baked": residual_baked,
        "detached_lm_head": detached_lm_head,
        "parametrized_modules_removed": parametrized_modules,
        "train_runtime_removed": train_runtime_removed,
        "residual_runtime_removed": residual_runtime_removed,
        "hadamard_unbaked": hadamard_unbaked,
        "removed_parameter_names": removed_parameter_names,
        "r2_count": len(r2_tensors),
    }


def materialize_rotate_runtime(
    model: nn.Module,
    rotate_runtime: dict[str, typing.Any],
    output_dir: Path,
) -> dict[str, typing.Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rotation_path = output_dir / "rotation.pt"
    rotations_payload = _extract_rotate_payload(model, rotate_runtime)
    materialized_paths: list[str] = []

    if rotations_payload["R1"] is not None:
        torch.save(rotations_payload, rotation_path)
        materialized_paths.append(str(rotation_path))

    rotate_meta = materialize_spinquant(
        model,
        rotations=rotate_runtime,
        apply_r4=(
            bool(rotate_runtime.get("apply_r4"))
            if rotate_runtime.get("apply_r4") is not None
            else None
        ),
    )
    runtime_update = {
        **rotate_runtime,
        **rotate_meta,
        "materialized": bool(rotate_meta.get("materialized")),
        "path": rotation_path if rotations_payload["R1"] is not None else rotate_runtime.get("path"),
        "R1": rotations_payload["R1"],
        "R2": list(rotations_payload["R2"]),
        "down_proj_hadamard_hooks": None,
        "hooks_active": False,
    }
    return {
        "meta": rotate_meta,
        "runtime_update": runtime_update,
        "materialized_paths": materialized_paths,
    }


def _remove_spinquant_manager(model: nn.Module, attr_name: str) -> bool:
    manager = getattr(model, attr_name, None)
    if manager is None:
        return False
    remove = getattr(manager, "remove", None)
    if callable(remove):
        remove()
    setattr(model, attr_name, None)
    return True


def _spinquant_r2_parameter_names(model: nn.Module) -> list[str]:
    names = [
        name
        for name in model._parameters.keys()
        if name.startswith("_sq_R2_")
    ]
    return sorted(names, key=lambda item: int(item.rsplit("_", 1)[1]))


def _drop_spinquant_parameters(model: nn.Module) -> list[str]:
    removed: list[str] = []
    for name in ["_sq_R1", *_spinquant_r2_parameter_names(model)]:
        if name in model._parameters:
            del model._parameters[name]
            removed.append(name)
        elif hasattr(model, name):
            delattr(model, name)
            removed.append(name)
    return removed


def _extract_rotate_payload(
    model: nn.Module,
    rotate_runtime: dict[str, typing.Any],
) -> dict[str, typing.Any]:
    rotations_payload = {
        "R1": None,
        "R2": [],
    }
    if hasattr(model, "_sq_R1"):
        rotations_payload["R1"] = model._sq_R1.detach().cpu()
        r2_names = _spinquant_r2_parameter_names(model)
        rotations_payload["R2"] = [getattr(model, name).detach().cpu() for name in r2_names]
        return rotations_payload

    raw_r1 = rotate_runtime.get("R1")
    if raw_r1 is not None:
        rotations_payload["R1"] = raw_r1.detach().cpu()
    rotations_payload["R2"] = [
        tensor.detach().cpu()
        for tensor in (rotate_runtime.get("R2") or [])
    ]
    return rotations_payload
