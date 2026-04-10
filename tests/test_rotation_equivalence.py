"""Test that SpinQuant R1 rotation is algebraically equivalent.

After applying norm fusion + weight rotations + online Hadamard hooks,
the model must produce identical activations as the norm-fused baseline.

Requires: GPU with CUDA, transformers, Llama-3.2-1B access (HF_TOKEN).
"""

from __future__ import annotations

import copy

import pytest
import torch

from pipeline.transforms.rotations import (
    apply_r1_rotation,
    fuse_layer_norms,
    generate_orthogonal_matrix,
    register_down_proj_hadamard_hooks,
)

SEED = 42
MODEL_ID = "meta-llama/Llama-3.2-1B"
ROTATION_VARIANTS = (
    {
        "name": "had",
        "apply_r2": True,
        "apply_r4": True,
        "logits_max": 1e-1,
        "logits_mean": 1e-2,
        "block_max": 1e-1,
        "block_mean": 2e-3,
        "hidden_max": 5e-1,
        "hidden_mean": 2e-3,
        "final_hidden_mean": 5e-3,
    },
    {
        "name": "no_had",
        "apply_r2": False,
        "apply_r4": False,
        "logits_max": 1e-1,
        "logits_mean": 1e-2,
        "block_max": 1e-1,
        "block_mean": 2e-3,
        "hidden_max": 5e-1,
        "hidden_mean": 2e-3,
        "final_hidden_mean": 5e-3,
    },
)


def _skip_if_no_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")


def _load_model():
    """Load Llama-3.2-1B in fp16 on CUDA."""
    import os

    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_token = os.environ.get("HF_TOKEN")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, token=hf_token
    )
    # Untie embeddings (same as load_step)
    if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "lm_head"):
        inp_emb = model.get_input_embeddings()
        if inp_emb is not None and getattr(inp_emb, "weight", None) is not None:
            model.lm_head.weight.data = inp_emb.weight.data.clone()
            model.config.tie_word_embeddings = False

    model.eval()
    model.to("cuda")
    return model, tokenizer


def _make_test_input(tokenizer, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Create a small deterministic input batch."""
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "SpinQuant applies learned orthogonal rotations to remove outliers."
    )
    tokens = tokenizer(text, return_tensors="pt", padding=False)
    return {k: v.to(device) for k, v in tokens.items()}


def _capture_activations(model, input_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Run forward pass and capture basis-sensitive residual-stream activations."""
    captures: dict[str, list[torch.Tensor]] = {}
    hooks = []

    for name, module in model.named_modules():
        if name and (
            name == "model.embed_tokens"
            or
            (".mlp" in name and name.endswith("mlp"))
            or (".self_attn" in name and name.endswith("self_attn"))
        ):
            alias = name.replace(".", "_")
            captures[alias] = []

            def _make_hook(a: str):
                def _hook(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    captures[a].append(t.detach().cpu().to(torch.float32))
                return _hook

            hooks.append(module.register_forward_hook(_make_hook(alias)))

    with torch.no_grad():
        outputs = model(
            **input_batch,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )

    for h in hooks:
        h.remove()

    result = {alias: chunks[0] for alias, chunks in captures.items() if chunks}
    if outputs.hidden_states is not None:
        for idx, hidden in enumerate(outputs.hidden_states):
            result[f"hidden_states_{idx}"] = hidden.detach().cpu().to(torch.float32)
    result["logits"] = outputs.logits.detach().cpu().to(torch.float32)
    return result


def _maybe_unwind_basis(alias: str, value: torch.Tensor, r1: torch.Tensor) -> torch.Tensor:
    """Map residual-stream tensors back to the baseline basis when needed."""
    if alias == "logits":
        return value
    if alias == "model_embed_tokens":
        return torch.matmul(value, r1.T)
    if alias.startswith("model_layers_") and (
        alias.endswith("_mlp") or alias.endswith("_self_attn")
    ):
        return torch.matmul(value, r1.T)
    if alias.startswith("hidden_states_"):
        return torch.matmul(value, r1.T)
    return value


def _hidden_state_alias_index(alias: str) -> int | None:
    if not alias.startswith("hidden_states_"):
        return None
    try:
        return int(alias.rsplit("_", 1)[1])
    except ValueError:
        return None


def _build_diagnostics_report(
    baseline_acts: dict[str, torch.Tensor],
    rotated_acts: dict[str, torch.Tensor],
    r1: torch.Tensor,
    limit: int = 8,
) -> str:
    rows: list[tuple[float, str, float]] = []
    r1_cpu = r1.detach().cpu().to(torch.float32)

    for alias, baseline in baseline_acts.items():
        rotated = rotated_acts.get(alias)
        if rotated is None:
            continue
        aligned = _maybe_unwind_basis(alias, rotated, r1_cpu)
        diff = (baseline - aligned).abs()
        rows.append((diff.max().item(), alias, diff.mean().item()))

    rows.sort(reverse=True)
    top = rows[:limit]
    return " | ".join(
        f"{alias}: max={max_diff:.4e}, mean={mean_diff:.4e}"
        for max_diff, alias, mean_diff in top
    )


class TestR1RotationEquivalence:
    """Prove R1 rotation preserves algebraic equivalence in runtime-hook variants."""

    @pytest.fixture(params=ROTATION_VARIANTS, scope="class")
    def variant(self, request):
        return request.param

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request, variant):
        """Load model once, create baseline and rotated copies."""
        _skip_if_no_gpu()

        model, tokenizer = _load_model()
        input_batch = _make_test_input(tokenizer)

        # Fuse norms on the original model
        fuse_layer_norms(model)

        # Deep-copy AFTER norm fusion: both copies are norm-fused
        model_baseline = copy.deepcopy(model)
        model_rotated = model  # reuse original, will be rotated in-place

        # Generate R1 and apply rotation to model_rotated
        torch.manual_seed(SEED)
        R1 = generate_orthogonal_matrix(
            model_rotated.config.hidden_size, "hadamard", device="cuda"
        )
        apply_r1_rotation(
            model_rotated,
            R1,
            residual_mode="runtime_hooks",
            apply_r2=variant["apply_r2"],
            apply_r4=variant["apply_r4"],
        )
        hadamard_manager = (
            register_down_proj_hadamard_hooks(model_rotated)
            if variant["apply_r4"]
            else None
        )

        # Capture activations from both
        baseline_acts = _capture_activations(model_baseline, input_batch)
        rotated_acts = _capture_activations(model_rotated, input_batch)

        # Store on the class for individual tests
        request.cls.R1 = R1
        request.cls.baseline_acts = baseline_acts
        request.cls.rotated_acts = rotated_acts
        request.cls.model_baseline = model_baseline
        request.cls.model_rotated = model_rotated
        request.cls.hadamard_manager = hadamard_manager
        request.cls.variant = variant

    def test_r1_is_orthogonal(self):
        """R1 @ R1^T must be the identity matrix."""
        R1 = self.R1
        identity = torch.eye(R1.shape[0], dtype=R1.dtype, device=R1.device)
        product = R1 @ R1.T
        assert torch.allclose(product, identity, atol=1e-10), (
            f"R1 is not orthogonal: max deviation = {(product - identity).abs().max():.2e}"
        )

    def test_logits_match(self):
        """Final logits must match within fp16 tolerance."""
        baseline = self.baseline_acts["logits"]
        rotated = self.rotated_acts["logits"]
        max_diff = (baseline - rotated).abs().max().item()
        mean_diff = (baseline - rotated).abs().mean().item()
        diagnostics = _build_diagnostics_report(
            self.baseline_acts,
            self.rotated_acts,
            self.R1,
        )
        assert max_diff < self.variant["logits_max"], (
            f"[{self.variant['name']}] Logits diverge: "
            f"max_abs_diff={max_diff:.4e}, mean_abs_diff={mean_diff:.4e}; "
            f"diagnostics={diagnostics}"
        )
        assert mean_diff < self.variant["logits_mean"], (
            f"[{self.variant['name']}] logits mean divergence too high: {mean_diff:.4e}"
        )

    def test_mlp_activations_match(self):
        """Per-layer MLP activations must match after undoing the R1 basis change."""
        r1_cpu = self.R1.detach().cpu().to(torch.float32)
        for alias in self.baseline_acts:
            if not alias.endswith("_mlp"):
                continue
            baseline = self.baseline_acts[alias]
            rotated = self.rotated_acts.get(alias)
            if rotated is None:
                continue
            rotated_unwound = _maybe_unwind_basis(alias, rotated, r1_cpu)
            max_diff = (baseline - rotated_unwound).abs().max().item()
            mean_diff = (baseline - rotated_unwound).abs().mean().item()
            assert max_diff < self.variant["block_max"], (
                f"[{self.variant['name']}] {alias}: max_abs_diff={max_diff:.4e}"
            )
            assert mean_diff < self.variant["block_mean"], (
                f"[{self.variant['name']}] {alias}: mean_abs_diff={mean_diff:.4e}"
            )

    def test_attention_outputs_match(self):
        """Attention block outputs must match after undoing the R1 basis change."""
        r1_cpu = self.R1.detach().cpu().to(torch.float32)
        for alias in self.baseline_acts:
            if not alias.endswith("_self_attn"):
                continue
            baseline = self.baseline_acts[alias]
            rotated = self.rotated_acts.get(alias)
            if rotated is None:
                continue
            rotated_unwound = _maybe_unwind_basis(alias, rotated, r1_cpu)
            max_diff = (baseline - rotated_unwound).abs().max().item()
            mean_diff = (baseline - rotated_unwound).abs().mean().item()
            assert max_diff < self.variant["block_max"], (
                f"[{self.variant['name']}] {alias}: max_abs_diff={max_diff:.4e}"
            )
            assert mean_diff < self.variant["block_mean"], (
                f"[{self.variant['name']}] {alias}: mean_abs_diff={mean_diff:.4e}"
            )

    def test_hidden_states_match(self):
        """Residual-stream hidden states must match after undoing the R1 basis change."""
        r1_cpu = self.R1.detach().cpu().to(torch.float32)
        final_hidden_idx = self.model_rotated.config.num_hidden_layers
        for alias in sorted(self.baseline_acts):
            if not alias.startswith("hidden_states_"):
                continue
            baseline = self.baseline_acts[alias]
            rotated = self.rotated_acts.get(alias)
            if rotated is None:
                continue
            hidden_idx = _hidden_state_alias_index(alias)
            if hidden_idx == final_hidden_idx:
                rotated_unwound = rotated
            else:
                rotated_unwound = _maybe_unwind_basis(alias, rotated, r1_cpu)
            max_diff = (baseline - rotated_unwound).abs().max().item()
            mean_diff = (baseline - rotated_unwound).abs().mean().item()
            assert max_diff < self.variant["hidden_max"], (
                f"[{self.variant['name']}] {alias}: max_abs_diff={max_diff:.4e}"
            )
            mean_threshold = (
                self.variant["final_hidden_mean"]
                if hidden_idx == final_hidden_idx
                else self.variant["hidden_mean"]
            )
            assert mean_diff < mean_threshold, (
                f"[{self.variant['name']}] {alias}: mean_abs_diff={mean_diff:.4e}"
            )

    def test_norms_are_ones(self):
        """After fusion, all norm weights should be ones."""
        for name, param in self.model_baseline.named_parameters():
            if "layernorm" in name and "weight" in name:
                assert torch.allclose(param, torch.ones_like(param)), (
                    f"Norm {name} not fused to ones"
                )
        # Also check model.norm
        norm_w = self.model_baseline.model.norm.weight.data
        assert torch.allclose(norm_w, torch.ones_like(norm_w)), "Final norm not fused"
