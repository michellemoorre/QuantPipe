from __future__ import annotations

from pathlib import Path

import torch

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.transform import transform_step


class TinyRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class TinyAttention(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)


class TinyMLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)


class TinyLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.input_layernorm = TinyRMSNorm(hidden_size)
        self.post_attention_layernorm = TinyRMSNorm(hidden_size)
        self.self_attn = TinyAttention(hidden_size)
        self.mlp = TinyMLP(hidden_size, intermediate_size)


class TinyTiedRotateLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 5, hidden_size: int = 4, intermediate_size: int = 8) -> None:
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "tie_word_embeddings": True,
            },
        )()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.model.layers = torch.nn.ModuleList([TinyLayer(hidden_size, intermediate_size)])
        self.model.norm = TinyRMSNorm(hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = torch.nn.Parameter(self.model.embed_tokens.weight)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.model.embed_tokens


def _artifacts(tmp_path: Path) -> StepArtifacts:
    step_dir = tmp_path / "run" / "steps" / "rotate"
    step_dir.mkdir(parents=True, exist_ok=True)
    return StepArtifacts(step_name="rotate", step_dir=step_dir)


def test_transform_rotate_detaches_tied_lm_head_before_fusing_norms(tmp_path: Path) -> None:
    model = TinyTiedRotateLM()
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(
            torch.tensor(
                [
                    [1.0, 2.0, 3.0, 4.0],
                    [0.0, 1.0, 0.0, 1.0],
                    [2.0, 0.0, 2.0, 0.0],
                    [4.0, 3.0, 2.0, 1.0],
                    [1.5, 1.0, 0.5, 0.0],
                ],
                dtype=torch.float32,
            )
        )
        model.model.norm.weight.copy_(torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float32))

    embed_before = model.model.embed_tokens.weight.detach().clone()
    final_norm_before = model.model.norm.weight.detach().clone()

    context = RunContext(
        run_name="rotate-test",
        seed=7,
        root_dir=tmp_path / "run",
        state={"model": model, "objects": {}, "runtime": {}},
    )
    artifacts = _artifacts(tmp_path)

    transform_step(
        context,
        {
            "method": "rotate",
            "fuse_norms": True,
        },
        artifacts,
    )

    expected_embed = embed_before - embed_before.mean(dim=-1, keepdim=True)
    expected_lm_head = embed_before * final_norm_before.unsqueeze(0)

    assert model.config.tie_word_embeddings is False
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    assert torch.allclose(model.model.embed_tokens.weight, expected_embed)
    assert torch.allclose(model.lm_head.weight, expected_lm_head)

    rotate_runtime = context.runtime_namespace("transforms")["rotate"]
    assert rotate_runtime["detached_lm_head_pre_fusion"] is True
    assert rotate_runtime["materialized"] is True
