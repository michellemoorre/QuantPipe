#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs" / "stage1" / "matrix"


MODELS = {
    "llama3_2_1b": {
        "hf_id": "meta-llama/Llama-3.2-1B",
        "label": "llama3.2-1b",
    },
    "llama3_2_3b": {
        "hf_id": "meta-llama/Llama-3.2-3B",
        "label": "llama3.2-3b",
    },
    "llama3_8b": {
        "hf_id": "meta-llama/Meta-Llama-3-8B",
        "label": "llama3-8b",
    },
}

WA_PRESETS = {
    "48": {"weights_n_bit": 4, "activations_n_bit": 8, "suffix": "w4a8"},
    "44": {"weights_n_bit": 4, "activations_n_bit": 4, "suffix": "w4a4"},
    "24": {"weights_n_bit": 2, "activations_n_bit": 4, "suffix": "w2a4"},
}


def _base_eval_cfg() -> dict:
    return {
        "wiki_ppl": {
            "data": {
                "dataset": "wikitext2-raw",
                "split": "test",
                "seq_len": 2048,
                "sample_mode": "joined_chunks",
            },
            "metrics": {"perplexity": {}},
        }
    }


def _base_load_cfg(hf_id: str, preset_name: str) -> dict:
    return {
        preset_name: {
            "kind": "hf_causal_lm",
            "hf_id": hf_id,
            "dtype": "float16",
            "device": "cuda",
        }
    }


def _base_quant_cfg(weights_n_bit: int, activations_n_bit: int, preset_name: str) -> dict:
    return {
        preset_name: {
            "backend": "qlip",
            "method": "ptq",
            "quantization_mode": "dynamic",
            "exclude_lm_head": True,
            "data": {
                "dataset": "wikitext2-raw",
                "split": "train",
                "n_samples": 512,
                "seq_len": 2048,
                "sample_mode": "joined_random_windows",
            },
            "weights": {
                "type": "int",
                "n_bit": weights_n_bit,
                "symmetric": True,
                "granularity": "per-channel",
            },
            "activations": {
                "type": "int",
                "n_bit": activations_n_bit,
                "symmetric": True,
                "granularity": "per-token",
            },
        }
    }


def _spinquant_transform_cfg() -> dict:
    return {
        "spinquant_weight_baked_had": {
            "method": "spinquant",
            "fuse_norms": True,
            "residual_mode": "weights",
            "online_hadamard": True,
            "apply_r4": True,
            "rotations": {
                "r1": {"mode": "hadamard"},
                "r2": {"enabled": True, "mode": "hadamard"},
            },
        }
    }


def _fp16_config(model_key: str, hf_id: str) -> dict:
    load_name = f"{model_key}_fp16"
    return {
        "run": {"name": f"{model_key}_fp16", "seed": 42},
        "pipeline": [
            {"step": "load", "name": "load_model", "use": load_name},
            {"step": "eval", "name": "eval", "use": "wiki_ppl"},
        ],
        "load": _base_load_cfg(hf_id, load_name),
        "eval": _base_eval_cfg(),
    }


def _ptq_config(model_key: str, hf_id: str, wa_key: str, wa_cfg: dict) -> dict:
    load_name = f"{model_key}_fp16"
    quant_name = f"ptq_{wa_cfg['suffix']}"
    return {
        "run": {"name": f"{model_key}_ptq_{wa_cfg['suffix']}", "seed": 42},
        "pipeline": [
            {"step": "load", "name": "load_model", "use": load_name},
            {"step": "quantize", "name": "ptq", "use": quant_name},
            {"step": "eval", "name": "eval", "use": "wiki_ppl"},
        ],
        "load": _base_load_cfg(hf_id, load_name),
        "quantize": _base_quant_cfg(
            weights_n_bit=wa_cfg["weights_n_bit"],
            activations_n_bit=wa_cfg["activations_n_bit"],
            preset_name=quant_name,
        ),
        "eval": _base_eval_cfg(),
    }


def _spinquant_config(model_key: str, hf_id: str, wa_key: str, wa_cfg: dict) -> dict:
    load_name = f"{model_key}_fp16"
    quant_name = f"spinquant_ptq_{wa_cfg['suffix']}"
    return {
        "run": {"name": f"{model_key}_spinquant_{wa_cfg['suffix']}", "seed": 42},
        "pipeline": [
            {"step": "load", "name": "load_model", "use": load_name},
            {"step": "transform", "name": "transform_spinquant", "use": "spinquant_weight_baked_had"},
            {"step": "quantize", "name": "ptq", "use": quant_name},
            {"step": "eval", "name": "eval", "use": "wiki_ppl"},
        ],
        "load": _base_load_cfg(hf_id, load_name),
        "transform": _spinquant_transform_cfg(),
        "quantize": _base_quant_cfg(
            weights_n_bit=wa_cfg["weights_n_bit"],
            activations_n_bit=wa_cfg["activations_n_bit"],
            preset_name=quant_name,
        ),
        "eval": _base_eval_cfg(),
    }


def _write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2))
        handle.write("\n")


def main() -> int:
    for model_key, model_cfg in MODELS.items():
        model_dir = CONFIG_ROOT / model_key
        _write_yaml(model_dir / "fp16.yaml", _fp16_config(model_key, model_cfg["hf_id"]))
        for wa_key, wa_cfg in WA_PRESETS.items():
            _write_yaml(
                model_dir / f"ptq_{wa_key}.yaml",
                _ptq_config(model_key, model_cfg["hf_id"], wa_key, wa_cfg),
            )
            _write_yaml(
                model_dir / f"spinquant_{wa_key}.yaml",
                _spinquant_config(model_key, model_cfg["hf_id"], wa_key, wa_cfg),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
