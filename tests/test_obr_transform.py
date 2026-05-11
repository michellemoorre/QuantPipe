from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.steps import obr as obr_step_module


def test_obr_step_rejects_old_in_pipeline_config_shape() -> None:
    with pytest.raises(ValueError, match="delegates to obr_standalone"):
        obr_step_module._validate_obr_step_config(
            {
                "data": {"dataset": "toy", "split": "train"},
                "weights": {"type": "int", "n_bit": 4},
                "percdamp": 0.01,
                "obr_alpha": 0.5,
            }
        )


def test_obr_step_builds_standalone_config_from_pipeline_config() -> None:
    obr_step_module._install_obr_standalone_path()

    from obr_standalone.config import (
        BackendConfig,
        CalibrationConfig,
        CompressionConfig,
        EvaluationConfig,
        ModelConfig,
        RotationConfig,
        RuntimeConfig,
        StandaloneConfig,
    )

    data_cfg = {
        "dataset": "text",
        "split": "train",
        "n_samples": 3,
        "seq_len": 16,
        "sample_mode": "joined_chunks",
    }
    standalone_config = obr_step_module._build_standalone_config(
        {
            "data": data_cfg,
            "compression": {
                "w_bits": 4,
                "w_groupsize": 64,
                "prune_n": 4,
                "prune_m": 8,
                "qep_alpha": 0.0,
            },
            "backend": {"name": "exact_quantopt"},
        },
        model_config_cls=ModelConfig,
        rotation_config_cls=RotationConfig,
        calibration_config_cls=CalibrationConfig,
        compression_config_cls=CompressionConfig,
        backend_config_cls=BackendConfig,
        evaluation_config_cls=EvaluationConfig,
        runtime_config_cls=RuntimeConfig,
        standalone_config_cls=StandaloneConfig,
        model_id="google/gemma-4-E4B-it",
        seed=42,
        data_cfg=data_cfg,
    )

    assert standalone_config.model.family == "pipeline"
    assert standalone_config.model.input_model == "google/gemma-4-E4B-it"
    assert standalone_config.calibration.dataset == "text"
    assert standalone_config.calibration.nsamples == 3
    assert standalone_config.calibration.seqlen == 16
    assert standalone_config.compression.w_bits == 4
    assert standalone_config.compression.w_groupsize == 64
    assert standalone_config.compression.prune_n == 4
    assert standalone_config.compression.prune_m == 8
    assert standalone_config.compression.qep_alpha == 0.0
    assert standalone_config.backend.name == "exact_quantopt"
    assert standalone_config.evaluation.ppl_eval is False


def test_obr_execution_options_match_standalone_groups() -> None:
    obr_step_module._install_obr_standalone_path()

    from obr_standalone.layer_runner import LayerRunnerOptions

    resolved = obr_step_module._resolve_execution_options(
        {
            "execution": {
                "groups": [0, 3],
                "only_modules": ["self_attn.k_proj", "mlp.down_proj"],
                "cache_device": "cpu",
            }
        },
        layer_runner_options_cls=LayerRunnerOptions,
    )

    assert resolved["selected_groups"] == {0, 3}
    assert resolved["selected_modules"] == {"self_attn.k_proj", "mlp.down_proj"}
    assert resolved["cache_device"] == "cpu"


def test_obr_layer_limit_honors_standalone_max_obr_layers() -> None:
    assert obr_step_module._resolve_layer_limit(40, None) == 40
    assert obr_step_module._resolve_layer_limit(40, 1) == 1
    assert obr_step_module._resolve_layer_limit(3, 10) == 3
    with pytest.raises(ValueError, match="max_obr_layers"):
        obr_step_module._resolve_layer_limit(40, 0)


def test_obr_step_rejects_existing_quantize_runtime() -> None:
    from pipeline.context import RunContext

    context = RunContext(
        run_name="obr-test",
        seed=1,
        root_dir=Path("/tmp/obr-test"),
        state={
            "runtime": {
                "quantization": {
                    "backend": "qlip",
                    "weights_only": True,
                }
            }
        },
    )

    with pytest.raises(RuntimeError, match="expects a dense model"):
        obr_step_module._validate_runtime_state(context)
