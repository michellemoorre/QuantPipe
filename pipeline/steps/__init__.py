from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from pipeline.context import RunContext, StepArtifacts
from pipeline.steps.eval import eval_step
from pipeline.steps.diagnose import diagnose_step
from pipeline.steps.denoise_rotator import denoise_rotator_step
from pipeline.steps.eoq_bench import eoq_bench_step
from pipeline.steps.ffn_perm_bench import ffn_perm_bench_step
from pipeline.steps.inspect import inspect_step
from pipeline.steps.load import load_step
from pipeline.steps.materialize import materialize_step
from pipeline.steps.obr import obr_step
from pipeline.steps.optimize import optimize_step
from pipeline.steps.packed_scale_training import packed_scale_training_step
from pipeline.steps.ple_aqlm_coding import ple_aqlm_coding_step
from pipeline.steps.ple_aqlm_pv_tune import ple_aqlm_pv_tune_step
from pipeline.steps.ple_sparse_coding import ple_sparse_coding_step
from pipeline.steps.sparsify import sparsify_step
from pipeline.steps.transform import transform_step
from pipeline.steps.quantize import quantize_step

StepFn = Callable[[RunContext, dict[str, Any], StepArtifacts], None]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


STEP_REGISTRY: dict[str, StepFn] = {
    "load": load_step,
    "diagnose": diagnose_step,
    "denoise_rotator": denoise_rotator_step,
    "inspect": inspect_step,
    "transform": transform_step,
    "sparsify": sparsify_step,
    "quantize": quantize_step,
    "optimize": optimize_step,
    "packed_scale_training": packed_scale_training_step,
    "ple_aqlm_coding": ple_aqlm_coding_step,
    "ple_aqlm_pv_tune": ple_aqlm_pv_tune_step,
    "ple_sparse_coding": ple_sparse_coding_step,
    "obr": obr_step,
    "eoq_bench": eoq_bench_step,
    "ffn_perm_bench": ffn_perm_bench_step,
    "materialize": materialize_step,
    "eval": eval_step,
}
