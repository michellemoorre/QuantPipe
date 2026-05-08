"""Standalone stricter-RHS buffered masked-HVP PCG backend bridge."""

from __future__ import annotations

BACKEND_NAME = "pcg_hvp_strict"
SOURCE_MODULE = "obr_standalone.backends.pcg_hvp_quantopt"
SOURCE_FUNCTION = "optimal_brain_restoration_pcg_hvp_buffered_quantopt_strict_rhs"


def load_backend():
    module = __import__(SOURCE_MODULE, fromlist=[SOURCE_FUNCTION])
    return getattr(module, SOURCE_FUNCTION)


def run_backend(wrapper, backend_config, **kwargs):
    backend = load_backend()
    return backend(
        wrapper,
        **kwargs,
        row_batch_size=backend_config.row_batch_size,
        pcg_iters=backend_config.pcg_iters,
        pcg_preconditioner=backend_config.pcg_preconditioner,
    )
