"""Backend bridge modules for the standalone OBR package."""

from __future__ import annotations

from importlib import import_module


_BACKEND_MODULES = {
    "eoq_joint1": "obr_standalone.backends.eoq_joint1",
    "exact_quantopt": "obr_standalone.backends.exact_quantopt",
    "experimental_sparse_quantopt": "obr_standalone.backends.experimental_sparse_quantopt",
    "grad_kfac_pcg": "obr_standalone.backends.grad_kfac_pcg",
    "pcg_hvp": "obr_standalone.backends.pcg_hvp",
    "pcg_hvp_prune_flow": "obr_standalone.backends.pcg_hvp_prune_flow",
    "pcg_hvp_strict": "obr_standalone.backends.pcg_hvp_strict",
}


def load_backend_runner(name: str):
    try:
        module_name = _BACKEND_MODULES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(_BACKEND_MODULES))
        raise ValueError(f"Unknown OBR standalone backend {name!r}; choices: {choices}") from exc
    return import_module(module_name).run_backend


__all__ = ["load_backend_runner"]
