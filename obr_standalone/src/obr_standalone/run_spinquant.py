"""Run current SpinQuant PTQ through the standalone YAML config."""

from __future__ import annotations

import argparse
import os
import runpy
import sys

from .backends import load_backend_runner
from .config import StandaloneConfig, load_config
from .runtime import (
    SPINQUANT_ROOT,
    hf_token,
    install_default_env,
    install_paths,
)


def build_spinquant_argv(config: StandaloneConfig) -> list[str]:
    """Build the SpinQuant/main.py argv from a standalone YAML config."""

    if config.model.family != "llama":
        raise ValueError(f"Only llama model family is supported, got {config.model.family!r}")
    if config.rotation.train_rotations:
        raise ValueError("rotation.train_rotations must stay false in obr_standalone")
    if config.rotation.enabled and not config.rotation.optimized_rotation_path:
        raise ValueError("rotation.optimized_rotation_path is required when rotation.enabled=true")
    if config.compression.sparsity_ratio is not None and (
        config.compression.prune_n != 0 or config.compression.prune_m != 0
    ):
        raise ValueError("Use either sparsity_ratio or prune_n/prune_m, not both")

    dtype = config.model.dtype.lower()
    if dtype not in {"bf16", "fp16", "fp32"}:
        raise ValueError(f"Unsupported dtype {config.model.dtype!r}")

    argv = [
        str(SPINQUANT_ROOT / "main.py"),
        "--input_model",
        config.model.input_model,
        "--cache_dir",
        os.environ.get("HF_HOME", ""),
        "--do_train",
        "False",
        "--do_eval",
        "True",
        "--per_device_eval_batch_size",
        "1",
        "--model_max_length",
        str(config.model.model_max_length),
        "--fp16",
        "True" if dtype == "fp16" else "False",
        "--bf16",
        "True" if dtype == "bf16" else "False",
        "--save_safetensors",
        "False",
        "--w_bits",
        str(config.compression.w_bits),
        "--a_bits",
        "16",
        "--k_bits",
        "16",
        "--v_bits",
        "16",
        "--nsamples",
        str(config.calibration.nsamples),
        "--calib_dataset",
        config.calibration.dataset,
        "--seed",
        str(config.calibration.seed),
        "--percdamp",
        str(config.compression.percdamp),
        "--obr_alpha",
        str(config.compression.obr_alpha),
        "--qep_alpha",
        str(config.compression.qep_alpha),
        "--obr_quant_fit_mode",
        config.compression.quant_fit_mode,
        "--obr_gptq_quant_mode",
        config.compression.gptq_quant_mode,
        "--obr_prune_score",
        config.compression.prune_score,
        "--obr_ria_alpha",
        str(config.compression.ria_alpha),
        "--obr_permutation",
        config.compression.permutation,
    ]

    if config.compression.w_clip:
        argv.append("--w_clip")
    if config.compression.w_groupsize > 0:
        argv.extend(["--w_groupsize", str(config.compression.w_groupsize)])
    if config.compression.sparsity_ratio is not None:
        argv.extend(["--sparsity_ratio", str(config.compression.sparsity_ratio)])
    else:
        argv.extend(["--prune_n", str(config.compression.prune_n)])
        argv.extend(["--prune_m", str(config.compression.prune_m)])
    if config.compression.obr_alpha_final is not None:
        argv.extend(["--obr_alpha_final", str(config.compression.obr_alpha_final)])
    if config.compression.obr_rtn:
        argv.append("--obr_rtn")
    if config.compression.permutation_reverse:
        argv.append("--obr_permutation_reverse")
    if config.compression.max_obr_layers is not None:
        argv.extend(["--max_obr_layers", str(config.compression.max_obr_layers)])
    if config.compression.debug_sync:
        argv.append("--obr_debug_sync")
    if config.compression.profile_stdout:
        argv.append("--obr_profile_stdout")
    if config.rotation.enabled:
        argv.extend(["--rotate", "--optimized_rotation_path", config.rotation.optimized_rotation_path])
    if config.evaluation.ppl_eval:
        argv.append("--ppl_eval")
    if config.evaluation.lm_eval:
        argv.append("--lm_eval")
    if config.evaluation.load_qmodel_path:
        argv.extend(["--load_qmodel_path", config.evaluation.load_qmodel_path])
    if config.evaluation.save_qmodel_path:
        argv.extend(["--save_qmodel_path", config.evaluation.save_qmodel_path])

    token = hf_token()
    if token:
        argv.extend(["--access_token", token])

    return argv


def install_backend(config: StandaloneConfig) -> None:
    install_paths()
    from eval_utils.obr_utils import OBR_Wrapper

    backend_runner = load_backend_runner(config.backend.name)

    def standalone_optimal_brain_restoration(
        self,
        percdamp=.01,
        sparsity_ratio=0.5,
        prune_n=0,
        prune_m=0,
        obr_rtn=False,
        obr_alpha=0.5,
        obr_alpha_final=None,
        blocksize=128,
        split_mode="retained",
        gptq_quant_mode="full",
        permutation_mode="none",
        permutation_reverse=False,
        quant_fit_mode="dense",
        qep_alpha=0.5,
        prune_score_mode="wanda",
        ria_alpha=0.5,
        debug_sync=False,
    ):
        return backend_runner(
            self,
            config.backend,
            percdamp=percdamp,
            sparsity_ratio=sparsity_ratio,
            prune_n=prune_n,
            prune_m=prune_m,
            obr_rtn=obr_rtn,
            obr_alpha=obr_alpha,
            obr_alpha_final=obr_alpha_final,
            blocksize=blocksize,
            split_mode=split_mode,
            gptq_quant_mode=gptq_quant_mode,
            permutation_mode=permutation_mode,
            permutation_reverse=permutation_reverse,
            quant_fit_mode=quant_fit_mode,
            qep_alpha=qep_alpha,
            prune_score_mode=prune_score_mode,
            ria_alpha=ria_alpha,
            debug_sync=debug_sync,
        )

    standalone_optimal_brain_restoration.__name__ = "optimal_brain_restoration"
    OBR_Wrapper.optimal_brain_restoration = standalone_optimal_brain_restoration
    print(f"OBR_STANDALONE_BACKEND name={config.backend.name}", flush=True)


def run(config: StandaloneConfig, *, dry_run: bool = False) -> list[str]:
    install_paths()
    install_default_env()
    argv = build_spinquant_argv(config)
    if dry_run:
        return argv

    install_backend(config)
    sys.argv = argv
    runpy.run_path(str(SPINQUANT_ROOT / "main.py"), run_name="__main__")
    return argv


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    config = load_config(args.config)
    spinquant_argv = run(config, dry_run=args.dry_run)
    if args.dry_run:
        print(" ".join(_quote_arg(arg) for arg in spinquant_argv))


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to an obr_standalone YAML config.")
    parser.add_argument("--dry-run", action="store_true", help="Print SpinQuant argv and exit.")
    return parser.parse_args(argv)


def _quote_arg(arg: str) -> str:
    if not arg:
        return "''"
    safe = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./:=+-")
    if all(char in safe for char in arg):
        return arg
    return "'" + arg.replace("'", "'\\''") + "'"


if __name__ == "__main__":
    main()
