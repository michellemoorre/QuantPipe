from pathlib import Path

from obr_standalone.config import load_config


def test_default_llama2_qep_config():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "llama2_7b_no_rotate_qep_4x8_g64.yaml")

    assert config.model.family == "llama"
    assert config.rotation.enabled is False
    assert config.rotation.train_rotations is False
    assert config.compression.qep_alpha == 0.5
    assert config.compression.prune_n == 4
    assert config.compression.prune_m == 8
    assert config.backend.name == "exact_quantopt"
    assert config.evaluation.ppl_eval is True
    assert config.evaluation.ppl_batch_size == 1
    assert config.evaluation.load_qmodel_path is None
    assert config.evaluation.save_qmodel_path is None


def test_grad_kfac_identity_config_uses_separate_backend():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root
        / "configs"
        / "llama2_7b_no_rotate_qep_grad_kfac_identity_pcg_jacobi24_4x8_g64.yaml"
    )

    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 24
    assert config.backend.pcg_preconditioner == "jacobi"
    assert config.backend.kfac_g_mode == "identity"


def test_grad_kfac_synthetic_diag_config_uses_separate_backend():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root
        / "configs"
        / "llama2_7b_no_rotate_qep_grad_kfac_synthetic_diag_pcg_jacobi24_4x8_g64.yaml"
    )

    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 24
    assert config.backend.pcg_preconditioner == "jacobi"
    assert config.backend.kfac_g_mode == "synthetic_diag"


def test_grad_kfac_diag_config_uses_separate_backend():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root / "configs" / "llama2_7b_no_rotate_qep_grad_kfac_diag_pcg_jacobi24_4x8_g64.yaml"
    )

    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 24
    assert config.backend.pcg_preconditioner == "jacobi"
    assert config.backend.kfac_g_mode == "diag"


def test_grad_kfac_explicit_config_uses_separate_backend():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root
        / "configs"
        / "llama2_7b_no_rotate_qep_grad_kfac_explicit_pcg_jacobi24_4x8_g64.yaml"
    )

    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 24
    assert config.backend.pcg_preconditioner == "jacobi"
    assert config.backend.kfac_g_mode == "explicit"
    assert config.backend.kfac_g_alpha == 1.0
    assert config.backend.kfac_g_damping == 0.0


def test_grad_kfac_correlation_config_uses_separate_backend():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root
        / "configs"
        / "llama2_7b_no_rotate_qep_grad_kfac_correlation_pcg_jacobi24_4x8_g64.yaml"
    )

    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 24
    assert config.backend.pcg_preconditioner == "jacobi"
    assert config.backend.kfac_g_mode == "explicit"
    assert config.backend.kfac_g_transform == "correlation"
    assert config.backend.kfac_g_rho == 0.01
    assert config.backend.kfac_g_corr_clip is None
    assert config.backend.kfac_g_spectral_delta_neg is None
    assert config.backend.kfac_g_spectral_delta_pos is None
    assert config.backend.kfac_warm_start == "none"
    assert config.backend.kfac_warm_start_iters == 24


def test_grad_kfac_correlation_spectral_delta_config_uses_separate_backend():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root
        / "configs"
        / "llama2_7b_no_rotate_qep_grad_kfac_correlation_spectral_delta_pcg_jacobi24_4x8_g64.yaml"
    )

    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 24
    assert config.backend.pcg_preconditioner == "jacobi"
    assert config.backend.kfac_g_mode == "explicit"
    assert config.backend.kfac_g_transform == "correlation"
    assert config.backend.kfac_g_rho == 0.003
    assert config.backend.kfac_g_corr_clip is None
    assert config.backend.kfac_g_spectral_delta_neg == 0.1
    assert config.backend.kfac_g_spectral_delta_pos == 0.25
    assert config.backend.kfac_warm_start == "none"
    assert config.backend.kfac_warm_start_iters == 24


def test_grad_kfac_correlation_spectral_delta_b0p15_c4_config():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root
        / "configs"
        / "llama2_7b_no_rotate_qep_grad_kfac_correlation_spectral_delta_b0p15_c4ns256_pcg_jacobi24_4x8_g64.yaml"
    )

    assert config.calibration.dataset == "c4"
    assert config.calibration.nsamples == 256
    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 24
    assert config.backend.kfac_g_mode == "explicit"
    assert config.backend.kfac_g_transform == "correlation"
    assert config.backend.kfac_g_rho == 0.003
    assert config.backend.kfac_g_spectral_delta_neg == 0.1
    assert config.backend.kfac_g_spectral_delta_pos == 0.15
    assert config.backend.kfac_g_max_rows == 4096
    assert config.backend.kfac_warm_start == "none"
    assert config.backend.kfac_warm_start_iters == 24


def test_grad_kfac_correlation_spectral_delta_warm_config_uses_identity_warm_start():
    root = Path(__file__).resolve().parents[1]
    config = load_config(
        root
        / "configs"
        / "llama2_7b_no_rotate_qep_grad_kfac_correlation_spectral_delta_warm_pcg4_jacobi24_4x8_g64.yaml"
    )

    assert config.backend.name == "grad_kfac_pcg"
    assert config.backend.row_batch_size == 4096
    assert config.backend.pcg_iters == 4
    assert config.backend.pcg_preconditioner == "jacobi"
    assert config.backend.kfac_g_mode == "explicit"
    assert config.backend.kfac_g_transform == "correlation"
    assert config.backend.kfac_g_rho == 0.003
    assert config.backend.kfac_g_spectral_delta_neg == 0.1
    assert config.backend.kfac_g_spectral_delta_pos == 0.1
    assert config.backend.kfac_warm_start == "identity"
    assert config.backend.kfac_warm_start_iters == 24
