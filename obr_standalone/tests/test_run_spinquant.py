from obr_standalone.config import EvaluationConfig, StandaloneConfig
from obr_standalone.run_spinquant import build_spinquant_argv
from pathlib import Path


def test_build_spinquant_argv_uses_no_rotate_by_default():
    argv = build_spinquant_argv(StandaloneConfig())

    assert "--rotate" not in argv
    assert "--optimized_rotation_path" not in argv
    assert "--qep_alpha" in argv
    assert argv[argv.index("--qep_alpha") + 1] == "0.5"
    assert "--obr_quant_fit_mode" in argv
    assert argv[argv.index("--obr_quant_fit_mode") + 1] == "post_prune_comp"


def test_build_spinquant_argv_passes_qmodel_load_path():
    config = StandaloneConfig(evaluation=EvaluationConfig(load_qmodel_path="/tmp/qmodel.pt"))
    argv = build_spinquant_argv(config)

    assert "--load_qmodel_path" in argv
    assert argv[argv.index("--load_qmodel_path") + 1] == "/tmp/qmodel.pt"


def test_default_bench_obr_kwargs_uses_structured_sparsity_defaults():
    from obr_standalone.layer_runner import obr_kwargs

    kwargs = obr_kwargs(StandaloneConfig())

    assert kwargs["sparsity_ratio"] == 0.5
    assert kwargs["prune_n"] == 4
    assert kwargs["prune_m"] == 8
    assert kwargs["qep_alpha"] == 0.5


def test_exact_quantopt_backend_is_not_obr_fast_bridge():
    backend_dir = Path(__file__).resolve().parents[1] / "src" / "obr_standalone" / "backends"
    sources = [
        backend_dir / "exact_quantopt.py",
        backend_dir / "_exact_gptq.py",
        backend_dir / "_exact_quantizer_no_sync.py",
    ]

    for source_path in sources:
        source = source_path.read_text(encoding="utf-8")
        assert "SOURCE_MODULE" not in source
        assert "obr_fast" not in source
        assert "eval_utils.obr_utils" not in source


def test_standalone_layer_runner_has_no_reference_obr_wrapper():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "obr_standalone"
        / "layer_runner.py"
    )
    source = source_path.read_text(encoding="utf-8")

    assert "eval_utils.obr_utils" not in source
    assert "ReferenceOBRWrapper" not in source
    assert "OBRWrapper" in source


def test_standalone_model_runner_uses_layer_runner_not_spinquant_main():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "obr_standalone"
        / "model_runner.py"
    )
    source = source_path.read_text(encoding="utf-8")

    assert "run_layer_obr" in source
    assert "runpy" not in source
    assert "OBR_Wrapper" not in source
    assert "SpinQuant/main.py" not in source
    assert "run_spinquant" not in source


def test_standalone_model_runner_uses_local_runtime_helpers():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "obr_standalone"
        / "model_runner.py"
    )
    source = source_path.read_text(encoding="utf-8")

    assert "from .data import get_calibration_loader" in source
    assert "from .eval import eval_wikitext2_ppl" in source
    assert "from .models import LlamaForCausalLM, load_llama_model" in source
    assert "from utils import data_utils" not in source
    assert "from eval_utils.modeling_llama" not in source


def test_checkpoint_state_dict_round_trip(tmp_path):
    import torch

    from obr_standalone.checkpoints import load_state_dict, save_state_dict

    state = {"linear.weight": torch.tensor([[1.0, 0.0], [0.5, -0.5]])}
    output_path = save_state_dict(state, tmp_path / "qmodel.pt")
    loaded = load_state_dict(output_path)

    torch.testing.assert_close(loaded["linear.weight"], state["linear.weight"])


def test_standalone_weight_quantizer_groupwise_shape():
    import torch

    from obr_standalone.quantization import WeightQuantizer

    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True, mse=False, weight_groupsize=2)
    weight = torch.tensor([[1.0, -2.0, 3.0, -4.0], [0.5, -0.5, 1.5, -1.5]])

    quantizer.find_params(weight)
    quantized = quantizer.quantize_row_subset(weight[0, [0, 2]], 0, torch.tensor([0, 2]))

    assert tuple(quantizer.scale.shape) == tuple(weight.shape)
    assert tuple(quantizer.zero.shape) == tuple(weight.shape)
    assert tuple(quantized.shape) == (2,)


def test_standalone_obr_wrapper_matches_spinquant_stats():
    import torch

    from obr_standalone.obr import OBRWrapper
    from obr_standalone.runtime import install_paths

    install_paths()
    from eval_utils.obr_utils import OBR_Wrapper

    torch.manual_seed(0)
    layer = torch.nn.Linear(4, 3, bias=False)
    reference_layer = torch.nn.Linear(4, 3, bias=False)
    reference_layer.load_state_dict(layer.state_dict())
    wrapper = OBRWrapper(layer)
    reference = OBR_Wrapper(reference_layer)

    inp = torch.randn(2, 5, 4)
    out = layer(inp)
    target_inp = inp + 0.125 * torch.randn_like(inp)
    wrapper.add_batch(inp, out, target_inp=target_inp)
    reference.add_batch(inp, out, target_inp=target_inp)

    assert wrapper.nsamples == reference.nsamples
    torch.testing.assert_close(wrapper.H, reference.H)
    torch.testing.assert_close(wrapper.qep_cross, reference.qep_cross)
    torch.testing.assert_close(wrapper.scaler_row, reference.scaler_row)


def test_standalone_obr_wrapper_batched_matches_serial_stats():
    import torch

    from obr_standalone.obr import OBRWrapper

    torch.manual_seed(1)
    layer = torch.nn.Linear(6, 4, bias=False)
    serial_layer = torch.nn.Linear(6, 4, bias=False)
    serial_layer.load_state_dict(layer.state_dict())
    batched = OBRWrapper(layer)
    serial = OBRWrapper(serial_layer)

    inp = torch.randn(4, 7, 6)
    out = layer(inp)
    target_inp = inp + 0.05 * torch.randn_like(inp)
    batched.add_batch(inp, out, target_inp=target_inp)
    for index in range(inp.shape[0]):
        serial.add_batch(
            inp[index : index + 1],
            out[index : index + 1],
            target_inp=target_inp[index : index + 1],
        )

    assert batched.nsamples == serial.nsamples == inp.shape[0]
    torch.testing.assert_close(batched.H, serial.H)
    torch.testing.assert_close(batched.qep_cross, serial.qep_cross)
    torch.testing.assert_close(batched.scaler_row, serial.scaler_row)


def test_standalone_obr_wrapper_flattened_batch_uses_explicit_sample_count():
    import torch

    from obr_standalone.obr import OBRWrapper

    torch.manual_seed(2)
    layer = torch.nn.Linear(5, 3, bias=False)
    batched = OBRWrapper(layer)
    flattened = OBRWrapper(torch.nn.Linear(5, 3, bias=False))
    flattened.layer.load_state_dict(layer.state_dict())

    inp = torch.randn(3, 11, 5)
    target_inp = inp + 0.1 * torch.randn_like(inp)
    out = layer(inp)
    batched.add_batch(inp, out, target_inp=target_inp)
    flattened.add_batch(
        inp.reshape(-1, inp.shape[-1]),
        out.reshape(-1, out.shape[-1]),
        target_inp=target_inp.reshape(-1, target_inp.shape[-1]),
        sample_count=inp.shape[0],
    )

    assert flattened.nsamples == batched.nsamples == inp.shape[0]
    torch.testing.assert_close(flattened.H, batched.H)
    torch.testing.assert_close(flattened.qep_cross, batched.qep_cross)
    torch.testing.assert_close(flattened.scaler_row, batched.scaler_row)


def test_standalone_obr_math_matches_spinquant_helpers():
    import torch

    from obr_standalone import obr_math
    from obr_standalone.runtime import install_paths

    install_paths()
    from eval_utils import obr_utils

    retained = torch.tensor([0, 2, 3, 6, 7])
    assert obr_math.resolve_obr_row_split(retained, 8, 0.5, "retained")[0] == 2
    assert obr_math.resolve_obr_row_split(retained, 8, 0.5, "global")[0] == 3
    assert obr_math.resolve_obr_gptq_boundary(8, 0.625) == 5

    perm = torch.tensor([2, 0, 1])
    torch.testing.assert_close(obr_math.invert_permutation(perm), obr_utils.invert_permutation(perm))

    W = torch.tensor([[1.0, -2.0, 0.5, 4.0], [0.25, -0.5, 3.0, -1.0]])
    XTX = torch.eye(4) * 2
    qep_term = obr_math.qep_linear_term(W, XTX)
    torch.testing.assert_close(qep_term, obr_utils.qep_linear_term(W, XTX))
    standalone_weight, standalone_delta = obr_math.resolve_qep_prune_weight(W, XTX, qep_term, 0.5)
    reference_weight, reference_delta = obr_utils.resolve_qep_prune_weight(W, XTX, qep_term, 0.5)
    torch.testing.assert_close(standalone_weight, reference_weight)
    torch.testing.assert_close(standalone_delta, reference_delta)

    scaler_row = torch.tensor([1.0, 4.0, 9.0, 16.0])
    for score_mode in ("wanda", "magnitude", "ria"):
        standalone_mask = obr_math.wanda_pruning(
            W,
            scaler_row,
            sparsity_ratio=0.5,
            score_mode=score_mode,
            ria_alpha=0.5,
        )
        reference_mask = obr_utils.wanda_pruning(
            W,
            scaler_row,
            sparsity_ratio=0.5,
            score_mode=score_mode,
            ria_alpha=0.5,
        )
        torch.testing.assert_close(standalone_mask, reference_mask)

    hessian = torch.eye(4)
    schur_mask = obr_math.hessian_nm_pruning(
        W,
        hessian,
        prune_n=2,
        prune_m=4,
        score_mode="schur",
    )
    no_comp_mask = obr_math.hessian_nm_pruning(
        W,
        hessian,
        prune_n=2,
        prune_m=4,
        score_mode="no_comp",
    )
    maxdet_mask = obr_math.hessian_nm_pruning(
        W,
        hessian,
        prune_n=2,
        prune_m=4,
        score_mode="maxdet",
    )
    pair_weight = torch.cat([W, W.flip(1)], dim=1)
    pair_hessian = torch.eye(8)
    schur_pair_mask = obr_math.hessian_nm_pruning(
        pair_weight,
        pair_hessian,
        prune_n=2,
        prune_m=4,
        score_mode="schur_pair",
    )
    assert schur_mask.shape == W.shape
    assert no_comp_mask.shape == W.shape
    assert maxdet_mask.shape == W.shape
    assert schur_pair_mask.shape == pair_weight.shape
    assert torch.all(schur_mask.sum(dim=1) == 2)
    assert torch.all(no_comp_mask.sum(dim=1) == 2)
    assert torch.all(maxdet_mask.sum(dim=1) == 2)
    assert torch.all(schur_pair_mask.reshape(pair_weight.shape[0], 2, 4).sum(dim=2) == 2)
    expected_l2_mask = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    torch.testing.assert_close(no_comp_mask, expected_l2_mask)
    torch.testing.assert_close(schur_mask, expected_l2_mask)
    torch.testing.assert_close(
        schur_pair_mask,
        torch.cat([expected_l2_mask, expected_l2_mask.flip(1)], dim=1),
    )
    torch.testing.assert_close(maxdet_mask, torch.tensor([[1.0, 1.0, 0.0, 0.0]]).expand_as(W))
