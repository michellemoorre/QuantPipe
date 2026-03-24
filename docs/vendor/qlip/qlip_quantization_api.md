# Qlip Quantization API

> **Source:** https://docs.thestage.ai/qlip.core/docs/source/qlip.quantization_api.html  
> **Access:** Requires an API token from [TheStage AI Platform](https://app.thestage.ai/) and additional access via frameworks@thestage.ai

---

## Important Notes

- The Quantization API is intended for **simulation and training**, not direct inference.
- For production deployment, use the [Nvidia Compiler and Inference API](https://docs.thestage.ai/qlip.core/docs/source/qlip.deploy_nvidia_api.html) or [Apple Compiler and Inference API](https://docs.thestage.ai/qlip.core/docs/source/qlip.deploy_apple_api.html).
- Not all quantization configurations are supported for inference — compatibility depends on target hardware.
- For standard workflows, prefer the [Quantization Algorithms](https://docs.thestage.ai/qlip/docs/source/qlip_algorithms_api.html) module with pre-defined state-of-the-art algorithms.
- This API is best suited for **custom quantization solutions**, debugging, or evaluating inference/memory impact.

---

## Overview

The `QuantizationManager` is a utility for quantizing PyTorch models. Quantization reduces the precision of model parameters, leading to smaller model sizes and faster inference times. Combined with ANNA (Automated NNs Analyzer), it provides full control over quality/model-size/speed trade-offs.

### Use Cases

- **Quantization algorithms development** — flexible framework for custom algorithms.
- **Research on model speed/quality** — experiment with different schemes and parameters.
- **Model optimization** — apply quantization to improve inference speed and memory footprint.
- **Memory footprint reduction** — smaller models for resource-constrained devices.
- **Inference speed improvement** — typically 1.5–2× speedup on LLMs on Nvidia GPUs.
- **Integration with compiler packages** — seamless integration with Nvidia and Apple compilers.

---

## Support Matrix

### Quantization API Support

| Data Type | Bitwidths | Symmetric | Asymmetric | Hardware Support |
|-----------|-----------|-----------|------------|-----------------|
| `int`     | 2–16      | Yes       | Yes        | NVIDIA, AMD, CPU, Apple |
| `uint`    | 2–16      | Yes       | Yes        | NVIDIA, AMD, CPU |
| `float`   | 8 (`e4m3fn`) | Yes    | No         | NVIDIA Ada Lovelace, Hopper, Blackwell |

### Compiler Support

| Configuration | Nvidia Compiler | Apple Compiler |
|--------------|-----------------|----------------|
| `w8a8` symmetric `int8`   | Turing, Ampere, Ada Lovelace, Hopper, Blackwell | M4+ (Neural Engine) |
| `w8a8` symmetric `float8` | Ada Lovelace, Hopper, Blackwell | Not supported |
| `w4a16` symmetric `int4`  | Ampere, Ada Lovelace, Hopper, Blackwell | All Apple Silicon |

---

## Quantization Theory

### Tensor Quantization

Quantization maps real-valued data to a finite discrete set:

```
Q : R^n → G = {x_1, ..., x_m}, Q(x) = argmin_i ρ(x, x_i)
```

- `n=1` → scalar quantization
- `n>1` → vector quantization

For tensors: apply elementwise, or split into subtensors and quantize each (per-channel / per-group).

### Fake Quantization Formula

```
T_fq = s * T_q + t
T_q  = Q((T - t) / s)
```

Where `s` = scale, `t` = zero-point (offset), `T_fq` = fake quantized tensor.

### Quantization Types

| Type | Description |
|------|-------------|
| **Symmetric** | Zero-point `t = 0` |
| **Asymmetric** | Zero-point `t ≠ 0` |
| **Per-tensor** | Single scalar scale `s` for entire tensor |
| **Per-channel** | Separate scale per output channel |
| **Per-group** | Separate scale per group of elements |

### Int8 Quantization Example

1. Compute scales: `s_w = (w_max - w_min) / 255`, same for `s_x`
2. Quantize: `W_int8 = round((W - w_min) / s_w) - 128`
3. Integer matmul: `W × X = s_w * s_x * (W_int8 × X_int8)`

### Weights-Only vs. Full Quantization

- **Weights-only**: Only weights are quantized; activations stay in FP32/FP16. Dequantization before matmul.
- **Weights + Activations**: Both are quantized; full integer matmul. Maximum performance.

### QAT (Quantization Aware Training)

Uses the **Straight-Through Estimator (STE)**:
- Forward pass: apply quantization normally.
- Backward pass: treat quantization as identity (`∂Q(x)/∂x = 1`).

### Qlip Quantization Capabilities

- **Dynamic Quantization** — scale/offset estimated at inference time.
- **Static Quantization** — scale/offset pre-computed during calibration (better speed).
- **Weight-only Quantization** — activations stay high-precision.
- **Granularity options** — per-tensor, per-channel, per-group, per-token.
- **Integer quantization** — 2–16 bits.
- **Float8 quantization** — `float8_e4m3fn`.
- **Symmetric and Asymmetric** modes.
- **Attention quantization** — special handling for transformer attention layers.
- **QAT with STE** — gradients flow through quantized operations.

---

## API Reference

Module: `qlip.quantization`

---

### `QuantizationManager`

```python
class qlip.quantization.QuantizationManager
```

Bases: `BaseManager`

Provides mechanism for quantization of module weights and input/output activations by setting corresponding hooks.

#### Methods

---

##### `setup_modules`

```python
setup_modules(
    modules,
    *,
    weights_scheme=int32,
    weights_granularity='per-channel',
    activations_scheme=int32,
    activations_granularity='per-batch',
    placement='input',
    quantization_mode='static',
    calibration_iterations=1,
    train_activations_scale=False,
    train_activations_offset=False,
    train_weights_scale=False,
    train_weights_offset=False,
    observer=None,
    observer_kwargs={},
    weights_scale_offset_dtype=torch.float32,
    activations_scale_offset_dtype=torch.float32,
    **kwargs
)
```

Attaches quantization parameters and sets quantization hooks.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `modules` | `list[torch.nn.Module]` | — | List of modules to quantize |
| `weights_scheme` | `QuantScheme` | `int32` | Quantization scheme for weights |
| `weights_granularity` | `str \| QuantGranularity \| dict` | `'per-channel'` | Granularity for weights |
| `activations_scheme` | `QuantScheme` | `int32` | Quantization scheme for activations |
| `activations_granularity` | `str \| QuantGranularity \| dict` | `'per-batch'` | Values: `per-batch`, `per-sample`, `per-token` |
| `placement` | `str \| QuantPlacement` | `'input'` | Values: `input`, `output`, `attention` |
| `quantization_mode` | `str \| QuantizationMode` | `'static'` | Values: `static`, `dynamic` |
| `calibration_iterations` | `int` | `1` | Batches to calibrate activation scale/offset. Ignored if `dynamic`. |
| `train_activations_scale` | `bool` | `False` | Set `requires_grad` for activation scale |
| `train_activations_offset` | `bool` | `False` | Set `requires_grad` for activation offset |
| `train_weights_scale` | `bool` | `False` | Set `requires_grad` for weights scale |
| `train_weights_offset` | `bool` | `False` | Set `requires_grad` for weights offset |
| `observer` | `qlip.observers.IObserver` | `MinMaxObserver` | Observer for calibration statistics |
| `observer_kwargs` | `dict` | `{}` | Extra kwargs for observer constructor |
| `weights_scale_offset_dtype` | `torch.dtype` | `torch.float32` | Dtype for weights scale/offset |
| `activations_scale_offset_dtype` | `torch.dtype` | `torch.float32` | Dtype for activations scale/offset |

---

##### `setup_modules_groups`

```python
setup_modules_groups(modules_groups)
```

Quantize each module group using a given config.

**Parameters:**
- `modules_groups`: `list[dict{'modules', 'config'}]` — Each dict has keys `modules` (list of `torch.nn.Module`) and `config` (dict matching kwargs of `setup_modules`).

---

##### `get_quantization_parameters`

```python
get_quantization_parameters() -> dict
```

Returns dict with keys: `weights_scales`, `weights_offsets`, `activations_scales`, `activations_offsets`.

---

##### `weights_round`

```python
weights_round(value: bool)
```

Turn on/off weights rounding during train mode.

---

##### `activations_round`

```python
activations_round(value: bool)
```

Turn on/off activations rounding during train mode.

---

##### `extend`

```python
extend(qmanager)
```

Merge another `QuantizationManager` into this one by concatenating managed modules.

---

##### `replace_modules` *(static)*

```python
replace_modules(model, module_type, replace_constructor, inplace=True)
```

Replace all modules of a specific type in the model.

**Parameters:**
- `model`: `torch.nn.Module`
- `module_type`: `type(torch.nn.Module)`
- `replace_constructor`: `callable` — Returns the replacement module.
- `inplace`: `bool` (default `True`) — Modify in-place or return a copy.

---

##### `make_param_groups` *(static)*

```python
make_param_groups(model) -> dict
```

Returns dict with keys `params`, `scales`, `offsets` — useful for optimizers that treat quantization parameters separately.

---

##### `set_observer_sync`

```python
set_observer_sync(value=True)
```

Turn on/off observer activation synchronization (e.g., across devices).

---

##### `enable`

```python
enable(val: bool)
```

Enable or disable quantization globally.

---

##### `remove`

```python
remove(leave_parametrized=False)
```

Remove quantization from all managed modules.

**Parameters:**
- `leave_parametrized`: `bool` (default `False`) — Keep parametrized wrapper but remove quantization hooks.

---

##### `setup_model`

```python
setup_model(model) -> Any
```

Abstract method for wrapping a model (implement in derived classes).

---

##### `get_quantizers`

```python
get_quantizers() -> dict
```

Returns mapping of `(module, parameter_name)` tuples to their quantizer instances.

---

### `QuantScheme`

```python
class qlip.quantization.QuantScheme(type=<factory>, n_bit=8, symmetric=False)
```

Bases: `Mapping`

Holds quantization scheme configuration. Used in `BaseQuantizer` to compute scale parameters.

**Attributes:**

| Attribute | Type | Default | Allowed Values |
|-----------|------|---------|----------------|
| `type` | `str` | `'int'` | `'int'`, `'uint'`, `'float'` |
| `n_bit` | `int` | `8` | 2–16 (int/uint), 8 (float) |
| `symmetric` | `bool` | `False` | `True`, `False` |

**Examples:**
```python
QuantScheme("int", 8, symmetric=True)   # int8 symmetric
QuantScheme("int", 4, symmetric=True)   # int4 symmetric
QuantScheme("float", 8, symmetric=True) # float8 e4m3fn
QuantScheme("int", 8, symmetric=False)  # int8 asymmetric
```

---

### `QuantGranularity`

```python
class qlip.quantization.QuantGranularity(type=<factory>, axis=0, block_size=64)
```

Bases: `Mapping`

Defines how quantization parameters (scale/offset) are shared across tensor dimensions.

**Attributes:**

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `type` | `QGranularityType` | — | See table below |
| `axis` | `Optional[int]` | `0` | Axis for per-channel and block quantization |
| `block_size` | `Optional[int]` | `64` | Block size for block quantization |

**Granularity types:**

| Context | Values |
|---------|--------|
| Weights | `per-channel`, `per-tensor`, `block` |
| Activations | `per-batch`, `per-sample`, `per-token` |

---

## Code Examples

### Minimal Example

```python
import torch
from qlip.quantization import QuantizationManager, QuantScheme, QuantGranularity

class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(10, 20)
        self.conv1 = torch.nn.Conv2d(1, 16, kernel_size=3)

    def forward(self, x):
        x = self.fc1(x)
        x = self.conv1(x.unsqueeze(0).unsqueeze(0))
        return x

model = SimpleModel()

quant_manager = QuantizationManager()
quant_manager.setup_modules(
    [m for m in model.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))],
    weights_scheme=QuantScheme("int", 8, symmetric=True),
    weights_granularity="per-channel",
    activations_scheme=QuantScheme("int", 8, symmetric=False),
    quantization_mode="static",
    calibration_iterations=1,
)

# Calibrate (required for static quantization)
input_data = torch.randn(1, 10)
model(input_data)
```

### Integer Quantization (4-bit weights, 8-bit activations)

```python
quant_manager.setup_modules(
    [m for m in model.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))],
    weights_scheme=QuantScheme("int", 4, symmetric=True),
    weights_granularity="per-channel",
    activations_scheme=QuantScheme("int", 8, symmetric=False),
    quantization_mode="static",
    calibration_iterations=1,
)
```

### Float8 Quantization

```python
quant_manager.setup_modules(
    ...,
    weights_scheme=QuantScheme("float", 8, symmetric=True),
    weights_granularity="per-channel",
    activations_scheme=QuantScheme("float", 8, symmetric=False),
    quantization_mode="static",
    calibration_iterations=1,
)
```

### Compilation for Nvidia GPUs

```python
import torch
import qlip
from qlip.quantization import QuantizationManager
from qlip.compiler.nvidia import NVIDIA_INT_W8A8, NVIDIA_FLOAT_W8A8, NVIDIA_INT_W4WO

model = ...  # Your PyTorch model

quantizer = QuantizationManager()
quantizer.setup_modules(
    [m for m in model.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))],
    calibration_iterations=1,
    **NVIDIA_INT_W8A8,
)

# Calibrate
model(input)

# Compile
from qlip.compiler.nvidia import NvidiaCompileManager

device = qlip.node.device
dtype = torch.bfloat16

cmanager = NvidiaCompileManager(model, workspace="model_qlip")
model_qlip = cmanager.setup_model(dtype=dtype)

with cmanager.shape_profile("static"):
    model_qlip(input)

cmanager.compile()
```

> **Note on `calibration_iterations`:** Values of 64–1024 are recommended for production calibration using a representative dataset. Higher values improve robustness for inputs with wide value ranges.

---

## Related Documentation

- [Get Started with Qlip](https://docs.thestage.ai/qlip/docs/source/get_started.html)
- [Nvidia Compiler and Inference API](https://docs.thestage.ai/qlip.core/docs/source/qlip.deploy_nvidia_api.html)
- [Apple Compiler and Inference API](https://docs.thestage.ai/qlip.core/docs/source/qlip.deploy_apple_api.html)
- [Quantization Algorithms API](https://docs.thestage.ai/qlip/docs/source/qlip_algorithms_api.html)
- [Automated Acceleration API (ANNA)](https://docs.thestage.ai/qlip/docs/source/anna_api.html)
- [Basics of Quantization (Tutorial)](https://docs.thestage.ai/tutorials/source/quantization_tutorial.html)
