# Qlip Quantization Algorithms API

> **Source:** https://docs.thestage.ai/qlip/docs/source/qlip_algorithms_api.html  
> **Module:** `qlip_algorithms.quantization`  
> **Access:** Requires an API token from [TheStage AI Platform](https://app.thestage.ai/) — contact frameworks@thestage.ai

---

## Overview

Three main high-level algorithms for quantizing PyTorch models:

| Algorithm | Type | When to use |
|-----------|------|-------------|
| `PostTrainingQuantization` (PTQ) | Post-training | Default choice; no retraining needed |
| `SmoothQuant` | Post-training | Transformer/LLM models with activation outliers |
| `LSQ` | Quantization-aware training | Maximum accuracy; low-bit quantization; training data available |

**Common features across all algorithms:**
- Unified API pattern: `setup_model` / `setup_modules`
- Works with any PyTorch architecture: Transformers, CNNs, Diffusion Models
- Supports INT4, INT8, FP8, FP16; symmetric and asymmetric
- Flexible granularities: per-tensor, per-channel, per-token
- Pluggable observers: Percentile (default), MinMax, custom

---

## Algorithm 1: PostTrainingQuantization (PTQ)

```python
from qlip_algorithms.quantization import PostTrainingQuantization
```

Converts a pre-trained model to lower precision **without retraining**. Supports static (calibration-based) and dynamic (runtime) quantization.

### `PostTrainingQuantization.setup_model`

```python
PostTrainingQuantization.setup_model(
    model,
    weights_scheme=QuantScheme('int', 8, True),
    weights_granularity='per-channel',
    activations_scheme=QuantScheme('int', 8, True),
    activations_granularity='per-batch',
    modules_types=(torch.nn.Conv2d, torch.nn.Linear),
    except_layers=[],
    placement='input',
    attention_cls=None,
    quantization_mode='static',
    observer=None,
    observer_kwargs={},
    calibration_iterations=np.inf,
    train_weights_offset=False,
    train_activations_offset=False,
    inplace=True,
    weights_scale_offset_dtype=torch.float32,
    activations_scale_offset_dtype=torch.float32,
) -> Tuple[torch.nn.Module, QuantizationManager, Dict[str, List]]
```

Automatically identifies and quantizes all modules of specified types in the model.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `torch.nn.Module` | — | Model to quantize |
| `weights_scheme` | `QuantScheme \| dict` | `int8 symmetric` | Scheme for weights |
| `weights_granularity` | `str \| QuantGranularity \| dict` | `'per-channel'` | Granularity for weights |
| `activations_scheme` | `QuantScheme \| dict` | `int8 symmetric` | Scheme for activations |
| `activations_granularity` | `str \| QuantGranularity \| dict` | `'per-batch'` | Granularity for activations |
| `modules_types` | `tuple` | `(Conv2d, Linear)` | Module types to quantize |
| `except_layers` | `list` | `[]` | Layer names to exclude |
| `placement` | `str` | `'input'` | `'input'`, `'output'`, or `'attention'` |
| `attention_cls` | `str` | `None` | Attention class name (e.g. `'MultiheadAttention'`) |
| `quantization_mode` | `str` | `'static'` | `'static'` or `'dynamic'` |
| `observer` | `Observer` | `BoundsObserver` | Observer for activation statistics |
| `observer_kwargs` | `dict` | `{}` | Extra kwargs for observer (e.g. percentile settings) |
| `calibration_iterations` | `int` | `np.inf` | Max calibration batches |
| `train_weights_offset` | `bool` | `False` | Make weight zero-points trainable |
| `train_activations_offset` | `bool` | `False` | Make activation zero-points trainable |
| `inplace` | `bool` | `True` | Modify model in-place or copy |
| `weights_scale_offset_dtype` | `torch.dtype` | `float32` | Dtype for weight quant params |
| `activations_scale_offset_dtype` | `torch.dtype` | `float32` | Dtype for activation quant params |

**Returns:** `(quantized_model, quantization_manager, param_groups)`

---

### `PostTrainingQuantization.setup_modules`

```python
PostTrainingQuantization.setup_modules(
    modules,
    weights_scheme=QuantScheme('int', 8, True),
    weights_granularity='per-channel',
    activations_scheme=QuantScheme('int', 8, False),
    activations_granularity='per-batch',
    placement='input',
    quantization_mode='static',
    observer=None,
    observer_kwargs={},
    calibration_iterations=np.inf,
    train_weights_offset=False,
    train_activations_offset=False,
    weights_scale_offset_dtype=torch.float32,
    activations_scale_offset_dtype=torch.float32,
) -> QuantizationManager
```

Fine-grained control over a specific list of modules. Same parameters as `setup_model`, but takes `modules: list` instead of `model`.

**Returns:** `QuantizationManager`

---

### `PostTrainingQuantization.configure_model`

```python
PostTrainingQuantization.configure_model(model) -> torch.nn.Module
```

Sets quantizers to training mode, other modules to eval mode. Call before running calibration data.

---

### PTQ Usage Examples

#### Basic INT8 for Nvidia

```python
from qlip_algorithms.quantization import PostTrainingQuantization
from qlip.deploy.nvidia import NVIDIA_INT_W8A8
import torch

model = torch.load('model.pth')

model, handle = PostTrainingQuantization.setup_model(
    model=model,
    **NVIDIA_INT_W8A8,
    calibration_iterations=256
)

with torch.no_grad():
    for i, batch in enumerate(calibration_dataloader):
        model(batch)
        if i > 256:
            break
```

#### Quantize specific layers only

```python
modules = [
    module for name, module in model.named_modules()
    if isinstance(module, torch.nn.Linear) and 'fc' not in name
]
model, handle = PostTrainingQuantization.setup_modules(
    modules=modules, **NVIDIA_INT_W8A8, calibration_iterations=256
)
```

#### Dynamic quantization (no calibration needed)

```python
from qlip.deploy.nvidia import NVIDIA_INT_W8A8_PER_TOKEN_DYNAMIC

model, handle = PostTrainingQuantization.setup_model(
    model=model, **NVIDIA_INT_W8A8_PER_TOKEN_DYNAMIC
)
# No calibration loop needed — scales computed at inference time
```

#### FP8 attention quantization

```python
from qlip.deploy.nvidia import NVIDIA_FLOAT_W8A8

modules = [m for m in model.modules() if isinstance(m, Attention)]
handle = PostTrainingQuantization.setup_modules(
    modules=modules, **NVIDIA_FLOAT_W8A8,
    calibration_iterations=256, placement='attention'
)
```

#### Custom 4-bit weights / 8-bit activations

```python
PostTrainingQuantization.setup_model(
    model=model,
    weights_scheme={'scheme': 'int', 'bits': 4, 'symmetric': True},
    activations_scheme={'scheme': 'uint', 'bits': 8, 'symmetric': False},
    calibration_iterations=256
)
```

#### Custom observer (percentile)

```python
model, handle = PostTrainingQuantization.setup_model(
    model=model, **NVIDIA_INT_W8A8,
    observer_kwargs={'percentile_min': 0.05, 'percentile_max': 0.95}
)
```

#### Custom observer (min/max)

```python
from qlip.base.observers import BaseObserver

class CustomObserver(BaseObserver):
    def _update(self, activations: torch.Tensor) -> None:
        if hasattr(self, '_min'):
            self._min = min(torch.min(activations), self._min)
        else:
            self._min = torch.min(activations)
        if hasattr(self, '_max'):
            self._max = max(torch.max(activations), self._max)
        else:
            self._max = torch.max(activations)

    def get_stats(self):
        return self._min, self._max

model, handle = PostTrainingQuantization.setup_model(
    model=model, **NVIDIA_INT_W8A8, observer=CustomObserver
)
```

#### Distributed Data Parallel (DDP)

```python
model, handle = PostTrainingQuantization.setup_model(
    model=model, **NVIDIA_INT_W8A8,
    observer_kwargs={'need_sync': True}  # sync stats across all processes
)
```

---

## Algorithm 2: SmoothQuant

```python
from qlip_algorithms.quantization import SmoothQuant
```

Addresses **activation outliers** in transformer models by migrating quantization difficulty from activations to weights via channel-wise scaling — a mathematically equivalent transformation. Best for LLMs.

Reference: [SmoothQuant paper](https://arxiv.org/pdf/2211.10438)

**Two-phase calibration:**
1. First `calibration_iterations / 2` batches — collect activation statistics, identify outlier channels.
2. Next `calibration_iterations / 2` batches — apply channel-wise smoothing, calibrate quantization parameters.

### `SmoothQuant.setup_model`

```python
SmoothQuant.setup_model(
    model,
    transformer_block_type=None,
    fusion_groups=None,
    ignore_modules=None,
    modules_types=(nn.Linear, nn.Conv2d),
    alpha=0.8,
    weights_scheme=QuantScheme('int', 8, True),
    weights_granularity='per-tensor',
    activations_scheme=QuantScheme('int', 8, True),
    activations_granularity='per-batch',
    quantization_mode='static',
    calibration_iterations=128,
    weights_scale_offset_dtype=torch.float32,
    activations_scale_offset_dtype=torch.float32,
    need_sync=False,
    inplace=True,
) -> Tuple[nn.Module, Dict[str, Manager]]
```

**Key parameters (beyond shared PTQ ones):**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `transformer_block_type` | `Type \| str` | `None` | Block class or name (e.g. `'LlamaDecoderLayer'`) |
| `fusion_groups` | `List[Dict]` | `None` | Which linear layers share smoothing scales (see below) |
| `ignore_modules` | `List[Type]` | `None` | Module types to exclude from quantization |
| `alpha` | `float` | `0.8` | Smoothness migration factor (0.0–1.0, see table below) |
| `need_sync` | `bool` | `False` | Sync statistics across distributed processes |

**Alpha values:**

| `alpha` | Effect |
|---------|--------|
| `0.0` | No migration (difficulty stays on activations) |
| `0.5` | Balanced migration |
| `0.8` | **Optimal in most cases** (recommended for LLaMA-3.1-8B) |
| `1.0` | Full migration to weights |

**Returns:** `(model_with_smoothquant, {'quantization': manager, 'adapter': manager})`

---

### `SmoothQuant.setup_modules`

```python
SmoothQuant.setup_modules(
    modules,
    transformer_blocks=None,
    fusion_groups=None,
    alpha=0.8,
    weights_scheme=QuantScheme('int', 8, True),
    weights_granularity='per-channel',
    activations_scheme=QuantScheme('int', 8, True),
    activations_granularity='per-batch',
    quantization_mode='static',
    calibration_iterations=np.inf,
    weights_scale_offset_dtype=torch.float32,
    activations_scale_offset_dtype=torch.float32,
    need_sync=False,
) -> Dict[str, Manager]
```

---

### `SmoothQuant.configure_equalization`

```python
SmoothQuant.configure_equalization(model) -> nn.Module
```

Configures model for **phase 1** calibration — collecting activation statistics for equalization.

---

### `SmoothQuant.configure_quantization`

```python
SmoothQuant.configure_quantization(model) -> nn.Module
```

Configures model for **phase 2** calibration — calibrating quantizers on smoothed distributions.

---

### `SmoothQuant.fuse_scales`

```python
SmoothQuant.fuse_scales(model, transformer_block_type, fusion_groups=None)
```

Fuses smoothing scales into preceding normalization layers (LayerNorm, RMSNorm) to eliminate runtime overhead. Call after calibration is complete.

---

### SmoothQuant Usage Examples

#### Basic usage (LLaMA)

```python
from qlip_algorithms.quantization import SmoothQuant
from qlip.deploy.nvidia import NVIDIA_INT_W8A8
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained('meta-llama/Meta-Llama-3.1-8B')

model, handle = SmoothQuant.setup_model(
    model=model,
    calibration_iterations=512,
    **NVIDIA_INT_W8A8
)

# Calibrate (two-phase happens automatically)
for batch in calibration_dataloader:
    model(**batch)
```

#### Per-token dynamic quantization (higher accuracy)

```python
from qlip.deploy.nvidia import NVIDIA_INT_W8A8_PER_TOKEN_DYNAMIC

model, handle = SmoothQuant.setup_model(
    model=model, **NVIDIA_INT_W8A8_PER_TOKEN_DYNAMIC
)
```

#### Fusion groups (LLaMA Q/K/V projections → LayerNorm)

```python
fusion_groups = {
    'input_layernorm': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj']
}

model, handle = SmoothQuant.setup_model(
    model=model,
    fusion_groups=fusion_groups,
    transformer_block_type='LlamaDecoderLayer',
    **NVIDIA_INT_W8A8,
)

# Calibrate
for batch in calibration_dataloader:
    model(**batch)

# Fuse scales into LayerNorm
SmoothQuant.fuse_scales(
    model,
    transformer_block_type='LlamaDecoderLayer',
    fusion_groups=fusion_groups
)
```

---

## Algorithm 3: LSQ (Learned Step Size Quantization)

```python
from qlip_algorithms.quantization import LSQ
```

**Quantization-aware training (QAT)** method that learns optimal quantizer step sizes via backpropagation. Achieves state-of-the-art accuracy for low-bit quantization.

Reference: [LSQ paper](https://arxiv.org/pdf/1902.08153)

> **Requires retraining.** Cannot be used post-training. Use when PTQ/SmoothQuant show unacceptable accuracy degradation.

**When to use:**
- Highest accuracy required for low-bit (e.g. INT4) quantization
- Training data and compute are available
- PTQ shows significant accuracy degradation

### `LSQ.setup_model`

```python
LSQ.setup_model(
    model,
    weights_scheme=QuantScheme('int', 8, True),
    weights_granularity='per-tensor',
    activations_scheme=QuantScheme('uint', 8, False),
    modules_types=(torch.nn.Conv2d,),
    except_layers=[],
    placement='input',
    observer=None,
    observer_kwargs={},
    trainable_offsets=False,
    calibration_iterations=1,
    inplace=False,
) -> Tuple[QuantizationManager, torch.nn.Module, Dict[str, List]]
```

**Key parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `trainable_offsets` | `bool` | `False` | Make zero-points trainable (enables LSQ+) |
| `calibration_iterations` | `int` | `1` | Batches for initial scale/offset estimation |
| `inplace` | `bool` | `False` | Modify in-place or copy (default: copy) |

**Returns:** `(quantization_manager, quantized_model, param_groups)`  
`param_groups` keys: `'model'`, `'scales'`, `'offsets'` — use for separate optimizer LR.

---

### `LSQ.setup_modules`

```python
LSQ.setup_modules(
    modules,
    weights_scheme=QuantScheme('int', 8, True),
    weights_granularity='per-tensor',
    activations_scheme=QuantScheme('uint', 8, False),
    placement='input',
    observer=None,
    observer_kwargs={},
    trainable_offsets=False,
    calibration_iterations=1,
) -> QuantizationManager
```

---

### `LSQ.wrap_modules_groups`

```python
LSQ.wrap_modules_groups(modules_groups) -> QuantizationManager
```

Apply different LSQ configurations to different groups of modules (heterogeneous quantization).

`modules_groups`: list of `{'modules': [...], 'config': {...}}` dicts.

---

### LSQ Usage Examples

#### Basic: 4-bit weights / 8-bit activations QAT

```python
from qlip_algorithms.quantization import LSQ
import torch.optim as optim

handle, quantized_model, param_groups = LSQ.setup_model(
    model=model,
    weights_scheme={'scheme': 'int', 'bits': 4, 'symmetric': True},
    activations_scheme={'scheme': 'uint', 'bits': 8, 'symmetric': False},
    calibration_iterations=32
)

# Initial calibration
for batch in calibration_dataloader:
    quantized_model(batch)

# Training loop
optimizer = optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(num_epochs):
    for batch in train_dataloader:
        optimizer.zero_grad()
        output = quantized_model(batch['input'])
        loss = criterion(output, batch['target'])
        loss.backward()
        optimizer.step()
```

#### Separate learning rate for quantization parameters

```python
handle, quantized_model, param_groups = LSQ.setup_model(
    model=model,
    weights_scheme={'scheme': 'int', 'bits': 4, 'symmetric': True},
    activations_scheme={'scheme': 'uint', 'bits': 8, 'symmetric': False},
    calibration_iterations=32
)

optimizer = optim.SGD([
    {'params': param_groups['model'],  'lr': 1e-4},
    {'params': param_groups['scales'], 'lr': 1e-2},  # 10-100x higher for quant params
])
```

> **Note:** LSQ uses built-in gradient scaling to balance quantization parameter updates with weight updates. Using a higher LR (10–100×) for `scales` is recommended.

---

## Serialize / Deserialize Quantized Models

Works with any of the three algorithms above.

#### Save

```python
from qlip import QlipConfig

config = QlipConfig.from_model(quantized_model)
config.save('config.pth')
```

#### Load and apply

```python
from qlip import QlipConfig

config = QlipConfig.from_file('config.pth')
model = config.apply(model)
```

---

## Pre-defined NVIDIA Quantization Configs

Import from `qlip.deploy.nvidia` or `qlip.compiler.nvidia`:

| Config | Description |
|--------|-------------|
| `NVIDIA_INT_W8A8` | INT8 static, weights + activations |
| `NVIDIA_FLOAT_W8A8` | FP8 static, weights + activations (for attention) |
| `NVIDIA_INT_W8A8_PER_TOKEN_DYNAMIC` | INT8 dynamic per-token (no calibration needed) |
| `NVIDIA_INT_W4WO` | INT4 weights-only |

Pass as `**NVIDIA_INT_W8A8` to unpack into `weights_scheme`, `activations_scheme`, etc.

---

## Related Documentation

- [Quantization API (low-level)](https://docs.thestage.ai/qlip.core/docs/source/qlip.quantization_api.html)
- [Nvidia Compiler and Inference API](https://docs.thestage.ai/qlip.core/docs/source/qlip.deploy_nvidia_api.html)
- [Apple Compiler and Inference API](https://docs.thestage.ai/qlip.core/docs/source/qlip.deploy_apple_api.html)
- [Automated Acceleration API (ANNA)](https://docs.thestage.ai/qlip/docs/source/anna_api.html)
- [Basics of Quantization (Tutorial)](https://docs.thestage.ai/tutorials/source/quantization_tutorial.html)
