# Gemma 4 Internal Quantization Diagnostics Spec

## Scope

This diagnostic run measures internal model properties that may explain why some tensors require higher precision.

The run is centered on:

```text
weight statistics
activation / Hessian spectra
Hessian-weighted quantization damage
computation-pattern stability
correlation with assigned bits / protected tensors
```

This is not a benchmark spec. External model-quality metrics may be joined later as labels, but they are not the main object of this run.

---

## Common units

Collect and report metrics at these levels:

```text
tensor-level:      layer × module, e.g. layers.12.mlp.down_proj
input-site-level:  activation site used to build H = X^T X / n
head-level:        layer × attention head
layer-level:       aggregated over modules / heads
family-level:      PLE, attention, FFN, embeddings, lm_head
```

Use consistent naming:

```text
attention:
  q_proj
  k_proj
  v_proj
  o_proj

FFN:
  gate_proj
  up_proj
  down_proj

PLE:
  per_layer_token_embd
  per_layer_model_projection
  per_layer_projection_norm
  PLE residual injection output

attention type:
  local
  global
```

---

## Input-site mapping

Hessian / activation metrics are attached to input sites, not directly to individual tensors.

Use this mapping:

```text
attn_in:
  shared input site for q_proj, k_proj, v_proj

o_proj_in:
  input site for o_proj

mlp_in:
  shared input site for gate_proj and up_proj

down_proj_in:
  input site for down_proj after activation(gate) * up

PLE sites:
  PLE projection input
  PLE projection output
  PLE residual injection output
```

Primary Hessian proxy:

```text
H = X^T X / n
```

where rows of `X` are sampled token activations at the corresponding input site.

Use uncentered `X^T X` for quantization-damage estimates.
Centered covariance may be computed as an optional diagnostic, but it must not replace the primary Hessian proxy.

---

## Numerical requirements

For every `H`:

```text
accumulate in fp64 when feasible, otherwise fp32 with fp64 reduction
symmetrize after accumulation: H = 0.5 * (H + H.T)
add only diagnostic damping when needed for eigensolvers
never use damping for reported raw trace / spectrum metrics
```

Report numerical health:

```text
min_diag
max_diag
num_negative_eigs_estimate
symmetry_error = ||H - H.T||_F / ||H||_F
finite_check
```

Do not store full `H` for every site by default. Store summaries for all sites and full matrices only for top offenders.

---

## 1. Weight-only statistics

For every tensor and optionally every quantization group, compute tail and scale statistics.

### Basic tails

```text
mean
std
kurtosis
max_abs / median_abs
p99_abs / p50_abs
p999_abs / p50_abs
tail_mass_abs_gt_3std
tail_mass_abs_gt_5std
row_norm_entropy
group_scale_mean
group_scale_std
group_scale_cv
```

### Centering / asymmetric-quantization usefulness

```text
mean_abs / std
abs(mean) / std
symmetric_q_error
asymmetric_q_error
sym_asym_error_ratio = symmetric_q_error / asymmetric_q_error
zero_point_range
zero_point_entropy
```

### Rate-distortion sweep

For each bitwidth:

```text
bits = {2, 3, 4, 5, 6, 8}
```

compute RTN errors:

```text
relative_mse_symmetric
relative_mse_asymmetric
max_row_relative_mse
p95_row_relative_mse
bin_occupancy_entropy
effective_used_codes
```

### Estimated required bits

Define required bits by configurable error thresholds:

```text
b_req_mse:
  smallest b such that relative_mse <= mse_threshold

b_req_row:
  smallest b such that p95_row_relative_mse <= row_mse_threshold

b_req_asym:
  smallest b under asymmetric RTN satisfying the same threshold
```

Keep thresholds in config and report them in the table header.

### Spectral statistics

For each weight matrix:

```text
top_singular_value
stable_rank = ||W||_F^2 / ||W||_2^2
effective_rank = exp(entropy(σ^2 / sum σ^2))
rank90
rank95
spectral_gap = σ1 / σ2
```

### Weight-only plots

```text
heatmap: layer × module -> b_req_mse
heatmap: layer × module -> sym_asym_error_ratio
heatmap: layer × module -> group_scale_cv
boxplot: b_req_mse by module family
line: b_req_mse by layer index
scatter: kurtosis vs b_req_mse
scatter: group_scale_cv vs b_req_mse
scatter: effective_rank vs b_req_mse
```

---

## 2. Activation / Hessian spectra

For every input site, build:

```text
H = X^T X / n
```

Compute:

```text
trace
trace_per_dim = trace / d
diag_mean
diag_std
diag_cv
max_diag / median_diag
```

### Eigenvalue metrics

Estimate top eigenvalues:

```text
λ1..λ16
```

using Lanczos, randomized SVD, or power iteration with deflation.

Report:

```text
anisotropy = λ1 * d / trace
stable_rank_H = trace / λ1
effective_rank_H = exp(entropy(λ / sum λ))
spectral_gap_H = λ1 / λ2
condition_proxy_k = λ1 / λk
```

where `k` is the largest reliably estimated eigen index.

### Off-diagonal and block structure

Compute:

```text
offdiag_energy = ||H - diag(H)||_F / ||H||_F
```

For block sizes:

```text
block_size = {64, 128}
```

compute:

```text
blockdiag_energy_ratio = ||blockdiag(H)||_F / ||H||_F
crossblock_energy_ratio = ||H - blockdiag(H)||_F / ||H||_F
group_anisotropy_distribution
```

### Hessian plots

```text
heatmap: layer × input_site -> anisotropy
heatmap: layer × input_site -> effective_rank_H
heatmap: layer × input_site -> offdiag_energy
heatmap: layer × input_site -> blockdiag_energy_ratio_128
line: eigenvalue decay by input-site family
boxplot: local vs global attention Hessian anisotropy
boxplot: attn_in vs mlp_in vs down_proj_in vs PLE sites
scatter: Hessian anisotropy vs weight b_req_mse
scatter: offdiag_energy vs full_diag_H_error_gap
```

---

## 3. Hessian-weighted quantization damage

For every quantized tensor and every target bitwidth:

```text
bits = {3, 4, 5, 6}
Q_b(W) = quantized-dequantized weight
E_b = W - Q_b(W)
```

Use the matching input-site Hessian `H`.

### Plain error

```text
plain_rel_error = ||E_b||_F^2 / ||W||_F^2
```

### Activation-space error

If activations `X` are available:

```text
activation_rel_error = ||X E_b^T||_F^2 / ||X W^T||_F^2
```

### Full Hessian-weighted error

For row-wise linear weights:

```text
hessian_error = sum_rows e_row^T H e_row
hessian_signal = sum_rows w_row^T H w_row
hessian_rel_error = hessian_error / hessian_signal
```

### Diagonal Hessian-weighted error

```text
diag_hessian_error = sum_rows sum_i H_ii * e_row_i^2
diag_hessian_rel_error = diag_hessian_error / hessian_signal
```

### Full-vs-diagonal gap

```text
full_diag_H_error_gap = hessian_rel_error / diag_hessian_rel_error
```

Interpretation:

```text
gap near 1:
  diagonal Hessian is probably enough

gap far from 1:
  cross-channel structure matters
```

### Bit-upgrade efficiency

For q4 -> q5 and q5 -> q6:

```text
error_reduction_q4_to_q5 = hessian_rel_error_q4 - hessian_rel_error_q5
error_reduction_q5_to_q6 = hessian_rel_error_q5 - hessian_rel_error_q6

byte_efficiency_q4_to_q5 = error_reduction_q4_to_q5 / added_bytes_q4_to_q5
byte_efficiency_q5_to_q6 = error_reduction_q5_to_q6 / added_bytes_q5_to_q6
```

Compute both symmetric and asymmetric variants when supported.

### Hessian-damage plots

```text
heatmap: layer × module -> hessian_rel_error_q4
heatmap: layer × module -> byte_efficiency_q4_to_q5
heatmap: layer × module -> byte_efficiency_q5_to_q6
heatmap: layer × module -> full_diag_H_error_gap_q4
bar top-30: highest hessian_rel_error_q4
bar top-30: best byte_efficiency_q4_to_q5
scatter: plain_rel_error_q4 vs hessian_rel_error_q4
scatter: Hessian anisotropy vs hessian_rel_error_q4
scatter: sym_asym_error_ratio vs hessian_rel_error_q4
```

---

## 4. Computation-pattern stability

Compare BF16 against selected quantized candidates on identical contexts.

Required candidates:

```text
uniform q4
Q4_K_M
UD-Q4_K_XL
current internal candidate
```

Pattern metrics must be computed on aligned forward passes only.

### FFN pattern stability

For each FFN layer:

```text
gate_sign_flip_rate
top1pct_active_neuron_jaccard
top5pct_active_neuron_jaccard
up_activation_cosine
down_proj_output_cosine
down_proj_output_norm_ratio
```

Jaccard definition:

```text
Jaccard(A, B) = |A ∩ B| / |A ∪ B|
```

where `A` and `B` are top-k activated neuron sets for BF16 and quantized candidate.

### Attention pattern stability

For each attention layer and head:

```text
attention_entropy_bf16
attention_entropy_q
attention_entropy_delta
attention_jsd
top8_attended_token_jaccard
top16_attended_token_jaccard
top32_attended_token_jaccard
```

Compute separately for:

```text
local attention layers
global attention layers
early / middle / late layers
frontier positions
generated-token positions
```

### Residual-stream stability

For each layer boundary:

```text
residual_cosine
residual_norm_ratio
residual_error_norm
```

### PLE stability

For each PLE-related site:

```text
PLE_norm_ratio = ||PLE_fp|| / ||residual_fp||
PLE_noise_ratio = ||PLE_q - PLE_fp|| / ||residual_fp||
PLE_cosine = cos(PLE_fp, PLE_q)
PLE_to_total_error = ||δPLE|| / ||δresidual||
```

### Pattern-stability plots

```text
line: residual_cosine by layer for each candidate
line: residual_norm_ratio by layer for each candidate
line: FFN top1pct Jaccard by layer
line: FFN gate_sign_flip_rate by layer
heatmap: layer × head -> attention_jsd
heatmap: layer × head -> top16_attended_token_jaccard
line: PLE_noise_ratio by layer
scatter: hessian_rel_error_q4 vs FFN Jaccard drop
scatter: hessian_rel_error_q4 vs residual_cosine drop
scatter: PLE_noise_ratio vs residual_cosine drop
```

### Failure-mode labels

Assign a soft label per layer / module family:

```text
Signal Degradation:
  residual cosine remains high
  attention / FFN patterns mostly preserved
  errors accumulate smoothly

Computation Collapse:
  sharp residual cosine drop
  attention JSD spike
  FFN Jaccard collapse
  high gate sign flip rate
```

Do not hard-code thresholds initially. Report raw metrics and add labels after visual inspection.

---

## 5. Assigned-bit / protection correlation

Join diagnostic features with quantization metadata.

For every tensor/group, include:

```text
assigned_bit_current
assigned_bit_UD_Q4_K_XL
assigned_bit_Q4_K_M
is_q5_or_q6_current
is_q5_or_q6_UD
module_family
layer_index
attention_type
```

Optional joined labels if available:

```text
downgrade_delta_KL
downgrade_delta_EAR
downgrade_delta_LCP
upgrade_recovery
proxy_score_delta
```

### Correlation plots

```text
scatter: b_req_mse vs assigned_bit
scatter: hessian_rel_error_q4 vs assigned_bit
scatter: byte_efficiency_q4_to_q5 vs assigned_bit
scatter: Hessian anisotropy vs assigned_bit
boxplot: hessian_rel_error_q4 for protected vs unprotected tensors
boxplot: b_req_mse for protected vs unprotected tensors
ROC/AUC: feature predicts protected flag
correlation heatmap across all numeric features
```

---

## 6. Main output tables

### Tensor feature table

One row per tensor:

```text
tensor_name
layer_index
module_family
module_name
attention_type
shape
num_params

assigned_bit_current
assigned_bit_UD_Q4_K_XL
assigned_bit_Q4_K_M
is_q5_or_q6_current
is_q5_or_q6_UD

kurtosis
max_abs_over_median_abs
p99_abs_over_p50_abs
p999_abs_over_p50_abs
group_scale_cv
sym_asym_error_ratio
b_req_mse
b_req_row
b_req_asym
stable_rank
effective_rank
rank90
rank95

hessian_rel_error_q3
hessian_rel_error_q4
hessian_rel_error_q5
hessian_rel_error_q6
plain_rel_error_q4
activation_rel_error_q4
diag_hessian_rel_error_q4
full_diag_H_error_gap_q4
byte_efficiency_q4_to_q5
byte_efficiency_q5_to_q6
```

### Input-site Hessian table

One row per input site:

```text
input_site_name
layer_index
site_family
attention_type
dim
num_tokens_used

trace
trace_per_dim
diag_cv
max_diag_over_median_diag
lambda_1
lambda_2
lambda_4
lambda_8
lambda_16
anisotropy
stable_rank_H
effective_rank_H
spectral_gap_H
condition_proxy_16
offdiag_energy
blockdiag_energy_ratio_64
blockdiag_energy_ratio_128
symmetry_error
```

### Pattern-stability table

One row per candidate × layer × module/head where applicable:

```text
candidate
layer_index
module_family
module_name
head_index optional
attention_type

gate_sign_flip_rate
top1pct_active_neuron_jaccard
top5pct_active_neuron_jaccard
up_activation_cosine
down_proj_output_cosine
attention_entropy_delta
attention_jsd
top16_attended_token_jaccard
residual_cosine
residual_norm_ratio
PLE_noise_ratio
PLE_cosine
```

---

## 7. Minimal dashboard

Generate these plots by default:

```text
1. heatmap: layer × module -> b_req_mse
2. heatmap: layer × input_site -> Hessian anisotropy
3. heatmap: layer × input_site -> effective_rank_H
4. heatmap: layer × module -> hessian_rel_error_q4
5. heatmap: layer × module -> byte_efficiency_q4_to_q5
6. heatmap: layer × module -> full_diag_H_error_gap_q4
7. line: Hessian eigenvalue decay by input-site family
8. line: residual_cosine by layer, one line per candidate
9. line: FFN top1pct Jaccard by layer, one line per candidate
10. heatmap: attention_jsd layer × head
11. scatter: hessian_rel_error_q4 vs assigned_bit
12. scatter: b_req_mse vs assigned_bit
13. scatter: PLE_noise_ratio vs residual_cosine drop
14. bar top-30: tensors by hessian_rel_error_q4
15. bar top-30: tensors by byte_efficiency_q4_to_q5
```

---

## 8. Primary questions answered by the run

```text
1. Are higher-bit tensors predictable from weight-only statistics?

2. Does Hessian / activation geometry explain higher-bit tensors better than weight-only statistics?

3. Is full-Hessian error materially different from diagonal-Hessian error?

4. Which tensors are the best q4 -> q5/q6 targets by byte efficiency?

5. Does PLE have abnormal norm, quantization noise, Hessian anisotropy, or residual-stream impact?

6. Are local and global attention layers different in Hessian spectra or pattern stability?

7. Are failures mostly FFN-specific, attention-specific, PLE-specific, or distributed?

8. Does quantization cause smooth Signal Degradation or localized Computation Collapse?
```
