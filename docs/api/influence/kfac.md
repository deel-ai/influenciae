# K-FAC and EK-FAC Curvature Approximations

<sub>
    <img src="https://upload.wikimedia.org/wikipedia/commons/9/91/Octicons-mark-github.svg" width="20">
</sub>[View IHVP source](https://github.com/deel-ai/influenciae/blob/main/deel/influenciae/common/inverse_hessian_vector_product.py) |
[View factor-fitting source](https://github.com/deel-ai/influenciae/blob/main/deel/influenciae/common/kfac_factors.py) |
📰 [K-FAC (Martens & Grosse, 2015)](https://arxiv.org/abs/1503.05671) |
📰 [EK-FAC (George et al., 2018)](https://arxiv.org/abs/1806.03884) |
📰 [Influence Application (Grosse et al., 2023)](https://arxiv.org/abs/2308.03296)

Kronecker-Factored Approximate Curvature (**K-FAC**) and Eigenvalue-Corrected K-FAC (**EK-FAC**)
provide scalable curvature inverses for [First Order Influence Calculator](first_order_influence_calculator.md).

Keep two independent choices separate when scaling first-order influence:

- **Curvature approximation (this guide):** `KfacIHVP` and `EkfacIHVP` change the inverse
  curvature operator $P \approx H^{-1}$, replacing the full Hessian with block-diagonal Fisher
  approximations on watched affine layers.
- **Preconditioning side ([Query Batching](query_batching.md)):** `preconditioning_mode="query"`
  changes whether a *fixed* inverse $P$ is applied to training gradients or query gradients. It
  preserves the mathematical influence score for that inverse.

## Why approximate curvature?

For a model with $P$ watched parameters, forming and inverting the full Hessian in `ExactIHVP`
requires $O(P^2)$ memory and $O(P^3)$ time. Iterative solvers (`ConjugateGradientDescentIHVP`,
`LissaIHVP`) avoid materializing the Hessian, but repeat Hessian-vector solves for every sample
they precondition.

K-FAC and EK-FAC fit a **fixed, self-adjoint, positive-semidefinite** inverse operator once over
the training data and reuse it cheaply for every subsequent gradient solve:

- Curvature is modeled as **independent blocks per watched affine layer** (`Dense`/`Linear` and
  standard `Conv2D`/`Conv2d`), discarding cross-layer interactions.
- Watched parameters outside the selected affine blocks (such as normalization parameters or
  unselected layers) are left unmapped and receive zero entries from the inverse operator.
- The blocks approximate the **Fisher** (or **empirical Fisher**), not the exact second-order
  Hessian $H_{\hat{\theta}}$. In particular, indefinite or negative-curvature directions of the
  Hessian are replaced by positive-semidefinite second-moment statistics, so K-FAC and EK-FAC
  scores are approximations and need not equal exact Hessian influence scores.

## K-FAC

Consider first a single unweighted affine layer invocation per example. Let
$a \in \mathbb{R}^{n_{\text{in,eff}}}$ be the layer's input activation vector (with a constant
trailing $1$ appended when the layer's bias is watched), and let
$\delta = \frac{\partial \ell}{\partial s} \in \mathbb{R}^{n_{\text{out}}}$ be the gradient of the
example's loss with respect to the preactivation $s = W a$. The per-example gradient arranged in
canonical output-by-input matrix order is:

$$D = \delta a^\top \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in,eff}}}.$$

Both TensorFlow and PyTorch watched parameter layouts are packed into this canonical
`(n_out, n_in_eff)` matrix before applying the block and unpacked back to the model's watched
parameter order afterward. Under **row-major vectorization** $\operatorname{vec}_r(D)$ (stacking
the $n_{\text{out}}$ rows of length $n_{\text{in,eff}}$), the layer's Fisher block is approximated
as the Kronecker product:

$$F_{\text{K-FAC}} = G \otimes A, \qquad A = \mathbb{E}[a a^\top] \in \mathbb{R}^{n_{\text{in,eff}} \times n_{\text{in,eff}}}, \qquad G = \mathbb{E}[\delta \delta^\top] \in \mathbb{R}^{n_{\text{out}} \times n_{\text{out}}}.$$

Using the eigendecompositions $A = Q_A \operatorname{diag}(\lambda_A) Q_A^\top$ and
$G = Q_G \operatorname{diag}(\lambda_G) Q_G^\top$ (computed in `float64` with eigenvalues clipped at
$0$), applying $(G \otimes A + \gamma I)^{-1}$ to a gradient matrix $D$ with damping $\gamma \ge 0$
avoids forming the $(n_{\text{out}} n_{\text{in,eff}}) \times (n_{\text{out}} n_{\text{in,eff}})$
block:

1. Rotate into the Kronecker eigenbasis: $\tilde{D} = Q_G^\top D Q_A$.
2. Divide elementwise by the damped product spectrum:
   $\hat{D} = \tilde{D} \oslash (\lambda_G \lambda_A^\top + \gamma)$.
3. Rotate back to parameter coordinates: $D_{\text{inv}} = Q_G \hat{D} Q_A^\top$.

### Convolution patches and shared positions

For standard 2-D convolutions (`Conv2D` / `Conv2d`) and `Dense`/`Linear` layers applied across
multiple sequence or spatial positions:

- Input activations are unfolded into per-position receptive-field patches (appending $1$ when the
  bias is watched).
- **Activation statistics $A$** average $a a^\top$ over all eligible (non-zero-weighted,
  non-ignored) positions across all invocations.
- **Derivative statistics $G$** sum $\delta \delta^\top$ across positions and invocations, then
  divide by the total number of examples in the dataset (including examples for which a conditional
  layer was not invoked).

This matches the standard expand-style Kronecker block and does not equal the exact Hessian.

## EK-FAC

K-FAC assumes the second moment in the Kronecker eigenbasis factors as the outer product
$\lambda_G \lambda_A^\top$. **EK-FAC** keeps the same eigenbasis $(Q_A, Q_G)$ from the K-FAC pass
and performs a second pass over the training dataset to estimate the diagonal second moment of the
rotated per-example gradients directly:

$$\Lambda_{\text{corr}} = \mathbb{E}\!\left[\left(Q_G^\top D_i Q_A\right)^{\odot 2}\right] \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in,eff}}},$$

where $(\cdot)^{\odot 2}$ denotes elementwise squaring. For each example $i$, contributions across
all spatial/sequence positions and all repeated calls to the same layer are **summed into $D_i$
before rotating and squaring**, preserving cross-position and cross-call correlations.

At solve time, EK-FAC replaces $\lambda_G \lambda_A^\top$ with $\Lambda_{\text{corr}}$:

$$D_{\text{inv}} = Q_G \left[\left(Q_G^\top D Q_A\right) \oslash \left(\Lambda_{\text{corr}} + \gamma\right)\right] Q_A^\top.$$

Because EK-FAC requires a correction pass after fitting $(Q_A, Q_G)$, it requires a **re-iterable**
dataset. Once the inverse operator is constructed, raw `A` and `G` matrices are cleared from memory.

## Choose and fit

The runnable example below uses a single bias-free scalar layer with weight fixed to $w = 1$ and
unreduced MSE loss $\ell(y, \hat{y}) = (\hat{y} - y)^2$. For each example $(x, y)$, the exact
per-example gradient is $g(x, y) = 2x(x - y)$, giving training gradients $[8, 0, -12]$ and query
gradients $[2, 8]$.

### Backend setup

#### TensorFlow

```python
import numpy as np
import tensorflow as tf
from deel.influenciae.common import InfluenceModel

core = tf.keras.Sequential([
    tf.keras.layers.Input((1,)),
    tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
])
model = InfluenceModel(
    core,
    start_layer=0,
    loss_function=tf.keras.losses.MeanSquaredError(reduction="none"),
)

x_train = tf.constant([[2.0], [1.0], [3.0]], dtype=tf.float32)
y_train = tf.constant([[0.0], [1.0], [5.0]], dtype=tf.float32)
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(3)

x_query = tf.constant([[1.0], [2.0]], dtype=tf.float32)
y_query = tf.constant([[0.0], [0.0]], dtype=tf.float32)
query_dataset = tf.data.Dataset.from_tensor_slices((x_query, y_query)).batch(1)

def seed_backend(seed: int) -> None:
    tf.random.set_seed(seed)

def to_numpy(tensor) -> np.ndarray:
    return tensor.numpy()
```

#### PyTorch

```python
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from deel.influenciae.common import InfluenceModel

core = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad():
    core.weight.fill_(1.0)
core.eval()
model = InfluenceModel(
    core,
    start_layer=0,
    loss_function=torch.nn.MSELoss(reduction="none"),
)

x_train = torch.tensor([[2.0], [1.0], [3.0]], dtype=torch.float32)
y_train = torch.tensor([[0.0], [1.0], [5.0]], dtype=torch.float32)
train_dataset = DataLoader(TensorDataset(x_train, y_train), batch_size=3, shuffle=False)

x_query = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
y_query = torch.tensor([[0.0], [0.0]], dtype=torch.float32)
query_dataset = DataLoader(TensorDataset(x_query, y_query), batch_size=1, shuffle=False)

def seed_backend(seed: int) -> None:
    torch.manual_seed(seed)

def to_numpy(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()
```

### Fitting empirical K-FAC, configured EK-FAC, and sampled true Fisher

You can select K-FAC or EK-FAC with strings (`"kfac"` / `"ekfac"`), enum values
(`IHVPCalculator.Kfac` / `IHVPCalculator.Ekfac`), configured factories (`KfacIHVPFactory` /
`EkfacIHVPFactory`), or an already fitted `KfacIHVP` / `EkfacIHVP` instance:

```python
import tempfile
from pathlib import Path
import numpy as np
from deel.influenciae.common import (
    EkfacIHVP,
    EkfacIHVPFactory,
    IHVPCalculator,
    KfacIHVP,
    KfacIHVPFactory,
)
from deel.influenciae.influence import FirstOrderInfluenceCalculator

# 1. Empirical K-FAC via string, enum, or factory
kfac_calc = FirstOrderInfluenceCalculator(model, train_dataset, ihvp_calculator="kfac")
kfac_enum_calc = FirstOrderInfluenceCalculator(model, train_dataset, ihvp_calculator=IHVPCalculator.Kfac)
kfac_configured = FirstOrderInfluenceCalculator(
    model,
    train_dataset,
    ihvp_calculator=KfacIHVPFactory(damping=1e-4),
)

# 2. Configured empirical EK-FAC via factory and pre-fitted instance
damping = 0.5
ekfac_factory = EkfacIHVPFactory(damping=damping, damping_mode="scalar")
ekfac_calc = FirstOrderInfluenceCalculator(model, train_dataset, ihvp_calculator=ekfac_factory)

# Compare empirical EK-FAC scores against the closed-form scalar formula:
# g_train = [8, 0, -12], g_query = [2, 8], denominator = (8^2 + 0^2 + (-12)^2) / 3 + d
analytic_denom = (8.0**2 + 0.0**2 + (-12.0)**2) / 3.0 + damping
analytic_scores = np.outer([2.0, 8.0], [8.0, 0.0, -12.0]) / analytic_denom

observed_rows = []
for _, scores_ds in ekfac_calc.estimate_influence_values_in_batches(query_dataset, train_dataset):
    observed_rows.append(np.concatenate([to_numpy(s) for _, s in scores_ds], axis=1))
observed_scores = np.concatenate(observed_rows, axis=0)
print("EK-FAC scores:\n", np.round(observed_scores, 4))
print("Closed-form scalar scores:\n", np.round(analytic_scores, 4))

# Both positive scalar inverses rank training inputs [2, 1, 3] descending.
_, _, top_samples = next(iter(kfac_calc.top_k(query_dataset, train_dataset, k=3)))
print("K-FAC top training inputs:", to_numpy(top_samples)[0, :, 0])  # [2. 1. 3.]

# 3. Sampled true Fisher (seeded, stored in its own checkpoint directory)
tmp_root = Path(tempfile.mkdtemp(prefix="influenciae_kfac_"))
true_fisher_dir = str(tmp_root / "ekfac_true_fisher")
seed_backend(0)
true_ekfac = EkfacIHVP(
    model,
    train_dataset,
    fisher_type="true",
    damping=1e-4,
    factors_path=true_fisher_dir,
)
true_fisher_calc = FirstOrderInfluenceCalculator(model, train_dataset, ihvp_calculator=true_ekfac)
```

## Reuse factors

Setting `factors_path` saves the fitted curvature factors to a validated **v4 checkpoint** directory.
Because damping and `singular_block_policy` are applied *after* loading, you can fit once, reload
with `train_dataset=None` on the IHVP constructor (avoiding any dataset scan during loading), and
sweep damping values on a separate scoring dataset:

```python
empirical_dir = str(tmp_root / "ekfac_empirical")

# First fit writes the v4 checkpoint into a fresh directory.
fitted = EkfacIHVP(model, train_dataset, damping=0.5, factors_path=empirical_dir)

# Reload without touching train_dataset on the IHVP constructor.
reloaded_same = EkfacIHVP(model, train_dataset=None, damping=0.5, factors_path=empirical_dir)
reloaded_stronger = EkfacIHVP(model, train_dataset=None, damping=5.0, factors_path=empirical_dir)

# Score against a separate scoring dataset with FirstOrderInfluenceCalculator.
scoring_dataset = train_dataset  # replace with any candidate dataset to score
calc_fit = FirstOrderInfluenceCalculator(model, scoring_dataset, ihvp_calculator=fitted)
calc_same = FirstOrderInfluenceCalculator(model, scoring_dataset, ihvp_calculator=reloaded_same)
calc_stronger = FirstOrderInfluenceCalculator(model, scoring_dataset, ihvp_calculator=reloaded_stronger)

def collect_scores(calculator):
    rows = []
    for _, scores_ds in calculator.estimate_influence_values_in_batches(query_dataset, scoring_dataset):
        rows.append(np.concatenate([to_numpy(s) for _, s in scores_ds], axis=1))
    return np.concatenate(rows, axis=0)

# Equal damping reproduces the same scores; stronger damping shrinks magnitudes.
scores_fit = collect_scores(calc_fit)
scores_same = collect_scores(calc_same)
scores_stronger = collect_scores(calc_stronger)
print("Max diff after reload (damping=0.5):", np.max(np.abs(scores_same - scores_fit)))  # ~0.0
print("Max |score| at damping=0.5:", np.round(np.max(np.abs(scores_fit)), 4))          # 1.3747
print("Max |score| at damping=5.0:", np.round(np.max(np.abs(scores_stronger)), 4))     # 1.2915
```

!!! warning "When you must refit"
    Checkpoints validate method, watched layout, Fisher options, `n_ekfac_samples`, and tensor
    metadata — **not** model weight values, custom loss code, or dataset identity. Refit into a new
    directory (or pass `overwrite_factors=True`) whenever model parameters, training data, or custom
    loss implementations change.

## Configuration and contracts

### Layer selection

- `InfluenceModel` determines which parameters are **watched** and in what flat order.
- `target_layers=None` (default) selects all watched supported affine layers discovered by
  `layer_collection`:
  - `"top_level"` (default): iterates top-level layers/submodules.
  - `"recursive"`: traverses nested sublayers/submodules recursively.
- Explicit `target_layers` must be **distinct integer indices** within the chosen collection
  (booleans, duplicates, and out-of-range indices raise `ValueError`). Explicit indices pointing to
  unsupported layer types emit a warning and are skipped.
- Watched parameters outside the selected affine blocks remain **unmapped** and receive zeros from
  the inverse operator. If no watched affine layers are selected, a warning is emitted and the
  inverse returns zeros.
- Watching a layer's bias **without** watching its kernel raises `ValueError`. Duplicate or
  overlapping watched parameters also raise `ValueError`.

### Supported models and execution mode

- **Supported affine layers:** `tf.keras.layers.Dense` / `torch.nn.Linear` and standard
  `tf.keras.layers.Conv2D` / `torch.nn.Conv2d`.
- **Outside this approximation:** grouped and depthwise convolutions (`groups != 1`), `Conv1d`,
  recurrent layers, normalization layers, and non-affine parameters.
- **TensorFlow / Keras rules:**
  - `Conv2D` layers must use `data_format="channels_last"` and `groups=1`.
  - Capture requires **eager** Keras calls; traced `@tf.function` model calls cannot be intercepted
    and raise `RuntimeError`.
  - Layers with LoRA (`lora_enabled=True`), quantization (`quantization_mode`), or overridden
    `call` / `convolution_op` are rejected.
- **PyTorch rules:**
  - `Conv2d` layers must use `groups=1` and `padding_mode="zeros"`.
  - Overridden `forward` / `_conv_forward` methods are rejected.
  - Fitting cannot run inside `torch.inference_mode()` (use `torch.no_grad()` outside fitting if
    needed).
- **Parameter access & repeated calls:** Access watched kernels and biases through their affine
  layer during the forward pass, not directly; uncaptured watched-parameter paths raise
  `RuntimeError`. Calling the same affine layer multiple times in one forward pass is supported.
- **Dtypes and model state:** Fitting requires `float32` or `float64` weights/compute dtypes
  (autocast is disabled during capture and inverse application). Fitting executes with evaluation
  behavior and restores the caller's training/eval mode afterward. For stateful models (e.g.,
  `BatchNormalization`, `Dropout`), put the model in evaluation mode during scoring.

### Data passes and memory

- **`module_partition_size`:** `None` (default) captures all selected layers in one pass. Setting a
  positive integer partitions selected layers into chunks of at most that size, reducing peak
  capture memory at the cost of extra dataset scans:
  - K-FAC scans the training dataset **once per partition**.
  - EK-FAC adds **one correction pass per partition**.
  - Any multi-pass fit (EK-FAC, or K-FAC with more than one partition) requires a **re-iterable**
    dataset; one-shot iterators/generators raise `TypeError`.
- **`n_ekfac_samples` vs `n_samples_for_hessian`:**
  - `n_ekfac_samples=None` (default) uses the full dataset for EK-FAC's correction pass; a positive
    integer limits **only** the EK-FAC correction pass to a prefix of that many examples (the
    initial K-FAC eigenbasis pass still scans the dataset provided to the IHVP).
  - `n_samples_for_hessian` on `FirstOrderInfluenceCalculator` shuffles and subsamples the training
    dataset *before* passing it to the IHVP, affecting **both** eigenbasis fitting and EK-FAC's
    correction pass.
- **`offload_activations_to_cpu`:** Defaults to `False`. Setting `True` moves captured activations
  and preactivation derivatives to CPU during accumulation, trading host-device transfer overhead
  for lower accelerator memory.

### Fisher estimates and sample weights

- **`fisher_type="empirical"` (default):** Differentiates the weighted loss on observed targets.
  For activation statistics $A$, positions with zero sample weight (or masked by `ignore_class` /
  `ignore_index`) are excluded; nonzero weights contribute uniformly to the activation average
  because backpropagation already weights $\delta$.
- **`fisher_type="true"`:** Samples synthetic targets from the model's predictive distribution and
  differentiates the sampled negative log-likelihood. Sample weights must be **finite and
  non-negative**:
  - The sampled per-position NLL is scaled by $\sqrt{w}$ so the second moment of the score
    $\delta \delta^\top$ is **linear** in $w$.
  - Activation statistics $A$ are weighted linearly by $w$.
- **Broadcasting and masks:** Sample weights align from the leading batch axis — scalar `()`,
  per-example `(B,)`, leading-singleton `(1,)`, `(B, 1)`, or shapes matching the layer's
  spatial/sequence position axes. Position-level weights apply to $A$ only when their axes match the
  invocation's position shape. True Fisher rejects per-output sample weights on 2-D predictions.
  Sparse categorical ignore masks (`ignore_class` / `ignore_index`) exclude ignored positions in
  both modes.
- **Reproducibility:** Seed with `tf.random.set_seed(...)` or `torch.manual_seed(...)` for
  reproducible true Fisher sampling under a fixed dataset order and `module_partition_size`.

### Supported likelihoods for `fisher_type="true"`

Pass an actual instance of one of the exact built-in loss classes below (custom subclasses or plain
Python callables are rejected for `fisher_type="true"` because their predictive likelihood cannot be
inferred):

| Predictive distribution | TensorFlow / Keras | PyTorch | Options & restrictions |
| :--- | :--- | :--- | :--- |
| Unit-variance Gaussian (MSE) | `tf.keras.losses.MeanSquaredError` | `torch.nn.MSELoss` | Must use unreduced loss (`reduction="none"`). |
| Categorical | `tf.keras.losses.CategoricalCrossentropy`, `tf.keras.losses.SparseCategoricalCrossentropy` | `torch.nn.CrossEntropyLoss` | Keras supports `from_logits` (`True`/`False`), non-batch `axis`, and `ignore_class` (sparse). PyTorch expects logits on `axis=1` and supports `ignore_index`. Class `weight` and `label_smoothing` are unsupported. |
| Bernoulli | `tf.keras.losses.BinaryCrossentropy` | `torch.nn.BCEWithLogitsLoss`, `torch.nn.BCELoss` | Supports logits or probabilities per loss class. Keras requires `axis=-1` and no `label_smoothing`. PyTorch rejects `weight` and `pos_weight`. |

### Damping and singular blocks

- **K-FAC:** `damping` defaults to `1e-4` and must be a finite, non-negative float (booleans raise
  `ValueError`).
- **EK-FAC:**
  - `damping_mode="scalar"` (default): `damping=None` resolves to `1e-4`, added directly to every
    entry of $\Lambda_{\text{corr}}$.
  - `damping_mode="relative"`: `damping=None` resolves to `0.1`, applying
    `damping * mean(Lambda_corrected)` independently to each block.
- **Zero-curvature / singular blocks:** When `damping=0` or when a block has zero corrected
  curvature under `damping_mode="relative"`, `singular_block_policy` controls unresolved (zero or
  subnormal) eigenvalues:
  - `"zero"` (default): projects unresolved directions to zero.
  - `"raise"`: raises `ValueError`.

### Checkpoint persistence (v4 format)

- `factors_path=None` (default) disables disk persistence.
- When `factors_path` points to a new or empty directory, fitting writes a v4 checkpoint
  (`metadata.json` plus per-layer `.npy` files: `A` and `G` for K-FAC; additionally `Q_A`, `Q_G`,
  `Lambda_A`, `Lambda_G`, and `Lambda_corrected` for EK-FAC).
- When `factors_path` already contains a compatible v4 checkpoint and `overwrite_factors=False`, the
  IHVP loads it without reading `train_dataset` (allowing `train_dataset=None`).
- **Validated on load:** schema version (`4`), method (`kfac`/`ekfac`), `layer_collection`,
  `nb_params`, watched layer signatures (index, name, shapes, bias flag, flat spans), `fisher_type`,
  `true_fisher_loss_config`, `n_ekfac_samples` (for EK-FAC), and every required tensor file's shape
  and dtype.
- **Not validated on load:** model parameter values, custom loss code, or dataset identity.
- **Applied after load:** `damping`, `damping_mode`, and `singular_block_policy`.
- **Safety guarantees:** Non-empty directories containing unrelated files or symbolic links are
  rejected (never overwritten, even when `overwrite_factors=True`). With `overwrite_factors=True`,
  the replacement checkpoint is staged and independently validated before publishing, and the
  previous checkpoint is restored if publication fails.

## Compatibility and next steps

- **First-order influence:** K-FAC and EK-FAC are supported by
  [First Order Influence Calculator](first_order_influence_calculator.md) and work with both default
  train-side scoring and opt-in [Query Batching](query_batching.md).
- **Second-order influence:** [Second Order Influence Calculator](second_order_influence_calculator.md)
  requires Hessian-vector products (`compute_hvp`), which K-FAC and EK-FAC do not provide, and
  rejects them before fitting.

## API reference

All K-FAC and EK-FAC classes are exported from `deel.influenciae.common` (sources:
[inverse_hessian_vector_product.py](https://github.com/deel-ai/influenciae/blob/main/deel/influenciae/common/inverse_hessian_vector_product.py),
[ihvp_factory.py](https://github.com/deel-ai/influenciae/blob/main/deel/influenciae/common/ihvp_factory.py)).

### `KfacIHVP`

```python
KfacIHVP(
    model,
    train_dataset=None,
    damping=1e-4,
    target_layers=None,
    fisher_type="empirical",
    module_partition_size=None,
    offload_activations_to_cpu=False,
    layer_collection="top_level",
    factors_path=None,
    overwrite_factors=False,
    singular_block_policy="zero",
)
```

Fits (or loads from a v4 checkpoint) a block-diagonal K-FAC Fisher inverse over watched affine
layers.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `model` | *(required)* | `BaseInfluenceModel` / `InfluenceModel` (`float32` or `float64` weights). |
| `train_dataset` | `None` | Batched training dataset for fitting; may be `None` when reloading a compatible checkpoint from `factors_path`. |
| `damping` | `1e-4` | Finite, non-negative scalar added to each block's Kronecker spectrum before inversion (applied after loading). |
| `target_layers` | `None` | Optional list of distinct layer indices within `layer_collection`; `None` selects all watched supported affine layers. |
| `fisher_type` | `"empirical"` | `"empirical"` (observed targets) or `"true"` (sampled NLL from an exact supported built-in loss). |
| `module_partition_size` | `None` | Positive integer bounding layers captured per pass (multi-partition fits require re-iterable data), or `None` for one pass. |
| `offload_activations_to_cpu` | `False` | Offload captured activations and deltas to CPU during accumulation. |
| `layer_collection` | `"top_level"` | Layer traversal strategy: `"top_level"` or `"recursive"`. |
| `factors_path` | `None` | Directory path for saving/reloading v4 checkpoints (`None` disables persistence). |
| `overwrite_factors` | `False` | Recompute and atomically replace a recognized checkpoint at `factors_path` (unrelated directories are always rejected). |
| `singular_block_policy` | `"zero"` | Unresolved zero/subnormal eigenvalue handling: `"zero"` (project to zero) or `"raise"` (`ValueError`). |

### `EkfacIHVP`

```python
EkfacIHVP(
    model,
    train_dataset=None,
    damping=None,
    target_layers=None,
    n_ekfac_samples=None,
    fisher_type="empirical",
    module_partition_size=None,
    offload_activations_to_cpu=False,
    layer_collection="top_level",
    factors_path=None,
    overwrite_factors=False,
    damping_mode="scalar",
    singular_block_policy="zero",
)
```

Fits the K-FAC eigenbasis and replays a re-iterable dataset to estimate the per-example corrected
spectrum $\Lambda_{\text{corr}}$, releasing raw `A` and `G` matrices once the inverse operator is
built. Shares all `KfacIHVP` parameters above plus:

| Additional / changed parameter | Default | Description |
| :--- | :--- | :--- |
| `train_dataset` | `None` | Must be **re-iterable** when fitting (two passes per partition); may be `None` when reloading a compatible v4 checkpoint. |
| `damping` | `None` | Resolves to `1e-4` when `damping_mode="scalar"`, or `0.1` (times each block's mean corrected eigenvalue) when `damping_mode="relative"`. |
| `n_ekfac_samples` | `None` | Optional positive integer capping **only** the EK-FAC correction pass to a prefix of examples (`None` uses the full dataset). |
| `damping_mode` | `"scalar"` | `"scalar"` (adds `damping` directly) or `"relative"` (adds `damping * mean(Lambda_corrected)` per block; applied after loading). |

### Supported IHVP methods on `KfacIHVP` and `EkfacIHVP`

| Member | Signature / Value | Contract |
| :--- | :--- | :--- |
| `compute_ihvp` | `compute_ihvp(group, use_gradient=True) -> DatasetLike` | Maps the block-diagonal inverse over batched inputs (or flat gradients when `use_gradient=False`), yielding `(nb_params, batch_size)` tensors per batch. |
| `supports_query_preconditioning` | `True` (property) | Indicates that the fixed, self-adjoint inverse supports `preconditioning_mode="query"`. |
| `precondition_gradient` | `precondition_gradient(gradient) -> Tensor` | Applies the block inverse to flat gradient rows of shape `(batch, nb_params)`; unmapped spans return zeros. |
| `precondition_query_gradient` | `precondition_query_gradient(gradient) -> Tensor` | Identical to `precondition_gradient` because the Kronecker inverse is self-adjoint ($P^\top = P$). |
| `compute_hvp` | *Unsupported* | Raises `NotImplementedError`; K-FAC and EK-FAC do not compute ordinary Hessian-vector products (and are rejected by `SecondOrderInfluenceCalculator`). |

### Factories and selectors

| Symbol | Role |
| :--- | :--- |
| `KfacIHVPFactory(...)` | Stores the same keyword options as `KfacIHVP` (without `model` or `train_dataset`) and constructs a fitted or loaded `KfacIHVP` when `build(model_influence, dataset)` is called. |
| `EkfacIHVPFactory(...)` | Stores the same keyword options as `EkfacIHVP` (without `model` or `train_dataset`) and constructs a fitted or loaded `EkfacIHVP` when `build(model_influence, dataset)` is called. |
| `IHVPCalculator.Kfac` / `"kfac"` | Default-configured K-FAC selector accepted by `FirstOrderInfluenceCalculator` and `IHVPCalculator.from_string("kfac")`. |
| `IHVPCalculator.Ekfac` / `"ekfac"` | Default-configured EK-FAC selector accepted by `FirstOrderInfluenceCalculator` and `IHVPCalculator.from_string("ekfac")`. |
