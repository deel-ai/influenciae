# Query Batching

`FirstOrderInfluenceCalculator` supports a query-side execution mode that applies the inverse-
hessian-vector product to query gradients before scoring them against raw training gradients.

This mode is available through:

- `stream_influence_values_query_batched()` — **bounded-memory grouped streaming** (retains one
  accumulated query group and one training batch at a time),
- `estimate_influence_values_in_batches(..., preconditioning_mode=PreconditioningMode.QUERY)` —
  the legacy nested `(query_batch, scores_dataset)` format, and
- `top_k(..., preconditioning_mode=PreconditioningMode.QUERY)` — streaming top-k / bottom-k
  (`ORDER.DESCENDING` and `ORDER.ASCENDING`).

It follows the same core idea used in Kronfluence and in Grosse et al. (2023): when the number
of query points is small compared to the number of training points, it is cheaper to precondition
each query batch once and stream raw training gradients against the accumulated query group.

## Supported IHVP & curvature configurations

Query-side preconditioning requires an IHVP calculator with `supports_query_preconditioning=True`:

- `ExactIHVP`
- `KfacIHVP`
- `EkfacIHVP`

Iterative methods (`ConjugateGradientDescentIHVP`, `LissaIHVP`) keep the train-side path only.

### Supported K-FAC / EK-FAC curvature configurations

- **Layer types:** `nn.Linear` / `tf.keras.layers.Dense` (including 3-D+ sequence inputs and
  inline Keras activations on exact `Dense`/`Conv2D`) and `nn.Conv2d` / `tf.keras.layers.Conv2D`
  with `groups=1`, zero padding (`"valid"`, `"same"`, or integer padding in PyTorch), and
  `channels_last` in TensorFlow. Unsupported convolution options (e.g. `groups != 1`,
  `padding_mode != "zeros"`, `channels_first`) and custom Keras layer subclasses with inline
  activations are rejected at construction time.
- **Watched parameters:** Weight and bias flat spans are tracked independently. A frozen or
  unwatched bias is excluded from `A_l`; watching a bias without its kernel raises `ValueError`.
- **Shared weights & masks:** Repeated module calls, spatial convolution locations, and sequence
  positions are paired per invocation. K-FAC uses K-FAC-expand scaling (`A_l` averaged over active
  positions, `G_l` summed over active positions per example and averaged over examples); EK-FAC
  forms the per-example gradient matrix $M_s = \sum_{c,t} \delta_{s,c,t} a_{s,c,t}^{\mathsf T}$
  across all positions and calls before rotating and squaring. Masked positions (`sample_weight == 0`,
  `ignore_index`, or TensorFlow `ignore_class`) are excluded from active counts and activation
  moments without re-masking backpropagated layer derivatives.
- **Boundary contracts:**
  - *Sequence / token inputs:* Pass 3-D `(B, T, D)` inputs to sequence layers so per-example
    identity is preserved; flattened `(B*T, D)` invocations whose leading batch dimension differs
    from the model input batch size raise `ValueError`.
  - *Eager Keras execution:* Run Keras models eagerly when fitting K-FAC/EK-FAC factors; a
    pre-traced `@tf.function` that bypasses `layer.call` hooks raises `RuntimeError` naming
    the uncaptured layer(s) during the full-data K-FAC pass.
  - *Dataset replay:* A one-shot `train_dataset` is accepted for single-pass K-FAC. A fresh
    EK-FAC fit or a K-FAC fit with multiple layer partitions requires a re-iterable dataset.
    Loading factors does not inspect the dataset.
  - *Parameter precision:* Fresh K-FAC/EK-FAC fits require `float32` or `float64` watched
    parameters and Keras `compute_dtype`. Unsupported dtypes raise `ValueError`. PyTorch fitting,
    inverse-spectrum reconstruction, and preconditioning disable ambient autocast.
  - *PyTorch grad mode:* Fitting works inside `torch.no_grad()` and restores the caller's grad
    mode. Fitting inside `torch.inference_mode()` raises `RuntimeError`.
  - *PyTorch capture:* Route watched parameters through their modules on all loss paths.
    Direct functional use (for example `F.linear(x, layer.weight)`) raises `RuntimeError` even
    if the module is also called in the same forward pass.
  - *Activation masks & per-output weights:* 2-D `(B, T)` activation masks assume aligned
    `(B, T, D)` sequence layers and are not applied to `Conv2d` spatial positions unless spatial
    dimensions match `(B, H', W')`. Under `fisher_type="true"`, NLL residuals/terms are scaled by
    `sqrt(sample_weight)` and per-output feature weights on 2-D layers are rejected with
    `ValueError` (under `fisher_type="empirical"`, 2-D per-output weights act as an active-example
    indicator).
- **Fisher variants:**
  - `fisher_type="empirical"` (default): differentiates `model.loss_function` on observed targets.
  - `fisher_type="true"`: samples targets from the modeled predictive distribution and differentiates
    its negative log-likelihood score (unit-variance Gaussian `0.5 * sum((f - y)^2)` for MSE losses,
    unweighted categorical NLL for cross-entropy, elementwise Bernoulli NLL for binary cross-entropy),
    scaling sample weights via `sqrt(sample_weight)`.
    Unsupported losses or options (e.g. `L1Loss`, `Huber`, `label_smoothing != 0`, class weights)
    raise `ValueError` rather than falling back silently.
- **Damping:** `EkfacIHVP` defaults to `damping_mode="scalar"` with `damping=1e-4` for compatibility.
  Pass `damping_mode="relative"` (defaults to `damping=0.1`) for Grosse et al.'s per-layer damping
  $\lambda_l = 0.1\,\mathrm{mean}(\Lambda_l)$. Singular blocks (e.g. zero-curvature layers under
  relative damping) are controlled via `singular_block_policy="zero"` (default pseudoinverse zeroing)
  or `"raise"`.
- **Factor checkpoints:** Factor directories use schema version 4. Loading validates the method,
  parameter spans, Fisher variant, true-Fisher likelihood options (`from_logits`, `axis`,
  `ignore_index`/`ignore_class`), and the EK-FAC sample cap. Stale v1–v3 or incompatible
  checkpoints are rejected.

## Streaming vs nested storage contract

| API | Output shape | Peak training-score storage | Shuffled `train_set` |
| --- | --- | --- | --- |
| `stream_influence_values_query_batched()` | `(query_batches, train_batch, group_scores)` | **O(1) training batch** (RAM) | Always aligned |
| `top_k(..., preconditioning_mode=QUERY)` | `(query_batch, values, samples)` | **O(group\_size × k)** (RAM) | Always aligned |
| `estimate_influence_values_in_batches(..., QUERY)` with `accumulation=1` | `(query_batch, scores_ds)` | **O(1) training batch** per view (outer query groups materialized) | Aligned per iteration |
| `estimate_influence_values_in_batches(..., QUERY)` with `accumulation>1`, `nested_score_storage="memory"` | `(query_batch, scores_ds)` | **O(n\_groups × N\_train)** backing entries in RAM | Aligned across group views |
| `estimate_influence_values_in_batches(..., QUERY)` with `accumulation>1`, `nested_score_storage="disk"` | `(query_batch, scores_ds)` | **O(1) training batch** RAM; **O(n\_groups × N\_train)** temp `.npz` entries on disk | Aligned across group views |

The legacy nested API (`estimate_influence_values_in_batches(..., QUERY)`) materializes outer query
groups up front and, when `query_gradient_accumulation_steps > 1`, retains
`O(n_groups * N_train)` backing entries across groups (in RAM for `"memory"` or in temporary `.npz`
files for `"disk"`). Strictly bounded-memory callers should use
`stream_influence_values_query_batched()` or `top_k()`.

## Basic usage

```python
from deel.influenciae.common import EkfacIHVP, InfluenceModel
from deel.influenciae.common.query_batching import PreconditioningMode, QueryBatchingConfig
from deel.influenciae.influence import FirstOrderInfluenceCalculator

influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
ihvp = EkfacIHVP(influence_model, train_dataset, damping_mode="relative")
calculator = FirstOrderInfluenceCalculator(influence_model, train_dataset, ihvp)

config = QueryBatchingConfig(
    query_gradient_accumulation_steps=2,
    score_data_partitions=2,
)

# Bounded-memory grouped streaming:
for query_batches, train_batch, group_scores in calculator.stream_influence_values_query_batched(
    samples_to_explain,
    train_dataset,
    config=config,
):
    ...

# Legacy nested API (with disk backing for bounded RAM when accumulation > 1):
scores = calculator.estimate_influence_values_in_batches(
    samples_to_explain,
    train_dataset,
    preconditioning_mode=PreconditioningMode.QUERY,
    query_batching_config=QueryBatchingConfig(
        query_gradient_accumulation_steps=2,
        nested_score_storage="disk",
    ),
)
```

## Configuration

`QueryBatchingConfig` exposes the following controls:

- `query_gradient_accumulation_steps`: number of query batches merged into one query group before
  scanning `train_set`.
- `query_gradient_low_rank`: optional SVD rank used to compress preconditioned query gradients
  (per-module for `KfacIHVP`/`EkfacIHVP`, global for `ExactIHVP`). Note that global low-rank
  compression (`ExactIHVP`) falls back to dense concatenation when
  `query_gradient_accumulation_steps > 1`.
- `query_gradient_svd_dtype`: optional factorization dtype (e.g. `torch.float64` / `tf.float64`);
  compressed factors are cast back to the scoring dtype before contraction.
- `score_data_partitions`: splits each training batch into contiguous row chunks during scoring
  (works with short tail batches in both PyTorch and TensorFlow).
- `score_module_partitions`: for per-module low-rank scoring, computes training Jacobians one
  module partition at a time to bound peak Jacobian memory (at the cost of one gradient pass per
  partition).
- `nested_score_storage` / `score_storage_dir`: explicit `"memory"` or `"disk"` backing storage
  for the legacy nested API when `query_gradient_accumulation_steps > 1`.

## Measured tradeoffs (runtime vs memory)

Benchmarks on PyTorch (`torch 2.7.0`, CPU and CUDA) with identical inputs, separating EK-FAC
curvature setup from scoring (`damping_mode="relative"`, `n_train=512`, `n_query=16` on a biased
3-layer MLP with 8,840 params, and `n_train=256`, `n_query=8`, `T=8` on a shared-weight sequence
MLP with 1,584 params):

| Workload (CUDA) | Mode | Time | Train passes | Top-10 overlap vs dense |
| --- | --- | ---: | ---: | ---: |
| Biased 3-layer MLP | EK-FAC setup | 0.832 s | — | — |
| Biased 3-layer MLP | Train-side cached | 0.243 s | 3 | 1.00 |
| Biased 3-layer MLP | Dense query stream | 0.185 s | 1 | 1.00 (`max_err=3.0e-4`) |
| Biased 3-layer MLP | Per-layer low-rank (`r=8, mp=1`) | 0.543 s | 1 | 0.98 (`rel_err=2.8e-2`) |
| Biased 3-layer MLP | Per-layer low-rank (`r=8, mp=2`) | 0.608 s | 1 scan (2 grad passes) | 0.99 (`rel_err=2.9e-2`) |
| Sequence MLP (`T=8`) | EK-FAC setup | 0.201 s | — | — |
| Sequence MLP (`T=8`) | Train-side cached | 0.183 s | 3 | 1.00 |
| Sequence MLP (`T=8`) | Dense query stream | 0.120 s | 1 | 1.00 (`max_err=4.6e-5`) |
| Sequence MLP (`T=8`) | Per-layer low-rank (`r=8, mp=1`) | 0.278 s | 1 | 0.94 (`rel_err=6.2e-2`) |
| Sequence MLP (`T=8`) | Per-layer low-rank (`r=8, mp=2`) | 0.314 s | 1 scan (2 grad passes) | 0.94 (`rel_err=6.2e-2`) |

**Separate runtime savings from memory savings:**

- **Faster runtime:** Dense query-batched streaming reduces training passes to 1 per query group
  and applies the IHVP once per query batch rather than to every training sample (1.3–1.5× faster
  on CUDA here, with exact dense agreement).
- **Lower peak memory (higher compute):** `stream_influence_values_query_batched()` and
  `nested_score_storage="disk"` bound training-score RAM to $O(1)$ batches;
  `query_gradient_low_rank` shrinks stored query representations on large layers (adding SVD and
  einsum overhead); `score_module_partitions > 1` bounds per-batch Jacobian memory by partitioning
  watched weights across gradient passes.

## Normalization

When `normalize=True`, query mode preserves RelatIF semantics by normalizing scores with the
exact train-side IHVP norm $\|H^{-1} g_{\text{train}}\|_2$ whenever nonzero (returning `0` when
the norm is zero). Each training batch's gradient is computed once and shared between scoring and
RelatIF norm accumulation.

## References

- Grosse et al. (2023), [arXiv:2308.03296](https://arxiv.org/abs/2308.03296)
- Kronfluence: [github.com/pomonam/kronfluence](https://github.com/pomonam/kronfluence)
