# Query Batching and Query-Side Preconditioning

<sub>
    <img src="https://upload.wikimedia.org/wikipedia/commons/9/91/Octicons-mark-github.svg" width="20">
</sub>[View config source](https://github.com/deel-ai/influenciae/blob/main/deel/influenciae/common/query_batching.py) |
[View calculator source](https://github.com/deel-ai/influenciae/blob/main/deel/influenciae/influence/first_order_influence_calculator.py) |
📘 [First Order Influence Calculator](first_order_influence_calculator.md) |
📘 [K-FAC and EK-FAC](kfac.md)

First-order influence scoring normally preconditions training gradients and stores or caches
one $P$-dimensional influence vector per training example. **Query-side preconditioning**
(`preconditioning_mode="query"`) flips the operator to the query side and streams scores over
training chunks instead.

Keep this decision separate from the choice of curvature approximation:

- **[K-FAC and EK-FAC](kfac.md)** change the curvature inverse $P \approx H_{\hat{\theta}}^{-1}$
  itself.
- **Query-side preconditioning (this guide)** changes *where* a **fixed** inverse $P$ is applied.
  For the same fixed inverse $P$, train-side and query-side scoring compute the same mathematical
  influence score (up to floating-point tolerance).

## Mathematical identity and supported IHVPs

Let $g_q \in \mathbb{R}^P$ and $g_z \in \mathbb{R}^P$ be column gradients of a query $q$ and a
training example $z$, and let $P \in \mathbb{R}^{P \times P}$ be a fixed inverse curvature
operator. The first-order influence score satisfies:

$$s(q, z) = g_q^\top P g_z = \left(P^\top g_q\right)^\top g_z.$$

- **Train-side mode (`"train"`, default):** computes $P g_z$ for each training example, caches or
  stores those $P$-dimensional influence vectors, and dots them with $g_q$.
- **Query-side mode (`"query"`, opt-in):** computes $P^\top g_q$ once per query, stacks one or more
  query batches into a group, and scans the training set to multiply against per-chunk training
  gradients $g_z$ without ever materializing a dataset of $P$-dimensional training vectors.

### Supported IHVP calculators

| IHVP calculator | Query mode (`supports_query_preconditioning`) | Operator applied to queries |
| :--- | :--- | :--- |
| `KfacIHVP` | Supported | Self-adjoint ($P^\top = P$); applies the same Kronecker block inverse |
| `EkfacIHVP` | Supported | Self-adjoint ($P^\top = P$); applies the same corrected Kronecker inverse |
| `ExactIHVP` | Supported | Applies the transpose of the **computed pseudoinverse** ($P^\top$). When `train_hessian` is supplied by the caller, it must be square and symmetric or nearly symmetric (`rtol=1e-5, atol=1e-6`). |
| `ConjugateGradientDescentIHVP` | Not supported | Raises `ValueError` |
| `LissaIHVP` | Not supported | Raises `ValueError` |

### Distinct training and query wrappers

When you pass a pre-fitted IHVP instance to `FirstOrderInfluenceCalculator`, the **IHVP's**
`model` wrapper computes training gradients $g_z$ (and training batch preprocessing), while the
**calculator's** `model` wrapper computes query gradients $g_q$. They may use different loss
functions and `process_batch_for_loss_fn` callables, but they **must watch the exact same model
parameters in the exact same order**.

## Train mode vs. query mode and RelatIF

Select the mode with `PreconditioningMode` or its string values:

- `PreconditioningMode.TRAIN` (`"train"`, default): preconditions training examples and supports
  train-vector caching (`CACHE.MEMORY`, `CACHE.DISK`, `load/save_influence_vector_*`) and custom
  `nearest_neighbors` indices. Best when you score **many** query batches repeatedly against a
  training set whose $P$-dimensional influence vectors fit in memory or on disk.
- `PreconditioningMode.QUERY` (`"query"`, opt-in): avoids storing $N_{\text{train}} \times P$
  training vectors at the cost of re-evaluating training gradients once per query group. Best when
  watched parameter count $P$ or training size $N_{\text{train}}$ makes storing training influence
  vectors impractical, or when evaluating a modest number of queries.

### RelatIF normalization (`normalize=True`)

With `normalize=True` (RelatIF), each training column $z$ is divided by the Euclidean norm of its
preconditioned training gradient:

$$s_{\text{RelatIF}}(q, z) = \frac{(P^\top g_q)^\top g_z}{\|P g_z\|_2}.$$

Columns with $\|P g_z\|_2 = 0$ return `0` rather than `NaN`. Computing $\|P g_z\|_2$ still applies
the ordinary inverse $P$ (`precondition_gradient`) to each training chunk's gradients, reusing the
same training Jacobian already computed for the score matrix product.

## Configuration: `QueryBatchingConfig`

`QueryBatchingConfig` takes two positive integer fields (booleans and non-positive values raise
`ValueError`), both defaulting to `1`:

- **`query_gradient_accumulation_steps` (default `1`):** Number of query batches grouped together
  before scanning `train_set`. Batches are combined by **stacking** their preconditioned query rows
  (not averaging). Larger groups keep more query rows live in memory (`queries_in_group × P`) but
  reduce the number of full scans over `train_set`. A full stream scans `train_set` once per query
  group, so having multiple query groups requires a **re-iterable** `train_set` (one-shot iterators
  raise `TypeError`).
- **`score_data_partitions` (default `1`):** Splits each incoming training batch into up to this
  many contiguous chunks (chunk width $\lceil B_{\text{train}} / \text{partitions} \rceil$),
  preserving uneven tail chunks (for example, a batch of 3 examples with `score_data_partitions=2`
  yields chunks of sizes 2 and 1).

!!! note "Fit-time vs. score-time partitioning"
    `score_data_partitions` slices *training batch examples* inside each scoring scan to bound how
    many training Jacobian rows are materialized at once. It is independent of K-FAC/EK-FAC's
    fit-time `module_partition_size` (see [K-FAC and EK-FAC](kfac.md#data-passes-and-memory)),
    which partitions *layers* across passes while fitting factors.

## Public entry points

| Entry point | Contract in query mode |
| :--- | :--- |
| `stream_influence_values_query_batched(queries, training, config=None, device=None)` | Yields `(query_batches, score_stream)` per query group. Consume each `score_stream` completely before advancing to the next group. Each `(training_chunk, scores)` has `scores` of shape `(queries_in_group, examples_in_chunk)`. Rows follow query-batch order; columns align with the paired `training_chunk`, even on shuffled datasets. |
| `estimate_influence_values_query_batched(queries, training, config=None, device=None)` | Returns a lazy nested `(query_batch, scores_dataset)` view. Requires `query_gradient_accumulation_steps == 1`. Iterating again can recompute scores. |
| `estimate_influence_values_in_batches(..., preconditioning_mode="query", query_batching_config=None)` | Same single-batch nested view (`query_gradient_accumulation_steps == 1`). Passing `save_influence_value_path` writes each query batch's score dataset to disk (`batch_000000`, ...) and returns a reloaded view backed by those files so subsequent reads do not recompute. |
| `top_k(..., preconditioning_mode="query", query_batching_config=None)` / `bottom_k(...)` | Returns highest (`ORDER.DESCENDING`) or lowest (`ORDER.ASCENDING`) scores. Groups queries internally according to `query_gradient_accumulation_steps`, then yields one `(query_batch, scores, ranked_inputs)` tuple per original query batch. `scores` has shape `(batch_size, min(k, n_train))` without padding when `k > n_train`. |

### Ranked inputs, `d_type`, and validation in `top_k` / `bottom_k`

- **Ranked inputs:** Drawn from the first field of each training batch (`training_chunk[0]`).
  Nested structures (tensors, tuples, lists, or dictionaries of batched tensors) are preserved leaf
  by leaf, with leading `(query, rank, ...)` axes.
- **`d_type`:** When `None` (default), each ranked input leaf keeps its original dtype and `scores`
  keeps the score dtype. When specified, both `scores` and every ranked input leaf are cast to
  `d_type`.
- **Validation:** `k` must be a positive integer (booleans raise `ValueError`), `order` must be
  `ORDER.DESCENDING` or `ORDER.ASCENDING`, and `train_set` must be non-empty (empty training data
  raises `ValueError`).
- **Persisting rankings:** Passing `save_top_k_ds_path` materializes and saves the ranked tuples
  and returns a reloaded dataset for reuse.

### Incompatible argument combinations and keyword-only options

`preconditioning_mode` and `query_batching_config` are **keyword-only** parameters placed after
`device` on `estimate_influence_values_in_batches` and `top_k` (and forwarded via `**kwargs` by
`bottom_k`), preserving backward compatibility for positional `device` arguments. Always pass them
by keyword.

Keep **saving results** distinct from **caching training influence vectors**:

- **Allowed in query mode:** `save_influence_value_path` (persists score batches) and
  `save_top_k_ds_path` (persists top-k / bottom-k results).
- **Rejected with `ValueError`:**
  - Passing `query_batching_config` when `preconditioning_mode="train"`.
  - Passing `influence_vector_in_cache`, `load_influence_vector_path` /
    `load_influence_vector_ds_path`, or `save_influence_vector_path` /
    `save_influence_vector_ds_path` in query mode.
  - Passing a custom `nearest_neighbors` object in query mode.
  - Passing `query_gradient_accumulation_steps > 1` to `estimate_influence_values_query_batched` or
    `estimate_influence_values_in_batches(..., preconditioning_mode="query")`.

## End-to-end example

The example below reuses the bias-free scalar layer ($w = 1$, unreduced MSE) from
[K-FAC and EK-FAC](kfac.md#choose-and-fit): training examples `(2, 0), (1, 1), (3, 5)` in a single
batch of 3 (gradients `[8, 0, -12]`) and two single-example query batches `(1, 0)` and `(2, 0)`
(gradients `[2]` and `[8]`). Using `QueryBatchingConfig(2, 2)` groups both query batches into one
training scan and splits the 3-row training batch into chunks of 2 and 1.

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

def to_numpy(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()
```

### 1. Fit a fixed inverse once

With $w = 1$ and unreduced MSE, the training gradients are $[8, 0, -12]$ and the query gradients are
$[2, 8]$, so we expect training example $x = 2$ to be helpful ($+$), $x = 1$ to be neutral ($0$),
and $x = 3$ to oppose the queries ($-$). Fit one EK-FAC inverse and reuse it across all scoring
calls below:

```python
import numpy as np
from deel.influenciae.common import EkfacIHVP, PreconditioningMode, QueryBatchingConfig
from deel.influenciae.influence import FirstOrderInfluenceCalculator

ihvp = EkfacIHVP(model, train_dataset, damping=0.5)
calculator = FirstOrderInfluenceCalculator(model, train_dataset, ihvp_calculator=ihvp)
```

### 2. Rank the most and least influential training examples (`top_k` / `bottom_k`)

Pass `preconditioning_mode="query"` and a `QueryBatchingConfig` to `top_k` or `bottom_k`. Here,
`query_gradient_accumulation_steps=2` groups both query batches into a single scan of
`train_dataset`, while `score_data_partitions=2` splits the 3-row training batch into chunks of
2 and 1. Results are still yielded **one tuple per original query batch**, and requesting `k=5`
on a 3-example training set returns all 3 real samples without padding:

```python
group_config = QueryBatchingConfig(
    query_gradient_accumulation_steps=2,
    score_data_partitions=2,
)

top_results = calculator.top_k(
    query_dataset,
    train_dataset,
    k=5,
    preconditioning_mode="query",
    query_batching_config=group_config,
)
bottom_results = calculator.bottom_k(
    query_dataset,
    train_dataset,
    k=5,
    preconditioning_mode="query",
    query_batching_config=group_config,
)

for batch_idx, ((_, top_scores, top_inputs), (_, bot_scores, bot_inputs)) in enumerate(
    zip(top_results, bottom_results)
):
    print(f"Query batch {batch_idx}:")
    print("  top_k scores:", np.round(to_numpy(top_scores), 4))
    print("  top_k inputs:", to_numpy(top_inputs)[0, :, 0])     # [2. 1. 3.]
    print("  bottom_k inputs:", to_numpy(bot_inputs)[0, :, 0])  # [3. 1. 2.]
```

Pass `save_top_k_ds_path="saved_top_k"` to materialize and save the ranked results to disk for
reloading without recomputation.

### 3. Stream full score matrices over training chunks

When you need every `(query, training_example)` score rather than only the top $k$, iterate over
`stream_influence_values_query_batched`. Consume each `score_stream` completely before moving to
the next query group:

```python
for group_idx, (query_batches, score_stream) in enumerate(
    calculator.stream_influence_values_query_batched(
        query_dataset, train_dataset, config=group_config
    )
):
    print(f"Group {group_idx}: {len(query_batches)} query batches stacked")
    chunk_scores = []
    for chunk_idx, (training_chunk, scores) in enumerate(score_stream):
        scores_np = to_numpy(scores)
        print(f"  chunk {chunk_idx}: scores shape {scores_np.shape}")  # (2, 2) then (2, 1)
        chunk_scores.append(scores_np)

    group_matrix = np.concatenate(chunk_scores, axis=1)  # shape (2, 3)
    print("  full group score matrix:\n", np.round(group_matrix, 4))
    # [[ 0.2291  0.     -0.3437]
    #  [ 0.9165  0.     -1.3747]]
```

For the same fixed `ihvp`, `group_matrix` matches the score matrix produced by default train-side
scoring (`estimate_influence_values_in_batches`) up to floating-point tolerance.

### 4. Use the lazy nested view and optionally persist score batches

The nested APIs (`estimate_influence_values_query_batched` and
`estimate_influence_values_in_batches(..., preconditioning_mode="query")`) process one query batch
per group (`query_gradient_accumulation_steps=1`). Passing `save_influence_value_path` writes each
query batch's score dataset to disk and returns a reloaded view so repeated reads do not recompute:

```python
import tempfile
from pathlib import Path

nested_config = QueryBatchingConfig(
    query_gradient_accumulation_steps=1,
    score_data_partitions=2,
)

# Lazy nested view (recomputes if iterated again)
nested_view = calculator.estimate_influence_values_query_batched(
    query_dataset, train_dataset, config=nested_config
)
for batch_idx, (_, scores_ds) in enumerate(nested_view):
    row = np.concatenate([to_numpy(s) for _, s in scores_ds], axis=1)
    print(f"Nested query batch {batch_idx} scores:", np.round(row, 4))

# Persist per-query-batch score datasets for reuse
saved_scores_dir = str(Path(tempfile.mkdtemp(prefix="influenciae_scores_")) / "scores")
persisted_view = calculator.estimate_influence_values_in_batches(
    query_dataset,
    train_dataset,
    save_influence_value_path=saved_scores_dir,
    preconditioning_mode=PreconditioningMode.QUERY,
    query_batching_config=nested_config,
)
for batch_idx, (_, scores_ds) in enumerate(persisted_view):
    row = np.concatenate([to_numpy(s) for _, s in scores_ds], axis=1)
    print(f"Persisted query batch {batch_idx} scores:", np.round(row, 4))
```

### 5. Relative influence with RelatIF (`normalize=True`)

Enabling `normalize=True` divides each training column by $\|P g_z\|_2$. Training example
$(x = 1, y = 1)$ has zero gradient, so column `1` evaluates cleanly to `0.0` rather than `NaN`:

```python
relatif_calc = FirstOrderInfluenceCalculator(
    model, train_dataset, ihvp_calculator=ihvp, normalize=True
)
_, rel_stream = next(
    relatif_calc.stream_influence_values_query_batched(
        query_dataset, train_dataset, config=group_config
    )
)
rel_scores = np.concatenate([to_numpy(s) for _, s in rel_stream], axis=1)
print("RelatIF scores:\n", np.round(rel_scores, 4))
# [[ 2.  0. -2.]
#  [ 8.  0. -8.]]
```

## Performance notes

- **Start with `score_data_partitions=1`.** Increasing `score_data_partitions` bounds how many
  training Jacobian rows are live at once, but adds per-chunk Python and kernel overhead and does
  not necessarily reduce peak allocator memory.
- **Tune `query_gradient_accumulation_steps` to your query budget.** Grouping multiple query
  batches amortizes the forward/backward scan over `train_set` across all queries in the group, up
  to the memory required to hold the stacked preconditioned query matrix of shape
  `(queries_in_group, nb_params)`.
- **Reference measurements:** Observed timings and memory tradeoffs depend strongly on model width,
  batch size, backend, and hardware. See the
  [PR #39 benchmark protocol and results](https://gist.github.com/Agustin-Picard/80d43bb628fa2236925b66507bb54325)
  for concrete CPU/GPU workloads, hardware specs, and measured numbers; avoid assuming a universal
  speedup or bitwise parity across backends and configurations.

## API reference

For the scoring methods (`stream_influence_values_query_batched`,
`estimate_influence_values_query_batched`, `estimate_influence_values_in_batches`, `top_k`, and
`bottom_k`), see [First Order Influence Calculator](first_order_influence_calculator.md#FirstOrderInfluenceCalculator).

{{deel.influenciae.common.query_batching.QueryBatchingConfig}}
