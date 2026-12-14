# Dense query-side influence scoring

First-order influence normally applies the inverse to training gradients.
`preconditioning_mode="query"` applies the transpose of the fixed inverse to
each query gradient instead. For K-FAC and EK-FAC the inverse is self-adjoint,
so both sides use the same operator. `ExactIHVP` uses the transpose of the
computed pseudoinverse for scoring and requires a symmetric or nearly symmetric
Hessian when supplied by the caller. Query mode cannot be combined with
train-vector caching or a custom nearest-neighbor search.

When supplying an IHVP instance, its model wrapper computes the training
gradients. The calculator's wrapper computes the query gradients. They can use
different losses and batch processors but must watch the same parameters in
the same order.

```python
from deel.influenciae.common import QueryBatchingConfig

config = QueryBatchingConfig(
    query_gradient_accumulation_steps=4,
    score_data_partitions=2,
)

for query_batches, score_stream in calculator.stream_influence_values_query_batched(
    queries, training, config
):
    for training_chunk, scores in score_stream:
        consume(query_batches, training_chunk, scores)
```

In the stream, each query batch is differentiated and preconditioned once.
The query rows are stacked in query-batch order. Each score matrix has shape
`(queries_in_group, examples_in_training_chunk)` and its columns match the
training chunk yielded alongside it, including on shuffled datasets. Consume
each score stream before moving to the next query group. Multiple groups require
a re-iterable training dataset and scan it once per group. Splitting training
batches into contiguous chunks limits the number of training Jacobian rows in
memory at once.

Pass `preconditioning_mode="query"` and `query_batching_config=config` to
`top_k` or `bottom_k` to keep up to `k` training items per query. If the
training set is smaller, all its examples are returned without padding.
Ranked inputs preserve the structure of the first training batch field
(tensor, tuple, list or dictionary of batched tensors). Each leaf keeps its
dtype unless `d_type` is specified and starts with the query and rank axes.
The nested `estimate_influence_values_in_batches` view supports one query
batch per group; use the grouped stream for larger groups.

With `normalize=True`, RelatIF still applies the inverse to each training
chunk to compute the column norms. This uses the same training Jacobian as the
score product. Columns with zero norm return zero.
