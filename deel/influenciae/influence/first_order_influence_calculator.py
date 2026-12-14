# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
First order Influence module implementing computations for all the different influence
related quantities: influence vector (delta of the weights after holding out the
sample and the original model's), Cook's distance (or influence values, a measure of
the model's reliance on the specific sample), both for individual points and whole
groups of data-points.

Disclaimer: This implements only a first order approximation of the influence function,
which does not take into account the pairwise interactions of data-points inside groups.
For a more precise (but much more computationally expensive) alternative, please refer
to the SecondOrderInfluenceCalculator module.
"""
from contextlib import AbstractContextManager, nullcontext
from itertools import chain, count, islice
from typing import Any, Callable, Iterable, Iterator, List, Optional, Tuple, Union

from .base_group_influence import BaseGroupInfluenceCalculator

from .._optional_imports import import_optional_module
from ..common import CACHE, Framework, InfluenceModel, PreconditioningMode, QueryBatchingConfig
from ..common import BaseInfluenceCalculator
from ..common import InverseHessianVectorProduct, InverseHessianVectorProductFactory, IHVPCalculator
from ..types import DType, DatasetLike, Tensor
from ..utils.nearest_neighbors import BaseNearestNeighbors
from ..utils.partitioning import as_batch_tuple, is_one_shot, slice_batch
from ..utils.sorted_dict import ORDER


class _ScoreDataset:
    """A lazy dataset-like view backed by a score iterator factory."""

    def __init__(self, factory: Callable[[], Iterator[Any]]):
        self._factory = factory

    def __iter__(self) -> Iterator[Any]:
        return self._factory()


class FirstOrderInfluenceCalculator(BaseInfluenceCalculator, BaseGroupInfluenceCalculator):
    """
    A class implementing the necessary methods to compute the different influence quantities
    using a first-order approximation. This makes it ideal for individual points and small
    groups of data, as it does so (relatively) efficiently.

    Notes
    -----
    For estimating the influence of large groups of data, please refer to the
    SecondOrderInfluenceCalculator class, which also takes into account the pairwise interactions
    between the points inside these groups.

    The methods currently implemented are available to evaluate one or a group of point(s):
    - Influence function vectors: the weights difference when removing points or groups of points
    - Influence values/Cook's distance: a measure of reliance of the model on the individual
      points or groups of points.

    For individual points, the following paper is used:
    [https://arxiv.org/abs/1703.04730](https://arxiv.org/abs/1703.04730).
    For groups of points, the following paper is used:
    [https://arxiv.org/abs/1905.13289](https://arxiv.org/abs/1905.13289)

    Parameters
    ----------
    model
        The model implementing the InfluenceModel interface (TensorFlow or PyTorch).
    dataset
        A batched dataset containing the training dataset over which we will estimate the
        inverse-hessian-vector product.
    ihvp_calculator
        IHVP selector or fitted instance: a string (``'exact'``, ``'cgd'``, ``'lissa'``,
        ``'kfac'``, or ``'ekfac'``), an ``IHVPCalculator`` enum member, an
        ``InverseHessianVectorProductFactory`` (such as ``KfacIHVPFactory`` or
        ``EkfacIHVPFactory``), or a fitted ``InverseHessianVectorProduct`` instance.
        ``'kfac'`` and ``'ekfac'`` are supported for first-order influence (including query-side
        scoring), while ``SecondOrderInfluenceCalculator`` rejects them.
    n_samples_for_hessian
        An integer indicating the amount of samples to take from the provided train dataset.
    shuffle_buffer_size
        An integer indicating the buffer size of the train dataset's shuffle operation -- when
        choosing the amount of samples for the hessian.
    normalize
        Implement "RelatIF: Identifying Explanatory Training Examples via Relative Influence"
        https://arxiv.org/pdf/2003.11630.pdf
        if True, compute the relative influence by normalizing the influence function.
    """

    def __init__(
            self,
            model: InfluenceModel,
            dataset: DatasetLike,
            ihvp_calculator: Union[str, InverseHessianVectorProduct, InverseHessianVectorProductFactory,
                                   IHVPCalculator] = 'exact',
            n_samples_for_hessian: Optional[int] = None,
            shuffle_buffer_size: Optional[int] = 10000,
            normalize: bool = False
    ):
        super().__init__(
            model,
            dataset,
            ihvp_calculator,
            n_samples_for_hessian,
            shuffle_buffer_size
        )

        self.normalize = normalize

    def _normalize_if_needed(self, v: Tensor) -> Tensor:
        """
        Normalize the input vector if the normalize property is True. If False, do nothing

        Parameters
        ----------
        v
            The vector to normalize of shape [Features_Space, Batch_Size]

        Returns
        -------
        v
            The normalized vector if the normalize property is True, otherwise the input vector
        """
        if self.normalize:
            v = self._normalize_columns(v, self._backend.norm(v, axis=0))
        return v

    def _normalize_columns(self, values: Tensor, norms: Tensor) -> Tensor:
        backend = self._backend
        mask = backend.cast(norms > 0, values.dtype)
        divisor = backend.cast(norms, values.dtype) * mask + (1 - mask)
        return (values / divisor) * mask

    def _compute_influence_vector(self, train_samples: Tuple[Tensor, ...]) -> Tensor:
        """
        Computes the influence vector (i.e. the delta of model's weights after a perturbation on the training
        dataset) for a single batch of training samples.

        Parameters
        ----------
        train_samples
            A tuple with the batch of training samples (with their labels).

        Returns
        -------
        influence_vector
            A tensor with the influence vector for each individual point. Shape will be (batch_size, nb_weights).
        """
        influence_vector = self.ihvp_calculator._compute_ihvp_single_batch(train_samples)  # pylint: disable=W0212
        influence_vector = self._normalize_if_needed(influence_vector)
        influence_vector = self._backend.transpose(influence_vector)
        return influence_vector

    def _preprocess_samples(self, samples: Tuple[Tensor, ...]) -> Tensor:
        """
        Preprocess a sample to evaluate

        Parameters
        ----------
        samples
            sample to evaluate

        Returns
        -------
        The preprocessed sample to evaluate
        """
        sample_evaluate_grads = self.model.batch_jacobian_tensor(samples)
        return sample_evaluate_grads

    def _estimate_individual_influence_values_from_batch(
            self,
            train_samples: Tuple[Tensor, ...],
            samples_to_evaluate: Tuple[Tensor, ...]
    ) -> Tensor:
        """
        Estimate the (individual) influence scores of a single batch of samples with respect to
        a batch of samples belonging to the model's training dataset.

        Parameters
        ----------
        train_samples
            A single batch of training samples (and their target values).
        samples_to_evaluate
            A single batch of samples of which we wish to compute the influence of removing the training
            samples.

        Returns
        -------
        A tensor containing the individual influence scores.
        """
        return self._estimate_influence_value_from_influence_vector(
            self._preprocess_samples(samples_to_evaluate),
            self._compute_influence_vector(train_samples)
        )

    def _estimate_influence_value_from_influence_vector(
            self,
            preproc_test_sample: Tensor,
            influence_vector: Tensor
    ) -> Tensor:
        """
        Estimates the influence score of leaving out the influence vector corresponding to a given training
        data-point on a test sample that has already been pre-processed.

        Parameters
        ----------
        preproc_test_sample
            A single pre-processed test sample we wish to evaluate.
        influence_vector
            A single influence vector corresponding to a data-point from the training dataset.

        Returns
        -------
        influence_values
            A tensor with the resulting influence value.
        """
        influence_values = self._backend.matmul(
            preproc_test_sample,
            self._backend.transpose(influence_vector)
        )
        return influence_values

    def _compute_influence_value_from_batch(self, train_samples: Tuple[Tensor, ...]) -> Tensor:
        """
        Computes the influence score (self-influence) for a single batch of training samples.

        Parameters
        ----------
        train_samples
            A tensor with a single batch of training sample.

        Returns
        -------
        influence_values
            The influence score of each sample in the batch train_samples.
        """
        evaluate_vect = self._preprocess_samples(train_samples)
        batched_inf_vect = self.ihvp_calculator._compute_ihvp_single_batch(  # pylint: disable=W0212
            (evaluate_vect,),
            use_gradient=False
        )
        batched_inf_vect = self._normalize_if_needed(batched_inf_vect)
        batched_inf_vect = self._backend.transpose(batched_inf_vect)
        influence_values = self._backend.reduce_sum(
            self._backend.multiply(evaluate_vect, batched_inf_vect), axis=1, keepdims=True)
        return influence_values

    def _query_config(self, config: Optional[QueryBatchingConfig]) -> QueryBatchingConfig:
        if not self.ihvp_calculator.supports_query_preconditioning:
            raise ValueError("Query-side preconditioning requires a fixed IHVP that supports it.")
        if config is not None and not isinstance(config, QueryBatchingConfig):
            raise TypeError("query_batching_config must be a QueryBatchingConfig.")
        return QueryBatchingConfig() if config is None else config

    @staticmethod
    def _query_mode(
        mode: Union[str, PreconditioningMode],
        config: Optional[QueryBatchingConfig],
        cache: Optional[CACHE],
        load: Optional[str],
        save: Optional[str],
        nearest_neighbors: Optional[BaseNearestNeighbors] = None,
    ) -> bool:
        try:
            mode = PreconditioningMode(mode)
        except ValueError as exc:
            raise ValueError(f"Unknown preconditioning_mode {mode!r}; use 'train' or 'query'.") from exc
        if mode is PreconditioningMode.TRAIN:
            if config is not None:
                raise ValueError("query_batching_config requires preconditioning_mode='query'.")
            return False
        if cache is not None or load is not None or save is not None:
            raise ValueError("Query-side scoring cannot use influence_vector_in_cache or train-vector paths.")
        if nearest_neighbors is not None:
            raise ValueError("Query-side scoring cannot use a custom nearest_neighbors search.")
        return True

    def _device_context(self, device: Optional[str]) -> AbstractContextManager[Any]:
        if device is not None and self._backend.framework == Framework.TENSORFLOW:
            tf = import_optional_module("tensorflow", extra="tensorflow")
            return tf.device(device)
        return nullcontext()

    def _query_batch(self, value: Any, device: Optional[str]) -> Any:
        if device is not None and self._backend.framework == Framework.PYTORCH:
            if isinstance(value, dict):
                return {key: self._query_batch(item, device) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(self._query_batch(item, device) for item in value)
            if hasattr(value, "to"):
                return value.to(device)
        return value

    def _infer_batch_size(self, inputs: Any, targets: Any) -> int:
        def _first_size(value: Any) -> Optional[int]:
            if isinstance(value, (dict, tuple, list)):
                items = value.values() if isinstance(value, dict) else value
                for item in items:
                    size = _first_size(item)
                    if size is not None:
                        return size
                return None
            shape: Any = getattr(value, "shape", None)
            if shape is not None and len(shape):
                return int(self._backend.get_batch_size(value))
            return None

        size = _first_size(targets)
        if size is None:
            size = _first_size(inputs)
        if size is None:
            raise ValueError("Could not infer batch size from batch targets or inputs.")
        return size

    def _iter_score_chunks(
        self,
        train_set: DatasetLike,
        preconditioned: Tensor,
        config: QueryBatchingConfig,
        device: Optional[str],
    ) -> Iterator[Tuple[Tuple[Any, ...], Tensor]]:
        backend = self._backend
        # A supplied IHVP can use a different loss and batch processor for training.
        train_model = self.ihvp_calculator.model
        for batch in train_set:
            batch = as_batch_tuple(self._query_batch(batch, device))
            chunks: Iterable[Tuple[Any, ...]]
            if config.score_data_partitions == 1:
                chunks = (batch,)
            else:
                inputs, targets, _ = train_model.process_batch_for_loss_fn(batch)
                size = self._infer_batch_size(inputs, targets)
                width = max(1, (size + config.score_data_partitions - 1) // config.score_data_partitions)
                chunks = (slice_batch(batch, start, min(start + width, size), size) for start in range(0, size, width))
            for chunk in chunks:
                with self._device_context(device):
                    grads = train_model.batch_jacobian_tensor(chunk)
                    score_grads = backend.cast(grads, preconditioned.dtype)
                    scores = backend.matmul(preconditioned, backend.transpose(score_grads))
                    if self.normalize:
                        solved = self.ihvp_calculator.precondition_gradient(grads)
                        scores = self._normalize_columns(scores, backend.norm(solved, axis=1))
                        del solved
                    del grads, score_grads
                yield chunk, scores

    def _query_groups(
        self,
        dataset_to_evaluate: DatasetLike,
        train_set: DatasetLike,
        config: QueryBatchingConfig,
        device: Optional[str],
    ) -> Iterator[Tuple[Tuple[Tuple[Any, ...], ...], List[int], _ScoreDataset]]:
        backend = self._backend
        query_iterator = iter(dataset_to_evaluate)
        for group_number in count():
            queries = tuple(
                as_batch_tuple(self._query_batch(batch, device))
                for batch in islice(query_iterator, config.query_gradient_accumulation_steps)
            )
            if not queries:
                break
            if group_number and is_one_shot(train_set):
                raise TypeError("Multiple query groups require a re-iterable train_set.")

            rows: List[Tensor] = []
            counts: List[int] = []
            with self._device_context(device):
                for batch in queries:
                    gradient = self.model.batch_jacobian_tensor(batch)
                    counts.append(int(backend.get_batch_size(gradient)))
                    rows.append(self.ihvp_calculator.precondition_query_gradient(gradient))
                preconditioned = rows[0] if len(rows) == 1 else backend.concat(rows, axis=0)
                del rows, gradient

            def score_group(
                preconditioned_group: Tensor = preconditioned,
            ) -> Iterator[Tuple[Tuple[Any, ...], Tensor]]:
                return self._iter_score_chunks(train_set, preconditioned_group, config, device)

            yield queries, counts, _ScoreDataset(score_group)

    def stream_influence_values_query_batched(
        self, dataset_to_evaluate: DatasetLike, train_set: DatasetLike,
        config: Optional[QueryBatchingConfig] = None, device: Optional[str] = None,
    ) -> Iterator[Tuple[Any, Iterator[Tuple[Any, Tensor]]]]:
        """
        Stream query-side influence scores grouped across query batches without caching training vectors.

        Preconditions up to ``config.query_gradient_accumulation_steps`` query batches at a time
        via ``ihvp_calculator.precondition_query_gradient`` and scans ``train_set`` once per
        group. Consume each ``score_stream`` completely before advancing to the next group.
        Requires an IHVP supporting query-side preconditioning (``ExactIHVP`` with a computed or
        symmetric/nearly symmetric Hessian, ``KfacIHVP``, or ``EkfacIHVP``) and a re-iterable
        ``train_set`` when more than one query group is produced.

        Parameters
        ----------
        dataset_to_evaluate
            Batched dataset of query samples to explain.
        train_set
            Batched training dataset to score against. Must be re-iterable if multiple query
            groups are emitted; otherwise raises ``TypeError``.
        config
            Optional ``QueryBatchingConfig`` controlling query batch grouping and training chunk
            partitioning. Defaults to ``QueryBatchingConfig(1, 1)``.
        device
            Optional target device string (e.g. ``"/CPU:0"`` or ``"cuda:0"``).

        Returns
        -------
        groups
            Iterator of ``(query_batches, score_stream)`` tuples. ``query_batches`` is a tuple
            of the grouped query batch tuples; ``score_stream`` is a single-pass iterator of
            ``(training_chunk, scores)`` pairs where ``scores`` has shape
            ``(queries_in_group, examples_in_chunk)``, rows follow query-batch order, and
            columns correspond to the paired ``training_chunk``.
        """
        config = self._query_config(config)
        return (
            (queries, iter(scores))
            for queries, _, scores in self._query_groups(dataset_to_evaluate, train_set, config, device)
        )

    def estimate_influence_values_query_batched(
        self, dataset_to_evaluate: DatasetLike, train_set: DatasetLike,
        config: Optional[QueryBatchingConfig] = None, device: Optional[str] = None,
    ) -> DatasetLike:
        """
        Return a lazy nested ``(query_batch, scores_dataset)`` view using query-side preconditioning.

        Supports single-batch query groups only (``config.query_gradient_accumulation_steps == 1``;
        larger values raise ``ValueError``). Iterating the returned outer or inner views again
        recomputes scores.

        Parameters
        ----------
        dataset_to_evaluate
            Batched dataset of query samples to explain.
        train_set
            Batched training dataset to score against (must be re-iterable when
            ``dataset_to_evaluate`` yields more than one batch).
        config
            Optional ``QueryBatchingConfig`` with ``query_gradient_accumulation_steps == 1``.
            Defaults to ``QueryBatchingConfig(1, 1)``.
        device
            Optional target device string.

        Returns
        -------
        influence_value_dataset
            Lazy iterable of ``(query_batch, scores_dataset)`` tuples, where iterating
            ``scores_dataset`` yields ``(training_chunk, scores)`` pairs with ``scores`` of
            shape ``(query_batch_size, examples_in_chunk)``.
        """
        config = self._query_config(config)
        if config.query_gradient_accumulation_steps != 1:
            raise ValueError(
                "The nested API supports one batch per query group; use "
                "stream_influence_values_query_batched or top_k for larger groups."
            )
        return _ScoreDataset(lambda: (
            (queries[0], scores)
            for queries, _, scores in self._query_groups(dataset_to_evaluate, train_set, config, device)
        ))

    def _save_query_output(self, dataset: DatasetLike, path: str, score_matrix: bool = False) -> None:
        if self._backend.framework == Framework.TENSORFLOW:
            tf = import_optional_module("tensorflow", extra="tensorflow")
            iterator = iter(dataset)
            first = next(iterator, None)
            if first is None:
                raise ValueError("Cannot infer the TensorFlow signature of an empty query result.")
            signature = tf.nest.map_structure(
                lambda x: tf.TensorSpec((None, *x.shape[1:]) if x.shape.rank else (), x.dtype), first,
            )
            if score_matrix:
                signature = signature[0], tf.TensorSpec((None, None), signature[1].dtype)
            dataset = tf.data.Dataset.from_generator(lambda: chain((first,), iterator), output_signature=signature)
        self._save_dataset(dataset, path)

    def estimate_influence_values_in_batches(
        self, dataset_to_evaluate: DatasetLike, train_set: DatasetLike,
        influence_vector_in_cache: Optional[CACHE] = None, load_influence_vector_path: Optional[str] = None,
        save_influence_vector_path: Optional[str] = None, save_influence_value_path: Optional[str] = None,
        device: Optional[str] = None, *,
        preconditioning_mode: Union[str, PreconditioningMode] = PreconditioningMode.TRAIN,
        query_batching_config: Optional[QueryBatchingConfig] = None,
    ) -> DatasetLike:
        """
        Estimate pairwise influence values in nested batches using train-side or query-side preconditioning.

        In default ``"train"`` mode, preconditions training examples and supports caching or
        saving training influence vectors. In ``"query"`` mode, preconditions single query
        batches (``query_gradient_accumulation_steps == 1``) and rejects train-vector caching
        or load/save paths with ``ValueError``; ``save_influence_value_path`` remains supported
        to persist per-query-batch score datasets for reuse without recomputation.

        Parameters
        ----------
        dataset_to_evaluate
            Batched dataset containing the query samples to evaluate.
        train_set
            Batched training dataset to score against.
        influence_vector_in_cache
            Train-side only. ``CACHE`` enum indicating whether to cache training influence
            vectors in memory (``CACHE.MEMORY``, default in train mode when ``None``), on disk
            (``CACHE.DISK``), or not at all (``CACHE.NO_CACHE``). Must be ``None`` in query
            mode.
        load_influence_vector_path
            Train-side only. Optional directory path to load previously saved training
            influence vectors (used with ``CACHE.DISK``). Must be ``None`` in query mode.
        save_influence_vector_path
            Train-side only. Optional directory path to save computed training influence
            vectors. Must be ``None`` in query mode.
        save_influence_value_path
            Optional directory path to persist computed score batches (``batch_000000``, ...).
            Supported in both modes; in query mode returns a reloaded view backed by the saved
            batches.
        device
            Optional target device string where the computation is executed.
        preconditioning_mode
            Keyword-only. ``"train"`` / ``PreconditioningMode.TRAIN`` (default) or ``"query"``
            / ``PreconditioningMode.QUERY``.
        query_batching_config
            Keyword-only. Optional ``QueryBatchingConfig`` for query mode (must have
            ``query_gradient_accumulation_steps == 1``). Must be ``None`` in train mode.

        Returns
        -------
        influence_value_dataset
            Nested dataset yielding ``(query_batch, scores_dataset)`` tuples, where
            ``scores_dataset`` yields ``(training_batch_or_chunk, scores)`` pairs.
        """
        if not self._query_mode(
            preconditioning_mode, query_batching_config, influence_vector_in_cache,
            load_influence_vector_path, save_influence_vector_path,
        ):
            return super().estimate_influence_values_in_batches(
                dataset_to_evaluate, train_set, influence_vector_in_cache or CACHE.MEMORY,
                load_influence_vector_path, save_influence_vector_path, save_influence_value_path, device,
            )
        scores = self.estimate_influence_values_query_batched(
            dataset_to_evaluate, train_set, query_batching_config, device,
        )
        if save_influence_value_path is not None:
            saved_batches: List[Tuple[Any, str]] = []
            for idx, (query_batch, batch_scores) in enumerate(scores):
                batch_path = f"{save_influence_value_path}/batch_{idx:06d}"
                self._save_query_output(batch_scores, batch_path, score_matrix=True)
                saved_batches.append((query_batch, batch_path))
            return _ScoreDataset(lambda: (
                (query_batch, self._load_dataset(batch_path))
                for query_batch, batch_path in saved_batches
            ))
        return scores

    def _gather_ranked_inputs(
        self,
        inputs: Any,
        previous: Any,
        indices: Tensor,
        width: int,
        prev_k: int,
        d_type: Optional[DType],
    ) -> Any:
        """Gather each input leaf from ``[new_chunk, *prior_winners_per_query]``."""
        backend = self._backend
        rows = indices
        if previous is not None and prev_k:
            # New chunk rows are shared across queries; prior winners sit in per-query blocks after them.
            offsets = backend.to_device(backend.arange(0, int(indices.shape[0]), dtype=indices.dtype), indices)
            rows = indices + backend.cast(indices >= width, indices.dtype) * (offsets[:, None] * prev_k)
        flat_rows = backend.reshape(rows, (-1,))

        def gather(current: Any, prior: Any) -> Any:
            if isinstance(current, dict):
                return {key: gather(current[key], None if prior is None else prior[key]) for key in current}
            if isinstance(current, (tuple, list)):
                priors = (None,) * len(current) if prior is None else prior
                return type(current)(gather(item, prev_item) for item, prev_item in zip(current, priors))

            values = backend.to_device(current, rows)
            if d_type is not None:
                values = backend.cast(values, d_type)
            shape = tuple(values.shape[1:])
            if prior is not None:
                values = backend.concat([values, backend.reshape(prior, (-1, *shape))], axis=0)
            selected = backend.gather_along_axis(values, flat_rows, axis=0)
            return backend.reshape(selected, (*rows.shape, *shape))

        return gather(inputs, previous)

    def _iter_query_top_k(
        self,
        dataset_to_evaluate: DatasetLike,
        train_set: DatasetLike,
        k: int,
        order: ORDER,
        d_type: Optional[DType],
        config: QueryBatchingConfig,
        device: Optional[str],
    ) -> Iterator[Tuple[Tuple[Any, ...], Tensor, Any]]:
        backend = self._backend
        for queries, counts, stream in self._query_groups(dataset_to_evaluate, train_set, config, device):
            n_queries = sum(counts)
            best_scores = samples = None
            for train_chunk, scores in stream:
                with self._device_context(device):
                    width = int(scores.shape[1])
                    prev_k = 0 if best_scores is None else int(best_scores.shape[1])
                    if d_type is not None:
                        scores = backend.cast(scores, d_type)
                    candidates = scores if best_scores is None else backend.concat([scores, best_scores], axis=1)
                    indices = backend.argsort(candidates, axis=1, descending=order == ORDER.DESCENDING)[:, :k]
                    samples = self._gather_ranked_inputs(train_chunk[0], samples, indices, width, prev_k, d_type)
                    best_scores = backend.gather_along_axis(candidates, indices, axis=1, batch_dims=1)
            if best_scores is None or not best_scores.shape[1]:
                raise ValueError("Query-side top_k requires a non-empty train_set.")
            start = 0
            for query, n_rows in zip(queries, counts):
                yield query, best_scores[start:start + n_rows], slice_batch(samples, start, start + n_rows, n_queries)
                start += n_rows

    def top_k(
        self, dataset_to_evaluate: DatasetLike, train_set: DatasetLike, k: int = 5,
        nearest_neighbors: Optional[BaseNearestNeighbors] = None, influence_vector_in_cache: Optional[CACHE] = None,
        load_influence_vector_ds_path: Optional[str] = None, save_influence_vector_ds_path: Optional[str] = None,
        save_top_k_ds_path: Optional[str] = None, order: ORDER = ORDER.DESCENDING,
        d_type: Optional[DType] = None, device: Optional[str] = None, *,
        preconditioning_mode: Union[str, PreconditioningMode] = PreconditioningMode.TRAIN,
        query_batching_config: Optional[QueryBatchingConfig] = None,
    ) -> DatasetLike:
        """
        Find the ``k`` highest- or lowest-scoring training examples for each query.

        In default ``"train"`` mode, preconditions training examples and queries a nearest-
        neighbor index. In ``"query"`` mode, groups queries according to
        ``query_batching_config`` during streaming, yields one tuple per original query batch,
        returns ``min(k, n_train)`` real training samples without padding, preserves nested
        input structures from the first training batch field, and rejects train-vector cache/
        path options or custom ``nearest_neighbors`` with ``ValueError``.

        Parameters
        ----------
        dataset_to_evaluate
            Batched dataset containing the query samples to explain.
        train_set
            Batched training dataset to search. Must be non-empty in query mode (empty
            training data raises ``ValueError``).
        k
            Positive integer number of training samples to retain per query. Defaults to ``5``.
            Non-positive integers and booleans raise ``ValueError`` in query mode.
        nearest_neighbors
            Train-side only. Optional custom ``BaseNearestNeighbors`` index (defaults to linear
            search in train mode). Must be ``None`` in query mode.
        influence_vector_in_cache
            Train-side only. ``CACHE`` enum controlling training influence vector caching
            (defaults to ``CACHE.MEMORY`` in train mode when ``None``). Must be ``None`` in
            query mode.
        load_influence_vector_ds_path
            Train-side only. Optional path to load saved training influence vectors. Must be
            ``None`` in query mode.
        save_influence_vector_ds_path
            Train-side only. Optional path to save computed training influence vectors. Must
            be ``None`` in query mode.
        save_top_k_ds_path
            Optional directory path to save the ranked results. Supported in both modes; in
            query mode saves and returns a reloaded dataset.
        order
            ``ORDER.DESCENDING`` (default, highest influence) or ``ORDER.ASCENDING`` (lowest
            influence).
        d_type
            Optional target dtype. In query mode, when ``None`` each ranked input leaf retains
            its original dtype; when set, casts both returned scores and ranked input leaves.
        device
            Optional target device string where the computation is executed.
        preconditioning_mode
            Keyword-only. ``"train"`` / ``PreconditioningMode.TRAIN`` (default) or ``"query"``
            / ``PreconditioningMode.QUERY``.
        query_batching_config
            Keyword-only. Optional ``QueryBatchingConfig`` for query mode. Must be ``None`` in
            train mode.

        Returns
        -------
        top_k_dataset
            Dataset yielding ``(query_batch, scores, ranked_inputs)`` per original query batch.
            In query mode, ``scores`` has shape ``(batch_size, min(k, n_train))`` and each
            leaf of ``ranked_inputs`` starts with ``(batch_size, min(k, n_train), ...)``.
        """
        if not self._query_mode(
            preconditioning_mode, query_batching_config, influence_vector_in_cache,
            load_influence_vector_ds_path, save_influence_vector_ds_path, nearest_neighbors,
        ):
            return super().top_k(
                dataset_to_evaluate, train_set, k, nearest_neighbors, influence_vector_in_cache or CACHE.MEMORY,
                load_influence_vector_ds_path, save_influence_vector_ds_path, save_top_k_ds_path, order, d_type, device,
            )
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")
        if order not in (ORDER.ASCENDING, ORDER.DESCENDING):
            raise ValueError("order must be ORDER.ASCENDING or ORDER.DESCENDING.")
        config = self._query_config(query_batching_config)
        ranks = _ScoreDataset(lambda: self._iter_query_top_k(
            dataset_to_evaluate, train_set, k, order, d_type, config, device,
        ))
        if save_top_k_ds_path is not None:
            self._save_query_output(ranks, save_top_k_ds_path)
            return self._load_dataset(save_top_k_ds_path)
        return ranks

    def bottom_k(self, dataset_to_evaluate: DatasetLike, train_set: DatasetLike, k: int = 5, **kwargs) -> DatasetLike:
        """
        Return the ``k`` least influential (most negatively influential) training examples per query.

        Forwards directly to ``top_k(..., order=ORDER.ASCENDING, **kwargs)`` so results are
        ordered ascending by influence score and all ``top_k`` keyword options (including
        ``preconditioning_mode``, ``query_batching_config``, ``save_top_k_ds_path``,
        ``d_type``, and ``device``) are supported.

        Parameters
        ----------
        dataset_to_evaluate
            Batched dataset containing the query samples to explain.
        train_set
            Batched training dataset to search.
        k
            Positive integer number of lowest-scoring training samples to retain per query.
            Defaults to ``5``.
        kwargs
            Additional keyword arguments forwarded to ``top_k`` (do not pass ``order``).

        Returns
        -------
        bottom_k_dataset
            Dataset yielding ``(query_batch, scores, ranked_inputs)`` ordered ascending by
            influence score.
        """
        return self.top_k(dataset_to_evaluate, train_set, k, order=ORDER.ASCENDING, **kwargs)

    def compute_influence_vector_group(
            self,
            group: DatasetLike
    ) -> Tensor:
        """
        Computes the influence function vector -- an estimation of the weights difference when
        removing the points -- of the whole group of points.

        Parameters
        ----------
        group
            A batched dataset containing the group of points of which we wish to compute the
            influence of removal.

        Returns
        -------
        influence_group
            A tensor containing one vector for the whole group.
        """
        self._backend.assert_batched_dataset(group)

        ihvp_ds = self.ihvp_calculator.compute_ihvp(group)
        reduced_ihvp = self._reduce_ihvp_batches(ihvp_ds, keepdims=True)

        reduced_ihvp = self._normalize_if_needed(reduced_ihvp)

        influence_group = self._backend.reshape(reduced_ihvp, (1, -1))

        return influence_group

    def estimate_influence_values_group(
            self,
            group_train: DatasetLike,
            group_to_evaluate: Optional[DatasetLike] = None
    ) -> Tensor:
        """
        Computes Cook's distance of the whole group of points provided, giving measure of the
        influence that the group carries on the model's weights.

        The dataset_train contains the points we will be removing and dataset_to_evaluate,
        those with respect to whom we will be measuring the influence. As we will be performing
        the same operation in batches, we consider that each point from one dataset corresponds
        to one from the other. As such, both datasets must contain the same amount of points.
        In case the group_to_evaluate is not given, use by default the
        group_to_train: compute the self influence of the group.


        Parameters
        ----------
        group_train
            A batched dataset containing the group of points we wish to remove.
        group_to_evaluate
            A batched dataset containing the group of points with respect to whom we wish to
            measure the influence of removing the training points.

        Returns
        -------
        influence_values_group
            A tensor containing one influence value for the whole group.
        """
        if group_to_evaluate is None:
            # default to self influence
            group_to_evaluate = group_train

        ds_size = self.assert_compatible_datasets(group_train, group_to_evaluate)

        # Compute reduced gradients
        jacobian = self.model.batch_jacobian(group_to_evaluate)
        reduced_grads = self._backend.reduce_sum(
            self._backend.reshape(jacobian, (ds_size, -1)),
            axis=0, keepdims=True
        )

        # Compute and reduce IHVP
        ihvp_ds = self.ihvp_calculator.compute_ihvp(group_train)
        reduced_ihvp = self._reduce_ihvp_batches(ihvp_ds, keepdims=True)

        reduced_ihvp = self._normalize_if_needed(reduced_ihvp)

        influence_values_group = self._backend.matmul(reduced_grads, reduced_ihvp)

        return influence_values_group
