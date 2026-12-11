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
import os
import weakref
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union, cast

import numpy as np

from .base_group_influence import BaseGroupInfluenceCalculator

from ..common import InfluenceModel
from ..common import BaseInfluenceCalculator
from ..common import InverseHessianVectorProduct, InverseHessianVectorProductFactory, IHVPCalculator
from ..common.query_batching import (
    LowRankGradient,
    LowRankModuleValue,
    QueryBatchingConfig,
    make_module_partitions,
    concat_query_representations,
)

from .._optional_imports import import_optional_module
from ..types import DatasetLike, Tensor
from ..utils.partitioning import cleanup_partition_dir, make_partition_dir
from ..utils.sorted_dict import BatchSort, ORDER


class _ReiterableStream:
    """Lightweight re-iterable wrapper around a generator factory (PyTorch streaming)."""

    def __init__(self, factory: Callable[[], Iterator[Any]]):
        self._factory = factory

    def __iter__(self) -> Iterator[Any]:
        return self._factory()


class _GroupedScoreBacking:
    """Single-scan backing store for nested multi-query-batch views.

    Arbitrary or repeated iteration of multiple per-query-batch ``scores_ds``
    views after a single scan of ``train_set`` requires storing the group's
    ``(train_batch, group_scores)`` pairs. This helper makes that storage
    explicit: either in-memory (``"memory"``) or disk-backed per-batch ``.npz``
    files (``"disk"``) with O(1) training-batch RAM.
    """

    def __init__(
        self,
        producer: Callable[[], Iterator[Tuple[Tuple[Tensor, ...], Tensor]]],
        backend: Any,
        storage_mode: str = "memory",
        storage_dir: Optional[str] = None,
    ):
        self._producer = producer
        self._backend = backend
        self._storage_mode = storage_mode
        self._storage_dir = storage_dir
        self._populated = False
        self._memory_entries: List[Tuple[Tuple[Tensor, ...], Tensor]] = []
        self._disk_dir: Optional[str] = None
        self._disk_files: List[str] = []
        self._train_dtypes: List[Any] = []
        self._train_refs: List[Any] = []
        self._score_dtype: Any = None
        self._score_ref: Any = None
        self._finalizer: Optional[weakref.finalize] = None

    def _populate(self) -> None:
        if self._populated:
            return
        if self._storage_mode == "memory":
            memory_entries = list(self._producer())
            self._memory_entries = memory_entries
            self._populated = True
            return

        disk_dir = make_partition_dir("query_scores", base_dir=self._storage_dir)
        local_files: List[str] = []
        local_train_dtypes: List[Any] = []
        local_train_refs: List[Any] = []
        local_score_dtype: Any = None
        local_score_ref: Any = None

        try:
            for batch_idx, (train_batch, scores) in enumerate(self._producer()):
                if batch_idx == 0:
                    local_train_dtypes = [self._backend.get_dtype(t) for t in train_batch]
                    local_train_refs = [
                        t.device if hasattr(t, "device") else None for t in train_batch
                    ]
                    local_score_dtype = self._backend.get_dtype(scores)
                    local_score_ref = scores.device if hasattr(scores, "device") else None

                payload: Dict[str, np.ndarray] = {
                    "n_train_tensors": np.asarray([len(train_batch)], dtype=np.int64),
                    "scores": np.asarray(self._backend.to_numpy(scores)),
                }
                for t_idx, tensor in enumerate(train_batch):
                    payload[f"train_{t_idx}"] = np.asarray(self._backend.to_numpy(tensor))

                file_path = os.path.join(disk_dir, f"batch_{batch_idx:06d}.npz")
                np.savez(file_path, **cast(Dict[str, Any], payload))
                local_files.append(file_path)
        except Exception:
            cleanup_partition_dir(disk_dir, False)
            raise

        self._disk_dir = disk_dir
        self._disk_files = local_files
        self._train_dtypes = local_train_dtypes
        self._train_refs = local_train_refs
        self._score_dtype = local_score_dtype
        self._score_ref = local_score_ref
        self._finalizer = weakref.finalize(self, cleanup_partition_dir, disk_dir, False)
        self._populated = True

    def _restore_tensor(self, array: np.ndarray, dtype: Any, device: Any) -> Any:
        tensor = self._backend.convert_to_tensor(array, dtype=dtype)
        if device is not None and self._backend.framework.value == "pytorch":
            tensor = tensor.to(device=device)
        return tensor

    def iter_slice(self, row_start: int, row_end: int) -> Iterator[Tuple[Tuple[Tensor, ...], Tensor]]:
        """Yield ``(train_batch, scores[row_start:row_end])`` from the single-scan backing store."""
        self._populate()
        if self._storage_mode == "memory":
            for train_batch, scores in self._memory_entries:
                yield train_batch, scores[row_start:row_end]
            return

        for file_path in self._disk_files:
            with np.load(file_path, allow_pickle=False) as archive:
                n_train_tensors = int(np.asarray(archive["n_train_tensors"]).reshape(-1)[0])
                train_batch = tuple(
                    self._restore_tensor(
                        np.asarray(archive[f"train_{t_idx}"]),
                        self._train_dtypes[t_idx],
                        self._train_refs[t_idx],
                    )
                    for t_idx in range(n_train_tensors)
                )
                scores_arr = np.asarray(archive["scores"])[row_start:row_end]
                scores = self._restore_tensor(scores_arr, self._score_dtype, self._score_ref)
            yield train_batch, scores

    def close(self) -> None:
        """Explicitly release any temporary disk-backed score files."""
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()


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
        Either a string containing the IHVP method ('exact' or 'cgd'), an
        IHVPCalculator object, an InverseHessianVectorProductFactory object,
        or an InverseHessianVectorProduct object.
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
            ihvp_calculator: Union[
                str,
                InverseHessianVectorProduct,
                InverseHessianVectorProductFactory,
                IHVPCalculator,
            ] = 'exact',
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

        self.normalize: bool = normalize

    def _apply_zero_safe_normalization(self, values: Tensor, norms: Tensor) -> Tensor:
        """Divide columns of *values* by *norms*, returning exact 0 wherever norm == 0.

        Shared zero-safe RelatIF normalization policy for train-side vectors
        ``(nb_params, n_train)`` and query-side score matrices ``(n_query, n_train)``.
        Whenever ``norm > 0``, divides by the exact ``norm`` without clamping;
        whenever ``norm == 0``, explicitly returns ``0`` without producing ``NaN``.
        """
        backend = self._backend
        value_dtype = backend.get_dtype(values)
        norms_cast = backend.to_device(backend.cast(norms, value_dtype), reference=values)
        zeros = backend.zeros_like(norms_cast)
        ones = backend.ones_like(norms_cast)
        nonzero_mask = backend.cast(norms_cast > zeros, value_dtype)
        safe_norms = norms_cast * nonzero_mask + (ones - nonzero_mask)
        if backend.tensor_ndim(values) > backend.tensor_ndim(norms_cast):
            safe_norms = backend.expand_dims(safe_norms, axis=0)
            nonzero_mask = backend.expand_dims(nonzero_mask, axis=0)
        return (values / safe_norms) * nonzero_mask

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
            norms = self._backend.norm(v, axis=0)
            v = self._apply_zero_safe_normalization(v, norms)
        return v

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
        Convert one evaluation batch to per-sample gradients for scoring.

        Parameters
        ----------
        samples
            A single batch of samples to evaluate.

        Returns
        -------
        sample_evaluate_grads
            Tensor of shape ``(batch_size, nb_params)`` containing the
            per-sample Jacobian of the loss with respect to the watched
            weights.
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
        Estimate influence scores from preprocessed query gradients and influence vectors.

        Parameters
        ----------
        preproc_test_sample
            Tensor of shape ``(n_query, nb_params)`` containing the
            preprocessed representation of the query batch.
        influence_vector
            Tensor of shape ``(n_train, nb_params)`` containing one influence
            vector per training sample.

        Returns
        -------
        influence_values
            Tensor of shape ``(n_query, n_train)`` whose ``(i, j)`` entry is
            the influence score of training sample ``j`` on query sample ``i``.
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

    # ------------------------------------------------------------------
    # Query-batched (query-side preconditioning) computation
    # ------------------------------------------------------------------

    def _validate_query_batched_config(
            self,
            config: Optional[QueryBatchingConfig],
    ) -> QueryBatchingConfig:
        """Validate and normalize query-batching configuration."""
        if not self.ihvp_calculator.supports_query_preconditioning:
            raise ValueError(
                f"The IHVP calculator {type(self.ihvp_calculator).__name__} does not "
                "support query-side preconditioning. Use ExactIHVP, KfacIHVP, or EkfacIHVP."
            )
        if config is None:
            config = QueryBatchingConfig()
        config.validate()
        return config

    @staticmethod
    def _as_query_batch(batch: Union[Tensor, Tuple[Tensor, ...], List[Tensor]]) -> Tuple[Tensor, ...]:
        """Normalize dataset elements to a tuple of tensors."""
        if isinstance(batch, (list, tuple)):
            return tuple(batch)
        return (batch,)

    def _slice_batch_rows(self, batch: Tuple[Tensor, ...], start: int, end: int) -> Tuple[Tensor, ...]:
        """Slice one contiguous row range from a batched sample tuple."""
        return tuple(tensor[start:end] for tensor in batch)

    def _split_batch_rows(
            self,
            batch: Tuple[Tensor, ...],
            num_partitions: int,
    ) -> List[Tuple[Tensor, ...]]:
        """Split a training batch into contiguous row partitions."""
        if num_partitions <= 1:
            return [batch]

        batch_size = batch[0].shape[0]
        if batch_size is None:
            runtime_batch_size = self._backend.get_batch_size(batch[0])
            try:
                batch_size = int(runtime_batch_size)
            except TypeError as exc:
                raise ValueError(
                    "score_data_partitions requires a statically known batch dimension."
                ) from exc

        if batch_size <= 1:
            return [batch]

        partition_size = max(1, (batch_size + num_partitions - 1) // num_partitions)
        return [
            self._slice_batch_rows(batch, start, min(batch_size, start + partition_size))
            for start in range(0, batch_size, partition_size)
        ]

    def _factorize_module_batch(
            self,
            module_tensor: Tensor,
            rank: int,
            svd_dtype: Optional[Any] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Factorize one per-module query tensor batch into low-rank factors in the scoring dtype."""
        backend = self._backend
        scoring_dtype = backend.get_dtype(module_tensor)
        work_tensor = backend.cast(module_tensor, svd_dtype) if svd_dtype is not None else module_tensor

        batch_size = int(backend.get_batch_size(work_tensor))
        shape = backend.tensor_shape(work_tensor)
        rows = int(shape[1])
        cols = int(shape[2])
        effective_rank = min(rank, rows, cols)

        left_parts = []
        right_parts = []
        for query_idx in range(batch_size):
            matrix = work_tensor[query_idx]
            u, s, vh = backend.svd_lowrank(matrix, effective_rank)
            left_parts.append(u * backend.expand_dims(s, axis=0))
            right_parts.append(vh)

        left = backend.stack(left_parts, axis=0)
        right = backend.stack(right_parts, axis=0)
        if svd_dtype is not None:
            left = backend.cast(left, scoring_dtype)
            right = backend.cast(right, scoring_dtype)
        return left, right

    def _compress_gradient_flat(
            self,
            grads: Tensor,
            rank: int,
            svd_dtype: Optional[Any] = None,
    ) -> LowRankGradient:
        """
        Compress a flat gradient batch using a global low-rank SVD.

        The gradient matrix of shape ``(batch, nb_params)`` is first
        transposed to ``(nb_params, batch)`` so the SVD is over samples.
        If *svd_dtype* is set, factorization runs in that dtype and the
        resulting factors are cast back to the original scoring dtype.
        """
        backend = self._backend
        scoring_dtype = backend.get_dtype(grads)
        work_grads = backend.cast(grads, svd_dtype) if svd_dtype is not None else grads

        grads_t = backend.transpose(work_grads)  # (nb_params, batch)
        grads_t_shape = backend.tensor_shape(grads_t)
        effective_rank = min(rank, int(grads_t_shape[0]), int(grads_t_shape[1]))
        u, s, vh = backend.svd_lowrank(grads_t, effective_rank)
        left = backend.expand_dims(u, axis=0)   # (1, nb_params, rank)
        s_diag = backend.expand_dims(backend.expand_dims(s, axis=0), axis=0)  # (1, 1, rank)
        left_scaled = left * s_diag  # (1, nb_params, rank)
        right = backend.expand_dims(vh, axis=0)  # (1, rank, batch)
        if svd_dtype is not None:
            left_scaled = backend.cast(left_scaled, scoring_dtype)
            right = backend.cast(right, scoring_dtype)
        return LowRankGradient({-1: (left_scaled, right)}, is_global=True)

    def _compress_gradient_per_module(
            self,
            preconditioned_modules: Dict[int, Tensor],
            rank: int,
            svd_dtype: Optional[Any] = None,
    ) -> LowRankGradient:
        """
        Compress per-module preconditioned gradients using low-rank SVD.

        Each module tensor has shape ``(batch, rows, cols)`` and is factorized
        independently per query sample into ``(left, right)`` factors cast back
        to the module's scoring dtype.
        """
        module_values: Dict[int, LowRankModuleValue] = {}
        for layer_idx, module_tensor in preconditioned_modules.items():
            module_values[layer_idx] = self._factorize_module_batch(
                module_tensor,
                rank,
                svd_dtype=svd_dtype,
            )
        return LowRankGradient(module_values, is_global=False)

    def _precondition_query_batch(
            self,
            query_batch: Tuple[Tensor, ...],
            config: QueryBatchingConfig,
    ) -> Union[Tensor, LowRankGradient]:
        """
        Compute the IHVP-preconditioned representation of a query batch.

        Applies the IHVP exactly once per query batch: uses per-module direct
        solving when per-module low-rank compression is active, and flat
        preconditioning otherwise.
        """
        backend = self._backend
        query_grads = backend.reshape(
            self.model.batch_jacobian_tensor(query_batch),
            (backend.get_batch_size(query_batch[0]), -1),
        )

        rank = config.query_gradient_low_rank
        has_per_module = hasattr(self.ihvp_calculator, "precondition_gradient_per_module")
        if rank is not None and has_per_module and self.ihvp_calculator.supports_query_preconditioning:
            per_module = cast(Any, self.ihvp_calculator).precondition_gradient_per_module(query_grads)
            return self._compress_gradient_per_module(
                per_module,
                rank,
                svd_dtype=config.query_gradient_svd_dtype,
            )

        if self.ihvp_calculator.supports_query_preconditioning:
            preconditioned = backend.transpose(
                self.ihvp_calculator.precondition_gradient(query_grads)
            )  # (batch, nb_params)
        else:
            preconditioned = query_grads

        if rank is None:
            return preconditioned

        return self._compress_gradient_flat(
            preconditioned,
            rank,
            svd_dtype=config.query_gradient_svd_dtype,
        )

    def _accumulate_module_ihvp_sq_norms(
            self,
            preconditioned_modules: Dict[int, Tensor],
            sq_norm_sum: Optional[Tensor],
    ) -> Optional[Tensor]:
        """Accumulate squared L2 norms across disjoint preconditioned layer blocks."""
        backend = self._backend
        for block in preconditioned_modules.values():
            batch_size = backend.get_batch_size(block)
            flat_block = backend.reshape(block, (batch_size, -1))
            block_sq = backend.reduce_sum(backend.multiply(flat_block, flat_block), axis=1)
            sq_norm_sum = block_sq if sq_norm_sum is None else (sq_norm_sum + block_sq)
        return sq_norm_sum

    def _compute_train_ihvp_norms_from_grads(
            self,
            train_grads: Tensor,
            score_dtype: Any,
            module_tensors: Optional[Dict[int, Tensor]] = None,
    ) -> Tensor:
        """Compute exact train-side RelatIF norms reusing already-computed training gradients."""
        backend = self._backend
        if module_tensors is not None and hasattr(self.ihvp_calculator, "precondition_module_gradients"):
            precond_modules = cast(Any, self.ihvp_calculator).precondition_module_gradients(module_tensors)
            sq_norm_sum = self._accumulate_module_ihvp_sq_norms(precond_modules, None)
            if sq_norm_sum is None:
                batch_size = backend.get_batch_size(train_grads)
                return backend.to_device(backend.zeros((batch_size,), dtype=score_dtype), reference=train_grads)
            return backend.cast(backend.sqrt(sq_norm_sum), score_dtype)

        if hasattr(self.ihvp_calculator, "precondition_gradient_per_module"):
            precond_modules = cast(Any, self.ihvp_calculator).precondition_gradient_per_module(train_grads)
            sq_norm_sum = self._accumulate_module_ihvp_sq_norms(precond_modules, None)
            if sq_norm_sum is None:
                batch_size = backend.get_batch_size(train_grads)
                return backend.to_device(backend.zeros((batch_size,), dtype=score_dtype), reference=train_grads)
            return backend.cast(backend.sqrt(sq_norm_sum), score_dtype)

        train_ihvp = self.ihvp_calculator.precondition_gradient(train_grads)
        norms = backend.norm(train_ihvp, axis=0)
        return backend.cast(norms, score_dtype)

    def _compute_partition_module_tensors(
            self,
            train_batch: Tuple[Tensor, ...],
            layer_infos: Sequence[Any],
    ) -> Dict[int, Tensor]:
        """Compute per-sample training gradients ONLY for the watched parameters in *layer_infos*.

        This bounds peak Jacobian memory to ``(batch, partition_params)`` instead
        of materializing the full ``(batch, nb_params)`` Jacobian.
        """
        backend = self._backend
        partition_weights: List[Any] = []
        local_spans: List[Tuple[Any, int, int, Optional[int], Optional[int]]] = []
        offset = 0

        for info in layer_infos:
            weight, bias = backend.get_layer_weight_and_bias(info.layer)
            w_size = info.n_in * info.n_out
            partition_weights.append(weight)
            w_start, w_end = offset, offset + w_size
            offset = w_end

            b_start: Optional[int] = None
            b_end: Optional[int] = None
            if info.has_bias:
                if bias is None:
                    raise ValueError(f"Layer '{info.layer_name}' marked has_bias=True but bias is None.")
                partition_weights.append(bias)
                b_start, b_end = offset, offset + info.n_out
                offset = b_end

            local_spans.append((info, w_start, w_end, b_start, b_end))

        if not partition_weights:
            return {}

        model_inp, y_true, sample_weight = self.model.process_batch_for_loss_fn(train_batch)
        part_grads = backend.compute_jacobian(
            self.model.model,
            partition_weights,
            self.model.loss_function,
            model_inp,
            y_true,
            sample_weight,
        )
        batch_size = backend.get_batch_size(part_grads)
        part_grads = backend.reshape(part_grads, (batch_size, -1))

        module_tensors: Dict[int, Tensor] = {}
        is_tf = backend.framework.value == "tensorflow"
        for info, w_start, w_end, b_start, b_end in local_spans:
            w_slice = part_grads[:, w_start:w_end]
            if is_tf:
                mat = backend.reshape(w_slice, (batch_size, info.n_in, info.n_out))
                if b_start is not None and b_end is not None:
                    b_row = backend.reshape(part_grads[:, b_start:b_end], (batch_size, 1, info.n_out))
                    mat = backend.concat([mat, b_row], axis=1)
            else:
                mat = backend.reshape(w_slice, (batch_size, info.n_out, info.n_in))
                if b_start is not None and b_end is not None:
                    b_col = backend.reshape(part_grads[:, b_start:b_end], (batch_size, info.n_out, 1))
                    mat = backend.concat([mat, b_col], axis=2)
            module_tensors[info.layer_idx] = mat

        return module_tensors

    def _merge_query_representations(
            self,
            query_reps: List[Union[Tensor, LowRankGradient]],
    ) -> Union[Tensor, LowRankGradient]:
        """
        Merge accumulated query representations.

        Per-module low-rank representations concatenate directly. Global
        low-rank representations are converted back to dense query vectors
        before concatenation because their factors are batch-local.
        """
        backend = self._backend
        first = query_reps[0]
        if not isinstance(first, LowRankGradient):
            return backend.concat([cast(Tensor, rep) for rep in query_reps], axis=0)

        if first.is_global and len(query_reps) > 1:
            dense_query_reps = []
            for query_rep in query_reps:
                if not isinstance(query_rep, LowRankGradient):
                    raise ValueError("Expected LowRankGradient entries when merging global low-rank batches.")
                value = query_rep.module_values[-1]
                if not isinstance(value, tuple):
                    raise ValueError("Global LowRankGradient must store a (left, right) tuple.")
                left, right = value
                left_sq = backend.squeeze(left, axis=0)
                right_sq = backend.squeeze(right, axis=0)
                dense_query_reps.append(backend.transpose(backend.matmul(left_sq, right_sq)))
            return backend.concat(dense_query_reps, axis=0)

        return concat_query_representations(query_reps, backend)

    def _compute_scores_for_train_partition(
            self,
            query_rep: Union[Tensor, LowRankGradient],
            train_partition: Tuple[Tensor, ...],
            config: QueryBatchingConfig,
    ) -> Tensor:
        """Compute (optionally RelatIF-normalized) scores for one training row partition.

        Guarantees at most one gradient evaluation per training sample (or one
        per module partition when ``score_module_partitions > 1``), reusing
        training gradients for both scoring and RelatIF normalization.
        """
        backend = self._backend

        # Partition-first path: avoid allocating full (batch, nb_params) Jacobian
        if (
            isinstance(query_rep, LowRankGradient)
            and not query_rep.is_global
            and config.score_module_partitions > 1
        ):
            if not hasattr(self.ihvp_calculator, "layer_map"):
                raise ValueError(
                    "score_module_partitions requires an IHVP calculator with a layer_map."
                )

            all_layer_infos = self.ihvp_calculator.layer_map.layers_info  # type: ignore[union-attr]
            layer_partitions = make_module_partitions(all_layer_infos, config.score_module_partitions)

            scores: Optional[Tensor] = None
            sq_norm_sum: Optional[Tensor] = None
            has_module_precond = hasattr(self.ihvp_calculator, "precondition_module_gradients")

            for layer_infos in layer_partitions:
                active_infos = [
                    info for info in layer_infos
                    if info.layer_idx in query_rep.module_values or self.normalize
                ]
                if not active_infos:
                    continue

                train_subset = self._compute_partition_module_tensors(train_partition, active_infos)
                query_subset = {
                    info.layer_idx: query_rep.module_values[info.layer_idx]
                    for info in active_infos
                    if info.layer_idx in query_rep.module_values and info.layer_idx in train_subset
                }
                if query_subset:
                    score_train_subset = {idx: train_subset[idx] for idx in query_subset}
                    partition_scores = LowRankGradient(query_subset, is_global=False).dot_with_modules(
                        score_train_subset,
                        backend,
                    )
                    scores = partition_scores if scores is None else (scores + partition_scores)

                if self.normalize:
                    if not has_module_precond:
                        raise ValueError(
                            "Normalized module-partitioned scoring requires an IHVP calculator "
                            "implementing precondition_module_gradients()."
                        )
                    precond_subset = cast(Any, self.ihvp_calculator).precondition_module_gradients(train_subset)
                    sq_norm_sum = self._accumulate_module_ihvp_sq_norms(precond_subset, sq_norm_sum)

            if scores is None:
                raise ValueError("Query representation contains no compatible module values.")

            if self.normalize:
                score_dtype = backend.get_dtype(scores)
                if sq_norm_sum is None:
                    n_train = backend.get_batch_size(train_partition[0])
                    norms = backend.to_device(backend.zeros((n_train,), dtype=score_dtype), reference=scores)
                else:
                    norms = backend.cast(backend.sqrt(sq_norm_sum), score_dtype)
                scores = self._apply_zero_safe_normalization(scores, norms)
            return scores

        # Single-pass training Jacobian shared across scoring and RelatIF normalization
        train_grads = backend.reshape(
            self.model.batch_jacobian_tensor(train_partition),
            (backend.get_batch_size(train_partition[0]), -1),
        )
        module_tensors: Optional[Dict[int, Tensor]] = None

        if isinstance(query_rep, LowRankGradient):
            if query_rep.is_global:
                scores = query_rep.dot_with_modules({-1: train_grads}, backend)
            else:
                if not hasattr(self.ihvp_calculator, "reshape_gradient_per_module"):
                    raise ValueError(
                        "Per-module query batching requires an IHVP calculator with "
                        "reshape_gradient_per_module()."
                    )
                module_tensors = cast(
                    Any, self.ihvp_calculator
                ).reshape_gradient_per_module(train_grads)
                scored_modules = {
                    layer_idx: module_tensor
                    for layer_idx, module_tensor in module_tensors.items()
                    if layer_idx in query_rep.module_values
                }
                scores = query_rep.dot_with_modules(scored_modules, backend)
        else:
            scores = backend.matmul(query_rep, backend.transpose(train_grads))

        if self.normalize:
            norms = self._compute_train_ihvp_norms_from_grads(
                train_grads,
                score_dtype=backend.get_dtype(scores),
                module_tensors=module_tensors,
            )
            scores = self._apply_zero_safe_normalization(scores, norms)

        return scores

    def _compute_partial_scores(
            self,
            query_rep: Union[Tensor, LowRankGradient],
            train_batch: Tuple[Tensor, ...],
            config: QueryBatchingConfig,
    ) -> Tensor:
        """
        Compute influence scores between a query representation and one training batch.

        Returns
        -------
        scores
            Tensor of shape ``(n_query, n_train)`` with influence scores.
        """
        backend = self._backend
        train_partitions = self._split_batch_rows(train_batch, config.score_data_partitions)
        partition_scores = [
            self._compute_scores_for_train_partition(query_rep, train_partition, config)
            for train_partition in train_partitions
        ]

        if len(partition_scores) == 1:
            return partition_scores[0]
        return backend.concat(partition_scores, axis=1)

    def _iter_query_groups(
            self,
            dataset_to_evaluate: DatasetLike,
            config: QueryBatchingConfig,
    ) -> Iterator[Tuple[List[Tuple[Tensor, ...]], Union[Tensor, LowRankGradient]]]:
        """Yield one accumulated ``(query_batches, merged_rep)`` group at a time."""
        query_reps: List[Union[Tensor, LowRankGradient]] = []
        query_batches: List[Tuple[Tensor, ...]] = []

        for query_batch_raw in dataset_to_evaluate:
            query_batch = self._as_query_batch(query_batch_raw)
            query_reps.append(self._precondition_query_batch(query_batch, config))
            query_batches.append(query_batch)

            if len(query_batches) < config.query_gradient_accumulation_steps:
                continue

            merged_rep = self._merge_query_representations(query_reps)
            yield query_batches, merged_rep
            query_reps = []
            query_batches = []

        if query_reps:
            merged_rep = self._merge_query_representations(query_reps)
            yield query_batches, merged_rep

    def _iter_group_train_scores(
            self,
            merged_rep: Union[Tensor, LowRankGradient],
            train_set: DatasetLike,
            config: QueryBatchingConfig,
    ) -> Iterator[Tuple[Tuple[Tensor, ...], Tensor]]:
        """Stream ``(train_batch, group_scores)`` one training batch at a time."""
        for train_batch_raw in train_set:
            train_batch = self._as_query_batch(train_batch_raw)
            yield train_batch, self._compute_partial_scores(merged_rep, train_batch, config)

    def stream_influence_values_query_batched(
            self,
            dataset_to_evaluate: DatasetLike,
            train_set: DatasetLike,
            config: Optional[QueryBatchingConfig] = None,
            device: Optional[str] = None,
    ) -> Iterator[Tuple[List[Tuple[Tensor, ...]], Tuple[Tensor, ...], Tensor]]:
        """Stream influence scores by accumulated query group and training batch.

        This is the bounded-memory streaming API: only one accumulated query
        group and one training batch of scores are retained at a time. Each
        yielded tuple pairs the exact ``train_batch`` with its score matrix
        (preserving sample alignment even when ``train_set`` shuffles).

        Parameters
        ----------
        dataset_to_evaluate
            A batched dataset of test/query samples.
        train_set
            A batched dataset of training samples.
        config
            Optional :class:`QueryBatchingConfig`.
        device
            Optional device hint (reserved for API parity).

        Yields
        ------
        query_batches
            List of original query batches forming the active accumulated group.
        train_batch
            The current training batch tuple.
        scores
            Score tensor of shape ``(sum(n_query_in_group), n_train_batch)``.
        """
        _ = device
        config = self._validate_query_batched_config(config)

        for query_batches, merged_rep in self._iter_query_groups(dataset_to_evaluate, config):
            for train_batch, scores in self._iter_group_train_scores(merged_rep, train_set, config):
                yield query_batches, train_batch, scores

    def _tensorflow_train_batch_signature(self, train_set: DatasetLike) -> Any:
        """Build a TensorFlow TensorSpec tuple for *train_set* with flexible batch axis 0."""
        tf = import_optional_module("tensorflow", extra="tensorflow")

        def _relax_spec(spec: Any) -> Any:
            if isinstance(spec, tf.TensorSpec):
                shape = tuple(spec.shape)
                if shape:
                    shape = (None,) + shape[1:]
                return tf.TensorSpec(shape=shape, dtype=spec.dtype)
            if isinstance(spec, (list, tuple)):
                return tuple(_relax_spec(s) for s in spec)
            return self._tensorflow_signature_from_value(spec)

        if hasattr(train_set, "element_spec"):
            elt_spec = train_set.element_spec
            if isinstance(elt_spec, (list, tuple)):
                return tuple(_relax_spec(s) for s in elt_spec)
            return (_relax_spec(elt_spec),)

        for batch_raw in train_set:
            train_batch = self._as_query_batch(batch_raw)
            return self._tensorflow_signature_from_value(train_batch)

        raise ValueError("Could not infer TensorFlow element signature from empty train_set.")

    def _wrap_score_stream(
            self,
            stream_factory: Callable[[], Iterator[Tuple[Tuple[Tensor, ...], Tensor]]],
            train_set: DatasetLike,
            score_dtype: Any,
    ) -> DatasetLike:
        """Wrap a ``(train_batch, scores)`` generator factory as a backend dataset."""
        if self._backend.framework.value != "tensorflow":
            return _ReiterableStream(stream_factory)

        tf = import_optional_module("tensorflow", extra="tensorflow")
        train_spec = self._tensorflow_train_batch_signature(train_set)
        # Scores have shape (n_query, n_train_batch): BOTH axes can vary on tail batches.
        scores_spec = tf.TensorSpec(shape=(None, None), dtype=score_dtype)
        return tf.data.Dataset.from_generator(
            stream_factory,
            output_signature=(train_spec, scores_spec),
        )

    def _build_query_score_outputs(
            self,
            query_batches: List[Tuple[Tensor, ...]],
            merged_rep: Union[Tensor, LowRankGradient],
            train_set: DatasetLike,
            config: QueryBatchingConfig,
            device: Optional[str] = None,
    ) -> List[Tuple[Tuple[Tensor, ...], DatasetLike]]:
        """Build per-original-query-batch score datasets for one accumulated group."""
        _ = device
        backend = self._backend
        score_dtype = self._infer_query_rep_dtype(merged_rep)

        def _produce_group() -> Iterator[Tuple[Tuple[Tensor, ...], Tensor]]:
            return self._iter_group_train_scores(merged_rep, train_set, config)

        if len(query_batches) == 1:
            stream_ds = self._wrap_score_stream(
                _produce_group,
                train_set=train_set,
                score_dtype=score_dtype,
            )
            return [(query_batches[0], stream_ds)]

        backing = _GroupedScoreBacking(
            producer=_produce_group,
            backend=backend,
            storage_mode=config.nested_score_storage,
            storage_dir=config.score_storage_dir,
        )

        outputs = []
        row_start = 0
        for query_batch in query_batches:
            batch_size = int(backend.get_batch_size(query_batch[0]))
            row_end = row_start + batch_size

            def _make_slice_iter(
                start: int = row_start,
                end: int = row_end,
            ) -> Iterator[Tuple[Tuple[Tensor, ...], Tensor]]:
                return backing.iter_slice(start, end)

            batch_scores_ds = self._wrap_score_stream(
                _make_slice_iter,
                train_set=train_set,
                score_dtype=score_dtype,
            )
            outputs.append((query_batch, batch_scores_ds))
            row_start = row_end
        return outputs

    def estimate_influence_values_query_batched(
            self,
            dataset_to_evaluate: DatasetLike,
            train_set: DatasetLike,
            config: Optional[QueryBatchingConfig] = None,
            device: Optional[str] = None,
    ) -> DatasetLike:
        """
        Estimate influence values using query-side preconditioning.

        Preserves the legacy nested ``(query_batch, scores_dataset)`` format.
        When ``query_gradient_accumulation_steps == 1``, each ``scores_dataset``
        streams training batches lazily with bounded O(1)-batch RAM. When
        ``query_gradient_accumulation_steps > 1``, backing storage for the
        shared single training scan is controlled explicitly by
        ``config.nested_score_storage`` (``"memory"`` or ``"disk"``). For
        strictly bounded-memory grouped streaming without per-query-batch
        views, prefer :meth:`stream_influence_values_query_batched`.

        Parameters
        ----------
        dataset_to_evaluate
            A batched dataset of test samples.
        train_set
            A batched dataset of training samples.
        config
            Optional :class:`QueryBatchingConfig`.
        device
            Optional device hint.

        Returns
        -------
        influence_value_dataset
            Dataset-like iterable containing ``(query_batch, scores_dataset)``
            pairs, where ``scores_dataset`` yields ``(train_batch, scores)``
            tuples and ``scores`` has shape ``(n_query, n_train_batch)``.
        """
        config = self._validate_query_batched_config(config)

        outputs = []
        for query_batches, merged_rep in self._iter_query_groups(dataset_to_evaluate, config):
            outputs.extend(
                self._build_query_score_outputs(query_batches, merged_rep, train_set, config, device)
            )
        return outputs

    def _estimate_influence_values_query_mode(
            self,
            dataset_to_evaluate: DatasetLike,
            train_set: DatasetLike,
            config: Optional[QueryBatchingConfig] = None,
            device: Optional[str] = None,
    ) -> DatasetLike:
        """Public API adapter for query-side influence value computation."""
        return self.estimate_influence_values_query_batched(
            dataset_to_evaluate,
            train_set,
            config=config,
            device=device,
        )

    def _infer_training_sample_shape(self, train_set: DatasetLike) -> Tuple[int, ...]:
        """Infer the unbatched shape of the first tensor in *train_set*."""
        elt_spec = self._backend.get_dataset_element_spec(train_set)
        first_spec = elt_spec[0] if isinstance(elt_spec, (list, tuple)) else elt_spec

        shape = None
        if hasattr(first_spec, "shape"):
            shape = tuple(first_spec.shape[1:])
        elif isinstance(first_spec, dict):
            shape = tuple(first_spec["shape"][1:])

        if shape is None:
            for batch in train_set:
                first_tensor = batch[0] if isinstance(batch, (list, tuple)) else batch
                shape = tuple(self._backend.tensor_shape(first_tensor)[1:])
                break

        if shape is None:
            raise ValueError("Could not determine training sample shape from dataset")
        return shape

    def _infer_query_rep_dtype(self, query_rep: Union[Tensor, LowRankGradient]) -> Any:
        """Infer a score dtype from a query representation."""
        if isinstance(query_rep, LowRankGradient):
            first_value = next(iter(query_rep.module_values.values()))
            if isinstance(first_value, tuple):
                return self._backend.get_dtype(first_value[0])
            return self._backend.get_dtype(first_value)
        return self._backend.get_dtype(query_rep)

    def _build_query_top_k_outputs(
            self,
            query_batches: List[Tuple[Tensor, ...]],
            merged_rep: Union[Tensor, LowRankGradient],
            train_set: DatasetLike,
            config: QueryBatchingConfig,
            k: int,
            order: ORDER,
            d_type: Optional[Any] = None,
    ) -> List[Tuple[Tuple[Tensor, ...], Tensor, Tensor]]:
        """Compute top-k results for one accumulated query group using the streaming producer."""
        backend = self._backend
        total_queries = sum(int(backend.get_batch_size(query_batch[0])) for query_batch in query_batches)
        sample_shape = self._infer_training_sample_shape(train_set)
        if d_type is None:
            d_type = self._infer_query_rep_dtype(merged_rep)

        batch_sorted = BatchSort(
            sample_shape,
            (total_queries, k),
            dtype=d_type,
            order=order,
            backend=backend,
        )

        for train_batch, scores in self._iter_group_train_scores(merged_rep, train_set, config):
            batch_input = train_batch[0]
            expanded_batch = backend.repeat(
                backend.expand_dims(batch_input, axis=0),
                total_queries,
                axis=0,
            )
            batch_sorted.add_all(expanded_batch, scores)

        training_samples, influence_values = batch_sorted.get()

        outputs = []
        row_start = 0
        for query_batch in query_batches:
            batch_size = int(backend.get_batch_size(query_batch[0]))
            row_end = row_start + batch_size
            outputs.append((
                query_batch,
                influence_values[row_start:row_end],
                training_samples[row_start:row_end],
            ))
            row_start = row_end
        return outputs

    def _tensorflow_signature_from_value(self, value: Any) -> Any:
        """Build a TensorFlow output signature with a flexible batch dimension."""
        tf = import_optional_module("tensorflow", extra="tensorflow")

        if isinstance(value, tf.Tensor):
            shape = tuple(value.shape)
            if shape:
                shape = (None,) + tuple(shape[1:])
            return tf.TensorSpec(shape=shape, dtype=value.dtype)
        if isinstance(value, (list, tuple)):
            return type(value)(self._tensorflow_signature_from_value(v) for v in value)
        raise TypeError(f"Unsupported TensorFlow dataset value type: {type(value)!r}")

    def _materialize_entries_dataset(self, entries: List[Any]) -> DatasetLike:
        """Convert materialized top-k entries to a backend-appropriate dataset-like object."""
        if self._backend.framework.value != "tensorflow" or not entries:
            return entries

        tf = import_optional_module("tensorflow", extra="tensorflow")
        output_signature = self._tensorflow_signature_from_value(entries[0])
        return tf.data.Dataset.from_generator(lambda: iter(entries), output_signature=output_signature)

    def _top_k_query_mode(
            self,
            dataset_to_evaluate: DatasetLike,
            train_set: DatasetLike,
            k: int = 5,
            order: ORDER = ORDER.DESCENDING,
            d_type: Optional[Any] = None,
            config: Optional[QueryBatchingConfig] = None,
            device: Optional[str] = None,
    ) -> DatasetLike:
        """Public API adapter for query-side top-k computation."""
        _ = device
        config = self._validate_query_batched_config(config)

        outputs = []
        for query_batches, merged_rep in self._iter_query_groups(dataset_to_evaluate, config):
            outputs.extend(
                self._build_query_top_k_outputs(
                    query_batches,
                    merged_rep,
                    train_set,
                    config,
                    k,
                    order,
                    d_type,
                )
            )

        return self._materialize_entries_dataset(outputs)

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
