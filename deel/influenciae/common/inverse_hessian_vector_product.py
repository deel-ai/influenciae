# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Module implementing the different approaches for computing and approximating the
inverse-hessian-vector product: an essential block in the computation of influence
functions.
"""
# pylint: disable=too-many-lines
from abc import ABC, abstractmethod
from enum import Enum
from argparse import ArgumentError
from math import isfinite
from pathlib import Path
from typing import Callable, List, Literal, Optional, Tuple, Union

import numpy as np

from .backend import BaseBackend
from ._kfac_checkpoint import check_checkpoint_directory, checkpoint_available, check_writable_checkpoint
from ._kfac_layout import LayerParameterMap
from .kfac_factors import (
    FittedKroneckerFactors,
    _KroneckerBlockOperator,
    _safe_inverse_eigenvalues,
    _without_autocast,
    fit_ekfac_factors,
    fit_kfac_factors,
    load_kfac_factors,
    save_kfac_factors,
)
from .model_wrappers import BaseInfluenceModel, InfluenceModel

from ..types import DatasetLike, Model, Tensor, WeightVariable
from ..utils.conjugate_gradients import conjugate_gradients_solve


class InverseHessianVectorProduct(ABC):
    """
    An interface for classes that perform hessian-vector products.

    Parameters
    ----------
    model
       A model following the InfluenceModel interface whose weights we wish to use for the calculation of
       these (inverse)-hessian-vector products.
    train_dataset
       A batched dataset containing the training dataset's point we wish to employ for the estimation of
       the hessian matrix.
    """
    def __init__(self, model: BaseInfluenceModel, train_dataset: Optional[DatasetLike]):
        self.model = model
        self.train_set = train_dataset
        self.backend: BaseBackend = model.backend
        self.cardinality: Optional[int] = None

        if train_dataset is not None:
            self.cardinality = self.backend.get_dataset_cardinality(train_dataset)

    @abstractmethod
    def _compute_ihvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        """
        Computes the inverse-hessian-vector product of a group of points provided in the form of
        a batch of tensors.

        Parameters
        ----------
        group_batch
            A Tuple with a single batch of tensors containing the points of which we wish to
            compute the inverse-hessian-vector product
        use_gradient
            A boolean indicating whether the IHVP is with the gradients wrt to the loss of the
            points in group or with these vectors instead.

        Returns
        -------
        ihvp
            A tensor containing a rank-1 tensor per input point.
        """
        raise NotImplementedError

    @property
    def supports_query_preconditioning(self) -> bool:
        """
        Whether this calculator exposes a fixed inverse suitable for query-side preconditioning.

        Returns
        -------
        supported
            ``True`` when ``precondition_gradient`` and ``precondition_query_gradient`` can be
            called to score queries without storing training influence vectors; ``False`` by
            default (e.g., for iterative solvers such as CGD and LiSSA).
        """
        return False

    def precondition_gradient(self, gradient: Tensor) -> Tensor:
        """
        Apply the fixed inverse curvature operator ``P`` to flat gradient rows.

        Parameters
        ----------
        gradient
            Flat gradient tensor of shape ``(batch, nb_params)`` in watched parameter order.

        Returns
        -------
        preconditioned
            Tensor of shape ``(batch, nb_params)`` containing ``(P @ gradient.T).T``.
            Raises ``NotImplementedError`` if ``supports_query_preconditioning`` is ``False``.
        """
        if not self.supports_query_preconditioning:
            raise NotImplementedError("This IHVP does not support query-side preconditioning.")
        return self.backend.transpose(self._compute_ihvp_single_batch((gradient,), use_gradient=False))

    def precondition_query_gradient(self, gradient: Tensor) -> Tensor:
        """
        Apply the adjoint inverse ``P.T`` to flat query gradient rows for query-side scoring.

        Defaults to ``precondition_gradient`` for self-adjoint operators (``P.T == P``).

        Parameters
        ----------
        gradient
            Flat query gradient tensor of shape ``(batch, nb_params)`` in watched parameter
            order.

        Returns
        -------
        preconditioned
            Tensor of shape ``(batch, nb_params)`` containing ``(P.T @ gradient.T).T``.
            Raises ``NotImplementedError`` if ``supports_query_preconditioning`` is ``False``.
        """
        return self.precondition_gradient(gradient)

    def compute_ihvp(self, group: DatasetLike, use_gradient: bool = True) -> DatasetLike:
        """
        Computes the inverse-hessian-vector product of a group of points.

        Parameters
        ----------
        group
            A dataset containing the group of points of which we wish to compute the
            inverse-hessian-vector product.
        use_gradient
            A boolean indicating whether the IHVP is with the gradients wrt to the loss of the
            points in group or with these vectors instead.

        Returns
        -------
        ihvp
            A tensor containing one rank-1 tensor per input point
        """
        self.backend.assert_batched_dataset(group)

        ihvp_dataset = self.backend.map_dataset(
            group,
            lambda *single_batch: self._compute_ihvp_single_batch(single_batch, use_gradient)
        )

        return ihvp_dataset

    @abstractmethod
    def _compute_hvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        """
        Computes the hessian-vector product of a group of points.

        Parameters
        ----------
        group_batch
            A dataset containing the group of points of which we wish to compute the
            hessian-vector product.
        use_gradient
            A boolean indicating whether the hvp is with the gradients wrt to the loss of the
            points in group or with these vectors instead.

        Returns
        -------
        hvp
            A tensor containing one rank-1 tensor per input point
        """
        raise NotImplementedError()

    def compute_hvp(self, group: DatasetLike, use_gradient: bool = True) -> DatasetLike:
        """
        Computes the hessian-vector product of a group of points.

        Parameters
        ----------
        group
            A dataset containing the group of points of which we wish to compute the
            hessian-vector product.
        use_gradient
            A boolean indicating whether the hvp is with the gradients wrt to the loss of the
            points in group or with these vectors instead.

        Returns
        -------
        hvp
            A tensor containing one rank-1 tensor per input point
        """
        self.backend.assert_batched_dataset(group)

        hvp_ds = self.backend.map_dataset(
            group,
            lambda *single_batch: self._compute_hvp_single_batch(single_batch, use_gradient)
        )

        return hvp_ds


class ExactIHVP(InverseHessianVectorProduct):
    """
    A class that performs the 'exact' computation of the inverse-hessian-vector product.
    As such, it will calculate the hessian of the provided model's loss wrt its parameters,
    compute its Moore-Penrose pseudo-inverse (for numerical stability) and the multiply it
    by the gradients.

    Notes
    -----
    To speed up the algorithm, the hessian matrix is calculated once at instantiation.

    For models with a considerable amount of weights, this implementation may be infeasible
    due to its O(n^2) complexity for the hessian, plus the O(n^3) for its inversion.
    If its memory consumption is too high, you should consider using the CGD approximation,
    or computing the hessian separately and initializing the ExactIHVP with this hessian while
    setting train_dataset to None. To expect it to work the hessian should be computed for
    the training_set.

    Parameters
    ----------
    model
        The model implementing the InfluenceModel interface.
    train_dataset
        The dataset, already batched and containing only the samples we wish to use for
        the computation of the hessian matrix. Either train_hessian or train_dataset should
        not be None but not both.
    train_hessian
        The estimated hessian matrix of the model's loss wrt its parameters computed with
        the samples used for the model's training. Either hessian or train_dataset should
        not be None but not both.
    """
    def __init__(
            self,
            model: InfluenceModel,
            train_dataset: Optional[DatasetLike] = None,
            train_hessian: Optional[Tensor] = None,
    ):
        super().__init__(model, train_dataset)
        if train_dataset is not None:
            self.inv_hessian = self._compute_inv_hessian(train_dataset)
            self.hessian = None
        elif train_hessian is not None:
            self.hessian = train_hessian
            self.inv_hessian = self.backend.pinv(train_hessian)
        else:
            raise ArgumentError(None, "Either train_dataset or train_hessian can be set to None, but not both")

    @property
    def supports_query_preconditioning(self) -> bool:
        """
        Whether this ``ExactIHVP`` instance supports query-side preconditioning.

        Always ``True`` when the Hessian was computed from ``train_dataset``. When
        ``train_hessian`` was supplied directly by the caller, returns ``True`` only if the
        supplied matrix is 2-D, square, and symmetric or nearly symmetric
        (``np.allclose(H, H.T, rtol=1e-5, atol=1e-6)``).

        Returns
        -------
        supported
            ``True`` if query-side scoring is permitted on this instance.
        """
        # A supplied matrix hasn't necessarily come from a Hessian computation.
        if self.hessian is None:
            return True
        hessian = self.backend.to_numpy(self.hessian)
        if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
            return False
        return bool(np.allclose(hessian, hessian.T, rtol=1e-5, atol=1e-6))

    def precondition_gradient(self, gradient: Tensor) -> Tensor:
        """
        Apply the computed Hessian pseudoinverse ``P`` to flat gradient rows.

        Parameters
        ----------
        gradient
            Flat gradient tensor of shape ``(batch, nb_params)`` in watched parameter order.

        Returns
        -------
        preconditioned
            Tensor of shape ``(batch, nb_params)`` containing ``(P @ gradient.T).T`` in the
            dtype of ``inv_hessian``.
        """
        backend = self.backend
        rows = backend.cast(gradient, backend.get_dtype(self.inv_hessian))
        return backend.transpose(backend.matmul(self.inv_hessian, backend.transpose(rows)))

    def precondition_query_gradient(self, gradient: Tensor) -> Tensor:
        """
        Apply the transpose ``P.T`` of the computed pseudoinverse to flat query gradient rows.

        Uses ``gradient @ inv_hessian`` rather than ``(inv_hessian @ gradient.T).T`` so that
        query-side scores match train-side scores even when the numerical pseudoinverse of a
        nearly symmetric Hessian is not exactly symmetric.

        Parameters
        ----------
        gradient
            Flat query gradient tensor of shape ``(batch, nb_params)`` in watched parameter
            order.

        Returns
        -------
        preconditioned
            Tensor of shape ``(batch, nb_params)`` containing ``gradient @ inv_hessian`` in
            the dtype of ``inv_hessian``.
        """
        backend = self.backend
        rows = backend.cast(gradient, backend.get_dtype(self.inv_hessian))
        # A pseudoinverse of a nearly symmetric Hessian can be far from symmetric.
        return backend.matmul(rows, self.inv_hessian)

    def _compute_inv_hessian(self, dataset: DatasetLike) -> Tensor:
        """
        Compute the (pseudo)-inverse of the hessian matrix wrt to the model's parameters using
        backward-mode AD.

        Disclaimer
        ----------
        This implementation trades memory usage for speed, so it can be quite
        memory intensive, especially when dealing with big models.

        Parameters
        ----------
        dataset
            A dataset containing the whole or part of the training dataset for the
            computation of the inverse of the mean hessian matrix.

        Returns
        ----------
        inv_hessian
            A tensor with the resulting inverse hessian matrix
        """
        hessian = self.backend.compute_hessian(
            self.model.model,
            self.model.weights,
            self.model.loss_function,
            dataset,
            self.model.nb_params
        )
        return self.backend.pinv(hessian)

    def _compute_ihvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        """
        Computes the inverse-hessian-vector product of a group of points provided in the form of
        a batch of tensors by computing the exact inverse hessian matrix and performing the product
        operation.

        Parameters
        ----------
        group_batch
            A Tuple with a single batch of tensors containing the points of which we wish to
            compute the inverse-hessian-vector product.
        use_gradient
            A boolean indicating whether the IHVP is with the gradients wrt to the loss of the
            points in group or with these vectors instead.

        Returns
        -------
        ihvp
            A tensor containing a rank-1 tensor per input point.
        """
        if use_gradient:
            grads = self.backend.reshape(
                self.model.batch_jacobian_tensor(group_batch),
                (-1, self.model.nb_params)
            )
        else:
            grads = self.backend.reshape(group_batch[0], (-1, self.model.nb_params))

        return self.backend.transpose(self.precondition_gradient(grads))

    def _compute_hvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        """
        Computes the hessian-vector product of a group of points provided in the form of a tuple
        of tensors by computing the hessian matrix and performing the product operation.

        Parameters
        ----------
        group_batch
            A Tuple with a single batch of tensors containing the points of which we wish to
            compute the hessian-vector product.
        use_gradient
            A boolean indicating whether the hvp is with the gradients wrt to the loss of the
            points in group or with these vectors instead.

        Returns
        -------
        hvp
            A tensor containing one rank-1 tensor per input point
        """
        if use_gradient:
            grads = self.backend.reshape(
                self.model.batch_jacobian_tensor(group_batch),
                (-1, self.model.nb_params)
            )
        else:
            grads = self.backend.reshape(group_batch[0], (-1, self.model.nb_params))

        assert self.hessian is not None
        hvp = self.backend.matmul(self.hessian, self.backend.transpose(grads))
        return hvp

    def compute_hvp(self, group: DatasetLike, use_gradient: bool = True) -> DatasetLike:
        """
        Computes the hessian-vector product of a group of points provided in the form of a tuple
        of tensors by computing the hessian matrix and performing the product operation.

        Parameters
        ----------
        group
            A dataset containing the points of which we wish to compute the hessian-vector product.
        use_gradient
            A boolean indicating whether the hvp is with the gradients wrt to the loss of the
            points in group or with these vectors instead.

        Returns
        -------
        hvp
            A tensor containing one rank-1 tensor per input point
        """
        if self.hessian is None:
            self.hessian = self.backend.pinv(self.inv_hessian)
        return super().compute_hvp(group, use_gradient)


class ForwardOverBackwardHVP:
    """
    A class for efficiently computing Hessian-vector products using forward-over-backward
    auto-differentiation.
    This module is used for the approximate IHVP calculations (CGD and LISSA).

    Parameters
    ----------
    model
        A model following the InfluenceModel interface.
    train_dataset
        A (batched) dataset with the data-points that will be used for the hessian.
    weights
        The target weights on which to calculate the HVP.
    stochastic_hvp
        Whether to use a stochastic approximation by sampling a subset of batches.
    hvp_steps_per_iter
        Number of batches to use when stochastic_hvp is enabled.
    hvp_batch_size
        Optional batch size to rebatch the train dataset for the HVP operator.
    """
    def __init__(
            self,
            model: BaseInfluenceModel,
            train_dataset: DatasetLike,
            weights: Optional[List[WeightVariable]] = None,
            stochastic_hvp: bool = False,
            hvp_steps_per_iter: int = 1,
            hvp_batch_size: Optional[int] = None
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.backend: BaseBackend = model.backend
        self.cardinality = self.backend.get_dataset_cardinality(train_dataset)

        if weights is None:
            self.weights = model.weights
        else:
            self.weights = weights

        self._weight_shapes = [self.backend.tensor_shape(w) for w in self.weights]
        self._weight_slices = []
        start = 0
        for shape in self._weight_shapes:
            size = 1
            for dim in shape:
                size *= int(dim)
            self._weight_slices.append((start, start + size, shape))
            start += size

        self.stochastic_hvp = stochastic_hvp
        self.hvp_steps_per_iter = max(1, int(hvp_steps_per_iter))
        self.hvp_batch_size = hvp_batch_size
        self._stochastic_dataset = None
        if stochastic_hvp:
            stochastic_dataset = self.train_dataset
            if hvp_batch_size is not None:
                stochastic_dataset = self.backend.unbatch_dataset(stochastic_dataset)
                stochastic_dataset = self.backend.batch_dataset(stochastic_dataset, hvp_batch_size)
            self._stochastic_dataset = stochastic_dataset

    def _reshape_vector(self, grads: Tensor) -> List[Tensor]:
        """
        Reshapes the gradient vector to the right shape for being input into the HVP computation.

        Parameters
        ----------
        grads
            A tensor with the computed gradients.
        Returns
        -------
        grads_reshape
            A list with the gradients in the right shape.
        """
        grads_reshape = []
        for start, end, shape in self._weight_slices:
            g = grads[start:end]
            grads_reshape.append(self.backend.reshape(g, shape))
        return grads_reshape

    def _sub_call(
            self,
            x: List[Tensor],
            feature_maps_hessian_current: Tensor,
            y_hessian_current: Tensor
    ) -> Tensor:
        """
        Performs the hessian-vector product for a batch of feature maps.

        Parameters
        ----------
        x
            The gradient vector (reshaped to weight shapes) to be multiplied by the hessian matrix.
        feature_maps_hessian_current
            The current batch of feature maps for the hessian calculation.
        y_hessian_current
            The labels corresponding to the current feature maps.

        Returns
        -------
        hessian_vector_product
            A tensor containing the summed hessian-vector product for the batch.
        """
        hvp = self.backend.compute_hvp_batch(
            self.model.model,
            self.weights,
            self.model.loss_function,
            x,
            feature_maps_hessian_current,
            y_hessian_current
        )

        return hvp

    def __call__(self, x_initial: Tensor) -> Tensor:
        """
        Computes the mean hessian-vector product for a given feature map over a set of points.

        Parameters
        ----------
        x_initial
            The vector (or matrix of column vectors) over which this product will be computed

        Returns
        -------
        hessian_vector_product
            Tensor with the hessian-vector product. If x_initial has multiple columns, the result
            is stacked on the last axis.
        """
        if self.backend.tensor_ndim(x_initial) == 1:
            x_matrix = self.backend.expand_dims(x_initial, axis=-1)
        else:
            x_matrix = x_initial

        dataset = self.train_dataset
        if self.stochastic_hvp:
            assert self._stochastic_dataset is not None
            dataset = self._stochastic_dataset
            dataset = self.backend.take_dataset(dataset, self.hvp_steps_per_iter)

        rhs_list = self.backend.transpose(x_matrix)

        def rhs_hvp(*inputs):
            if len(inputs) == 1:
                rhs_vec, features_block, labels_block = inputs[0]
            else:
                rhs_vec, features_block, labels_block = inputs
            rhs_weights = self._reshape_vector(rhs_vec)
            return self._sub_call(rhs_weights, features_block, labels_block)

        hvp_init = self.backend.transpose(self.backend.zeros_like(rhs_list))
        nb_hessian = 0
        hessian_vector_product = hvp_init

        for batch in dataset:
            features_block, labels_block = batch[0], batch[1]
            rhs_count = self.backend.get_batch_size(rhs_list)
            features_tiled = self.backend.repeat(
                self.backend.expand_dims(features_block, axis=0),
                repeats=rhs_count,
                axis=0
            )
            labels_tiled = self.backend.repeat(
                self.backend.expand_dims(labels_block, axis=0),
                repeats=rhs_count,
                axis=0
            )
            hvp_batch = self.backend.map_fn(
                fn=rhs_hvp,
                elems=(rhs_list, features_tiled, labels_tiled),
                output_signature=self.backend.get_dtype(rhs_list)
            )
            hvp_batch = self.backend.transpose(hvp_batch)
            hessian_vector_product = hessian_vector_product + hvp_batch
            nb_hessian += self.backend.get_batch_size(features_block)

        hessian_vector_product = hessian_vector_product / self.backend.cast(
            nb_hessian,
            self.backend.get_dtype(hessian_vector_product)
        )

        return hessian_vector_product


class IterativeIHVP(InverseHessianVectorProduct):
    """
    A class that approximately computes inverse-hessian-vector products leveraging forward-over-backward
    automatic differentiation with an iterative procedure to estimate the product directly, without needing to
    calculate the hessian matrix or invert it.
    Notes
    -----
    It is ideal for models containing a considerable amount of parameters. It does however trade memory for
    speed, as the calculations for estimating the inverse hessian operator are repeated for each sample.
    Parameters
    ----------
    iterative_function
        The procedure to compute the inverse hessian product operation
    model
        The model implementing the InfluenceModel interface
    extractor_layer
        An integer indicating the position of the last layer of the feature extraction network.
    train_dataset
        The dataset, already batched and containing only the samples we wish to use for the computation of the
        hessian matrix
    n_opt_iters
        The maximum amount of CGD iterations to perform when estimating the inverse-hessian
    feature_extractor
        If the feature extraction model is not Sequential, the full model graph must be provided for the computation of
        the different feature maps.
    stochastic_hvp
        Whether to use a stochastic approximation by sampling a subset of batches.
    hvp_steps_per_iter
        Number of batches to use when stochastic_hvp is enabled.
    hvp_batch_size
        Optional batch size to rebatch the train dataset for the HVP operator.
    """
    def __init__(
            self,
            iterative_function: Callable,
            model: InfluenceModel,
            extractor_layer: Union[int, str],
            train_dataset: DatasetLike,
            n_opt_iters: Optional[int] = 100,
            feature_extractor: Optional[Model] = None,
            stochastic_hvp: bool = False,
            hvp_steps_per_iter: int = 1,
            hvp_batch_size: Optional[int] = None,
    ):
        super().__init__(model, train_dataset)
        self.n_opt_iters = 100 if n_opt_iters is None else int(n_opt_iters)
        self._batch_shape_tensor: Optional[Tuple[int, ...]] = None
        self.extractor_layer = extractor_layer
        extractor_layer_idx = self._resolve_extractor_layer_idx(model.model, extractor_layer)

        if feature_extractor is None:
            assert self.backend.is_sequential_model(model.model), \
                "Model must be Sequential if feature_extractor is not provided"
            layers = self.backend.get_layers(model.model)
            self.feature_extractor = self.backend.create_sequential_from_layers(layers[:extractor_layer_idx])
        else:
            self.feature_extractor = feature_extractor

        assert self.train_set is not None
        self.train_set = self._compute_feature_map_dataset(self.train_set)  # extract the train set's features

        # Create model that predicts based on the extracted feature maps
        layers = self.backend.get_layers(model.model)
        self.model = BaseInfluenceModel(
            self.backend.create_sequential_from_layers(layers[extractor_layer_idx:]),
            weights_to_watch=model.weights,
            loss_function=model.loss_function,
            weights_processed=True
        )
        self.weights = self.model.weights
        self.hessian_vector_product = ForwardOverBackwardHVP(
            self.model,
            self.train_set,
            self.weights,
            stochastic_hvp=stochastic_hvp,
            hvp_steps_per_iter=hvp_steps_per_iter,
            hvp_batch_size=hvp_batch_size,
        )
        self.iterative_function = iterative_function

    def _resolve_extractor_layer_idx(self, full_model: Model, extractor_layer: Union[int, str]) -> int:
        """Resolve a layer name/index to a concrete integer index."""
        if isinstance(extractor_layer, str):
            layer_idx, _ = self.backend.find_layer_by_name(full_model, extractor_layer)
            return layer_idx
        return extractor_layer

    def batch_shape_tensor(self):
        """
        Return the batch shape of a tensor
        """
        return self._batch_shape_tensor

    def _compute_feature_map_dataset(self, dataset: DatasetLike) -> DatasetLike:
        """
        Extracts the feature maps for an entire dataset and creates a dataset associating them with
        their corresponding labels.
        Parameters
        ----------
        dataset
            The dataset whose feature maps we wish to extract using the model's first layers
        Returns
        -------
        feature_map_dataset
            A dataset with the pairs (feature_maps, labels), batched using the same batch_size as the one provided
            as input
        """
        feature_map_dataset = self.backend.map_dataset(
            dataset,
            lambda x_batch, y: (self.backend.forward(self.feature_extractor, x_batch), y)
        )
        feature_map_dataset = self.backend.cache_dataset(feature_map_dataset)

        if self._batch_shape_tensor is None:
            # Get shape from first batch
            for batch in feature_map_dataset:
                self._batch_shape_tensor = self.backend.tensor_shape(batch[0])
                break

        return feature_map_dataset

    def _compute_ihvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        """
        Computes the inverse-hessian-vector product of a group of points provided in the form of
        a batch of tensors by inverting the hessian-vector product that is calculated through
        forward-over-backward AD.
        Parameters
        ----------
        group_batch
            A Tuple with a single batch of tensors containing the points of which we wish to
            compute the inverse-hessian-vector product.
        use_gradient
            A boolean indicating whether the IHVP is with the gradients wrt to the loss of the
            points in group or with these vectors instead.
        Returns
        -------
        ihvp
            A tensor containing a rank-1 tensor per input point.
        """
        # Transform the dataset into a set of feature maps-labels
        if use_gradient:
            feature_maps = self.backend.forward(self.feature_extractor, group_batch[0])
            grads = self.model.batch_jacobian_tensor((feature_maps, *group_batch[1:]))
        else:
            grads = self.backend.reshape(group_batch[0], (-1, self.model.nb_params))

        # Compute the IHVP for each pair feature map-label
        rhs = self.backend.transpose(grads)
        ihvp_list = self.iterative_function(self.hessian_vector_product, rhs, self.n_opt_iters)
        return ihvp_list

    def _compute_hvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        """
        Computes the hessian-vector product of a group of points provided in the form of a tuple
        of tensors through forward-over-backward AD.
        Parameters
        ----------
        group_batch
            A Tuple with a single batch of tensors containing the points of which we wish to
            compute the hessian-vector product.
        use_gradient
            A boolean indicating whether the hvp is with the gradients wrt to the loss of the
            points in group or with these vectors instead.
        Returns
        -------
        hvp
            A tensor containing one rank-1 tensor per input point
        """
        # Transform the dataset into a set of feature maps-labels
        if use_gradient:
            feature_maps = self.backend.forward(self.feature_extractor, group_batch[0])
            grads = self.model.batch_jacobian_tensor((feature_maps, *group_batch[1:]))
        else:
            grads = self.backend.reshape(group_batch[0], (-1, self.model.nb_params))

        # Compute the HVP for each pair features map - label
        rhs = self.backend.transpose(grads)
        hvp_list = self.hessian_vector_product(rhs)
        return hvp_list


class ConjugateGradientDescentIHVP(IterativeIHVP):
    """
    A class that approximately computes inverse-hessian-vector products leveraging forward-over-backward
    automatic differentiation and Conjugate Gradient Descent to estimate the product directly, without needing to
    calculate the hessian matrix or invert it.
    Notes
    -----
    It is ideal for models containing a considerable amount of parameters. It does however trade memory for
    speed, as the calculations for estimating the inverse hessian operator are repeated for each sample.
    Parameters
    ----------
    model
        The model implementing the InfluenceModel interface
    extractor_layer
        An integer indicating the position of the last layer of the feature extraction network.
    train_dataset
        The dataset, already batched and containing only the samples we wish to use for the computation of the
        hessian matrix
    n_opt_iters
        The maximum amount of CGD iterations to perform when estimating the inverse-hessian
    feature_extractor
        If the feature extraction model is not Sequential, the full model graph must be provided for the computation of
        the different feature maps.
    stochastic_hvp
        Whether to use a stochastic approximation by sampling a subset of batches.
    hvp_steps_per_iter
        Number of batches to use when stochastic_hvp is enabled.
    hvp_batch_size
        Optional batch size to rebatch the train dataset for the HVP operator.
    """
    def __init__(
            self,
            model: InfluenceModel,
            extractor_layer: Union[int, str],
            train_dataset: DatasetLike,
            n_opt_iters: Optional[int] = 100,
            feature_extractor: Optional[Model] = None,
            stochastic_hvp: bool = False,
            hvp_steps_per_iter: int = 1,
            hvp_batch_size: Optional[int] = None,
    ):
        def iterative_function(operator, v, maxiter):  # pylint: disable=W0613
            return conjugate_gradients_solve(operator, v, x0=None, maxiter=self.n_opt_iters)
        super().__init__(
            iterative_function,
            model,
            extractor_layer,
            train_dataset,
            n_opt_iters,
            feature_extractor,
            stochastic_hvp=stochastic_hvp,
            hvp_steps_per_iter=hvp_steps_per_iter,
            hvp_batch_size=hvp_batch_size,
        )


class LissaIHVP(IterativeIHVP):
    """
    A class that approximately computes inverse-hessian-vector products leveraging forward-over-backward
    automatic differentiation and lissa [https://arxiv.org/pdf/1703.04730.pdf , https://arxiv.org/pdf/1602.03943.pdf]
    to estimate the product directly, without needing to calculate the hessian matrix or invert it.

    [A^{-1}v]_{j+1} = v + (I - (A + d * I))[A^{-1}v]_j * v

    Notes
    -----
    It is ideal for models containing a considerable amount of parameters. It does however trade memory for
    speed, as the calculations for estimating the inverse hessian operator are repeated for each sample.

    Parameters
    ----------
    model
        The model implementing the InfluenceModel interface
    extractor_layer
        An integer indicating the position of the last layer of the feature extraction network.
    train_dataset
        The dataset, already batched and containing only the samples we wish to use for the computation of the
        hessian matrix
    n_opt_iters
        The maximum amount of CGD iterations to perform when estimating the inverse-hessian
    feature_extractor
        If the feature extraction model is not Sequential, the full model graph must be provided for the computation of
        the different feature maps.
    damping
        A damping parameter to regularize a nearly singular operator.
    scale
        A rescaling factor to verify the hypothesis of norm(operator / scale) < 1.
    stochastic_hvp
        Whether to use a stochastic approximation by sampling a subset of batches.
    hvp_steps_per_iter
        Number of batches to use when stochastic_hvp is enabled.
    hvp_batch_size
        Optional batch size to rebatch the train dataset for the HVP operator.
    """
    def __init__(
            self,
            model: InfluenceModel,
            extractor_layer: Union[int, str],
            train_dataset: DatasetLike,
            n_opt_iters: Optional[int] = 100,
            feature_extractor: Optional[Model] = None,
            damping: float = 1e-4,
            scale: float = 10.,
            stochastic_hvp: bool = False,
            hvp_steps_per_iter: int = 1,
            hvp_batch_size: Optional[int] = None,
    ):
        super().__init__(
            self.lissa,
            model,
            extractor_layer,
            train_dataset,
            n_opt_iters,
            feature_extractor,
            stochastic_hvp=stochastic_hvp,
            hvp_steps_per_iter=hvp_steps_per_iter,
            hvp_batch_size=hvp_batch_size,
        )
        self.damping = self.backend.convert_to_tensor(damping, dtype=self.backend.float32_dtype())
        self.scale = self.backend.convert_to_tensor(scale, dtype=self.backend.float32_dtype())

    def lissa(self, operator: Callable, v: Tensor, maxiter: int) -> Tensor:
        """
        Performs the Linear time Stochastic Second-order Algorithm (LiSSA) optimization procedure to solve
        a problem of the shape Ax = b by iterating as follows:

            [A^{-1}v]_{j+1} = v + (I - (A + d * I))[A^{-1}v]_j * v

        Parameters
        ----------
        operator
            The operator that transforms the input vector v into Av
        v
            The vector v of the problem
        maxiter
            Number of iterations of the algorithm

        Returns
        -------
        ihvp_result
            A tensor containing inv(A)v
        """
        ihvp = v
        one_minus_damping = self.backend.cast(
            self.backend.constant(1.0) - self.damping,
            self.backend.float32_dtype()
        )

        for _ in range(maxiter):
            ihvp = v + one_minus_damping * ihvp - operator(ihvp) / self.scale

        ihvp_result = ihvp / self.scale
        return ihvp_result


def _validate_kronecker_damping(damping: float, singular_block_policy: str) -> None:
    if isinstance(damping, bool) or not isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and non-negative.")
    if singular_block_policy not in ("zero", "raise"):
        raise ValueError("singular_block_policy must be either 'zero' or 'raise'.")


def _kronecker_batch(
    operator: _KroneckerBlockOperator,
    model: BaseInfluenceModel,
    batch: Tuple[Tensor, ...],
    use_gradient: bool,
) -> Tensor:
    with _without_autocast(model, gradients=use_gradient):
        if use_gradient:
            # The PyTorch Jacobian fallback uses autograd even when the solve itself doesn't.
            gradient = model.batch_jacobian_tensor(batch)
        else:
            gradient = batch[0]
        rows = model.backend.reshape(gradient, (-1, model.nb_params))
        return model.backend.transpose(operator.apply_flat(rows))


def _fit_or_load_kronecker(
    model: BaseInfluenceModel,
    layer_map: LayerParameterMap,
    method: Literal["kfac", "ekfac"],
    fisher_type: Literal["empirical", "true"],
    n_samples: Optional[int],
    path: Optional[Union[str, Path]],
    overwrite: bool,
    fit: Callable[[], FittedKroneckerFactors],
) -> FittedKroneckerFactors:
    if path is not None:
        if not overwrite and checkpoint_available(path):
            check_checkpoint_directory(path)
            return load_kfac_factors(path, model, layer_map, method, fisher_type, n_samples)
        check_writable_checkpoint(path, overwrite)
    factors = fit()
    if path is not None:
        save_kfac_factors(path, model, factors, overwrite)
    return factors


class KfacIHVP(InverseHessianVectorProduct):
    """
    K-FAC block-diagonal Kronecker Fisher inverse on watched affine parameters.

    Approximates curvature with independent ``G ⊗ A`` blocks for watched ``Dense``/``Linear``
    and standard ``Conv2D``/``Conv2d`` layers (leaving unmapped watched parameters as zeros).
    Self-adjoint and compatible with query-side preconditioning; does not implement
    ``compute_hvp`` and is rejected by ``SecondOrderInfluenceCalculator``.

    Parameters
    ----------
    model
        A model implementing the ``BaseInfluenceModel`` / ``InfluenceModel`` interface
        (``float32`` or ``float64`` weights; eager Keras calls or PyTorch modules outside
        ``torch.inference_mode()``).
    train_dataset
        Batched training dataset used to fit activation and derivative covariances. May be
        ``None`` when reloading a compatible v4 checkpoint from ``factors_path`` with
        ``overwrite_factors=False``. Multi-partition fits require a re-iterable dataset.
    damping
        Finite, non-negative scalar added to each block's Kronecker eigenvalue spectrum before
        inversion. Defaults to ``1e-4``. Applied after checkpoint loading.
    target_layers
        Optional list of distinct layer indices within ``layer_collection`` to fit. If
        ``None``, selects all watched supported affine layers in the collection.
    fisher_type
        Curvature estimator: ``"empirical"`` (default, weighted loss on observed targets) or
        ``"true"`` (sampled negative log-likelihood from an exact supported built-in loss).
    module_partition_size
        Optional positive integer bounding how many selected layers are captured per scan over
        ``train_dataset``. If ``None``, captures all selected layers in one pass.
    offload_activations_to_cpu
        If ``True``, offloads captured activations and preactivation derivatives to CPU during
        accumulation to trade host-device transfer overhead for lower accelerator memory.
        Defaults to ``False``.
    layer_collection
        Layer traversal order: ``"top_level"`` (default) or ``"recursive"``.
    factors_path
        Optional directory path for saving or reloading v4 factor checkpoints. If ``None``,
        disk persistence is disabled. Unrelated non-empty directories are rejected.
    overwrite_factors
        If ``True``, recomputes and atomically replaces an existing recognized checkpoint at
        ``factors_path`` after validating the replacement. Defaults to ``False``.
    singular_block_policy
        Policy for zero or subnormal damped eigenvalues (e.g., when ``damping=0``): ``"zero"``
        (default, projects unresolved directions to zero) or ``"raise"`` (raises ``ValueError``).
        Applied after checkpoint loading.
    """

    def __init__(
        self,
        model: BaseInfluenceModel,
        train_dataset: Optional[DatasetLike] = None,
        damping: float = 1e-4,
        target_layers: Optional[List[int]] = None,
        fisher_type: Literal["empirical", "true"] = "empirical",
        module_partition_size: Optional[int] = None,
        offload_activations_to_cpu: bool = False,
        layer_collection: str = "top_level",
        factors_path: Optional[str] = None,
        overwrite_factors: bool = False,
        singular_block_policy: str = "zero",
    ):
        _validate_kronecker_damping(damping, singular_block_policy)
        # Count batches while fitting; the generic constructor may scan the dataset.
        super().__init__(model, None)
        self.train_set = train_dataset
        self.damping = damping
        self.fisher_type = fisher_type
        self.layer_map = LayerParameterMap(model, target_layers, layer_collection)
        self.factors = _fit_or_load_kronecker(
            model, self.layer_map, "kfac", fisher_type, None, factors_path, overwrite_factors,
            lambda: fit_kfac_factors(
                model, train_dataset, self.layer_map, module_partition_size, offload_activations_to_cpu, fisher_type,
            ),
        )
        self.cardinality = self.factors.n_batches
        with _without_autocast(model):
            inverse = {}
            for info in self.layer_map.layers_info:
                idx = info.layer_idx
                spectrum = self.backend.outer(self.factors.Lambda_G[idx], self.factors.Lambda_A[idx])
                inverse[idx] = _safe_inverse_eigenvalues(
                    spectrum, damping, max(info.n_out, info.n_in_eff), singular_block_policy, self.backend,
                )
        self._operator = _KroneckerBlockOperator(model, self.factors, inverse)

    def _compute_ihvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        return _kronecker_batch(self._operator, self.model, group_batch, use_gradient)

    @property
    def supports_query_preconditioning(self) -> bool:
        """
        Return ``True`` because the K-FAC block inverse is fixed and self-adjoint.

        Returns
        -------
        supported
            Always ``True``.
        """
        return True

    def precondition_gradient(self, gradient: Tensor) -> Tensor:
        """
        Apply the self-adjoint K-FAC inverse to flat gradient rows.

        Parameters
        ----------
        gradient
            Flat gradient tensor of shape ``(batch, nb_params)`` in watched parameter order.

        Returns
        -------
        preconditioned
            Tensor of shape ``(batch, nb_params)`` with zero entries on unmapped spans.
        """
        return self._operator.apply_flat(gradient)

    def _compute_hvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        raise NotImplementedError("K-FAC does not provide Hessian-vector products.")


class EkfacIHVP(InverseHessianVectorProduct):
    """
    EK-FAC block-diagonal inverse with a per-example corrected eigenvalue spectrum.

    Fits the K-FAC eigenbasis ``(Q_A, Q_G)`` on watched affine layers and replays a
    re-iterable dataset to estimate the mean squared rotated per-example gradient before
    releasing raw ``A`` and ``G`` matrices. Self-adjoint and compatible with query-side
    preconditioning; does not implement ``compute_hvp`` and is rejected by
    ``SecondOrderInfluenceCalculator``.

    Parameters
    ----------
    model
        A model implementing the ``BaseInfluenceModel`` / ``InfluenceModel`` interface
        (``float32`` or ``float64`` weights; eager Keras calls or PyTorch modules outside
        ``torch.inference_mode()``).
    train_dataset
        Re-iterable batched training dataset used to fit the Kronecker eigenbasis and
        corrected spectrum. May be ``None`` when reloading a compatible v4 checkpoint from
        ``factors_path`` with ``overwrite_factors=False``.
    damping
        Optional finite, non-negative damping value applied after loading or fitting. If
        ``None``, defaults to ``1e-4`` when ``damping_mode="scalar"`` or ``0.1`` (times each
        block's mean corrected eigenvalue) when ``damping_mode="relative"``.
    target_layers
        Optional list of distinct layer indices within ``layer_collection`` to fit. If
        ``None``, selects all watched supported affine layers in the collection.
    n_ekfac_samples
        Optional positive integer limiting only EK-FAC's spectrum-correction pass to a prefix
        of examples. If ``None``, the full dataset is used for the correction pass.
    fisher_type
        Curvature estimator: ``"empirical"`` (default, weighted loss on observed targets) or
        ``"true"`` (sampled negative log-likelihood from an exact supported built-in loss).
    module_partition_size
        Optional positive integer bounding how many selected layers are captured per pass over
        ``train_dataset`` (each partition scans once for K-FAC and once for EK-FAC correction).
        If ``None``, all selected layers are captured together.
    offload_activations_to_cpu
        If ``True``, offloads captured activations and preactivation derivatives to CPU during
        accumulation. Defaults to ``False``.
    layer_collection
        Layer traversal order: ``"top_level"`` (default) or ``"recursive"``.
    factors_path
        Optional directory path for saving or reloading v4 factor checkpoints. If ``None``,
        disk persistence is disabled. Unrelated non-empty directories are rejected.
    overwrite_factors
        If ``True``, recomputes and atomically replaces an existing recognized checkpoint at
        ``factors_path`` after validating the replacement. Defaults to ``False``.
    damping_mode
        Damping schedule: ``"scalar"`` (default, adds ``damping`` directly) or ``"relative"``
        (adds ``damping * mean(Lambda_corrected)`` per block). Applied after checkpoint loading.
    singular_block_policy
        Policy for zero or subnormal damped eigenvalues (including zero-curvature blocks under
        relative damping): ``"zero"`` (default, projects unresolved directions to zero) or
        ``"raise"`` (raises ``ValueError``). Applied after checkpoint loading.
    """

    def __init__(
        self,
        model: BaseInfluenceModel,
        train_dataset: Optional[DatasetLike] = None,
        damping: Optional[float] = None,
        target_layers: Optional[List[int]] = None,
        n_ekfac_samples: Optional[int] = None,
        fisher_type: Literal["empirical", "true"] = "empirical",
        module_partition_size: Optional[int] = None,
        offload_activations_to_cpu: bool = False,
        layer_collection: str = "top_level",
        factors_path: Optional[str] = None,
        overwrite_factors: bool = False,
        damping_mode: str = "scalar",
        singular_block_policy: str = "zero",
    ):
        defaults = {"scalar": 1e-4, "relative": 0.1}
        if damping_mode not in defaults:
            raise ValueError("damping_mode must be either 'scalar' or 'relative'.")
        self.damping = defaults[damping_mode] if damping is None else damping
        _validate_kronecker_damping(self.damping, singular_block_policy)
        super().__init__(model, None)
        self.train_set = train_dataset
        self.damping_mode = damping_mode
        self.fisher_type = fisher_type
        self.layer_map = LayerParameterMap(model, target_layers, layer_collection)
        self.factors = _fit_or_load_kronecker(
            model, self.layer_map, "ekfac", fisher_type, n_ekfac_samples, factors_path, overwrite_factors,
            lambda: fit_ekfac_factors(
                model, train_dataset, self.layer_map, n_ekfac_samples, module_partition_size,
                offload_activations_to_cpu,
                fisher_type,
            ),
        )
        self.cardinality = self.factors.n_batches
        inverse = {}
        corrected = self.factors.Lambda_corrected
        assert corrected is not None
        with _without_autocast(model):
            for info in self.layer_map.layers_info:
                idx = info.layer_idx
                spectrum = corrected[idx]
                block_damping = (self.damping * self.backend.reduce_mean(spectrum)
                                 if damping_mode == "relative" else self.damping)
                inverse[idx] = _safe_inverse_eigenvalues(
                    spectrum, block_damping, max(info.n_out, info.n_in_eff), singular_block_policy, self.backend,
                )
        self._operator = _KroneckerBlockOperator(model, self.factors, inverse)
        self.factors.A.clear()
        self.factors.G.clear()

    def _compute_ihvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        return _kronecker_batch(self._operator, self.model, group_batch, use_gradient)

    @property
    def supports_query_preconditioning(self) -> bool:
        """
        Return ``True`` because the EK-FAC block inverse is fixed and self-adjoint.

        Returns
        -------
        supported
            Always ``True``.
        """
        return True

    def precondition_gradient(self, gradient: Tensor) -> Tensor:
        """
        Apply the self-adjoint EK-FAC inverse to flat gradient rows.

        Parameters
        ----------
        gradient
            Flat gradient tensor of shape ``(batch, nb_params)`` in watched parameter order.

        Returns
        -------
        preconditioned
            Tensor of shape ``(batch, nb_params)`` with zero entries on unmapped spans.
        """
        return self._operator.apply_flat(gradient)

    def _compute_hvp_single_batch(self, group_batch: Tuple[Tensor, ...], use_gradient: bool = True) -> Tensor:
        raise NotImplementedError("EK-FAC does not provide Hessian-vector products.")


class IHVPCalculator(Enum):
    """
    Inverse Hessian Vector Product Calculator selector enum.

    Members map method names to their IHVP classes: ``Exact`` (``ExactIHVP``), ``Cgd``
    (``ConjugateGradientDescentIHVP``), ``Lissa`` (``LissaIHVP``), ``Kfac`` (``KfacIHVP``),
    and ``Ekfac`` (``EkfacIHVP``).
    """
    Exact = ExactIHVP
    Cgd = ConjugateGradientDescentIHVP
    Lissa = LissaIHVP
    Kfac = KfacIHVP
    Ekfac = EkfacIHVP

    @staticmethod
    def from_string(ihvp_calculator: str) -> 'IHVPCalculator':
        """
        Resolve an ``IHVPCalculator`` enum member from its lowercase method name.

        Parameters
        ----------
        ihvp_calculator
            Lowercase method name: ``'exact'``, ``'cgd'``, ``'lissa'``, ``'kfac'``, or
            ``'ekfac'``. Unrecognized strings raise ``AssertionError``.

        Returns
        -------
        ihvp_calculator
            Matching ``IHVPCalculator`` enum member.
        """
        calculators = {method.name.lower(): method for method in IHVPCalculator}
        assert ihvp_calculator in calculators, f"Supported inverse Hessian calculators: {', '.join(calculators)}."
        return calculators[ihvp_calculator]
