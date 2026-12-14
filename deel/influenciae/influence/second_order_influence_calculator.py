# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Module implementing a second order approximation for groups of data-points, where
pairwise interactions of how holding out one sample affects another in the group
that's being held out are now taken into account. This method was originally
presented in https://arxiv.org/abs/1911.00418 and it is supposed to greatly improve
the accuracy of the influence estimations for big groups of data.

Disclaimer: this method can be very computationally expensive, especially when calculating
the influence for a large number of weights.
"""
from typing import Optional, Union

from .base_group_influence import BaseGroupInfluenceCalculator
from ..common import ExactIHVP, ConjugateGradientDescentIHVP, LissaIHVP
from ..common import InfluenceModel
from ..common import InverseHessianVectorProduct, InverseHessianVectorProductFactory, IHVPCalculator
from ..common import EkfacIHVP, EkfacIHVPFactory, KfacIHVP, KfacIHVPFactory

from ..types import DatasetLike, Tensor


class SecondOrderInfluenceCalculator(BaseGroupInfluenceCalculator):
    """
    A class implementing the necessary methods to compute the different influence quantities
    (only for groups) using a second-order approximation, thus allowing us to take into
    account the pairwise interactions between points inside the group. For small groups of
    points, consider using the first order alternative if the computational cost is
    too high.

    Notes
    -----
    The methods currently implemented are available to evaluate groups of points:
    - Influence function vectors: the weights difference when removing groups of points.
    - Influence values/Cook's distance: a measure of reliance of the model on the group of points.

    This implementation is based on the following paper:
    [https://arxiv.org/abs/1911.00418](https://arxiv.org/abs/1911.00418)

    Parameters
    ----------
    model
        The model implementing the InfluenceModel interface (TensorFlow or PyTorch).
    dataset
        A batched dataset containing the training dataset over which we will estimate the
        inverse-hessian-vector product.
    ihvp_calculator
        IHVP selector or fitted instance supporting ordinary Hessian-vector products: a string
        (``'exact'``, ``'cgd'``, or ``'lissa'``), the corresponding ``IHVPCalculator`` enum
        member, a matching ``InverseHessianVectorProductFactory``, or a fitted
        ``ExactIHVP``, ``ConjugateGradientDescentIHVP``, or ``LissaIHVP`` instance. K-FAC and
        EK-FAC (in string, enum, factory, or fitted form) are rejected with ``ValueError``
        before fitting because they do not provide ``compute_hvp``.
    n_samples_for_hessian
        An integer indicating the amount of samples to take from the provided train dataset.
    shuffle_buffer_size
        An integer indicating the buffer size of the train dataset's shuffle operation -- when
        choosing the amount of samples for the hessian.
    """
    def __init__(
            self,
            model: InfluenceModel,
            dataset: DatasetLike,
            ihvp_calculator: Union[str, InverseHessianVectorProduct, InverseHessianVectorProductFactory,
                                   IHVPCalculator] = 'exact',
            n_samples_for_hessian: Optional[int] = None,
            shuffle_buffer_size: Optional[int] = 10000
    ):

        if ihvp_calculator in ("kfac", "ekfac", IHVPCalculator.Kfac, IHVPCalculator.Ekfac) or isinstance(
            ihvp_calculator, (KfacIHVP, EkfacIHVP, KfacIHVPFactory, EkfacIHVPFactory),
        ):
            raise ValueError("K-FAC and EK-FAC are not supported by SecondOrderInfluenceCalculator.")
        super().__init__(
            model,
            dataset,
            ihvp_calculator,
            n_samples_for_hessian,
            shuffle_buffer_size
        )

        self.train_size = self._backend.get_dataset_size(dataset)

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

        group_size = self._backend.get_dataset_size(group)
        fraction = self._backend.cast(
            group_size,
            self._backend.float32_dtype()
        ) / self._backend.cast(
            self.train_size,
            self._backend.float32_dtype()
        )

        train_size_float = self._backend.cast(self.train_size, self._backend.float32_dtype())
        one_minus_fraction = 1.0 - fraction
        one_minus_fraction_sq = one_minus_fraction * one_minus_fraction

        coeff_additive_term = (1.0 - 2.0 * fraction) / (one_minus_fraction_sq * train_size_float)
        coeff_pairwise_term = 1.0 / (one_minus_fraction_sq * train_size_float * train_size_float)

        additive = self._compute_additive_term(group)
        additive = self._scalar_multiply(additive, coeff_additive_term)

        pairwise = self._compute_pairwise_interactions(group)
        pairwise = self._scalar_multiply(pairwise, coeff_pairwise_term)

        influence_group = additive + pairwise
        influence_group = self._backend.transpose(influence_group)  # to get the right shape for the output

        return influence_group

    def _scalar_multiply(self, tensor: Tensor, scalar: Union[Tensor, float, int]) -> Tensor:
        """
        Multiply a tensor by a scalar.

        Parameters
        ----------
        tensor
            The tensor to multiply.
        scalar
            The scalar value.

        Returns
        -------
        result
            The multiplied tensor.
        """
        # Convert scalar to tensor if needed and multiply
        scalar_tensor = self._backend.cast(
            self._backend.constant(scalar) if not hasattr(scalar, 'dtype') else scalar,
            self._backend.get_dtype(tensor)
        )
        return self._backend.multiply(tensor, scalar_tensor)

    def _compute_additive_term(self, dataset: DatasetLike) -> Tensor:
        """
        Computes the additive term as per Basu et al.'s article. It accounts for the influence of each of the
        points that we wish to remove, without taking into account the interactions between each other

        Parameters
        ----------
        dataset
            A batched dataset containing the points we wish to remove

        Returns
        -------
        interactions
            A tensor containing the addition of the influence of the points in the group
        """
        ihvp_ds = self.ihvp_calculator.compute_ihvp(dataset)
        return self._reduce_ihvp_batches(ihvp_ds, keepdims=True)

    def _compute_pairwise_interactions(self, dataset: DatasetLike) -> Tensor:
        """
        Computes the term corresponding to the pairwise interactions as per Basu et al.'s article. It will
        contain all the interactions between each of the points with each of the other points.

        Disclaimer: this term can be quite computationally intensive to calculate, as there are 3 nested hessian-vector
        products. Thus, it can also be a source of numerical instability when using an approximate version of an
        IHVP calculator.

        Parameters
        ----------
        dataset
            A batched dataset containing the points we wish to remove

        Returns
        -------
        interactions
            A tensor containing the sum of all the interactions of each point we are removing with each other point
            of the group
        """
        local_ihvp: Union[ExactIHVP, ConjugateGradientDescentIHVP, LissaIHVP]
        if isinstance(self.ihvp_calculator, ExactIHVP):
            local_ihvp = ExactIHVP(self.model, dataset)
        elif isinstance(self.ihvp_calculator, ConjugateGradientDescentIHVP):
            local_ihvp = ConjugateGradientDescentIHVP(self.model, self.ihvp_calculator.extractor_layer,
                                                      dataset, self.ihvp_calculator.n_opt_iters,
                                                      self.ihvp_calculator.feature_extractor)
        elif isinstance(self.ihvp_calculator, LissaIHVP):
            local_ihvp = LissaIHVP(self.model, self.ihvp_calculator.extractor_layer,
                                   dataset, self.ihvp_calculator.n_opt_iters,
                                   self.ihvp_calculator.feature_extractor)
        else:
            raise TypeError("Unsupported IHVP calculator type for second-order interactions.")

        ihvp_ds = self.ihvp_calculator.compute_ihvp(dataset)
        reduced_ihvp = self._reduce_ihvp_batches(ihvp_ds, keepdims=False)

        # Create a dataset from the reduced IHVP
        batch_size = self._backend.get_dataset_batch_size(dataset)
        reduced_ihvp_ds = self._backend.create_dataset_from_tensors(reduced_ihvp, batch_size)

        # Compute HVP
        local_hvp = local_ihvp.compute_hvp(reduced_ihvp_ds, use_gradient=False)
        local_hvp_batched = self._backend.batch_dataset(local_hvp, batch_size)

        # Compute final IHVP
        interactions = self.ihvp_calculator.compute_ihvp(
            local_hvp_batched, use_gradient=False
        )

        # Multiply by dataset size and return single element
        ds_size = self._backend.get_dataset_size(dataset)

        result = None
        for batch in interactions:
            scaled_batch = self._scalar_multiply(batch, self._backend.cast(ds_size, self._backend.get_dtype(batch)))
            if result is None:
                result = scaled_batch
            else:
                result = result + scaled_batch

        assert result is not None, "interactions dataset must not be empty"
        return result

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
            group_to_evaluate = group_train
        ds_size = self.assert_compatible_datasets(group_train, group_to_evaluate)

        influence = self._backend.transpose(self.compute_influence_vector_group(group_train))

        jacobian = self.model.batch_jacobian(group_to_evaluate)
        reduced_grads = self._backend.reduce_sum(
            self._backend.reshape(jacobian, (ds_size, -1)),
            axis=0, keepdims=True
        )

        return self._backend.matmul(reduced_grads, influence)
