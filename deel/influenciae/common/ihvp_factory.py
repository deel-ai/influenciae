# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Module defining the interface and classes that implement factories for objects of
class InverseHessianVectorProduct. This will prove itself useful for creating
the objects necessary for computing the different (I)HVPs in second order influence
functions.
"""
from abc import abstractmethod
from typing import Any, Dict, List, Literal, Optional, Union

from .model_wrappers import InfluenceModel
from .inverse_hessian_vector_product import (
    InverseHessianVectorProduct,
    ExactIHVP,
    ConjugateGradientDescentIHVP,
    EkfacIHVP,
    LissaIHVP,
    KfacIHVP,
)

from ..types import DatasetLike, Model


class InverseHessianVectorProductFactory:
    """
    The base interface for InverseHessianVectorProduct factories.
    """
    @abstractmethod
    def build(self, model_influence: InfluenceModel, dataset: DatasetLike) -> InverseHessianVectorProduct:
        """
        Creates an instance of an InverseHessianVectorProduct class with the provided
        parameters.

        Parameters
        ----------
        model_influence
            A model implementing the InfluenceModel interface.
        dataset
            A batched dataset (tf.data.Dataset or PyTorch DataLoader) containing
            the model's (full or partial) training dataset.

        Returns
        -------
        ihvp
            An instance of an InverseHessianVectorProduct class.
        """
        raise NotImplementedError()


class KfacIHVPFactory(InverseHessianVectorProductFactory):
    """
    Factory that stores K-FAC configuration and fits or loads a ``KfacIHVP`` on ``build``.

    Constructing the factory only records the options; curvature fitting or v4 checkpoint
    loading happens when ``build(model_influence, dataset)`` is called.

    Parameters
    ----------
    damping
        Finite, non-negative scalar added to the Kronecker eigenvalue spectrum before
        inversion. Defaults to ``1e-4``.
    target_layers
        Optional sequence of distinct layer indices within ``layer_collection`` to include.
        If ``None``, all watched supported affine layers in the collection are selected.
    fisher_type
        Curvature estimator: ``"empirical"`` (default, weighted loss on observed targets) or
        ``"true"`` (sampled negative log-likelihood from a supported built-in loss).
    module_partition_size
        Optional positive integer bounding how many selected layers are captured per pass over
        ``dataset``. Multi-partition fits require a re-iterable dataset. If ``None``, all
        selected layers are captured in one pass.
    offload_activations_to_cpu
        If ``True``, moves captured activations and preactivation derivatives to CPU during
        accumulation to trade transfer cost for lower accelerator memory. Defaults to ``False``.
    layer_collection
        Layer traversal strategy: ``"top_level"`` (default) or ``"recursive"``.
    factors_path
        Optional directory path for saving or reloading v4 factor checkpoints. If ``None``,
        disk persistence is disabled.
    overwrite_factors
        If ``True``, recomputes and atomically replaces an existing recognized checkpoint at
        ``factors_path``. Unrelated directories are never overwritten. Defaults to ``False``.
    singular_block_policy
        How to handle zero or subnormal damped eigenvalues (e.g. when ``damping=0``):
        ``"zero"`` (default, project unresolved directions to zero) or ``"raise"``.
    """

    def __init__(
        self,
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
        self._options: Dict[str, Any] = {
            "damping": damping,
            "target_layers": target_layers,
            "fisher_type": fisher_type,
            "module_partition_size": module_partition_size,
            "offload_activations_to_cpu": offload_activations_to_cpu,
            "layer_collection": layer_collection,
            "factors_path": factors_path,
            "overwrite_factors": overwrite_factors,
            "singular_block_policy": singular_block_policy,
        }

    def build(self, model_influence: InfluenceModel, dataset: DatasetLike) -> KfacIHVP:
        """
        Instantiate ``KfacIHVP`` with the stored options, fitting factors or loading a checkpoint.

        Parameters
        ----------
        model_influence
            A model implementing the ``InfluenceModel`` interface.
        dataset
            A batched training dataset used to fit Kronecker factors (may be ``None`` when
            reloading a compatible v4 checkpoint from ``factors_path``).

        Returns
        -------
        kfac_ihvp
            A fitted or checkpoint-loaded ``KfacIHVP`` instance.
        """
        return KfacIHVP(model_influence, dataset, **self._options)


class EkfacIHVPFactory(InverseHessianVectorProductFactory):
    """
    Factory that stores EK-FAC configuration and fits or loads an ``EkfacIHVP`` on ``build``.

    Constructing the factory only records the options; eigenbasis fitting, spectrum correction,
    or v4 checkpoint loading happens when ``build(model_influence, dataset)`` is called.

    Parameters
    ----------
    damping
        Optional finite, non-negative damping value. If ``None``, defaults to ``1e-4`` when
        ``damping_mode="scalar"`` or ``0.1`` when ``damping_mode="relative"``.
    target_layers
        Optional sequence of distinct layer indices within ``layer_collection`` to include.
        If ``None``, all watched supported affine layers in the collection are selected.
    n_ekfac_samples
        Optional positive integer capping only the EK-FAC spectrum-correction pass to a prefix
        of examples. If ``None``, the full dataset is used for the correction pass.
    fisher_type
        Curvature estimator: ``"empirical"`` (default, weighted loss on observed targets) or
        ``"true"`` (sampled negative log-likelihood from a supported built-in loss).
    module_partition_size
        Optional positive integer bounding how many selected layers are captured per pass over
        ``dataset``. If ``None``, all selected layers are captured together.
    offload_activations_to_cpu
        If ``True``, moves captured activations and preactivation derivatives to CPU during
        accumulation. Defaults to ``False``.
    layer_collection
        Layer traversal strategy: ``"top_level"`` (default) or ``"recursive"``.
    factors_path
        Optional directory path for saving or reloading v4 factor checkpoints. If ``None``,
        disk persistence is disabled.
    overwrite_factors
        If ``True``, recomputes and atomically replaces an existing recognized checkpoint at
        ``factors_path``. Unrelated directories are never overwritten. Defaults to ``False``.
    damping_mode
        Damping schedule: ``"scalar"`` (default, adds ``damping`` directly) or ``"relative"``
        (adds ``damping`` times each block's mean corrected eigenvalue).
    singular_block_policy
        How to handle zero or subnormal damped eigenvalues: ``"zero"`` (default, project
        unresolved directions to zero) or ``"raise"``.
    """

    def __init__(
        self,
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
        self._options: Dict[str, Any] = {
            "damping": damping,
            "target_layers": target_layers,
            "n_ekfac_samples": n_ekfac_samples,
            "fisher_type": fisher_type,
            "module_partition_size": module_partition_size,
            "offload_activations_to_cpu": offload_activations_to_cpu,
            "layer_collection": layer_collection,
            "factors_path": factors_path,
            "overwrite_factors": overwrite_factors,
            "damping_mode": damping_mode,
            "singular_block_policy": singular_block_policy,
        }

    def build(self, model_influence: InfluenceModel, dataset: DatasetLike) -> EkfacIHVP:
        """
        Instantiate ``EkfacIHVP`` with the stored options, fitting factors or loading a checkpoint.

        Parameters
        ----------
        model_influence
            A model implementing the ``InfluenceModel`` interface.
        dataset
            A re-iterable batched training dataset used to fit Kronecker factors and the
            corrected spectrum (may be ``None`` when reloading a compatible v4 checkpoint from
            ``factors_path``).

        Returns
        -------
        ekfac_ihvp
            A fitted or checkpoint-loaded ``EkfacIHVP`` instance.
        """
        return EkfacIHVP(model_influence, dataset, **self._options)


class ExactIHVPFactory(InverseHessianVectorProductFactory):
    """
    A factory for instantiating ExactIHVP objects.
    """
    def build(self, model_influence: InfluenceModel, dataset: DatasetLike) -> InverseHessianVectorProduct:
        """
        Creates an instance of the ExactIHVP class for a given model
        implementing the InfluenceModel interface and its (full or partial) training dataset.

        Parameters
        ----------
        model_influence
            A model implementing the InfluenceModel interface.
        dataset
            A batched dataset (tf.data.Dataset or PyTorch DataLoader) containing
            the model's (full or partial) training dataset.

        Returns
        -------
        exact_ihvp
            An instance of the ExactIHVP class.
        """
        return ExactIHVP(model_influence, dataset)


class CGDIHVPFactory(InverseHessianVectorProductFactory):
    """
    A factory for instantiating ConjugateGradientDescentIHVP objects.

    Attributes
    ----------
    feature_extractor
        Either a feature-extractor model (TF or PyTorch) or the index of the layer of a
        whole model which will be cut into two for computing the influence vectors and scores.
    n_cgd_iters
        An integer specifying the amount of iterations of the optimizer to run before
        (prematurely) considering the optimization completed.
    extractor_layer
        The cutoff layer for the feature extractor, if specified in model format.
    """
    def __init__(
        self,
        feature_extractor: Union[int, Model] = -1,
        n_cgd_iters: int = 100,
        extractor_layer: Optional[Union[str, int]] = None
    ):
        self.n_cgd_iters = n_cgd_iters
        if isinstance(feature_extractor, int):
            self.extractor_layer: Union[str, int] = feature_extractor
            self.feature_extractor: Optional[Model] = None
        else:
            if extractor_layer is None:
                raise ValueError(
                    "If you provide a model as a feature extractor, you should also "
                    "provide the id of the last extracted layer"
                )
            self.extractor_layer = extractor_layer
            self.feature_extractor = feature_extractor

    def build(self, model_influence: InfluenceModel, dataset: DatasetLike) -> InverseHessianVectorProduct:
        """
        Creates an instance of the ConjugateGradientDescentIHVP class for the provided model and its
        corresponding (full or partial) training dataset.

        Parameters
        ----------
        model_influence
            A model implementing the InfluenceModel interface.
        dataset
            A batched dataset (tf.data.Dataset or PyTorch DataLoader) containing
            the model's (full or partial) training dataset.

        Returns
        -------
        cgd_ihvp
            An instance of the ConjugateGradientDescentIHVP class
        """
        return ConjugateGradientDescentIHVP(
            model_influence,
            self.extractor_layer,
            dataset,
            self.n_cgd_iters,
            self.feature_extractor,
        )


class LissaIHVPFactory(InverseHessianVectorProductFactory):
    """
    A factory for instantiating LissaIHVP objects.

    Attributes
    ----------
    feature_extractor
        Either a feature-extractor model (TF or PyTorch) or the index of the layer of a
        whole model which will be cut into two for computing the influence vectors and scores.
    n_cgd_iters
        An integer specifying the amount of iterations of the optimizer to run before
        (prematurely) considering the optimization completed.
    extractor_layer
        The cutoff layer for the feature extractor, if specified in model format.
    damping
        A damping parameter to regularize a nearly singular operator.
    scale
        A rescaling factor to verify the hypothesis of norm(operator / scale) < 1.
    """
    def __init__(
        self,
        feature_extractor: Union[int, Model] = -1,
        n_cgd_iters: int = 100,
        extractor_layer: Optional[Union[str, int]] = None,
        damping: float = 1e-4,
        scale: float = 10.
    ):
        self.n_cgd_iters = n_cgd_iters
        self.damping = damping
        self.scale = scale
        if isinstance(feature_extractor, int):
            self.extractor_layer: Union[str, int] = feature_extractor
            self.feature_extractor: Optional[Model] = None
        else:
            if extractor_layer is None:
                raise ValueError(
                    "If you provide a model as a feature extractor, you should also "
                    "provide the id of the last extracted layer"
                )
            self.extractor_layer = extractor_layer
            self.feature_extractor = feature_extractor

    def build(self, model_influence: InfluenceModel, dataset: DatasetLike) -> InverseHessianVectorProduct:
        """
        Creates an instance of the LissaIHVP class for the provided model and its
        corresponding (full or partial) training dataset.

        Parameters
        ----------
        model_influence
            A model implementing the InfluenceModel interface.
        dataset
            A batched dataset (tf.data.Dataset or PyTorch DataLoader) containing
            the model's (full or partial) training dataset.

        Returns
        -------
        lissa_ihvp
            An instance of the LissaIHVP class.
        """
        return LissaIHVP(
            model_influence,
            self.extractor_layer,
            dataset,
            self.n_cgd_iters,
            self.feature_extractor,
            self.damping,
            self.scale
        )
