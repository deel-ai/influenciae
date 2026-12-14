# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Configuration for dense first-order query-side scoring."""
from dataclasses import dataclass
from enum import Enum
from numbers import Integral


class PreconditioningMode(str, Enum):
    """
    Choose whether to apply a fixed inverse curvature operator on the training or query side.

    Values
    ------
    TRAIN : ``"train"``
        Default mode. Preconditions training gradients, enabling train-vector caching and
        custom nearest-neighbor indices.
    QUERY : ``"query"``
        Opt-in mode. Preconditions query gradients with the adjoint inverse and streams
        scores against training chunks without storing per-training-example influence vectors.
    """

    TRAIN = "train"
    QUERY = "query"


@dataclass(frozen=True)
class QueryBatchingConfig:
    """
    Configuration for dense first-order query-side preconditioning and streaming.

    Both fields must be strictly positive integers (booleans and values ``<= 0`` raise
    ``ValueError`` during initialization).

    Parameters
    ----------
    query_gradient_accumulation_steps
        Number of query batches grouped per full pass over ``train_set`` by stacking
        preconditioned query rows (not averaging). Defaults to ``1``. Must be ``1`` for
        nested single-batch views (``estimate_influence_values_query_batched`` and
        ``estimate_influence_values_in_batches``).
    score_data_partitions
        Maximum number of contiguous chunks into which each training batch is split before
        computing training Jacobians and scores, preserving uneven tail chunks. Defaults to
        ``1``. Distinct from K-FAC/EK-FAC fit-time ``module_partition_size``.
    """

    query_gradient_accumulation_steps: int = 1
    score_data_partitions: int = 1

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """
        Validate that both query-batching options are strictly positive integers.

        Raises ``ValueError`` if either ``query_gradient_accumulation_steps`` or
        ``score_data_partitions`` is a boolean, non-integral, or ``<= 0``.
        """
        for field in ("query_gradient_accumulation_steps", "score_data_partitions"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{field} must be a positive integer.")
