# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Configuration for dense first-order query-side scoring."""
from dataclasses import dataclass
from enum import Enum
from numbers import Integral


class PreconditioningMode(str, Enum):
    """Choose whether to apply the inverse to training or query gradients."""

    TRAIN = "train"
    QUERY = "query"


@dataclass(frozen=True)
class QueryBatchingConfig:
    """Bound the number of query batches grouped and the training Jacobian size."""

    query_gradient_accumulation_steps: int = 1
    score_data_partitions: int = 1

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Check that both options are positive integer counts."""
        for field in ("query_gradient_accumulation_steps", "score_data_partitions"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{field} must be a positive integer.")
