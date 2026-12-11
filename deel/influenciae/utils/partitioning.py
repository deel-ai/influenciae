# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Small helpers for work that needs multiple dataset passes."""
from typing import Any, Iterator, Sequence, TypeVar

T = TypeVar("T")


def as_batch_tuple(batch: Any) -> tuple[Any, ...]:
    """Keep structured single inputs intact when unpacking dataset elements."""
    return tuple(batch) if isinstance(batch, (tuple, list)) else (batch,)


def is_one_shot(dataset):
    """Identify known one-pass iterables without calling ``iter(dataset)``."""
    return isinstance(dataset, Iterator) or (
        getattr(dataset, "_is_one_pass_iterator", False) and getattr(dataset, "_materialized", None) is None
    )


def chunk_items(items: Sequence[T], chunk_size: int) -> Iterator[Sequence[T]]:
    """Yield contiguous chunks of at most ``chunk_size`` items."""
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def slice_batch(value, start: int, end: int, batch_size: int):
    """Slice batch-aligned leaves, retaining scalar and shared values."""
    if isinstance(value, dict):
        return {key: slice_batch(item, start, end, batch_size) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(slice_batch(item, start, end, batch_size) for item in value)
    shape = getattr(value, "shape", ())
    return value[start:end] if len(shape) and shape[0] == batch_size else value
