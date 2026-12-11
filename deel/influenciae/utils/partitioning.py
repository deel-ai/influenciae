# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Small helpers for work that needs multiple dataset passes."""
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
from typing import Any, Callable, Iterator, Sequence, TypeVar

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
    shape: Any = getattr(value, "shape", None)
    return value[start:end] if shape is not None and len(shape) and shape[0] == batch_size else value


def replace_directory(target: Path, writer: Callable[[Path], None], check_target: Callable[[], None]) -> None:
    """Publish a validated sibling directory, restoring a prior target on failure."""
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_name(f".{target.name}.lock")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Another checkpoint writer holds {lock}.") from exc
    stage = None
    backup = lock / "previous"
    try:
        check_target()
        stage = Path(mkdtemp(prefix=f".{target.name}.stage-", dir=target.parent))
        writer(stage)
        check_target()
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(stage, target)
        except BaseException:
            if backup.exists():
                os.replace(backup, target)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
        # Keep the backup and lock intact if even the rollback failed.
        if not backup.exists():
            lock.rmdir()
