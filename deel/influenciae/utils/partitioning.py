# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Utilities shared by factor and score partitioning code.
"""
import os
import shutil
import tempfile
from typing import Callable, List, Optional, Sequence, TypeVar


T = TypeVar("T")


def chunk_items(items: Sequence[T], chunk_size: int) -> List[List[T]]:
    """Split *items* into chunks of at most *chunk_size* entries."""
    return [list(items[i:i + chunk_size]) for i in range(0, len(items), chunk_size)]


def remove_path(path: str) -> None:
    """Remove a file or directory if it exists."""
    if not os.path.exists(path):
        return
    if os.path.isdir(path):
        shutil.rmtree(path)
    else:
        os.remove(path)


def atomic_write_directory(target_dir: str, writer: Callable[[str], None], prefix: str = ".tmp_partition_") -> None:
    """Atomically write a checkpoint directory by replacing it at the end."""
    parent_dir = os.path.dirname(target_dir) or "."
    os.makedirs(parent_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=prefix, dir=parent_dir)
    try:
        writer(tmp_dir)
        remove_path(target_dir)
        os.replace(tmp_dir, target_dir)
    except Exception:
        remove_path(tmp_dir)
        raise


def make_partition_dir(prefix: str, base_dir: Optional[str] = None) -> str:
    """Create a directory for temporary partition files."""
    if base_dir is None:
        return tempfile.mkdtemp(prefix=f"{prefix}_")

    os.makedirs(base_dir, exist_ok=True)
    return tempfile.mkdtemp(prefix=f"{prefix}_", dir=base_dir)


def cleanup_partition_dir(partition_dir: Optional[str], keep_artifacts: bool) -> None:
    """Cleanup temporary partition files unless explicitly preserved."""
    if partition_dir is None or keep_artifacts:
        return
    remove_path(partition_dir)
