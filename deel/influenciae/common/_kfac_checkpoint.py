# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Read and validate the on-disk v4 Kronecker factor format."""
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Set, Tuple, Union

import numpy as np

from ..types import Tensor
from ..utils.partitioning import replace_directory
from ._kfac_layout import LayerInfo, LayerParameterMap
from .backend import BaseBackend


_METADATA = "metadata.json"
_SCHEMA_VERSION = 4
_GUIDANCE = "Use a compatible checkpoint or recompute the factors with overwrite_factors=True."


def _signature(info: LayerInfo) -> Dict[str, Any]:
    weight_start, weight_end = info.weight_span
    bias_start, bias_end = info.bias_span if info.bias_span is not None else (None, None)
    return {
        "layer_idx": info.layer_idx,
        "layer_name": info.layer_name,
        "n_in": info.n_in,
        "n_out": info.n_out,
        "weight_shape": list(info.weight_shape),
        "bias_shape": list(info.bias_shape) if info.has_bias and info.bias_shape is not None else None,
        "has_bias": info.has_bias,
        "weight_flat_start": weight_start,
        "weight_flat_end": weight_end,
        "bias_flat_start": bias_start,
        "bias_flat_end": bias_end,
        "flat_start": weight_start,
        # v4 schema (5739c79) records the combined span end when bias immediately follows kernel.
        "flat_end": bias_end if bias_start == weight_end else weight_end,
    }


def _read_metadata(path: Path) -> Dict[str, Any]:
    with (path / _METADATA).open(encoding="utf-8") as file:
        metadata = json.load(file)
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")
    return metadata


def _tensor_path(path: Path, entry: Dict[str, Any]) -> Path:
    name = entry["file"]
    if not isinstance(name, str) or Path(name).name != name or Path(name).suffix not in (".npy", ".npz"):
        raise ValueError(f"invalid checkpoint tensor filename {name!r}")
    file = path / name
    if file.is_symlink():
        raise ValueError(f"checkpoint tensor {name!r} is a symbolic link")
    return file


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _has_checkpoint_signature(metadata: Dict[str, Any]) -> bool:
    return (
        _is_int(metadata.get("schema_version"))
        and metadata.get("method") in ("kfac", "ekfac")
        and isinstance(metadata.get("layers"), list)
        and _is_int(metadata.get("nb_params"))
    )


def _has_non_checkpoint_entries(path: Path) -> bool:
    return any(
        not file.is_file() or (file.name != _METADATA and file.suffix not in (".npy", ".npz"))
        for file in path.iterdir()
    )


def _known_checkpoint_files(path: Path, metadata: Dict[str, Any]) -> Optional[Set[str]]:
    known_files: Set[str] = {_METADATA}
    for layer in metadata["layers"]:
        if not isinstance(layer, dict) or not isinstance(layer.get("tensors"), dict):
            return None
        for entry in layer["tensors"].values():
            if not isinstance(entry, dict) or "file" not in entry:
                return None
            known_files.add(_tensor_path(path, entry).name)
    return known_files


def checkpoint_available(path: Union[str, Path]) -> bool:
    """Return whether a target contains anything to load; reject non-directory targets."""
    path = Path(path)
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"Factor checkpoint path must be a directory: {path}")
    return path.exists() and any(path.iterdir())


def check_checkpoint_directory(path: Union[str, Path]) -> None:
    """Reject a non-empty directory that contains unrelated files rather than a checkpoint."""
    path = Path(path)
    if not checkpoint_available(path):
        return
    metadata_path = path / _METADATA
    if metadata_path.is_symlink():
        return
    unrelated_msg = f"Refusing to use directory with unrelated files at {path}. Choose a new factors_path."
    if not metadata_path.is_file():
        raise ValueError(unrelated_msg)
    try:
        metadata = _read_metadata(path)
    except (OSError, ValueError):
        if _has_non_checkpoint_entries(path):
            raise ValueError(unrelated_msg) from None
        return
    if not _has_checkpoint_signature(metadata):
        raise ValueError(unrelated_msg)
    try:
        known_files = _known_checkpoint_files(path, metadata)
    except ValueError:
        known_files = None
    if known_files is not None:
        has_unrelated = any(file.name not in known_files or not file.is_file() for file in path.iterdir())
    else:
        has_unrelated = _has_non_checkpoint_entries(path)
    if has_unrelated:
        raise ValueError(unrelated_msg)


def check_writable_checkpoint(path: Union[str, Path], overwrite: bool) -> None:
    """Only allow replacing directories identifiable as factor checkpoints."""
    path = Path(path)
    if not checkpoint_available(path):
        return
    if not overwrite:
        raise FileExistsError(f"Factor checkpoint already exists: {path}")
    try:
        if (path / _METADATA).is_symlink():
            raise ValueError("metadata is a symbolic link")
        metadata = _read_metadata(path)
        if not _has_checkpoint_signature(metadata):
            raise ValueError("metadata is missing a recognizable factor checkpoint signature")
        known_files = {_METADATA}
        for layer in metadata["layers"]:
            known_files.update(_tensor_path(path, entry).name for entry in layer.get("tensors", {}).values())
        if any(file.name not in known_files or not file.is_file() for file in path.iterdir()):
            raise ValueError("directory contains files not listed in the factor checkpoint")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Refusing to overwrite unrelated files in {path}. Choose a new factors_path.") from exc


def _tensor_shapes(info: LayerInfo, method: str) -> Dict[str, Tuple[int, ...]]:
    shapes: Dict[str, Tuple[int, ...]] = {"A": (info.n_in_eff, info.n_in_eff), "G": (info.n_out, info.n_out)}
    if method == "ekfac":
        shapes.update(
            Q_A=shapes["A"], Q_G=shapes["G"], Lambda_A=(info.n_in_eff,), Lambda_G=(info.n_out,),
            Lambda_corrected=(info.n_in_eff * info.n_out,),
        )
    return shapes


def _block_arrays(
    path: Path,
    layer_map: LayerParameterMap,
    backend: BaseBackend,
    expected: Dict[str, Any],
) -> Iterator[Tuple[LayerInfo, str, Tensor, np.ndarray]]:
    metadata = _read_metadata(path)
    for key, value in expected.items():
        if key not in metadata or metadata[key] != value:
            raise ValueError(f"{key} mismatch: expected {value!r}, found {metadata.get(key)!r}")
    layers = metadata["layers"]
    if not isinstance(layers, list) or len(layers) != len(layer_map.layers_info):
        raise ValueError("layer count does not match the watched blocks")
    for info, entry in zip(layer_map.layers_info, layers):
        for key, value in _signature(info).items():
            if key not in entry or entry[key] != value:
                raise ValueError(f"layer {info.layer_idx}: incompatible {key}")
        tensors = entry["tensors"]
        shapes = _tensor_shapes(info, expected["method"])
        if tensors.keys() != shapes.keys():
            raise ValueError(f"layer {info.layer_idx}: expected tensors {sorted(shapes)}")
        weight, _ = backend.get_layer_weight_and_bias(info.layer)
        reference = backend.normalize_weights_to_watch([weight])[0]
        if reference.dtype not in (backend.float32_dtype(), backend.float64_dtype()):
            raise ValueError(f"layer {info.layer_idx}: expected a float32 or float64 kernel")
        dtype = np.dtype("float64" if reference.dtype == backend.float64_dtype() else "float32")
        for name, shape in shapes.items():
            tensor_entry = tensors[name]
            file = _tensor_path(path, tensor_entry)
            if file.suffix == ".npz":
                with np.load(file, allow_pickle=False) as archive:
                    array = archive[name]
            else:
                array = np.load(file, allow_pickle=False)
            if (
                array.shape != shape
                or array.dtype != dtype
                or tensor_entry["shape"] != list(shape)
                or tensor_entry["dtype"] != str(dtype)
            ):
                raise ValueError(f"layer {info.layer_idx}: {name} must have shape {shape} and dtype {dtype}")
            yield info, name, reference, array


def read_checkpoint(
    path: Union[str, Path],
    layer_map: LayerParameterMap,
    backend: BaseBackend,
    expected: Dict[str, Any],
) -> Dict[int, Dict[str, Tensor]]:
    """Load complete, layout-checked factors in one snapshot."""
    path = Path(path)
    if path.is_symlink() or (path / _METADATA).is_symlink():
        raise ValueError(f"Factor checkpoint cannot be a symbolic link: {path}")
    try:
        identity = path.stat()
        blocks: Dict[int, Dict[str, Tensor]] = {}
        for info, name, reference, array in _block_arrays(path, layer_map, backend, expected):
            blocks.setdefault(info.layer_idx, {})[name] = backend.to_device(backend.convert_to_tensor(array), reference)
        final = path.stat()
        if (final.st_dev, final.st_ino, final.st_mtime_ns) != (identity.st_dev, identity.st_ino, identity.st_mtime_ns):
            raise ValueError("checkpoint changed during loading; retry the read")
        return blocks
    except (OSError, ValueError, TypeError, KeyError, AttributeError, EOFError) as exc:
        raise ValueError(f"Invalid factor checkpoint at {path}: {exc}. {_GUIDANCE}") from exc


def write_checkpoint(
    path: Union[str, Path],
    layer_map: LayerParameterMap,
    backend: BaseBackend,
    expected: Dict[str, Any],
    tensors: Dict[str, Any],
    overwrite: bool,
) -> None:
    """Stage v4 data, validate it independently of the writer, then publish."""
    path = Path(path)

    def write(stage: Path) -> None:
        metadata = {**expected, "layers": []}
        for info in layer_map.layers_info:
            idx = info.layer_idx
            entries = {}
            for name in _tensor_shapes(info, expected["method"]):
                tensor = tensors[name][idx]
                if name == "Lambda_corrected":
                    tensor = backend.reshape(tensor, (-1,))
                array = backend.to_numpy(tensor)
                filename = f"{name}_layer_{idx}.npy"
                np.save(stage / filename, array, allow_pickle=False)
                entries[name] = {"file": filename, "shape": list(array.shape), "dtype": str(array.dtype)}
            metadata["layers"].append({**_signature(info), "tensors": entries})
        with (stage / _METADATA).open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, sort_keys=True)
        # Consume validation one tensor at a time; don't duplicate factors on the accelerator.
        for _ in _block_arrays(stage, layer_map, backend, expected):
            pass

    replace_directory(path, write, lambda: check_writable_checkpoint(path, overwrite))


def checkpoint_options(
    layer_map: LayerParameterMap,
    method: str,
    fisher_type: str,
    loss_config: Optional[Dict[str, Any]],
    n_ekfac_samples: Optional[int],
) -> Dict[str, Any]:
    """The subset of v4 options that identifies a compatible fit."""
    options: Dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "method": method,
        "fisher_type": fisher_type,
        "true_fisher_loss_config": loss_config,
        "layer_collection": layer_map.layer_collection,
        "nb_params": layer_map.nb_params,
    }
    if method == "ekfac":
        options["n_ekfac_samples"] = n_ekfac_samples
    return options
