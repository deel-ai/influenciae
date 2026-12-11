# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
K-FAC and EK-FAC Kronecker factor computation for Inverse Hessian Vector Products.

This module implements the Kronecker-Factored Approximate Curvature (K-FAC) and its
eigenvalue-corrected variant (EK-FAC) as described in:

- Martens & Grosse (2015), "Optimizing Neural Networks with Kronecker-Factored
  Approximate Curvature"
- Grosse & Martens (2016), "A Kronecker-Factored Approximate Fisher Matrix for
  Convolution Layers"
- Grosse et al. (2023), "Studying Large Language Model Generalization with Influence
  Functions" (arXiv:2308.03296)

Computational contract
----------------------
* Each supported layer (``nn.Linear`` / ``Dense`` or ``nn.Conv2d`` / ``Conv2D``)
  tracks its watched kernel and optional watched bias flat parameter spans
  independently. A frozen or unwatched bias is excluded from the layer's
  augmented input dimension.
* Activations ``a`` and preactivation derivatives ``delta = dL/dz`` are paired
  per invocation and kept on separate ``(example, position)`` axes.
* For K-FAC, factors follow the K-FAC-expand scaling:
  ``A_l = (1 / sum w_{s,t}) sum_{s,t} w_{s,t} a_{s,t} a_{s,t}^T`` and
  ``G_l = (1 / N) sum_{s,t} delta_{s,t} delta_{s,t}^T`` (excluding masked
  positions), so ``G_l kron A_l`` matches the expected scale of per-example
  gradients under position independence for both summed and averaged losses.
* For EK-FAC, each example's full parameter gradient matrix is formed across
  all positions and repeated invocations,
  ``M_s = sum_{c,t} delta_{s,c,t} a_{s,c,t}^T``, and corrected eigenvalues are
  ``Lambda_l = (1 / N) sum_s (Q_G^T M_s Q_A)^2``, preserving cross-position
  and cross-call terms.
* ``fisher_type="empirical"`` differentiates the model's configured loss on the
  observed targets; ``fisher_type="true"`` samples targets from the modeled
  predictive distribution and differentiates that distribution's negative
  log-likelihood score (rejecting unsupported loss configurations).
* In PyTorch, captured activations/gradients are detached immediately and
  factor accumulation, eigendecomposition, and diagonal correction execute
  outside autograd.
"""
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, cast
import warnings

import numpy as np

from ..types import DatasetLike, LossFunction, Tensor
from ..utils.partitioning import (
    atomic_write_directory,
    chunk_items,
    cleanup_partition_dir,
    make_partition_dir,
    merge_tensor_partitions_from_disk,
    write_tensor_partition_to_disk,
)
from .backend import BaseBackend
from .model_wrappers import BaseInfluenceModel


_FACTOR_CHECKPOINT_SCHEMA_VERSION = 3
_FACTOR_CHECKPOINT_METADATA_FILE = "metadata.json"
_CAPTURE_SEMANTICS_VERSION = "preactivation_per_example_v3"
_KFAC_LOCATION_SCALING = "expand"
_TRUE_FISHER_SCORE_SEMANTICS = "distribution_nll_v3"


def _no_grad_context(backend: BaseBackend) -> Any:
    """Return a ``torch.no_grad()`` context manager on PyTorch, else a no-op."""
    if backend.framework.value == "pytorch":
        import torch

        return torch.no_grad()
    return nullcontext()


def _detach_tensor(backend: BaseBackend, tensor: Any) -> Any:
    """Detach a tensor from PyTorch autograd (no-op on TensorFlow)."""
    if backend.framework.value == "pytorch" and hasattr(tensor, "detach"):
        return tensor.detach()
    return tensor


def _to_int(value: Any) -> int:
    """Convert backend scalar values to Python int."""
    try:
        return int(value)
    except TypeError:
        return int(value.numpy())


def _infer_batch_size(model_inp: Any, y_true: Any, backend: BaseBackend) -> int:
    """Infer the leading example batch size from *model_inp* (or fallback *y_true*)."""
    candidate = model_inp
    while isinstance(candidate, (list, tuple, dict)):
        if isinstance(candidate, dict):
            if not candidate:
                break
            candidate = next(iter(candidate.values()))
        else:
            if not candidate:
                break
            candidate = candidate[0]
    if candidate is not None and hasattr(candidate, "shape"):
        return _to_int(backend.get_batch_size(candidate))
    return _to_int(backend.get_batch_size(y_true))


def _slice_batch_leading_axis(obj: Any, count: int) -> Any:
    """Slice a batch tensor or nested batch container along axis 0 to *count* examples."""
    if obj is None:
        return None
    if isinstance(obj, tuple):
        return tuple(_slice_batch_leading_axis(item, count) for item in obj)
    if isinstance(obj, list):
        return [_slice_batch_leading_axis(item, count) for item in obj]
    if isinstance(obj, dict):
        return {key: _slice_batch_leading_axis(val, count) for key, val in obj.items()}
    if (hasattr(obj, "ndim") and obj.ndim == 0) or (hasattr(obj, "shape") and len(obj.shape) == 0):
        return obj
    return obj[:count]


def _validate_invocation_batch_size(
    info: "LayerInfo",
    invocation_batch_size: int,
    model_batch_size: int,
) -> None:
    """Reject flattened-token invocations whose leading axis does not match model batch size."""
    if invocation_batch_size != model_batch_size:
        raise ValueError(
            f"Layer '{info.layer_name}' (index {info.layer_idx}) was invoked with batch size "
            f"{invocation_batch_size}, which does not match model batch size {model_batch_size}. "
            "Flattened token invocations such as (B*T, D) cannot preserve per-example identity "
            "for K-FAC/EK-FAC curvature estimation; pass structured (B, T, D) inputs instead."
        )


def _check_forward_capture_coverage(
    layer_infos: List["LayerInfo"],
    seen_forward_layers: Set[int],
    total_batches: int,
) -> None:
    """Raise a clear RuntimeError if any mapped layer recorded zero forward invocations."""
    if total_batches <= 0:
        return
    missing = [
        f"'{info.layer_name}' (index {info.layer_idx})"
        for info in layer_infos if info.layer_idx not in seen_forward_layers
    ]
    if missing:
        raise RuntimeError(
            f"Mapped Keras layers {', '.join(missing)} recorded zero forward invocations "
            "during full-dataset curvature capture. Run the model eagerly (for example "
            "with run_eagerly=True or without pre-traced @tf.function call wrappers) so "
            "preactivation capture can intercept layer calls."
        )


def _extract_true_fisher_loss_config_pytorch(loss_function: LossFunction) -> Dict[str, Any]:
    """Validate a PyTorch loss for ``fisher_type='true'`` and return its canonical config."""
    from torch import nn  # pylint: disable=import-outside-toplevel

    if isinstance(loss_function, nn.MSELoss):
        return {
            "family": "gaussian",
            "from_logits": None,
            "axis": None,
            "ignore_index": None,
        }
    if isinstance(loss_function, nn.CrossEntropyLoss):
        if getattr(loss_function, "weight", None) is not None:
            raise ValueError(
                "fisher_type='true' does not support nn.CrossEntropyLoss with class weights."
            )
        if float(getattr(loss_function, "label_smoothing", 0.0)) != 0.0:
            raise ValueError(
                "fisher_type='true' does not support nn.CrossEntropyLoss with label_smoothing != 0."
            )
        return {
            "family": "categorical",
            "from_logits": True,
            "axis": 1,
            "ignore_index": int(getattr(loss_function, "ignore_index", -100)),
        }
    if isinstance(loss_function, nn.BCEWithLogitsLoss):
        if getattr(loss_function, "weight", None) is not None:
            raise ValueError(
                "fisher_type='true' does not support nn.BCEWithLogitsLoss with weight != None."
            )
        if getattr(loss_function, "pos_weight", None) is not None:
            raise ValueError(
                "fisher_type='true' does not support nn.BCEWithLogitsLoss with pos_weight != None."
            )
        return {
            "family": "bernoulli",
            "from_logits": True,
            "axis": None,
            "ignore_index": None,
        }
    if isinstance(loss_function, nn.BCELoss):
        if getattr(loss_function, "weight", None) is not None:
            raise ValueError(
                "fisher_type='true' does not support nn.BCELoss with weight != None."
            )
        return {
            "family": "bernoulli",
            "from_logits": False,
            "axis": None,
            "ignore_index": None,
        }
    raise ValueError(
        f"fisher_type='true' is not supported for loss {type(loss_function).__name__}; "
        "supported PyTorch losses are MSELoss, CrossEntropyLoss (unweighted, no label smoothing), "
        "BCEWithLogitsLoss (unweighted), and BCELoss (unweighted)."
    )


def _extract_true_fisher_loss_config_tensorflow(loss_function: LossFunction) -> Dict[str, Any]:
    """Validate a TensorFlow loss for ``fisher_type='true'`` and return its canonical config."""
    import tensorflow as tf  # pylint: disable=import-outside-toplevel

    if isinstance(loss_function, tf.keras.losses.MeanSquaredError):
        return {
            "family": "gaussian",
            "from_logits": None,
            "axis": None,
            "ignore_class": None,
        }
    if isinstance(
        loss_function,
        (
            tf.keras.losses.CategoricalCrossentropy,
            tf.keras.losses.SparseCategoricalCrossentropy,
        ),
    ):
        if float(_keras_loss_option(loss_function, "label_smoothing", 0.0) or 0.0) != 0.0:
            raise ValueError(
                f"fisher_type='true' does not support {type(loss_function).__name__} "
                "with label_smoothing != 0."
            )
        raw_axis = _keras_loss_option(loss_function, "axis", -1)
        axis = -1 if raw_axis is None else int(raw_axis)
        raw_ignore = _keras_loss_option(loss_function, "ignore_class", None)
        ignore_class = None if raw_ignore is None else int(raw_ignore)
        return {
            "family": "categorical",
            "from_logits": bool(_keras_loss_option(loss_function, "from_logits", False)),
            "axis": axis,
            "ignore_class": ignore_class,
        }
    if isinstance(loss_function, tf.keras.losses.BinaryCrossentropy):
        if float(_keras_loss_option(loss_function, "label_smoothing", 0.0) or 0.0) != 0.0:
            raise ValueError(
                f"fisher_type='true' does not support {type(loss_function).__name__} "
                "with label_smoothing != 0."
            )
        return {
            "family": "bernoulli",
            "from_logits": bool(_keras_loss_option(loss_function, "from_logits", False)),
            "axis": None,
            "ignore_class": None,
        }
    raise ValueError(
        f"fisher_type='true' is not supported for loss {type(loss_function).__name__}; "
        "supported TensorFlow losses are MeanSquaredError, CategoricalCrossentropy, "
        "SparseCategoricalCrossentropy, and BinaryCrossentropy (with label_smoothing=0)."
    )


def _extract_true_fisher_loss_config(
    loss_function: LossFunction,
    backend: BaseBackend,
) -> Dict[str, Any]:
    """Validate *loss_function* for ``fisher_type='true'`` and return its canonical config."""
    if backend.framework.value == "pytorch":
        return _extract_true_fisher_loss_config_pytorch(loss_function)
    return _extract_true_fisher_loss_config_tensorflow(loss_function)


def _shape_to_list(shape: Optional[Tuple[int, ...]]) -> Optional[List[Optional[int]]]:
    """Convert tensor shape tuples to JSON-serializable lists."""
    if shape is None:
        return None
    serialized_shape: List[Optional[int]] = []
    for dim in shape:
        if dim is None:
            serialized_shape.append(None)
        else:
            serialized_shape.append(int(dim))
    return serialized_shape


def _serialize_layer_infos(layer_infos: List["LayerInfo"]) -> List[Dict[str, Any]]:
    """Serialize layer signatures for checkpoint metadata."""
    serialized = []
    for info in layer_infos:
        serialized.append(
            {
                "layer_name": str(info.layer_name),
                "layer_idx": int(info.layer_idx),
                "flat_start": int(info.flat_start),
                "flat_end": int(info.flat_end),
                "weight_flat_start": int(info.weight_flat_start),
                "weight_flat_end": int(info.weight_flat_end),
                "bias_flat_start": None if info.bias_flat_start is None else int(info.bias_flat_start),
                "bias_flat_end": None if info.bias_flat_end is None else int(info.bias_flat_end),
                "has_bias": bool(info.has_bias),
                "weight_shape": _shape_to_list(info.weight_shape),
                "bias_shape": _shape_to_list(info.bias_shape),
                "n_in": int(info.n_in),
                "n_out": int(info.n_out),
            }
        )
    return serialized


def _read_checkpoint_metadata(path: str) -> Dict[str, Any]:
    """Load and validate the checkpoint metadata JSON file."""
    metadata_path = os.path.join(path, _FACTOR_CHECKPOINT_METADATA_FILE)
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(
            f"No factor checkpoint metadata found at '{metadata_path}'."
        )
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    if not isinstance(metadata, dict):
        raise ValueError("Factor checkpoint metadata must be a JSON object.")
    return metadata


def _write_checkpoint_metadata(path: str, metadata: Dict[str, Any]) -> None:
    """Write metadata.json for factor checkpoints."""
    metadata_path = os.path.join(path, _FACTOR_CHECKPOINT_METADATA_FILE)
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)


def _make_tensor_metadata(file_name: str, array: np.ndarray) -> Dict[str, Any]:
    """Create metadata entry for a saved tensor."""
    return {
        "file": file_name,
        "shape": [int(dim) for dim in array.shape],
        "dtype": str(array.dtype),
    }


def _validate_checkpoint_compatibility(
    metadata: Dict[str, Any],
    expected_method: str,
    expected_fisher_type: str,
    model: BaseInfluenceModel,
    layer_map: "LayerParameterMap",
    expected_n_ekfac_samples: Optional[int] = None,
) -> None:
    """Validate that checkpoint metadata matches the current model/configuration."""
    schema_version = metadata.get("schema_version")
    if schema_version != _FACTOR_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported factor checkpoint schema version "
            f"{schema_version!r}; expected {_FACTOR_CHECKPOINT_SCHEMA_VERSION}. "
            "Recompute factors with overwrite_factors=True."
        )

    capture_semantics = metadata.get("capture_semantics")
    if capture_semantics != _CAPTURE_SEMANTICS_VERSION:
        raise ValueError(
            "Factor checkpoint capture_semantics mismatch: "
            f"expected '{_CAPTURE_SEMANTICS_VERSION}', got {capture_semantics!r}."
        )

    location_scaling = metadata.get("kfac_location_scaling")
    if location_scaling != _KFAC_LOCATION_SCALING:
        raise ValueError(
            "Factor checkpoint kfac_location_scaling mismatch: "
            f"expected '{_KFAC_LOCATION_SCALING}', got {location_scaling!r}."
        )

    method = metadata.get("method")
    if method != expected_method:
        raise ValueError(
            f"Factor checkpoint method mismatch: expected '{expected_method}', got '{method}'."
        )

    fisher_type = metadata.get("fisher_type")
    if fisher_type != expected_fisher_type:
        raise ValueError(
            "Factor checkpoint fisher_type mismatch: "
            f"expected '{expected_fisher_type}', got '{fisher_type}'."
        )

    if expected_fisher_type == "true":
        score_semantics = metadata.get("true_fisher_score_semantics")
        if score_semantics != _TRUE_FISHER_SCORE_SEMANTICS:
            raise ValueError(
                "Factor checkpoint true_fisher_score_semantics mismatch: "
                f"expected '{_TRUE_FISHER_SCORE_SEMANTICS}', got {score_semantics!r}."
            )
        expected_loss_config = _extract_true_fisher_loss_config(
            model.loss_function,
            model.backend,
        )
        saved_loss_config = metadata.get("true_fisher_loss_config")
        if saved_loss_config != expected_loss_config:
            raise ValueError(
                "Factor checkpoint true_fisher_loss_config mismatch: "
                f"expected {expected_loss_config!r}, got {saved_loss_config!r}."
            )

    checkpoint_nb_params = metadata.get("nb_params")
    if checkpoint_nb_params != int(model.nb_params):
        raise ValueError(
            "Factor checkpoint nb_params mismatch: "
            f"expected {int(model.nb_params)}, got {checkpoint_nb_params}."
        )

    if expected_method == "ekfac":
        checkpoint_n_ekfac_samples = metadata.get("n_ekfac_samples")
        if checkpoint_n_ekfac_samples != expected_n_ekfac_samples:
            raise ValueError(
                "EK-FAC checkpoint n_ekfac_samples mismatch: "
                f"expected {expected_n_ekfac_samples}, got {checkpoint_n_ekfac_samples}."
            )

    checkpoint_layers = metadata.get("layers")
    if not isinstance(checkpoint_layers, list):
        raise ValueError("Factor checkpoint metadata must contain a 'layers' list.")

    current_layers = _serialize_layer_infos(layer_map.layers_info)
    if len(checkpoint_layers) != len(current_layers):
        raise ValueError(
            "Factor checkpoint layer count mismatch: "
            f"expected {len(current_layers)}, got {len(checkpoint_layers)}."
        )

    layer_collection = metadata.get("layer_collection")
    if layer_collection != layer_map.layer_collection:
        raise ValueError(
            "Factor checkpoint layer_collection mismatch: "
            f"expected '{layer_map.layer_collection}', got '{layer_collection}'."
        )

    compared_fields = (
        "layer_name",
        "layer_idx",
        "weight_flat_start",
        "weight_flat_end",
        "bias_flat_start",
        "bias_flat_end",
        "has_bias",
        "weight_shape",
        "bias_shape",
        "n_in",
        "n_out",
    )
    for layer_position, (saved_layer, current_layer) in enumerate(zip(checkpoint_layers, current_layers)):
        if not isinstance(saved_layer, dict):
            raise ValueError(
                f"Invalid layer metadata at position {layer_position}: expected object."
            )
        for field in compared_fields:
            if saved_layer.get(field) != current_layer[field]:
                raise ValueError(
                    "Factor checkpoint layer signature mismatch at position "
                    f"{layer_position} for field '{field}': "
                    f"expected {current_layer[field]!r}, got {saved_layer.get(field)!r}."
                )


def _load_tensor_from_checkpoint(
    backend: BaseBackend,
    checkpoint_dir: str,
    layer_idx: int,
    tensor_name: str,
    tensor_metadata: Dict[str, Any],
    reference_tensor: Optional[Tensor],
) -> Tensor:
    """Load a tensor from checkpoint metadata and move it to the target device."""
    file_name = tensor_metadata.get("file")
    if not isinstance(file_name, str):
        raise ValueError(
            f"Invalid checkpoint metadata for layer {layer_idx} tensor '{tensor_name}': missing file name."
        )

    tensor_path = os.path.join(checkpoint_dir, file_name)
    if not os.path.isfile(tensor_path):
        raise FileNotFoundError(
            f"Missing checkpoint tensor file for layer {layer_idx} tensor '{tensor_name}': '{tensor_path}'."
        )

    tensor_array = np.load(tensor_path, allow_pickle=False)

    expected_shape = tensor_metadata.get("shape")
    if expected_shape is not None:
        expected_shape_tuple = tuple(int(dim) for dim in expected_shape)
        if tuple(tensor_array.shape) != expected_shape_tuple:
            raise ValueError(
                f"Checkpoint tensor shape mismatch for layer {layer_idx} tensor '{tensor_name}': "
                f"expected {expected_shape_tuple}, got {tuple(tensor_array.shape)}."
            )

    tensor = backend.convert_to_tensor(tensor_array)
    return backend.to_device(tensor, reference=reference_tensor)


# ---------------------------------------------------------------------------
# Shared math & layout helpers
# ---------------------------------------------------------------------------

def symmetrize_and_eigh(matrix: Tensor, backend: BaseBackend) -> Tuple[Tensor, Tensor]:
    """Symmetrize *matrix*, run float64 ``eigh`` outside autograd, clamp tiny negative noise."""
    with _no_grad_context(backend):
        mat = _detach_tensor(backend, matrix)
        sym = 0.5 * (mat + backend.transpose(mat))
        orig_dtype = backend.get_dtype(sym)
        lam, eigvecs = backend.eigh(backend.cast(sym, backend.float64_dtype()))
        lam = backend.maximum(lam, backend.zeros_like(lam))
        return backend.cast(lam, orig_dtype), backend.cast(eigvecs, orig_dtype)


def _derive_layer_dimensions(
    layer: Any,
    weight_shape: Tuple[int, ...],
    backend: BaseBackend,
) -> Tuple[int, int]:
    """Return ``(n_in, n_out)`` for a supported Linear/Dense or Conv2d/Conv2D layer."""
    if backend.framework.value == "pytorch":
        if backend.is_linear_layer(layer):
            if len(weight_shape) != 2:
                raise ValueError(
                    f"Unsupported PyTorch Linear weight shape {weight_shape}; expected 2-D."
                )
            return int(weight_shape[1]), int(weight_shape[0])
        if backend.is_conv2d_layer(layer):
            if len(weight_shape) != 4:
                raise ValueError(
                    f"Unsupported PyTorch Conv2d weight shape {weight_shape}; expected 4-D."
                )
            n_out = int(weight_shape[0])
            n_in = int(weight_shape[1]) * int(weight_shape[2]) * int(weight_shape[3])
            return n_in, n_out
    else:
        if backend.is_linear_layer(layer):
            if len(weight_shape) != 2:
                raise ValueError(
                    f"Unsupported Keras Dense kernel shape {weight_shape}; expected 2-D."
                )
            return int(weight_shape[0]), int(weight_shape[1])
        if backend.is_conv2d_layer(layer):
            if len(weight_shape) != 4:
                raise ValueError(
                    f"Unsupported Keras Conv2D kernel shape {weight_shape}; expected 4-D."
                )
            n_in = int(weight_shape[0]) * int(weight_shape[1]) * int(weight_shape[2])
            n_out = int(weight_shape[3])
            return n_in, n_out

    raise ValueError(f"Unsupported layer type {type(layer).__name__} for K-FAC.")


def _keras_loss_option(loss_function: Any, key: str, default: Any = None) -> Any:
    """Read a Keras loss configuration option across Keras 2 and Keras 3."""
    if hasattr(loss_function, key):
        return getattr(loss_function, key)
    fn_kwargs = getattr(loss_function, "_fn_kwargs", None)
    if isinstance(fn_kwargs, dict) and key in fn_kwargs:
        return fn_kwargs[key]
    get_config = getattr(loss_function, "get_config", None)
    if callable(get_config):
        try:
            cfg = get_config()
            if isinstance(cfg, dict) and key in cfg:
                return cfg[key]
        except Exception:  # pylint: disable=broad-except
            pass
    return default


def _keras_has_nonlinear_activation(layer: Any) -> bool:
    """Return whether a Keras layer has a non-identity inline activation."""
    import tensorflow as tf

    activation = getattr(layer, "activation", None)
    if activation is None:
        return False
    if activation is tf.keras.activations.linear:
        return False
    return getattr(activation, "__name__", None) != "linear"


def validate_layer_capture_support(info: "LayerInfo", backend: BaseBackend) -> None:
    """Validate that a layer's configuration is faithfully supported by K-FAC factor capture."""
    layer = info.layer
    if backend.framework.value == "pytorch":
        if backend.is_conv2d_layer(layer):
            if getattr(layer, "groups", 1) != 1:
                raise ValueError(
                    f"Layer '{info.layer_name}' uses Conv2d groups={layer.groups}, "
                    "which is not supported by K-FAC patch extraction (only groups=1 is supported)."
                )
            padding_mode = getattr(layer, "padding_mode", "zeros")
            if padding_mode != "zeros":
                raise ValueError(
                    f"Layer '{info.layer_name}' uses Conv2d padding_mode='{padding_mode}', "
                    "which is not supported by K-FAC patch extraction (only padding_mode='zeros' is supported)."
                )
            padding = getattr(layer, "padding", (0, 0))
            if isinstance(padding, str):
                if padding not in ("valid", "same"):
                    raise ValueError(
                        f"Layer '{info.layer_name}' uses unsupported Conv2d padding={padding!r}."
                    )
            elif isinstance(padding, int):
                if padding < 0:
                    raise ValueError(
                        f"Layer '{info.layer_name}' uses negative Conv2d padding={padding!r}."
                    )
            elif (
                isinstance(padding, tuple)
                and len(padding) == 2
                and all(isinstance(p, int) and p >= 0 for p in padding)
            ):
                pass
            else:
                raise ValueError(
                    f"Layer '{info.layer_name}' uses unsupported Conv2d padding={padding!r}."
                )
        return

    # TensorFlow / Keras validation
    import tensorflow as tf

    if getattr(layer, "lora_enabled", False):
        raise ValueError(
            f"Layer '{info.layer_name}' has LoRA enabled, which is not supported by K-FAC capture."
        )
    if getattr(layer, "quantization_mode", None) is not None:
        raise ValueError(
            f"Layer '{info.layer_name}' uses quantization_mode={layer.quantization_mode!r}, "
            "which is not supported by K-FAC capture."
        )

    if backend.is_conv2d_layer(layer):
        data_format = getattr(layer, "data_format", "channels_last")
        if data_format != "channels_last":
            raise ValueError(
                f"Layer '{info.layer_name}' uses Conv2D data_format='{data_format}', "
                "which is not supported by K-FAC patch extraction (only 'channels_last' is supported)."
            )
        groups = getattr(layer, "groups", 1)
        if groups != 1:
            raise ValueError(
                f"Layer '{info.layer_name}' uses Conv2D groups={groups}, "
                "which is not supported by K-FAC patch extraction (only groups=1 is supported)."
            )
        padding = getattr(layer, "padding", "valid")
        if not isinstance(padding, str) or padding.lower() not in ("valid", "same"):
            raise ValueError(
                f"Layer '{info.layer_name}' uses unsupported Conv2D padding={padding!r} "
                "(only 'valid' and 'same' are supported)."
            )
        dilation_rate = getattr(layer, "dilation_rate", (1, 1))
        if not (isinstance(dilation_rate, (tuple, list)) and len(dilation_rate) == 2):
            raise ValueError(
                f"Layer '{info.layer_name}' uses unsupported Conv2D dilation_rate={dilation_rate!r}."
            )
        strides = getattr(layer, "strides", (1, 1))
        if any(int(s) > 1 for s in strides) and any(int(d) > 1 for d in dilation_rate):
            raise ValueError(
                f"Layer '{info.layer_name}' combines strides={strides} with dilation_rate={dilation_rate}, "
                "which is not supported by K-FAC patch extraction."
            )

    if _keras_has_nonlinear_activation(layer):
        if type(layer) not in (tf.keras.layers.Dense, tf.keras.layers.Conv2D):
            raise ValueError(
                f"Layer '{info.layer_name}' ({type(layer).__name__}) has an inline activation "
                "on a custom subclass; K-FAC cannot faithfully extract its preactivation derivative. "
                "Separate the activation into its own layer."
            )


def pack_layer_gradient(
    grads: Tensor,
    info: "LayerInfo",
    backend: BaseBackend,
) -> Tensor:
    """Pack a layer's watched flat gradient slice(s) into its augmented matrix layout.

    * TensorFlow: ``(batch, n_in_eff, n_out)`` with bias as the last row when watched.
    * PyTorch: ``(batch, n_out, n_in_eff)`` with bias as the last column when watched.
    """
    batch_size = backend.get_batch_size(grads)
    weight_slice = grads[:, info.weight_flat_start:info.weight_flat_end]

    if backend.framework.value == "tensorflow":
        mat = backend.reshape(weight_slice, (batch_size, info.n_in, info.n_out))
        if info.has_bias:
            assert info.bias_flat_start is not None and info.bias_flat_end is not None
            bias_slice = grads[:, info.bias_flat_start:info.bias_flat_end]
            bias_row = backend.reshape(bias_slice, (batch_size, 1, info.n_out))
            mat = backend.concat([mat, bias_row], axis=1)
        return mat

    mat = backend.reshape(weight_slice, (batch_size, info.n_out, info.n_in))
    if info.has_bias:
        assert info.bias_flat_start is not None and info.bias_flat_end is not None
        bias_slice = grads[:, info.bias_flat_start:info.bias_flat_end]
        bias_col = backend.reshape(bias_slice, (batch_size, info.n_out, 1))
        mat = backend.concat([mat, bias_col], axis=2)
    return mat


def unpack_layer_gradient(
    layer_mat: Tensor,
    info: "LayerInfo",
    backend: BaseBackend,
) -> List[Tuple[int, int, Tensor]]:
    """Unpack an augmented layer matrix back into ``(flat_start, flat_end, flat_tensor)`` spans."""
    batch_size = backend.get_batch_size(layer_mat)
    spans: List[Tuple[int, int, Tensor]] = []

    if backend.framework.value == "tensorflow":
        weight_mat = layer_mat[:, :info.n_in, :]
        weight_flat = backend.reshape(weight_mat, (batch_size, info.n_in * info.n_out))
        spans.append((info.weight_flat_start, info.weight_flat_end, weight_flat))
        if info.has_bias:
            assert info.bias_flat_start is not None and info.bias_flat_end is not None
            bias_mat = layer_mat[:, info.n_in:, :]
            bias_flat = backend.reshape(bias_mat, (batch_size, info.n_out))
            spans.append((info.bias_flat_start, info.bias_flat_end, bias_flat))
        return spans

    weight_mat = layer_mat[:, :, :info.n_in]
    weight_flat = backend.reshape(weight_mat, (batch_size, info.n_out * info.n_in))
    spans.append((info.weight_flat_start, info.weight_flat_end, weight_flat))
    if info.has_bias:
        assert info.bias_flat_start is not None and info.bias_flat_end is not None
        bias_mat = layer_mat[:, :, info.n_in:]
        bias_flat = backend.reshape(bias_mat, (batch_size, info.n_out))
        spans.append((info.bias_flat_start, info.bias_flat_end, bias_flat))
    return spans


def assemble_flat_gradients(
    spans: Sequence[Tuple[int, int, Tensor]],
    batch_size: Any,
    nb_params: int,
    reference_tensor: Tensor,
    backend: BaseBackend,
) -> Tensor:
    """Assemble per-parameter spans into a single ``(batch, nb_params)`` tensor in one concat."""
    if not spans:
        return backend.zeros_like(reference_tensor)

    sorted_spans = sorted(spans, key=lambda item: item[0])
    dtype = backend.get_dtype(reference_tensor)
    parts: List[Tensor] = []
    cursor = 0

    for start, end, tensor in sorted_spans:
        if start < cursor:
            raise ValueError(
                f"Overlapping parameter spans detected during flat assembly: "
                f"span [{start}, {end}) starts before cursor {cursor}."
            )
        if start > cursor:
            gap = backend.zeros((batch_size, start - cursor), dtype=dtype)
            gap = backend.to_device(gap, reference=reference_tensor)
            parts.append(gap)
        parts.append(tensor)
        cursor = end

    if cursor < nb_params:
        tail = backend.zeros((batch_size, nb_params - cursor), dtype=dtype)
        tail = backend.to_device(tail, reference=reference_tensor)
        parts.append(tail)

    if len(parts) == 1:
        return parts[0]
    return backend.concat(parts, axis=1)


# ---------------------------------------------------------------------------
# Helper data structures
# ---------------------------------------------------------------------------

@dataclass
class LayerInfo:
    """Metadata for a single K-FAC-supported layer.

    Attributes
    ----------
    layer
        The framework-specific layer object.
    layer_name
        Layer/module name as reported by backend traversal.
    layer_idx
        Index of the layer in the selected collection order
        (top-level or recursive).
    weight_shape
        Shape of the weight tensor as reported by the framework.
    has_bias
        Whether the layer has a bias parameter **and** that bias is watched
        in ``model.weights``.
    flat_start
        Start index of this layer's watched parameters in the flat gradient
        vector (equals ``weight_flat_start`` when contiguous).
    flat_end
        End index (exclusive) of this layer's watched parameters when
        contiguous (equals ``bias_flat_end`` if bias immediately follows
        weight, otherwise ``weight_flat_end``). Prefer ``weight_flat_start/end``
        and ``bias_flat_start/end`` when slicing.
    weight_flat_start
        Start index of this layer's kernel/weight in the flat gradient vector.
    weight_flat_end
        End index (exclusive) of this layer's kernel/weight in the flat vector.
    bias_flat_start
        Start index of this layer's bias in the flat gradient vector, or ``None``
        when no bias is watched.
    bias_flat_end
        End index (exclusive) of this layer's bias in the flat gradient vector,
        or ``None`` when no bias is watched.
    bias_shape
        Shape of the watched bias tensor, or ``None`` when no bias is watched.
    n_in
        Effective input feature size of the kernel (``in_features`` for Linear,
        ``c_in * kH * kW`` for Conv2d), excluding bias.
    n_out
        Output feature size of the kernel (``out_features`` / ``c_out``).
    """
    layer: Any
    layer_name: str
    layer_idx: int
    weight_shape: Tuple[int, ...]
    has_bias: bool
    flat_start: int
    flat_end: int
    weight_flat_start: int = 0
    weight_flat_end: int = 0
    bias_flat_start: Optional[int] = None
    bias_flat_end: Optional[int] = None
    bias_shape: Optional[Tuple[int, ...]] = None
    n_in: int = 0
    n_out: int = 0

    @property
    def n_in_eff(self) -> int:
        """Input dimension including the homogeneous bias coordinate if watched."""
        return self.n_in + (1 if self.has_bias else 0)

    @property
    def total_watched_params(self) -> int:
        """Total number of watched scalar parameters for this layer."""
        return self.n_out * self.n_in_eff


class LayerParameterMap:
    """Maps between flat gradient vectors and per-layer matrix representations.

    Parameters
    ----------
    model
        The influence model wrapper.
    backend
        The backend abstraction.
    target_layers
        If provided, restrict K-FAC to these layer indices only.
    layer_collection
        Layer traversal mode. ``"top_level"`` keeps previous behavior;
        ``"recursive"`` traverses nested submodules/layers.
    """

    def __init__(
        self,
        model: BaseInfluenceModel,
        backend: BaseBackend,
        target_layers: Optional[List[int]] = None,
        layer_collection: str = "top_level",
    ):
        self.backend = backend
        self.layers_info: List[LayerInfo] = []
        if layer_collection not in ("top_level", "recursive"):
            raise ValueError("layer_collection must be either 'top_level' or 'recursive'.")
        self.layer_collection = layer_collection

        all_named_layers = backend.get_named_layers(
            model.model,
            recursive=layer_collection == "recursive",
        )
        unique_named_layers: List[Tuple[str, Any]] = []
        seen_layer_ids = set()
        for layer_name, layer in all_named_layers:
            layer_id = id(layer)
            if layer_id in seen_layer_ids:
                continue
            seen_layer_ids.add(layer_id)
            unique_named_layers.append((layer_name, layer))
        all_named_layers = unique_named_layers

        weights = model.weights

        def _iter_weight_keys(weight: Any) -> List[Tuple[str, Any]]:
            """Return matching keys for a weight object across backend wrappers."""
            id_keys: List[Tuple[str, Any]] = []
            name_keys: List[Tuple[str, Any]] = []
            to_visit = [weight]

            normalize_weights = getattr(backend, "normalize_weights_to_watch", None)
            if callable(normalize_weights):
                try:
                    normalized = normalize_weights([weight])
                    if isinstance(normalized, (list, tuple)):
                        for normalized_weight in normalized:
                            to_visit.append(normalized_weight)
                    elif normalized is not None:
                        to_visit.append(normalized)
                except Exception:  # pylint: disable=broad-except
                    pass

            seen_ids = set()
            while to_visit:
                current = to_visit.pop()
                if current is None:
                    continue

                current_id = id(current)
                if current_id in seen_ids:
                    continue
                seen_ids.add(current_id)

                id_keys.append(("id", current_id))

                # Only include non-empty variable names (skip handle/value tensors
                # whose .name can be empty or non-unique in TensorFlow eager mode).
                current_name = getattr(current, "name", None)
                if isinstance(current_name, str) and current_name and not hasattr(current, "numpy"):
                    name_keys.append(("name", current_name))
                elif isinstance(current_name, str) and current_name and hasattr(current, "assign"):
                    name_keys.append(("name", current_name))

                for attr_name in ("_variable", "variable", "handle"):
                    attr_value = getattr(current, attr_name, None)
                    if callable(attr_value):
                        try:
                            attr_value = attr_value()
                        except TypeError:
                            continue
                    if attr_value is not None:
                        to_visit.append(attr_value)

            return id_keys + name_keys

        # Build a mapping from backend-stable parameter keys to their position
        # in the flat gradient vector.
        weight_key_to_flat: Dict[Tuple[str, Any], Tuple[int, int, Tuple[int, ...]]] = {}
        offset = 0
        for w in weights:
            shape = backend.tensor_shape(w)
            size = 1
            for d in shape:
                size *= int(d)
            flat_entry = (offset, offset + size, shape)
            for key in _iter_weight_keys(w):
                if key not in weight_key_to_flat:
                    weight_key_to_flat[key] = flat_entry
            offset += size

        seen_spans: List[Tuple[int, int, str]] = []

        for layer_idx, (layer_name, layer) in enumerate(all_named_layers):
            if target_layers is not None and layer_idx not in target_layers:
                continue

            normalized_layer_name = str(layer_name) if layer_name else f"<layer_{layer_idx}>"

            if not (backend.is_linear_layer(layer) or backend.is_conv2d_layer(layer)):
                if target_layers is not None:
                    warnings.warn(
                        f"Layer {layer_idx} ('{normalized_layer_name}', {type(layer).__name__}) "
                        f"is not a Linear/Dense or Conv2d layer and will be skipped by K-FAC.",
                        stacklevel=2,
                    )
                continue

            weight, bias = backend.get_layer_weight_and_bias(layer)
            weight_shape = tuple(int(d) for d in backend.tensor_shape(weight))

            weight_entry = None
            for key in _iter_weight_keys(weight):
                if key in weight_key_to_flat:
                    weight_entry = weight_key_to_flat[key]
                    break

            bias_entry = None
            if bias is not None:
                for key in _iter_weight_keys(bias):
                    if key in weight_key_to_flat:
                        bias_entry = weight_key_to_flat[key]
                        break

            if weight_entry is None:
                if bias_entry is not None:
                    raise ValueError(
                        f"Layer {layer_idx} ('{normalized_layer_name}') has a watched bias "
                        "parameter without its kernel/weight in model.weights. "
                        "K-FAC requires the layer's kernel to be watched whenever its bias is watched."
                    )
                # Neither weight nor bias is tracked (frozen or outside watched range)
                continue

            n_in, n_out = _derive_layer_dimensions(layer, weight_shape, backend)
            weight_flat_start, weight_flat_end, mapped_weight_shape = weight_entry
            if weight_flat_end - weight_flat_start != n_in * n_out:
                raise ValueError(
                    f"Layer {layer_idx} ('{normalized_layer_name}') kernel flat span "
                    f"[{weight_flat_start}, {weight_flat_end}) does not match kernel size "
                    f"{n_in * n_out} (shape {mapped_weight_shape})."
                )

            has_bias = bias_entry is not None
            bias_flat_start: Optional[int] = None
            bias_flat_end: Optional[int] = None
            bias_shape: Optional[Tuple[int, ...]] = None
            if has_bias:
                assert bias_entry is not None
                bias_flat_start, bias_flat_end, raw_bias_shape = bias_entry
                bias_shape = tuple(int(d) for d in raw_bias_shape)
                if bias_flat_end - bias_flat_start != n_out:
                    raise ValueError(
                        f"Layer {layer_idx} ('{normalized_layer_name}') bias flat span "
                        f"[{bias_flat_start}, {bias_flat_end}) does not match n_out={n_out} "
                        f"(shape {bias_shape})."
                    )

            # Check for duplicate/shared parameter mapping conflicts
            for span_start, span_end, prev_name in seen_spans:
                if not (weight_flat_end <= span_start or weight_flat_start >= span_end):
                    raise ValueError(
                        f"Layer '{normalized_layer_name}' weight span [{weight_flat_start}, {weight_flat_end}) "
                        f"overlaps previously mapped parameter span [{span_start}, {span_end}) from '{prev_name}'."
                    )
                if bias_flat_start is not None and bias_flat_end is not None:
                    if not (bias_flat_end <= span_start or bias_flat_start >= span_end):
                        raise ValueError(
                            f"Layer '{normalized_layer_name}' bias span [{bias_flat_start}, {bias_flat_end}) "
                            f"overlaps previously mapped parameter span [{span_start}, {span_end}) from '{prev_name}'."
                        )
            seen_spans.append((weight_flat_start, weight_flat_end, normalized_layer_name))
            if bias_flat_start is not None and bias_flat_end is not None:
                seen_spans.append((bias_flat_start, bias_flat_end, normalized_layer_name))

            flat_start = weight_flat_start
            if has_bias and bias_flat_start == weight_flat_end:
                assert bias_flat_end is not None
                flat_end = bias_flat_end
            else:
                flat_end = weight_flat_end

            self.layers_info.append(LayerInfo(
                layer=layer,
                layer_name=normalized_layer_name,
                layer_idx=layer_idx,
                weight_shape=weight_shape,
                has_bias=has_bias,
                flat_start=flat_start,
                flat_end=flat_end,
                weight_flat_start=weight_flat_start,
                weight_flat_end=weight_flat_end,
                bias_flat_start=bias_flat_start,
                bias_flat_end=bias_flat_end,
                bias_shape=bias_shape,
                n_in=n_in,
                n_out=n_out,
            ))

        if not self.layers_info:
            warnings.warn(
                "No supported layers (Linear/Dense, Conv2d) found for K-FAC. "
                "The IHVP will fall back to a zero approximation.",
                stacklevel=2,
            )

    @property
    def n_supported_layers(self) -> int:
        """Return the number of supported layers tracked by this map."""
        return len(self.layers_info)


# ---------------------------------------------------------------------------
# K-FAC factor computation
# ---------------------------------------------------------------------------

class KroneckerFactors:
    """Compute and store Kronecker factors A_l and G_l for each supported layer.

    For a supported layer with kernel dimensions ``(n_in, n_out)`` and optional
    watched bias:

    * ``A_l = E_pos[a_l a_l^T]`` — input activation second moment of shape
      ``(n_in_eff, n_in_eff)`` averaged over active positions (with homogeneous
      ``1`` appended only when the layer's bias is watched).
    * ``G_l = E_ex[sum_t delta_{l,t} delta_{l,t}^T]`` — preactivation derivative
      second moment of shape ``(n_out, n_out)`` summed over active positions and
      repeated uses per example, then averaged over examples (K-FAC-expand).

    Parameters
    ----------
    model
        The influence model wrapper.
    train_dataset
        Batched training dataset for estimating the factors.
    backend
        The backend abstraction.
    layer_map
        Pre-computed ``LayerParameterMap``.
    fisher_type
        Fisher variant used for curvature estimation: ``"empirical"`` (default,
        differentiating ``model.loss_function`` on observed targets) or ``"true"``
        (sampling targets from the modeled predictive distribution and
        differentiating that distribution's negative log-likelihood score).
    module_partition_size
        Optional number of supported layers to process per pass. ``None`` means
        process all supported layers together.
    offload_activations_to_cpu
        If ``True``, captured activations and derivatives are moved to CPU
        before accumulation and brought back to the compute device when needed.
    data_partition_size
        Optional number of batches per data partition.
    accumulator_offload_mode
        Accumulator checkpoint mode used at data-partition boundaries:
        ``"none"`` (default), ``"memory"``, or ``"disk"``.
    accumulator_offload_dir
        Optional directory where temporary disk-offload partition files are
        stored when ``accumulator_offload_mode="disk"``.
    keep_accumulator_offload_artifacts
        If ``True``, keep temporary disk-offload partition files after factor
        computation. Otherwise they are removed.
    """

    def __init__(
        self,
        model: BaseInfluenceModel,
        train_dataset: DatasetLike,
        backend: BaseBackend,
        layer_map: LayerParameterMap,
        fisher_type: str = "empirical",
        module_partition_size: Optional[int] = None,
        offload_activations_to_cpu: bool = False,
        data_partition_size: Optional[int] = None,
        accumulator_offload_mode: str = "none",
        accumulator_offload_dir: Optional[str] = None,
        keep_accumulator_offload_artifacts: bool = False,
    ):
        self.backend = backend
        self.model = model
        self.layer_map = layer_map
        if fisher_type not in ("empirical", "true"):
            raise ValueError("fisher_type must be either 'empirical' or 'true'.")
        if module_partition_size is not None and module_partition_size <= 0:
            raise ValueError("module_partition_size must be a strictly positive integer or None.")
        if data_partition_size is not None and data_partition_size <= 0:
            raise ValueError("data_partition_size must be a strictly positive integer or None.")
        if accumulator_offload_mode not in ("none", "memory", "disk"):
            raise ValueError(
                "accumulator_offload_mode must be one of 'none', 'memory', or 'disk'."
            )

        for info in layer_map.layers_info:
            validate_layer_capture_support(info, backend)
        if fisher_type == "true":
            self._validate_true_fisher_loss(model.loss_function)

        self.fisher_type = fisher_type
        self.module_partition_size = module_partition_size
        self.offload_activations_to_cpu = offload_activations_to_cpu
        self.data_partition_size = data_partition_size
        self.accumulator_offload_mode = accumulator_offload_mode
        self.accumulator_offload_dir = accumulator_offload_dir
        self.keep_accumulator_offload_artifacts = keep_accumulator_offload_artifacts
        self._factor_checkpoint: Optional[Dict[str, Any]] = None
        self.A: Dict[int, Tensor] = {}  # layer_idx -> A factor
        self.G: Dict[int, Tensor] = {}  # layer_idx -> G factor

        self._compute_factors(train_dataset)

    @staticmethod
    def checkpoint_exists(path: str) -> bool:
        """Return whether *path* points to a factor checkpoint directory."""
        metadata_path = os.path.join(path, _FACTOR_CHECKPOINT_METADATA_FILE)
        return os.path.isfile(metadata_path)

    def _build_checkpoint_metadata(self, method: str) -> Dict[str, Any]:
        """Build common checkpoint metadata payload."""
        return {
            "schema_version": _FACTOR_CHECKPOINT_SCHEMA_VERSION,
            "capture_semantics": _CAPTURE_SEMANTICS_VERSION,
            "kfac_location_scaling": _KFAC_LOCATION_SCALING,
            "true_fisher_score_semantics": (
                _TRUE_FISHER_SCORE_SEMANTICS if self.fisher_type == "true" else None
            ),
            "true_fisher_loss_config": (
                _extract_true_fisher_loss_config(self.model.loss_function, self.backend)
                if self.fisher_type == "true"
                else None
            ),
            "method": method,
            "fisher_type": self.fisher_type,
            "nb_params": int(self.model.nb_params),
            "layer_collection": self.layer_map.layer_collection,
            "module_partition_size": self.module_partition_size,
            "offload_activations_to_cpu": bool(self.offload_activations_to_cpu),
            "data_partition_size": self.data_partition_size,
            "layers": _serialize_layer_infos(self.layer_map.layers_info),
        }

    def save_to_dir(self, path: str) -> None:
        """Serialize computed K-FAC factors to *path*."""

        def _writer(tmp_dir: str) -> None:
            metadata = self._build_checkpoint_metadata(method="kfac")
            for layer_entry in metadata["layers"]:
                layer_idx = int(layer_entry["layer_idx"])
                if layer_idx not in self.A or layer_idx not in self.G:
                    continue

                tensor_entries = {}
                for tensor_name, tensor in (("A", self.A[layer_idx]), ("G", self.G[layer_idx])):
                    tensor_array = np.asarray(self.backend.to_numpy(tensor))
                    file_name = f"{tensor_name}_layer_{layer_idx}.npy"
                    np.save(os.path.join(tmp_dir, file_name), tensor_array, allow_pickle=False)
                    tensor_entries[tensor_name] = _make_tensor_metadata(file_name, tensor_array)

                layer_entry["tensors"] = tensor_entries

            _write_checkpoint_metadata(tmp_dir, metadata)

        atomic_write_directory(path, _writer, prefix=".tmp_kfac_")

    @classmethod
    def load_from_dir(
        cls,
        model: BaseInfluenceModel,
        backend: BaseBackend,
        layer_map: LayerParameterMap,
        path: str,
        fisher_type: str = "empirical",
        module_partition_size: Optional[int] = None,
        offload_activations_to_cpu: bool = False,
        data_partition_size: Optional[int] = None,
        accumulator_offload_mode: str = "none",
        accumulator_offload_dir: Optional[str] = None,
        keep_accumulator_offload_artifacts: bool = False,
    ) -> "KroneckerFactors":
        """Load precomputed K-FAC factors from *path* without recomputing."""
        if accumulator_offload_mode not in ("none", "memory", "disk"):
            raise ValueError(
                "accumulator_offload_mode must be one of 'none', 'memory', or 'disk'."
            )

        metadata = _read_checkpoint_metadata(path)
        _validate_checkpoint_compatibility(
            metadata=metadata,
            expected_method="kfac",
            expected_fisher_type=fisher_type,
            model=model,
            layer_map=layer_map,
        )

        instance = cls.__new__(cls)
        instance.backend = backend
        instance.model = model
        instance.layer_map = layer_map
        instance.fisher_type = fisher_type
        instance.module_partition_size = module_partition_size
        instance.offload_activations_to_cpu = offload_activations_to_cpu
        instance.data_partition_size = data_partition_size
        instance.accumulator_offload_mode = accumulator_offload_mode
        instance.accumulator_offload_dir = accumulator_offload_dir
        instance.keep_accumulator_offload_artifacts = keep_accumulator_offload_artifacts
        instance._factor_checkpoint = None
        instance.A = {}
        instance.G = {}

        reference_tensor = instance._get_device_reference_tensor()
        for layer_entry in metadata["layers"]:
            tensors = layer_entry.get("tensors")
            if not isinstance(tensors, dict):
                continue

            layer_idx = int(layer_entry["layer_idx"])
            if "A" not in tensors or "G" not in tensors:
                raise ValueError(
                    f"Invalid checkpoint metadata for layer {layer_idx}: both 'A' and 'G' tensors are required."
                )

            instance.A[layer_idx] = _load_tensor_from_checkpoint(
                backend,
                path,
                layer_idx,
                "A",
                tensors["A"],
                reference_tensor,
            )
            instance.G[layer_idx] = _load_tensor_from_checkpoint(
                backend,
                path,
                layer_idx,
                "G",
                tensors["G"],
                reference_tensor,
            )

        return instance

    def _validate_true_fisher_loss(self, loss_function: LossFunction) -> None:
        """Validate that *loss_function* has a well-defined true Fisher score."""
        _extract_true_fisher_loss_config(loss_function, self.backend)

    def _symmetrize_matrix(self, matrix: Tensor) -> Tensor:
        """Return the symmetric part of a square matrix outside autograd."""
        with _no_grad_context(self.backend):
            mat = _detach_tensor(self.backend, matrix)
            return 0.5 * (mat + self.backend.transpose(mat))

    def _iter_layer_partitions(self) -> List[List[LayerInfo]]:
        """Return layer partitions according to ``module_partition_size``."""
        if self.module_partition_size is None:
            return [self.layer_map.layers_info]
        return chunk_items(self.layer_map.layers_info, self.module_partition_size)

    def _get_device_reference_tensor(self) -> Optional[Tensor]:
        """Return a tensor living on the target compute device."""
        model_weights = getattr(self.model, "weights", None)
        if model_weights:
            return model_weights[0]
        return None

    def _checkpoint_factor_accumulators(
        self,
        a_sums: Dict[int, Tensor],
        g_sums: Dict[int, Tensor],
        a_weights_per_layer: Dict[int, float],
        n_examples_per_layer: Dict[int, int],
    ) -> None:
        """Store in-memory factor checkpoint state at data-partition boundaries."""
        self._factor_checkpoint = {
            "mode": "memory",
            "a_sums": a_sums,
            "g_sums": g_sums,
            "a_weights_per_layer": a_weights_per_layer,
            "n_examples_per_layer": n_examples_per_layer,
            "n_rows_per_layer": n_examples_per_layer,
        }

    # ------------------------------------------------------------------
    # True Fisher NLL & mask/weight helpers
    # ------------------------------------------------------------------

    def _broadcast_weights_to_loss_pytorch(self, loss_tensor: Any, weights: Any) -> Any:
        """Broadcast non-negative sample/position weights to match *loss_tensor*."""
        return cast(Any, self.backend).broadcast_sample_weight(loss_tensor, weights)

    def _broadcast_weights_to_loss_tensorflow(self, loss_tensor: Any, weights: Any) -> Any:
        """Broadcast non-negative sample/position weights to match *loss_tensor*."""
        import tensorflow as tf  # pylint: disable=import-outside-toplevel

        w = tf.cast(weights, loss_tensor.dtype)
        while (
            w.shape.rank is not None
            and loss_tensor.shape.rank is not None
            and w.shape.rank > loss_tensor.shape.rank
            and w.shape[-1] == 1
        ):
            w = tf.squeeze(w, axis=-1)
        while (
            w.shape.rank is not None
            and loss_tensor.shape.rank is not None
            and w.shape.rank < loss_tensor.shape.rank
        ):
            w = tf.expand_dims(w, axis=-1)
        return w

    def _build_position_weights_pytorch(
        self,
        info: LayerInfo,
        batch_size: int,
        n_positions: int,
        pos_shape: Tuple[int, ...],
        sample_weight: Optional[Any],
        y_true: Any,
        loss_function: LossFunction,
        reference_tensor: Any,
    ) -> Optional[Tensor]:
        """Derive per-position ``(B, T)`` weights/mask on PyTorch, or ``None`` if uniform."""
        import torch  # pylint: disable=import-outside-toplevel
        from torch import nn  # pylint: disable=import-outside-toplevel

        dtype = self.backend.get_dtype(reference_tensor)
        device = reference_tensor.device
        is_conv2d = self.backend.is_conv2d_layer(info.layer)
        pos_w: Optional[torch.Tensor] = None

        if sample_weight is not None:
            if isinstance(sample_weight, torch.Tensor):
                sw = sample_weight.detach().to(device=device, dtype=dtype)
            else:
                sw = torch.as_tensor(sample_weight, device=device, dtype=dtype)
            if sw.ndim > 0 and sw.shape[0] == 1:
                sw = sw.expand(batch_size, *sw.shape[1:])
            sw_shape = tuple(int(d) for d in sw.shape)
            if sw_shape == (batch_size,):
                pos_w = sw.unsqueeze(1).expand(batch_size, n_positions)
            elif sw_shape == (batch_size, 1) or (
                sw_shape and sw_shape[0] == batch_size and sw.numel() == batch_size
            ):
                pos_w = sw.reshape(batch_size, 1).expand(batch_size, n_positions)
            elif is_conv2d:
                if sw_shape in (
                    (batch_size, *pos_shape),
                    (batch_size, 1, *pos_shape),
                    (batch_size, *pos_shape, 1),
                ):
                    pos_w = sw.reshape(batch_size, n_positions)
            elif n_positions == 1 and sw.ndim > 1 and sw_shape[0] == batch_size and sw.numel() > batch_size:
                if self.fisher_type == "true":
                    raise ValueError(
                        "fisher_type='true' does not support per-output sample_weight on 2-D layers; "
                        "provide per-sample weights of shape (B,) or (B, 1)."
                    )
                pos_w = (sw.reshape(batch_size, -1) > 0).any(dim=1, keepdim=True).to(dtype=dtype)
            elif pos_shape and sw_shape in (
                (batch_size, *pos_shape),
                (batch_size, *pos_shape, 1),
            ):
                pos_w = sw.reshape(batch_size, n_positions)

        if isinstance(loss_function, nn.CrossEntropyLoss) and y_true is not None:
            ignore_index = getattr(loss_function, "ignore_index", -100)
            yt = y_true.detach()
            if yt.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                yt_shape = tuple(int(d) for d in yt.shape)
                active: Optional[torch.Tensor] = None
                if yt_shape == (batch_size,):
                    active = (yt != ignore_index).to(device=device, dtype=dtype).unsqueeze(1).expand(
                        batch_size, n_positions
                    )
                elif pos_shape and yt_shape == (batch_size, *pos_shape):
                    active = (yt != ignore_index).to(device=device, dtype=dtype).reshape(
                        batch_size, n_positions
                    )
                if active is not None:
                    pos_w = active if pos_w is None else (pos_w * active)

        return pos_w

    def _build_position_weights_tensorflow(
        self,
        info: LayerInfo,
        batch_size: int,
        n_positions: int,
        pos_shape: Tuple[int, ...],
        sample_weight: Optional[Any],
        y_true: Any,
        loss_function: LossFunction,
        reference_tensor: Any,
    ) -> Optional[Tensor]:
        """Derive per-position ``(B, T)`` weights/mask on TensorFlow, or ``None`` if uniform."""
        import tensorflow as tf  # pylint: disable=import-outside-toplevel

        dtype = self.backend.get_dtype(reference_tensor)
        is_conv2d = self.backend.is_conv2d_layer(info.layer)
        pos_w_tf: Optional[tf.Tensor] = None

        if sample_weight is not None:
            sw = tf.cast(sample_weight, dtype)
            sw_shape = tuple(int(d) for d in tf.shape(sw).numpy())
            sw_numel = int(np.prod(sw_shape)) if sw_shape else 1
            if sw_shape == (batch_size,):
                pos_w_tf = tf.broadcast_to(tf.expand_dims(sw, axis=1), (batch_size, n_positions))
            elif sw_shape == (batch_size, 1) or (
                sw_shape and sw_shape[0] == batch_size and sw_numel == batch_size
            ):
                pos_w_tf = tf.broadcast_to(tf.reshape(sw, (batch_size, 1)), (batch_size, n_positions))
            elif is_conv2d:
                if sw_shape in (
                    (batch_size, *pos_shape),
                    (batch_size, *pos_shape, 1),
                    (batch_size, 1, *pos_shape),
                ):
                    pos_w_tf = tf.reshape(sw, (batch_size, n_positions))
            elif n_positions == 1 and len(sw_shape) > 1 and sw_shape[0] == batch_size and sw_numel > batch_size:
                if self.fisher_type == "true":
                    raise ValueError(
                        "fisher_type='true' does not support per-output sample_weight on 2-D layers; "
                        "provide per-sample weights of shape (B,) or (B, 1)."
                    )
                pos_w_tf = tf.cast(
                    tf.reduce_any(
                        tf.reshape(sw, (batch_size, -1)) > tf.cast(0, dtype),
                        axis=1,
                        keepdims=True,
                    ),
                    dtype,
                )
            elif pos_shape and sw_shape in (
                (batch_size, *pos_shape),
                (batch_size, *pos_shape, 1),
            ):
                pos_w_tf = tf.reshape(sw, (batch_size, n_positions))

        if isinstance(loss_function, tf.keras.losses.SparseCategoricalCrossentropy) and y_true is not None:
            ignore_class = _keras_loss_option(loss_function, "ignore_class", None)
            if ignore_class is not None:
                yt = y_true
                yt_shape = tuple(int(d) for d in tf.shape(yt).numpy())
                if len(yt_shape) > 1 and yt_shape[-1] == 1:
                    yt = tf.squeeze(yt, axis=-1)
                    yt_shape = yt_shape[:-1]
                active_tf: Optional[tf.Tensor] = None
                if yt_shape == (batch_size,):
                    active_tf = tf.broadcast_to(
                        tf.expand_dims(
                            tf.cast(tf.not_equal(yt, tf.cast(ignore_class, yt.dtype)), dtype),
                            axis=1,
                        ),
                        (batch_size, n_positions),
                    )
                elif pos_shape and yt_shape == (batch_size, *pos_shape):
                    active_tf = tf.reshape(
                        tf.cast(tf.not_equal(yt, tf.cast(ignore_class, yt.dtype)), dtype),
                        (batch_size, n_positions),
                    )
                if active_tf is not None:
                    pos_w_tf = active_tf if pos_w_tf is None else (pos_w_tf * active_tf)

        return pos_w_tf

    def _build_position_weights_for_invocation(
        self,
        info: LayerInfo,
        batch_size: int,
        n_positions: int,
        pos_shape: Tuple[int, ...],
        sample_weight: Optional[Any],
        y_true: Any,
        loss_function: LossFunction,
        reference_tensor: Any,
    ) -> Optional[Tensor]:
        """Derive per-position ``(B, T)`` weights/mask for an invocation, or ``None`` if uniform."""
        if self.backend.framework.value == "pytorch":
            return self._build_position_weights_pytorch(
                info=info,
                batch_size=batch_size,
                n_positions=n_positions,
                pos_shape=pos_shape,
                sample_weight=sample_weight,
                y_true=y_true,
                loss_function=loss_function,
                reference_tensor=reference_tensor,
            )
        return self._build_position_weights_tensorflow(
            info=info,
            batch_size=batch_size,
            n_positions=n_positions,
            pos_shape=pos_shape,
            sample_weight=sample_weight,
            y_true=y_true,
            loss_function=loss_function,
            reference_tensor=reference_tensor,
        )

    def _compute_true_fisher_loss_pytorch(
        self,
        predictions: Any,
        y_true: Any,
        sample_weight: Optional[Any],
        loss_function: LossFunction,
    ) -> Any:
        """Sample targets from the modeled distribution and return weighted NLL scalar (PyTorch)."""
        import torch  # pylint: disable=import-outside-toplevel
        from torch import nn  # pylint: disable=import-outside-toplevel
        import torch.nn.functional as F  # pylint: disable=import-outside-toplevel

        detached_preds = predictions.detach()

        if isinstance(loss_function, nn.MSELoss):
            sampled = detached_preds + torch.randn_like(detached_preds)
            # Unit-variance Gaussian negative log-likelihood: 0.5 * (f - y)^2
            per_elem_nll = 0.5 * (predictions - sampled) ** 2
        elif isinstance(loss_function, nn.CrossEntropyLoss):
            if detached_preds.ndim < 2:
                raise ValueError(
                    "CrossEntropyLoss expects predictions with at least 2 dims, "
                    f"got shape {tuple(detached_preds.shape)}."
                )
            logits = detached_preds.movedim(1, -1)
            n_classes = logits.shape[-1]
            sampled_flat = torch.distributions.Categorical(logits=logits.reshape(-1, n_classes)).sample()
            sampled = sampled_flat.reshape(logits.shape[:-1]).to(dtype=torch.long)
            per_elem_nll = F.cross_entropy(predictions, sampled, reduction="none")
            ignore_index = getattr(loss_function, "ignore_index", -100)
            if (
                y_true is not None
                and y_true.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
            ):
                if y_true.shape == per_elem_nll.shape:
                    mask = (y_true.to(device=per_elem_nll.device) != ignore_index).to(dtype=per_elem_nll.dtype)
                    per_elem_nll = per_elem_nll * mask
        elif isinstance(loss_function, nn.BCEWithLogitsLoss):
            probs = torch.sigmoid(detached_preds)
            sampled = torch.bernoulli(probs).to(dtype=detached_preds.dtype)
            per_elem_nll = F.binary_cross_entropy_with_logits(predictions, sampled, reduction="none")
        elif isinstance(loss_function, nn.BCELoss):
            probs = torch.clamp(detached_preds, min=1e-7, max=1.0 - 1e-7)
            sampled = torch.bernoulli(probs).to(dtype=detached_preds.dtype)
            safe_preds = torch.clamp(predictions, min=1e-7, max=1.0 - 1e-7)
            per_elem_nll = F.binary_cross_entropy(safe_preds, sampled, reduction="none")
        else:
            self._validate_true_fisher_loss(loss_function)
            raise AssertionError("Unreachable true Fisher loss branch.")

        if sample_weight is not None:
            w = self._broadcast_weights_to_loss_pytorch(per_elem_nll, sample_weight).detach()
            if bool(torch.any(w < 0)):
                raise ValueError("sample_weight must be non-negative when fisher_type='true'.")
            # Scaling the score by sqrt(w) makes E[g g^T] linear in w (and 0 where w == 0).
            per_elem_nll = per_elem_nll * torch.sqrt(w)

        return per_elem_nll.sum()

    def _compute_true_fisher_loss_tensorflow(
        self,
        predictions: Any,
        y_true: Any,
        sample_weight: Optional[Any],
        loss_function: LossFunction,
    ) -> Any:
        """Sample targets from the modeled distribution and return weighted NLL scalar (TensorFlow)."""
        import tensorflow as tf

        _ = y_true
        detached_preds = tf.stop_gradient(predictions)

        if isinstance(loss_function, tf.keras.losses.MeanSquaredError):
            noise = tf.random.normal(tf.shape(detached_preds), dtype=detached_preds.dtype)
            sampled = detached_preds + noise
            # Unit-variance Gaussian negative log-likelihood: 0.5 * (f - y)^2
            per_elem_nll = 0.5 * tf.square(predictions - sampled)
        elif isinstance(
            loss_function,
            (tf.keras.losses.CategoricalCrossentropy, tf.keras.losses.SparseCategoricalCrossentropy),
        ):
            from_logits = bool(_keras_loss_option(loss_function, "from_logits", False))
            raw_axis = _keras_loss_option(loss_function, "axis", -1)
            axis = -1 if raw_axis is None else int(raw_axis)
            rank = predictions.shape.rank
            if rank is None:
                rank = int(tf.rank(predictions).numpy())
            if rank < 2:
                raise ValueError(
                    f"{type(loss_function).__name__} expects predictions with at least 2 dims, "
                    f"got rank {rank}."
                )
            norm_axis = axis if axis >= 0 else rank + axis
            if norm_axis < 0 or norm_axis >= rank:
                raise ValueError(
                    f"Invalid class axis={axis} for predictions of rank {rank}."
                )
            if norm_axis != rank - 1:
                perm = [dim for dim in range(rank) if dim != norm_axis] + [norm_axis]
                preds_last = tf.transpose(predictions, perm=perm)
            else:
                preds_last = predictions

            detached_preds_last = tf.stop_gradient(preds_last)
            n_classes = tf.shape(detached_preds_last)[-1]
            pred_prefix_shape = tf.shape(detached_preds_last)[:-1]
            if from_logits:
                logits_flat = tf.reshape(detached_preds_last, (-1, n_classes))
                sampled_flat = tf.squeeze(tf.random.categorical(logits_flat, 1), axis=-1)
                sampled_idx = tf.reshape(sampled_flat, pred_prefix_shape)
                per_elem_nll = tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=tf.cast(sampled_idx, tf.int32),
                    logits=preds_last,
                )
            else:
                norm_preds = preds_last / tf.maximum(
                    tf.reduce_sum(preds_last, axis=-1, keepdims=True),
                    tf.cast(1e-12, preds_last.dtype),
                )
                probs = tf.stop_gradient(norm_preds)
                probs = tf.clip_by_value(
                    probs,
                    tf.cast(1e-12, probs.dtype),
                    tf.cast(1.0, probs.dtype),
                )
                probs_flat = tf.reshape(probs, (-1, n_classes))
                sampled_flat = tf.squeeze(tf.random.categorical(tf.math.log(probs_flat), 1), axis=-1)
                sampled_idx = tf.reshape(sampled_flat, pred_prefix_shape)
                sampled_oh = tf.one_hot(
                    tf.cast(sampled_idx, tf.int32),
                    depth=n_classes,
                    dtype=preds_last.dtype,
                )
                clipped_preds = tf.clip_by_value(
                    norm_preds,
                    tf.cast(1e-7, preds_last.dtype),
                    tf.cast(1.0 - 1e-7, preds_last.dtype),
                )
                per_elem_nll = -tf.reduce_sum(sampled_oh * tf.math.log(clipped_preds), axis=-1)

            ignore_class = _keras_loss_option(loss_function, "ignore_class", None)
            if (
                isinstance(loss_function, tf.keras.losses.SparseCategoricalCrossentropy)
                and ignore_class is not None
                and y_true is not None
            ):
                yt = y_true
                yt_rank = yt.shape.rank
                nll_rank = per_elem_nll.shape.rank
                if yt_rank is not None and nll_rank is not None and yt_rank == nll_rank + 1:
                    trailing_dim = yt.shape[-1]
                    if trailing_dim == 1 or (
                        trailing_dim is None and int(tf.shape(yt)[-1].numpy()) == 1
                    ):
                        yt = tf.squeeze(yt, axis=-1)
                        yt_rank = nll_rank
                if yt_rank == nll_rank:
                    mask = tf.cast(
                        tf.not_equal(yt, tf.cast(ignore_class, yt.dtype)),
                        per_elem_nll.dtype,
                    )
                    per_elem_nll = per_elem_nll * mask
        elif isinstance(loss_function, tf.keras.losses.BinaryCrossentropy):
            from_logits = bool(_keras_loss_option(loss_function, "from_logits", False))
            if from_logits:
                probs = tf.math.sigmoid(detached_preds)
                uniforms = tf.random.uniform(tf.shape(probs), dtype=probs.dtype)
                sampled = tf.cast(uniforms < probs, predictions.dtype)
                per_elem_nll = tf.nn.sigmoid_cross_entropy_with_logits(labels=sampled, logits=predictions)
            else:
                probs = tf.clip_by_value(
                    detached_preds,
                    tf.cast(1e-7, detached_preds.dtype),
                    tf.cast(1.0 - 1e-7, detached_preds.dtype),
                )
                uniforms = tf.random.uniform(tf.shape(probs), dtype=probs.dtype)
                sampled = tf.cast(uniforms < probs, predictions.dtype)
                safe_preds = tf.clip_by_value(
                    predictions,
                    tf.cast(1e-7, predictions.dtype),
                    tf.cast(1.0 - 1e-7, predictions.dtype),
                )
                one_t = tf.cast(1.0, predictions.dtype)
                per_elem_nll = -(
                    sampled * tf.math.log(safe_preds)
                    + (one_t - sampled) * tf.math.log(one_t - safe_preds)
                )
        else:
            self._validate_true_fisher_loss(loss_function)
            raise AssertionError("Unreachable true Fisher loss branch.")

        if sample_weight is not None:
            w = self._broadcast_weights_to_loss_tensorflow(per_elem_nll, sample_weight)
            if bool(tf.reduce_any(w < 0).numpy()):
                raise ValueError("sample_weight must be non-negative when fisher_type='true'.")
            per_elem_nll = per_elem_nll * tf.sqrt(w)

        return tf.reduce_sum(per_elem_nll)

    # ------------------------------------------------------------------
    # Invocation capture (PyTorch & TensorFlow)
    # ------------------------------------------------------------------

    def _capture_batch_invocations(
        self,
        model_inp: Tensor,
        y_true: Tensor,
        sample_weight: Optional[Tensor],
        layer_infos: List[LayerInfo],
    ) -> Dict[int, List[Tuple[Tensor, Tensor]]]:
        """Run forward + backward and return paired ``(activation, preact_grad)`` per invocation."""
        if self.backend.framework.value == "pytorch":
            return self._capture_batch_invocations_pytorch(
                model_inp, y_true, sample_weight, layer_infos
            )
        return self._capture_batch_invocations_tensorflow(
            model_inp, y_true, sample_weight, layer_infos
        )

    def _capture_batch_invocations_pytorch(
        self,
        model_inp: Any,
        y_true: Any,
        sample_weight: Optional[Any],
        layer_infos: List[LayerInfo],
    ) -> Dict[int, List[Tuple[Any, Any]]]:
        """Capture paired detached ``(a, delta)`` in eval mode via ``torch.autograd.grad``."""
        import torch  # pylint: disable=import-outside-toplevel

        backend = self.backend
        model = self.model
        captured: List[Tuple[int, Any, Any]] = []
        handles = []

        for info in layer_infos:
            idx = info.layer_idx

            def _fwd_hook(layer, inp, out, _idx=idx):
                _ = layer
                a = inp[0] if isinstance(inp, tuple) else inp
                a_detached = a.detach()
                if self.offload_activations_to_cpu:
                    a_detached = backend.to_cpu(a_detached)
                out_tensor = out[0] if isinstance(out, tuple) else out
                captured.append((_idx, a_detached, out_tensor))
                if isinstance(out_tensor, torch.Tensor) and out_tensor.requires_grad:
                    cloned = out_tensor.clone()
                    if isinstance(out, tuple):
                        return (cloned, *out[1:])
                    return cloned
                return None

            handles.append(info.layer.register_forward_hook(_fwd_hook))

        pt_model = cast(Any, model.model)
        training_states = [(module, module.training) for module in pt_model.modules()]
        pt_model.eval()
        tracked_outputs: List[Any] = []
        tracked_positions: List[int] = []
        grads_by_pos: Dict[int, Any] = {}

        try:
            predictions = pt_model(model_inp)
            if self.fisher_type == "true":
                total_loss = self._compute_true_fisher_loss_pytorch(
                    predictions, y_true, sample_weight, model.loss_function
                )
            else:
                loss = model.loss_function(predictions, y_true)
                if sample_weight is not None:
                    w = self._broadcast_weights_to_loss_pytorch(loss, sample_weight)
                    loss = loss * w
                loss_ps: Any = backend.ensure_per_sample_loss(loss)
                total_loss = loss_ps.sum()

            for pos, (_, _, out_tensor) in enumerate(captured):
                if isinstance(out_tensor, torch.Tensor) and out_tensor.requires_grad:
                    tracked_positions.append(pos)
                    tracked_outputs.append(out_tensor)

            if tracked_outputs and isinstance(total_loss, torch.Tensor) and total_loss.requires_grad:
                grads_tuple = torch.autograd.grad(
                    total_loss,
                    tracked_outputs,
                    allow_unused=True,
                )
                for pos, grad_val in zip(tracked_positions, grads_tuple):
                    grads_by_pos[pos] = grad_val

            paired: Dict[int, List[Tuple[Any, Any]]] = {}
            for pos, (idx, a_detached, out_tensor) in enumerate(captured):
                grad_out: Optional[Any] = grads_by_pos.get(pos)
                if grad_out is None:
                    g_detached = torch.zeros_like(out_tensor).detach()
                else:
                    g_detached = grad_out.detach()
                if self.offload_activations_to_cpu:
                    g_detached = backend.to_cpu(g_detached)
                paired.setdefault(idx, []).append((a_detached, g_detached))
        finally:
            for handle in handles:
                handle.remove()
            for module, was_training in training_states:
                module.train(was_training)
            captured.clear()
            tracked_outputs.clear()
            grads_by_pos.clear()

        return paired

    def _keras_preactivation(self, layer: Any, x: Any) -> Any:
        """Compute the exact affine preactivation for a supported Keras Dense/Conv2D layer."""
        import tensorflow as tf

        if isinstance(layer, tf.keras.layers.Dense):
            kernel = tf.cast(layer.kernel, x.dtype) if x.dtype != layer.kernel.dtype else layer.kernel
            preact = tf.linalg.matmul(x, kernel)
            if getattr(layer, "use_bias", False) and layer.bias is not None:
                bias = tf.cast(layer.bias, preact.dtype) if preact.dtype != layer.bias.dtype else layer.bias
                preact = preact + bias
            return preact

        if isinstance(layer, tf.keras.layers.Conv2D):
            kernel = tf.cast(layer.kernel, x.dtype) if x.dtype != layer.kernel.dtype else layer.kernel
            preact = tf.nn.convolution(
                x,
                kernel,
                strides=list(layer.strides),
                padding=layer.padding.upper(),
                dilations=list(layer.dilation_rate),
                data_format="NHWC",
            )
            if getattr(layer, "use_bias", False) and layer.bias is not None:
                bias = tf.cast(layer.bias, preact.dtype) if preact.dtype != layer.bias.dtype else layer.bias
                preact = tf.nn.bias_add(preact, bias, data_format="NHWC")
            return preact

        raise ValueError(f"Cannot compute explicit preactivation for layer type {type(layer).__name__}.")

    def _capture_batch_invocations_tensorflow(
        self,
        model_inp: Any,
        y_true: Any,
        sample_weight: Optional[Any],
        layer_infos: List[LayerInfo],
    ) -> Dict[int, List[Tuple[Any, Any]]]:
        """Capture paired ``(a, preact_grad)`` per call using a single GradientTape sweep."""
        import tensorflow as tf  # pylint: disable=import-outside-toplevel

        backend = self.backend
        model = self.model
        original_calls: Dict[int, Tuple[bool, Callable]] = {}
        recorded_records: List[Tuple[int, Any, Any]] = []

        try:
            with tf.GradientTape() as tape:
                for info in layer_infos:
                    idx = info.layer_idx
                    layer = info.layer
                    had_instance_call = "call" in getattr(layer, "__dict__", {})
                    orig_call = layer.call
                    original_calls[idx] = (had_instance_call, orig_call)
                    has_inline_act = _keras_has_nonlinear_activation(layer)

                    def _wrapped_call(
                        *args,
                        _idx=idx,
                        _layer_name=info.layer_name,
                        _layer=layer,
                        _orig=orig_call,
                        _has_inline_act=has_inline_act,
                        _tape=tape,
                        **kwargs,
                    ):
                        if not tf.executing_eagerly():
                            raise RuntimeError(
                                f"Mapped layer '{_layer_name}' (index {_idx}) executed inside a "
                                "traced TensorFlow graph (@tf.function) during curvature capture. "
                                "Run the model eagerly (for example with run_eagerly=True or "
                                "without @tf.function call wrappers) so preactivation capture can "
                                "record eager tensors."
                            )
                        x = args[0] if args else kwargs.get("inputs")
                        if _has_inline_act:
                            preact = self._keras_preactivation(_layer, x)
                            _tape.watch(preact)
                            out = _layer.activation(preact)
                        else:
                            preact = _orig(*args, **kwargs)
                            _tape.watch(preact)
                            out = preact

                        if tf.is_symbolic_tensor(preact):
                            raise RuntimeError(
                                f"Mapped layer '{_layer_name}' (index {_idx}) produced a symbolic "
                                "tensor during curvature capture. Run the model eagerly (for "
                                "example with run_eagerly=True or without @tf.function call "
                                "wrappers) so preactivation capture can record eager tensors."
                            )

                        a_store = backend.to_cpu(x) if self.offload_activations_to_cpu else x
                        recorded_records.append((_idx, a_store, preact))
                        return out

                    layer.call = _wrapped_call

                predictions = model.model(model_inp, training=False)

                if self.fisher_type == "true":
                    total_loss = self._compute_true_fisher_loss_tensorflow(
                        predictions, y_true, sample_weight, model.loss_function
                    )
                else:
                    if sample_weight is not None:
                        loss = model.loss_function(y_true, predictions, sample_weight)
                    else:
                        loss = model.loss_function(y_true, predictions)
                    loss = backend.ensure_per_sample_loss(loss)
                    total_loss = tf.reduce_sum(loss)

            if not recorded_records:
                return {}

            preacts = [rec[2] for rec in recorded_records]
            grads = tape.gradient(total_loss, preacts)
        finally:
            for info in layer_infos:
                idx = info.layer_idx
                if idx in original_calls:
                    had_instance_call, orig_call = original_calls[idx]
                    if had_instance_call:
                        info.layer.call = orig_call
                    elif "call" in getattr(info.layer, "__dict__", {}):
                        delattr(info.layer, "call")

        paired: Dict[int, List[Tuple[Any, Any]]] = {}
        for (idx, a_store, preact), g in zip(recorded_records, grads):
            if g is None:
                g = tf.zeros_like(preact)
            g_store = backend.to_cpu(g) if self.offload_activations_to_cpu else g
            paired.setdefault(idx, []).append((a_store, g_store))
        return paired

    # ------------------------------------------------------------------
    # Per-invocation 3-D (B, T, D) formatting
    # ------------------------------------------------------------------

    def _prepare_invocation_3d(
        self,
        info: LayerInfo,
        activation: Tensor,
        grad_output: Tensor,
    ) -> Tuple[Tensor, Tensor, Tuple[int, ...]]:
        """Format one invocation as ``(a_3d, g_3d, pos_shape)``."""
        backend = self.backend
        if backend.is_conv2d_layer(info.layer):
            return self._prepare_conv2d_3d(info, activation, grad_output)

        a = activation
        g = grad_output
        if backend.tensor_ndim(a) < 2:
            a = backend.expand_dims(a, axis=0)
        if backend.tensor_ndim(g) < 2:
            g = backend.expand_dims(g, axis=0)

        a_shape = backend.tensor_shape(a)
        g_shape = backend.tensor_shape(g)
        if int(a_shape[-1]) != info.n_in:
            raise ValueError(
                f"Activation feature dimension mismatch for layer '{info.layer_name}': "
                f"expected {info.n_in}, got {int(a_shape[-1])}."
            )
        if int(g_shape[-1]) != info.n_out:
            raise ValueError(
                f"Gradient feature dimension mismatch for layer '{info.layer_name}': "
                f"expected {info.n_out}, got {int(g_shape[-1])}."
            )

        batch_size = _to_int(backend.get_batch_size(a))
        g_batch_size = _to_int(backend.get_batch_size(g))
        if batch_size != g_batch_size:
            raise ValueError(
                f"Activation/gradient batch size mismatch for layer '{info.layer_name}': "
                f"{batch_size} vs {g_batch_size}."
            )

        pos_shape = tuple(int(dim) for dim in a_shape[1:-1])
        a_3d = backend.reshape(a, (batch_size, -1, info.n_in))
        g_3d = backend.reshape(g, (batch_size, -1, info.n_out))
        if int(backend.tensor_shape(a_3d)[1]) != int(backend.tensor_shape(g_3d)[1]):
            raise ValueError(
                f"Activation/gradient position count mismatch for layer '{info.layer_name}': "
                f"{int(backend.tensor_shape(a_3d)[1])} vs {int(backend.tensor_shape(g_3d)[1])}."
            )

        if info.has_bias:
            ones = backend.ones_like(a_3d[:, :, :1])
            a_3d = backend.concat([a_3d, ones], axis=2)

        return a_3d, g_3d, pos_shape

    def _prepare_conv2d_3d(
        self,
        info: LayerInfo,
        activation: Tensor,
        grad_output: Tensor,
    ) -> Tuple[Tensor, Tensor, Tuple[int, ...]]:
        """Unfold Conv2d activations and align gradients as ``(B, L, n_in_eff)`` and ``(B, L, C_out)``."""
        if self.backend.framework.value == "pytorch":
            return self._prepare_conv2d_3d_pytorch(info, activation, grad_output)
        return self._prepare_conv2d_3d_tensorflow(info, activation, grad_output)

    def _prepare_conv2d_3d_pytorch(
        self,
        info: LayerInfo,
        activation: Any,
        grad_output: Any,
    ) -> Tuple[Any, Any, Tuple[int, ...]]:
        """PyTorch Conv2d unfolding preserving separate ``(B, L)`` axes."""
        import torch  # pylint: disable=import-outside-toplevel
        import torch.nn.functional as F  # pylint: disable=import-outside-toplevel

        layer = info.layer
        padding = layer.padding
        if isinstance(padding, str):
            if padding == "valid":
                unfold_padding: Tuple[int, int] = (0, 0)
            elif padding == "same":
                activation = F.pad(
                    activation,
                    layer._reversed_padding_repeated_twice,  # pylint: disable=protected-access
                )
                unfold_padding = (0, 0)
            else:
                raise ValueError(f"Unsupported PyTorch Conv2d padding={padding!r}.")
        elif isinstance(padding, int):
            unfold_padding = (padding, padding)
        else:
            unfold_padding = (int(padding[0]), int(padding[1]))

        a_unfold = F.unfold(
            activation,
            kernel_size=layer.kernel_size,
            stride=layer.stride,
            padding=unfold_padding,
            dilation=layer.dilation,
        )
        # (B, C_in*kH*kW, L) -> (B, L, C_in*kH*kW)
        a_3d = a_unfold.permute(0, 2, 1).contiguous()
        b, n_loc, _ = a_3d.shape

        if info.has_bias:
            ones = torch.ones((b, n_loc, 1), device=a_3d.device, dtype=a_3d.dtype)
            a_3d = torch.cat([a_3d, ones], dim=2)

        # (B, C_out, H', W') -> (B, L, C_out)
        spatial_shape = (int(grad_output.shape[2]), int(grad_output.shape[3]))
        g_3d = grad_output.permute(0, 2, 3, 1).reshape(b, -1, info.n_out)
        if int(g_3d.shape[1]) != int(n_loc):
            raise ValueError(
                f"Conv2d patch/gradient spatial mismatch for layer '{info.layer_name}': "
                f"{int(n_loc)} vs {int(g_3d.shape[1])}."
            )
        return a_3d, g_3d, spatial_shape

    def _prepare_conv2d_3d_tensorflow(
        self,
        info: LayerInfo,
        activation: Any,
        grad_output: Any,
    ) -> Tuple[Any, Any, Tuple[int, ...]]:
        """TensorFlow Conv2D unfolding preserving separate ``(B, L)`` axes."""
        import tensorflow as tf  # pylint: disable=import-outside-toplevel

        layer = info.layer
        kernel_size = layer.kernel_size
        strides = layer.strides
        dilation_rate = getattr(layer, "dilation_rate", (1, 1))
        padding = layer.padding.upper()

        a_patches = tf.image.extract_patches(
            activation,
            sizes=[1, int(kernel_size[0]), int(kernel_size[1]), 1],
            strides=[1, int(strides[0]), int(strides[1]), 1],
            rates=[1, int(dilation_rate[0]), int(dilation_rate[1]), 1],
            padding=padding,
        )
        shape = tf.shape(a_patches)
        b = shape[0]
        h_out = _to_int(shape[1])
        w_out = _to_int(shape[2])
        n_loc = shape[1] * shape[2]
        patch_dim = shape[3]

        a_3d = tf.reshape(a_patches, (b, n_loc, patch_dim))
        if info.has_bias:
            ones = tf.ones((b, n_loc, 1), dtype=a_3d.dtype)
            a_3d = tf.concat([a_3d, ones], axis=2)

        g_3d = tf.reshape(grad_output, (b, -1, info.n_out))
        if _to_int(tf.shape(g_3d)[1]) != _to_int(n_loc):
            raise ValueError(
                f"Conv2D patch/gradient spatial mismatch for layer '{info.layer_name}': "
                f"{_to_int(n_loc)} vs {_to_int(tf.shape(g_3d)[1])}."
            )
        return a_3d, g_3d, (h_out, w_out)

    # ------------------------------------------------------------------
    # Factor computation
    # ------------------------------------------------------------------

    def _compute_factors(self, train_dataset: DatasetLike) -> None:
        """Estimate A and G from *train_dataset*."""
        for layer_partition in self._iter_layer_partitions():
            self._compute_factors_for_layer_partition(train_dataset, layer_partition)

    def _compute_factors_for_layer_partition(
        self,
        train_dataset: DatasetLike,
        layer_infos: List[LayerInfo],
    ) -> None:
        """Estimate A and G for a specific partition of layers."""
        backend = self.backend
        model = self.model
        device_reference = self._get_device_reference_tensor()

        a_sums: Dict[int, Tensor] = {}
        g_sums: Dict[int, Tensor] = {}
        a_weights_per_layer: Dict[int, float] = {}
        n_examples_per_layer: Dict[int, int] = {}

        partition_batch_count = 0
        partition_idx = 0
        partition_paths: List[str] = []
        partition_dir: Optional[str] = None
        if self.accumulator_offload_mode == "disk":
            partition_dir = make_partition_dir("kfac_accumulators", base_dir=self.accumulator_offload_dir)

        def _flush_partition_to_checkpoint() -> None:
            nonlocal a_sums, g_sums, a_weights_per_layer, n_examples_per_layer, partition_idx
            if not a_sums:
                return

            if self.accumulator_offload_mode == "memory":
                self._checkpoint_factor_accumulators(
                    a_sums, g_sums, a_weights_per_layer, n_examples_per_layer
                )
                return

            if self.accumulator_offload_mode != "disk":
                return

            if partition_dir is None:
                raise RuntimeError("partition_dir is required for disk accumulator offload mode.")

            a_weight_tensors = {
                idx: backend.convert_to_tensor(np.asarray([val], dtype=np.float64))
                for idx, val in a_weights_per_layer.items()
            }
            partition_path = write_tensor_partition_to_disk(
                backend=backend,
                partition_dir=partition_dir,
                partition_idx=partition_idx,
                tensors={
                    "a_sums": a_sums,
                    "g_sums": g_sums,
                    "a_weights": a_weight_tensors,
                },
                n_rows_per_layer=n_examples_per_layer,
            )
            partition_idx += 1
            partition_paths.append(partition_path)
            self._factor_checkpoint = {
                "mode": "disk",
                "partition_dir": partition_dir,
                "partition_files": list(partition_paths),
            }

            a_sums = {}
            g_sums = {}
            a_weights_per_layer = {}
            n_examples_per_layer = {}

        try:
            dataset_seen_forward_layers: Set[int] = set()
            total_batches = 0
            for batch in train_dataset:
                total_batches += 1
                batch_tuple = tuple(batch) if isinstance(batch, (list, tuple)) else (batch,)
                model_inp, y_true, sample_weight = model.process_batch_for_loss_fn(batch_tuple)
                model_batch_size = _infer_batch_size(model_inp, y_true, backend)

                invocations = self._capture_batch_invocations(
                    model_inp, y_true, sample_weight, layer_infos
                )
                dataset_seen_forward_layers.update(invocations)

                with _no_grad_context(backend):
                    for info in layer_infos:
                        idx = info.layer_idx
                        if idx not in invocations:
                            continue

                        batch_a_sum: Optional[Tensor] = None
                        batch_g_sum: Optional[Tensor] = None
                        batch_a_weight = 0.0
                        batch_examples: Optional[int] = None

                        for a_raw, g_raw in invocations[idx]:
                            if self.offload_activations_to_cpu:
                                a = backend.to_device(a_raw, reference=device_reference)
                                g = backend.to_device(g_raw, reference=device_reference)
                            else:
                                a = a_raw
                                g = g_raw
                            a = _detach_tensor(backend, a)
                            g = _detach_tensor(backend, g)

                            a_3d, g_3d, pos_shape = self._prepare_invocation_3d(info, a, g)
                            b_sz = _to_int(backend.get_batch_size(a_3d))
                            _validate_invocation_batch_size(info, b_sz, model_batch_size)
                            n_pos = int(backend.tensor_shape(a_3d)[1])
                            if batch_examples is None:
                                batch_examples = b_sz

                            pos_w = self._build_position_weights_for_invocation(
                                info=info,
                                batch_size=b_sz,
                                n_positions=n_pos,
                                pos_shape=pos_shape,
                                sample_weight=sample_weight,
                                y_true=y_true,
                                loss_function=model.loss_function,
                                reference_tensor=a_3d,
                            )

                            a_flat = backend.reshape(a_3d, (b_sz * n_pos, info.n_in_eff))
                            g_flat = backend.reshape(g_3d, (b_sz * n_pos, info.n_out))

                            if pos_w is not None:
                                w_flat = backend.reshape(pos_w, (b_sz * n_pos, 1))
                                zeros_w = backend.zeros_like(w_flat)
                                if self.fisher_type == "true":
                                    # Weight A linearly by w_flat (and zero out masked entries)
                                    w_pos = backend.maximum(w_flat, zeros_w)
                                    a_weighted = a_flat * backend.sqrt(w_pos)
                                    inv_a_weight = float(np.asarray(backend.to_numpy(backend.reduce_sum(w_pos))))
                                else:
                                    # Empirical Fisher: exclude masked positions (w == 0) from A and count.
                                    # Backprop already routes the masked loss derivative into g_flat.
                                    active_mask = backend.cast(w_flat > zeros_w, backend.get_dtype(a_flat))
                                    a_weighted = a_flat * active_mask
                                    inv_a_weight = float(np.asarray(backend.to_numpy(backend.reduce_sum(active_mask))))
                            else:
                                a_weighted = a_flat
                                inv_a_weight = float(b_sz * n_pos)

                            a_cov = backend.matmul(backend.transpose(a_weighted), a_weighted)
                            g_cov = backend.matmul(backend.transpose(g_flat), g_flat)

                            batch_a_sum = a_cov if batch_a_sum is None else (batch_a_sum + a_cov)
                            batch_g_sum = g_cov if batch_g_sum is None else (batch_g_sum + g_cov)
                            batch_a_weight += inv_a_weight

                        if batch_a_sum is None or batch_g_sum is None or batch_examples is None:
                            continue

                        a_weights_per_layer[idx] = a_weights_per_layer.get(idx, 0.0) + batch_a_weight
                        n_examples_per_layer[idx] = n_examples_per_layer.get(idx, 0) + batch_examples

                        if idx not in a_sums:
                            a_sums[idx] = batch_a_sum
                            g_sums[idx] = batch_g_sum
                        else:
                            a_sums[idx] = a_sums[idx] + batch_a_sum
                            g_sums[idx] = g_sums[idx] + batch_g_sum

                partition_batch_count += 1
                if self.data_partition_size is not None and partition_batch_count >= self.data_partition_size:
                    _flush_partition_to_checkpoint()
                    partition_batch_count = 0

            if backend.framework.value == "tensorflow":
                _check_forward_capture_coverage(layer_infos, dataset_seen_forward_layers, total_batches)

            if self.data_partition_size is not None and partition_batch_count > 0:
                _flush_partition_to_checkpoint()

            if self.accumulator_offload_mode == "disk":
                _flush_partition_to_checkpoint()

            with _no_grad_context(backend):
                if self.accumulator_offload_mode == "disk":
                    merged_tensors, merged_examples = merge_tensor_partitions_from_disk(
                        partition_paths,
                        tensor_names=("a_sums", "g_sums", "a_weights"),
                    )

                    for info in layer_infos:
                        idx = info.layer_idx
                        if idx not in merged_tensors["a_sums"]:
                            continue

                        n_examples = merged_examples.get(idx, 0)
                        if n_examples <= 0:
                            continue
                        a_weight_total = float(
                            np.asarray(merged_tensors["a_weights"][idx]).reshape(-1)[0]
                        ) if idx in merged_tensors["a_weights"] else float(n_examples)
                        if a_weight_total <= 0.0:
                            a_factor = np.zeros_like(merged_tensors["a_sums"][idx])
                            g_factor = np.zeros_like(merged_tensors["g_sums"][idx])
                        else:
                            a_factor = merged_tensors["a_sums"][idx] / a_weight_total
                            g_factor = merged_tensors["g_sums"][idx] / float(n_examples)

                        a_tensor = backend.to_device(backend.convert_to_tensor(a_factor), reference=device_reference)
                        g_tensor = backend.to_device(backend.convert_to_tensor(g_factor), reference=device_reference)

                        self.A[idx] = self._symmetrize_matrix(a_tensor)
                        self.G[idx] = self._symmetrize_matrix(g_tensor)
                else:
                    for info in layer_infos:
                        idx = info.layer_idx
                        if idx not in a_sums:
                            continue

                        n_examples = n_examples_per_layer.get(idx, 0)
                        if n_examples <= 0:
                            continue
                        a_weight_total = a_weights_per_layer.get(idx, 0.0)
                        if a_weight_total <= 0.0:
                            self.A[idx] = backend.zeros_like(a_sums[idx])
                            self.G[idx] = backend.zeros_like(g_sums[idx])
                        else:
                            self.A[idx] = self._symmetrize_matrix(a_sums[idx] / a_weight_total)
                            self.G[idx] = self._symmetrize_matrix(g_sums[idx] / float(n_examples))
        finally:
            cleanup_partition_dir(partition_dir, keep_artifacts=self.keep_accumulator_offload_artifacts)


# ---------------------------------------------------------------------------
# EK-FAC factor computation
# ---------------------------------------------------------------------------

class EKFACFactors(KroneckerFactors):
    """Extends :class:`KroneckerFactors` with eigendecomposition and corrected eigenvalues.

    After computing the base Kronecker factors ``A_l`` and ``G_l``, this class:

    1. Eigendecomposes each: ``A_l = Q_A Lambda_A Q_A^T``, ``G_l = Q_G Lambda_G Q_G^T``.
    2. Estimates *corrected* diagonal eigenvalues from a second pass over training
       data (or a subset), forming each example's full gradient matrix
       ``M_s = sum_{c,t} delta_{s,c,t} a_{s,c,t}^T`` before rotating and squaring:
       ``Lambda_corrected = (1 / N) sum_s (Q_G^T M_s Q_A)^2``.
    """

    def __init__(
        self,
        model: BaseInfluenceModel,
        train_dataset: DatasetLike,
        backend: BaseBackend,
        layer_map: LayerParameterMap,
        n_ekfac_samples: Optional[int] = None,
        fisher_type: str = "empirical",
        module_partition_size: Optional[int] = None,
        offload_activations_to_cpu: bool = False,
        data_partition_size: Optional[int] = None,
        accumulator_offload_mode: str = "none",
        accumulator_offload_dir: Optional[str] = None,
        keep_accumulator_offload_artifacts: bool = False,
    ):
        if n_ekfac_samples is not None and n_ekfac_samples <= 0:
            raise ValueError("n_ekfac_samples must be a strictly positive integer or None.")
        super().__init__(
            model,
            train_dataset,
            backend,
            layer_map,
            fisher_type=fisher_type,
            module_partition_size=module_partition_size,
            offload_activations_to_cpu=offload_activations_to_cpu,
            data_partition_size=data_partition_size,
            accumulator_offload_mode=accumulator_offload_mode,
            accumulator_offload_dir=accumulator_offload_dir,
            keep_accumulator_offload_artifacts=keep_accumulator_offload_artifacts,
        )

        self.Q_A: Dict[int, Tensor] = {}
        self.Lambda_A: Dict[int, Tensor] = {}
        self.Q_G: Dict[int, Tensor] = {}
        self.Lambda_G: Dict[int, Tensor] = {}

        with _no_grad_context(backend):
            for info in layer_map.layers_info:
                idx = info.layer_idx
                if idx not in self.A:
                    continue
                self.A[idx] = self._symmetrize_matrix(self.A[idx])
                self.G[idx] = self._symmetrize_matrix(self.G[idx])

                lam_a, q_a = symmetrize_and_eigh(self.A[idx], backend)
                lam_g, q_g = symmetrize_and_eigh(self.G[idx], backend)
                self.Q_A[idx] = q_a
                self.Lambda_A[idx] = lam_a
                self.Q_G[idx] = q_g
                self.Lambda_G[idx] = lam_g

        self.Lambda_corrected: Dict[int, Tensor] = {}
        self._corrected_checkpoint: Optional[Dict[str, Any]] = None
        self.n_ekfac_samples = n_ekfac_samples
        self._estimate_corrected_eigenvalues(train_dataset, n_ekfac_samples)

    def save_to_dir(self, path: str) -> None:
        """Serialize computed EK-FAC factors to *path*."""

        def _writer(tmp_dir: str) -> None:
            metadata = self._build_checkpoint_metadata(method="ekfac")
            metadata["n_ekfac_samples"] = self.n_ekfac_samples

            for layer_entry in metadata["layers"]:
                layer_idx = int(layer_entry["layer_idx"])
                if layer_idx not in self.A or layer_idx not in self.G:
                    continue
                if layer_idx not in self.Q_A or layer_idx not in self.Q_G:
                    continue
                if layer_idx not in self.Lambda_A or layer_idx not in self.Lambda_G:
                    continue
                if layer_idx not in self.Lambda_corrected:
                    continue

                tensors = {
                    "A": self.A[layer_idx],
                    "G": self.G[layer_idx],
                    "Q_A": self.Q_A[layer_idx],
                    "Q_G": self.Q_G[layer_idx],
                    "Lambda_A": self.Lambda_A[layer_idx],
                    "Lambda_G": self.Lambda_G[layer_idx],
                    "Lambda_corrected": self.Lambda_corrected[layer_idx],
                }

                tensor_entries = {}
                for tensor_name, tensor in tensors.items():
                    tensor_array = np.asarray(self.backend.to_numpy(tensor))
                    file_name = f"{tensor_name}_layer_{layer_idx}.npy"
                    np.save(os.path.join(tmp_dir, file_name), tensor_array, allow_pickle=False)
                    tensor_entries[tensor_name] = _make_tensor_metadata(file_name, tensor_array)

                layer_entry["tensors"] = tensor_entries

            _write_checkpoint_metadata(tmp_dir, metadata)

        atomic_write_directory(path, _writer, prefix=".tmp_kfac_")

    @classmethod
    def load_from_dir(
        cls,
        model: BaseInfluenceModel,
        backend: BaseBackend,
        layer_map: LayerParameterMap,
        path: str,
        fisher_type: str = "empirical",
        module_partition_size: Optional[int] = None,
        offload_activations_to_cpu: bool = False,
        data_partition_size: Optional[int] = None,
        accumulator_offload_mode: str = "none",
        accumulator_offload_dir: Optional[str] = None,
        keep_accumulator_offload_artifacts: bool = False,
        n_ekfac_samples: Optional[int] = None,
    ) -> "EKFACFactors":
        """Load precomputed EK-FAC factors from *path* without recomputing."""
        if accumulator_offload_mode not in ("none", "memory", "disk"):
            raise ValueError(
                "accumulator_offload_mode must be one of 'none', 'memory', or 'disk'."
            )

        metadata = _read_checkpoint_metadata(path)
        _validate_checkpoint_compatibility(
            metadata=metadata,
            expected_method="ekfac",
            expected_fisher_type=fisher_type,
            model=model,
            layer_map=layer_map,
            expected_n_ekfac_samples=n_ekfac_samples,
        )

        instance = cls.__new__(cls)
        instance.backend = backend
        instance.model = model
        instance.layer_map = layer_map
        instance.fisher_type = fisher_type
        instance.module_partition_size = module_partition_size
        instance.offload_activations_to_cpu = offload_activations_to_cpu
        instance.data_partition_size = data_partition_size
        instance.accumulator_offload_mode = accumulator_offload_mode
        instance.accumulator_offload_dir = accumulator_offload_dir
        instance.keep_accumulator_offload_artifacts = keep_accumulator_offload_artifacts
        instance._factor_checkpoint = None

        instance.A = {}
        instance.G = {}
        instance.Q_A = {}
        instance.Lambda_A = {}
        instance.Q_G = {}
        instance.Lambda_G = {}
        instance.Lambda_corrected = {}
        instance._corrected_checkpoint = None
        instance.n_ekfac_samples = n_ekfac_samples

        reference_tensor = instance._get_device_reference_tensor()
        required_tensor_names = (
            "A",
            "G",
            "Q_A",
            "Q_G",
            "Lambda_A",
            "Lambda_G",
            "Lambda_corrected",
        )

        for layer_entry in metadata["layers"]:
            tensors = layer_entry.get("tensors")
            if not isinstance(tensors, dict):
                continue

            layer_idx = int(layer_entry["layer_idx"])
            missing_names = [name for name in required_tensor_names if name not in tensors]
            if missing_names:
                raise ValueError(
                    f"Invalid EK-FAC checkpoint metadata for layer {layer_idx}: "
                    f"missing tensors {missing_names}."
                )

            instance.A[layer_idx] = _load_tensor_from_checkpoint(
                backend, path, layer_idx, "A", tensors["A"], reference_tensor
            )
            instance.G[layer_idx] = _load_tensor_from_checkpoint(
                backend, path, layer_idx, "G", tensors["G"], reference_tensor
            )
            instance.Q_A[layer_idx] = _load_tensor_from_checkpoint(
                backend, path, layer_idx, "Q_A", tensors["Q_A"], reference_tensor
            )
            instance.Q_G[layer_idx] = _load_tensor_from_checkpoint(
                backend, path, layer_idx, "Q_G", tensors["Q_G"], reference_tensor
            )
            instance.Lambda_A[layer_idx] = _load_tensor_from_checkpoint(
                backend, path, layer_idx, "Lambda_A", tensors["Lambda_A"], reference_tensor
            )
            instance.Lambda_G[layer_idx] = _load_tensor_from_checkpoint(
                backend, path, layer_idx, "Lambda_G", tensors["Lambda_G"], reference_tensor
            )
            instance.Lambda_corrected[layer_idx] = _load_tensor_from_checkpoint(
                backend, path, layer_idx, "Lambda_corrected", tensors["Lambda_corrected"], reference_tensor
            )

        return instance

    def _estimate_corrected_eigenvalues(
        self, train_dataset: DatasetLike, n_ekfac_samples: Optional[int]
    ) -> None:
        """Estimate corrected eigenvalues, optionally using module partitions."""
        for layer_partition in self._iter_layer_partitions():
            self._estimate_corrected_eigenvalues_for_layer_partition(
                train_dataset,
                n_ekfac_samples,
                layer_partition,
            )

    def _checkpoint_corrected_accumulators(
        self,
        corrected_sums: Dict[int, Tensor],
        n_examples_per_layer: Dict[int, int],
    ) -> None:
        """Store in-memory EK-FAC checkpoint state at data-partition boundaries."""
        self._corrected_checkpoint = {
            "mode": "memory",
            "corrected_sums": corrected_sums,
            "n_examples_per_layer": n_examples_per_layer,
            "n_rows_per_layer": n_examples_per_layer,
        }

    def _estimate_corrected_eigenvalues_for_layer_partition(
        self,
        train_dataset: DatasetLike,
        n_ekfac_samples: Optional[int],
        layer_infos: List[LayerInfo],
    ) -> None:
        """Estimate corrected diagonal eigenvalues per example in the K-FAC eigenbasis.

        For each example ``s``, forms ``M_s = sum_{c,t} delta_{s,c,t} a_{s,c,t}^T``
        across all positions and repeated uses of the layer, then accumulates
        ``(Q_G^T M_s Q_A)^2`` and divides by the number of examples ``N``.
        """
        backend = self.backend
        model = self.model
        device_reference = self._get_device_reference_tensor()

        corrected_sums: Dict[int, Tensor] = {}
        n_examples_per_layer: Dict[int, int] = {}
        n_samples = 0

        partition_batch_count = 0
        partition_idx = 0
        partition_paths: List[str] = []
        partition_dir: Optional[str] = None
        if self.accumulator_offload_mode == "disk":
            partition_dir = make_partition_dir("ekfac_accumulators", base_dir=self.accumulator_offload_dir)

        def _flush_partition_to_checkpoint() -> None:
            nonlocal corrected_sums, n_examples_per_layer, partition_idx
            if not corrected_sums:
                return

            if self.accumulator_offload_mode == "memory":
                self._checkpoint_corrected_accumulators(corrected_sums, n_examples_per_layer)
                return

            if self.accumulator_offload_mode != "disk":
                return

            if partition_dir is None:
                raise RuntimeError("partition_dir is required for disk accumulator offload mode.")

            partition_path = write_tensor_partition_to_disk(
                backend=backend,
                partition_dir=partition_dir,
                partition_idx=partition_idx,
                tensors={"corrected_sums": corrected_sums},
                n_rows_per_layer=n_examples_per_layer,
            )
            partition_idx += 1
            partition_paths.append(partition_path)
            self._corrected_checkpoint = {
                "mode": "disk",
                "partition_dir": partition_dir,
                "partition_files": list(partition_paths),
            }

            corrected_sums = {}
            n_examples_per_layer = {}

        try:
            for batch in train_dataset:
                batch_tuple = tuple(batch) if isinstance(batch, (list, tuple)) else (batch,)
                model_inp, y_true, sample_weight = model.process_batch_for_loss_fn(batch_tuple)
                batch_size = _infer_batch_size(model_inp, y_true, backend)
                if n_ekfac_samples is not None:
                    remaining = n_ekfac_samples - n_samples
                    if batch_size > remaining:
                        model_inp = _slice_batch_leading_axis(model_inp, remaining)
                        y_true = _slice_batch_leading_axis(y_true, remaining)
                        sample_weight = _slice_batch_leading_axis(sample_weight, remaining)
                        batch_size = remaining
                n_samples += batch_size

                invocations = self._capture_batch_invocations(
                    model_inp, y_true, sample_weight, layer_infos
                )

                with _no_grad_context(backend):
                    for info in layer_infos:
                        idx = info.layer_idx
                        if idx not in invocations or idx not in self.Q_A:
                            continue

                        q_a = self.Q_A[idx]
                        q_g = self.Q_G[idx]
                        q_g_t = backend.transpose(q_g)

                        a_parts: List[Tensor] = []
                        g_parts: List[Tensor] = []
                        layer_batch_size: Optional[int] = None

                        for a_raw, g_raw in invocations[idx]:
                            if self.offload_activations_to_cpu:
                                a = backend.to_device(a_raw, reference=device_reference)
                                g = backend.to_device(g_raw, reference=device_reference)
                            else:
                                a = a_raw
                                g = g_raw
                            a = _detach_tensor(backend, a)
                            g = _detach_tensor(backend, g)

                            a_3d, g_3d, _ = self._prepare_invocation_3d(info, a, g)
                            b_sz = _to_int(backend.get_batch_size(a_3d))
                            _validate_invocation_batch_size(info, b_sz, batch_size)
                            if layer_batch_size is None:
                                layer_batch_size = b_sz

                            # Backprop already routes masked loss derivatives into g_3d;
                            # never re-mask g_3d using output-coordinate masks.
                            a_parts.append(a_3d)
                            g_parts.append(g_3d)

                        if not a_parts or layer_batch_size is None:
                            continue

                        if len(a_parts) == 1:
                            a_seq = a_parts[0]
                            g_seq = g_parts[0]
                        else:
                            a_seq = backend.concat(a_parts, axis=1)
                            g_seq = backend.concat(g_parts, axis=1)

                        total_positions = int(backend.tensor_shape(a_seq)[1])
                        if total_positions == 1:
                            # Single position and single invocation: no cross-position terms,
                            # so (Q_G^T (g a^T) Q_A)^2 = (Q_G^T g)^2 (Q_A^T a)^2 without
                            # materializing a (B, n_out, n_in_eff) tensor.
                            a_2d = backend.squeeze(a_seq, axis=1)
                            g_2d = backend.squeeze(g_seq, axis=1)
                            a_rot = backend.matmul(a_2d, q_a)
                            g_rot = backend.matmul(g_2d, q_g)
                            batch_sum = backend.matmul(
                                backend.transpose(backend.multiply(g_rot, g_rot)),
                                backend.multiply(a_rot, a_rot),
                            )
                        else:
                            # Multiple positions or repeated calls: sum per example first
                            # M_s = sum_{c,t} delta_{s,c,t} a_{s,c,t}^T  -> (B, n_out, n_in_eff)
                            # then rotate once per example: Q_G^T M_s Q_A.
                            per_example_grad = backend.einsum("bto,bti->boi", g_seq, a_seq)
                            rotated = backend.matmul(backend.matmul(q_g_t, per_example_grad), q_a)
                            batch_sum = backend.reduce_sum(backend.multiply(rotated, rotated), axis=0)

                        n_examples_per_layer[idx] = n_examples_per_layer.get(idx, 0) + layer_batch_size
                        if idx not in corrected_sums:
                            corrected_sums[idx] = batch_sum
                        else:
                            corrected_sums[idx] = corrected_sums[idx] + batch_sum

                partition_batch_count += 1
                if self.data_partition_size is not None and partition_batch_count >= self.data_partition_size:
                    _flush_partition_to_checkpoint()
                    partition_batch_count = 0

                if n_ekfac_samples is not None and n_samples >= n_ekfac_samples:
                    break

            if self.data_partition_size is not None and partition_batch_count > 0:
                _flush_partition_to_checkpoint()

            if self.accumulator_offload_mode == "disk":
                _flush_partition_to_checkpoint()

            with _no_grad_context(backend):
                if self.accumulator_offload_mode == "disk":
                    merged_tensors, _ = merge_tensor_partitions_from_disk(
                        partition_paths,
                        tensor_names=("corrected_sums",),
                    )
                    merged_corrected = merged_tensors["corrected_sums"]

                    for info in layer_infos:
                        idx = info.layer_idx
                        if idx not in merged_corrected:
                            continue
                        corrected_array = merged_corrected[idx] / float(n_samples)
                        corrected_tensor = backend.to_device(
                            backend.convert_to_tensor(corrected_array),
                            reference=device_reference,
                        )
                        self.Lambda_corrected[idx] = backend.reshape(corrected_tensor, (-1,))
                else:
                    for info in layer_infos:
                        idx = info.layer_idx
                        if idx not in corrected_sums:
                            continue
                        corrected_factor = corrected_sums[idx] / float(n_samples)
                        self.Lambda_corrected[idx] = backend.reshape(corrected_factor, (-1,))

                if n_samples > 0:
                    for info in layer_infos:
                        idx = info.layer_idx
                        if idx not in self.Q_A or idx in self.Lambda_corrected:
                            continue
                        # The full-data fit observed this layer, but the correction
                        # subset did not use it, so each selected gradient was zero.
                        q_a = self.Q_A[idx]
                        self.Lambda_corrected[idx] = backend.to_device(
                            backend.zeros((info.n_out * info.n_in_eff,), dtype=backend.get_dtype(q_a)),
                            reference=q_a,
                        )
        finally:
            cleanup_partition_dir(partition_dir, keep_artifacts=self.keep_accumulator_offload_artifacts)
