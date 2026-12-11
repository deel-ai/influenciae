# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Fit Kronecker curvature blocks and apply their spectral inverse."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
from math import prod
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union, cast

import numpy as np

from .._optional_imports import import_optional_module
from ..types import DatasetLike, Tensor
from ..utils.partitioning import as_batch_tuple, chunk_items, is_one_shot, slice_batch
from ._kfac_checkpoint import checkpoint_options, read_checkpoint, write_checkpoint
from ._kfac_layout import LayerInfo, LayerParameterMap, _swap_matrix_axes
from ._kfac_layout import assemble_flat_gradients, pack_layer_gradient, unpack_layer_gradient
from .backend import BaseBackend, Framework
from .model_wrappers import BaseInfluenceModel


@dataclass
class FittedKroneckerFactors:
    """Data-derived factors and eigenbases, independent of damping."""

    layer_map: LayerParameterMap
    method: Literal["kfac", "ekfac"] = "kfac"
    fisher_type: Literal["empirical", "true"] = "empirical"
    A: Dict[int, Tensor] = field(default_factory=dict)
    G: Dict[int, Tensor] = field(default_factory=dict)
    Q_A: Dict[int, Tensor] = field(default_factory=dict)
    Q_G: Dict[int, Tensor] = field(default_factory=dict)
    Lambda_A: Dict[int, Tensor] = field(default_factory=dict)
    Lambda_G: Dict[int, Tensor] = field(default_factory=dict)
    Lambda_corrected: Optional[Dict[int, Tensor]] = None
    n_batches: Optional[int] = None
    n_ekfac_samples: Optional[int] = None


def _capture_module(backend: BaseBackend) -> Any:
    module = "_kfac_capture_pytorch" if backend.framework == Framework.PYTORCH else "_kfac_capture_tensorflow"
    return import_optional_module(f".{module}", package=__package__, extra=backend.framework.value)


@contextmanager
def _without_autocast(model: BaseInfluenceModel, *, gradients: bool = False) -> Iterator[None]:
    with ExitStack() as stack:
        if model.backend.framework == Framework.PYTORCH:
            torch = import_optional_module("torch", extra="pytorch")
            for device_type in {"cpu", *(cast(Any, weight).device.type for weight in model.weights)}:
                # PyTorch 2.0 does not expose is_autocast_available.
                is_available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
                if (is_available(device_type) if is_available else device_type in ("cpu", "cuda")):
                    stack.enter_context(torch.autocast(device_type, enabled=False))
            stack.enter_context(torch.enable_grad() if gradients else torch.no_grad())
        yield


def _first_batch_size(value: Any, backend: BaseBackend) -> Optional[int]:
    if isinstance(value, (dict, tuple, list)):
        items = value.values() if isinstance(value, dict) else value
        for item in items:
            size = _first_batch_size(item, backend)
            if size is not None:
                return size
        return None
    shape = getattr(value, "shape", None)
    return int(backend.get_batch_size(value)) if shape is not None and len(shape) > 0 else None


def _infer_batch_size(inputs: Any, targets: Any, backend: BaseBackend) -> int:
    for candidate in (targets, inputs):
        size = _first_batch_size(candidate, backend)
        if size is not None:
            return size
    raise ValueError("Could not infer batch size from batch targets or inputs.")


def _fit_partitions(
    layer_map: LayerParameterMap,
    train_dataset: Optional[DatasetLike],
    module_partition_size: Optional[int],
) -> List[Sequence[LayerInfo]]:
    if train_dataset is None:
        raise ValueError("Provide a train_dataset to fit K-FAC factors.")
    layers = layer_map.layers_info
    if module_partition_size is None:
        return [layers]
    if (isinstance(module_partition_size, bool) or not isinstance(module_partition_size, Integral)
            or module_partition_size <= 0):
        raise ValueError("module_partition_size must be a positive integer or None.")
    if len(layers) > module_partition_size and is_one_shot(train_dataset):
        raise TypeError("Partitioned K-FAC fitting requires a re-iterable train_dataset.")
    return list(chunk_items(layers, int(module_partition_size))) or [layers]


def _position_weights(
    weight: Any,
    reference: Tensor,
    positions: Tuple[int, ...],
    convolution: bool,
    backend: BaseBackend,
) -> Optional[Tensor]:
    """Align a sample weight to a call only when the axes describe its positions."""
    if weight is None:
        return None
    weights = backend.to_device(backend.cast(backend.convert_to_tensor(weight), reference.dtype), reference)
    shape = tuple(weights.shape)
    batch_size = int(reference.shape[0])
    n_positions = int(reference.shape[1])
    if not shape:
        return backend.ones_like(reference[:, :, 0]) * weights
    if shape[0] not in (1, batch_size):
        raise ValueError("sample_weight must have a leading singleton or batch axis.")
    if prod(shape[1:]) == 1:
        return backend.ones_like(reference[:, :, 0]) * backend.reshape(weights, (shape[0], 1))
    if positions and (
        shape[1:] in (positions, (*positions, 1)) or (convolution and shape[1:] == (1, *positions))
    ):
        return backend.ones_like(reference[:, :, 0]) * backend.reshape(weights, (shape[0], n_positions))
    if not positions and not convolution:
        # A dense example with multiple output weights is active if any output is weighted.
        return backend.cast(
            backend.expand_dims(backend.reduce_any(backend.reshape(weights, (shape[0], -1)) != 0, axis=1), 1),
            reference.dtype,
        ) * backend.ones_like(reference[:, :, 0])
    # Equal cell count alone is not evidence that loss and layer positions align.
    return None


def _invocation_rows(
    model: BaseInfluenceModel,
    capture: Any,
    info: LayerInfo,
    activation: Tensor,
    delta: Tensor,
    batch_size: int,
) -> Tuple[Tensor, Tensor, Tuple[int, ...]]:
    if activation.shape[0] != batch_size or delta.shape[0] != batch_size:
        raise ValueError(
            f"Layer '{info.layer_name}' received {activation.shape[0]} rows for a batch of {batch_size}. "
            "Pass structured (B, T, D) inputs instead of flattening example and position axes."
        )
    backend = model.backend
    weight, _ = backend.get_layer_weight_and_bias(info.layer)
    reference = backend.normalize_weights_to_watch([weight])[0]
    activation = backend.to_device(backend.cast(activation, reference.dtype), reference)
    delta = backend.to_device(backend.cast(delta, reference.dtype), reference)
    a, d, positions = capture.invocation_rows(info, activation, delta)
    if a.shape[1] != d.shape[1]:
        raise ValueError(f"Layer '{info.layer_name}' has mismatched activation and preactivation positions.")
    if info.has_bias:
        a = backend.concat([a, backend.ones_like(a[:, :, :1])], axis=2)
    return a, d, tuple(positions)


def _eigh(matrix: Tensor, backend: BaseBackend) -> Tuple[Tensor, Tensor]:
    symmetric = (matrix + backend.transpose(matrix)) * 0.5
    values, vectors = backend.eigh(backend.cast(symmetric, backend.float64_dtype()))
    values = backend.maximum(values, backend.zeros_like(values))
    return backend.cast(values, matrix.dtype), backend.cast(vectors, matrix.dtype)


def _diagonalize(factors: FittedKroneckerFactors, backend: BaseBackend) -> None:
    for idx, a in factors.A.items():
        factors.Lambda_A[idx], factors.Q_A[idx] = _eigh(a, backend)
        factors.Lambda_G[idx], factors.Q_G[idx] = _eigh(factors.G[idx], backend)


def _fisher_config(model: BaseInfluenceModel, fisher_type: str) -> Optional[Dict[str, Any]]:
    if fisher_type == "true":
        return _capture_module(model.backend).true_fisher_config(model.loss_function)
    if fisher_type != "empirical":
        raise ValueError("fisher_type must be either 'empirical' or 'true'.")
    return None


def load_kfac_factors(
    path: Union[str, Path],
    model: BaseInfluenceModel,
    layer_map: LayerParameterMap,
    method: Literal["kfac", "ekfac"],
    fisher_type: Literal["empirical", "true"],
    n_ekfac_samples: Optional[int],
) -> FittedKroneckerFactors:
    """Reconstruct damping-independent fit state from a v4 checkpoint."""
    expected = checkpoint_options(layer_map, method, fisher_type, _fisher_config(model, fisher_type), n_ekfac_samples)
    backend = model.backend
    blocks = read_checkpoint(path, layer_map, backend, expected)
    factors = FittedKroneckerFactors(
        layer_map, method=method, fisher_type=fisher_type, n_ekfac_samples=n_ekfac_samples,
    )
    for idx, tensors in blocks.items():
        for name, value in tensors.items():
            if name != "Lambda_corrected":
                getattr(factors, name)[idx] = value
    with _without_autocast(model):
        if method == "kfac":
            _diagonalize(factors, backend)
        else:
            factors.Lambda_corrected = {
                info.layer_idx: backend.reshape(
                    blocks[info.layer_idx]["Lambda_corrected"], (info.n_out, info.n_in_eff),
                )
                for info in layer_map.layers_info
            }
    return factors


def save_kfac_factors(
    path: Union[str, Path],
    model: BaseInfluenceModel,
    factors: FittedKroneckerFactors,
    overwrite: bool,
) -> None:
    """Save data-derived curvature independently of the inverse's damping."""
    expected = checkpoint_options(
        factors.layer_map, factors.method, factors.fisher_type, _fisher_config(model, factors.fisher_type),
        factors.n_ekfac_samples,
    )
    write_checkpoint(path, factors.layer_map, model.backend, expected, vars(factors), overwrite)


def fit_kfac_factors(
    model: BaseInfluenceModel,
    train_dataset: Optional[DatasetLike],
    layer_map: LayerParameterMap,
    module_partition_size: Optional[int] = None,
    offload_activations_to_cpu: bool = False,
    fisher_type: Literal["empirical", "true"] = "empirical",
) -> FittedKroneckerFactors:
    """Fit the expand approximation in one pass per layer partition."""
    backend = model.backend
    if train_dataset is None:
        raise ValueError("Provide a train_dataset to fit K-FAC factors.")
    capture = _capture_module(backend)
    fisher_config = _fisher_config(model, fisher_type)
    partitions = _fit_partitions(layer_map, train_dataset, module_partition_size)
    for info in layer_map.layers_info:
        weight, _ = backend.get_layer_weight_and_bias(info.layer)
        if backend.get_dtype(weight) not in (backend.float32_dtype(), backend.float64_dtype()):
            raise ValueError(f"Layer '{info.layer_name}' must use float32 or float64 for K-FAC.")
        capture.validate_layer(info)

    factors = FittedKroneckerFactors(layer_map, fisher_type=fisher_type)
    with _without_autocast(model):
        for partition in partitions:
            _accumulate_factors(
                factors, model, train_dataset, partition, capture, offload_activations_to_cpu, fisher_config,
            )
        _diagonalize(factors, backend)
    return factors


def _accumulate_factors(
    factors: FittedKroneckerFactors,
    model: BaseInfluenceModel,
    train_dataset: DatasetLike,
    partition: Sequence[LayerInfo],
    capture: Any,
    offload: bool,
    fisher_config: Optional[Dict[str, Any]],
) -> None:
    backend = model.backend
    a_sums: Dict[int, Tensor] = {}
    g_sums: Dict[int, Tensor] = {}
    activation_counts: Dict[int, float] = {}
    invoked: set[int] = set()
    n_examples = n_batches = 0
    for batch in train_dataset:
        inputs, targets, sample_weight = model.process_batch_for_loss_fn(as_batch_tuple(batch))
        batch_size = _infer_batch_size(inputs, targets, backend)
        n_examples += batch_size
        n_batches += 1
        calls = capture.capture_batch(
            model, inputs, targets, sample_weight, partition, offload, fisher_config,
        ) if partition else {}
        label_mask = capture.label_mask(model.loss_function, targets)
        invoked.update(calls)
        for info in partition:
            idx = info.layer_idx
            for activation, delta in calls.get(idx, ()):
                a, d, positions = _invocation_rows(model, capture, info, activation, delta, batch_size)
                convolution = backend.is_conv2d_layer(info.layer)
                weights = _position_weights(sample_weight, a, positions, convolution, backend)
                active_labels = _position_weights(label_mask, a, positions, convolution, backend)
                if active_labels is not None:
                    weights = active_labels if weights is None else weights * active_labels
                count = float(batch_size * int(a.shape[1]))
                if weights is not None:
                    # Empirical binarizes weights != 0 on A while true Fisher weights A linearly via sqrt(weights);
                    # d is not re-masked because backprop already carries the loss weights.
                    if fisher_config is None:
                        weights = backend.cast(weights != 0, a.dtype)
                    count = float(backend.to_numpy(backend.reduce_sum(weights)))
                    a = a * backend.expand_dims(backend.sqrt(weights), 2)
                a = backend.reshape(a, (-1, info.n_in_eff))
                d = backend.reshape(d, (-1, info.n_out))
                a_sums[idx] = a_sums.get(idx, 0) + backend.matmul(backend.transpose(a), a)
                g_sums[idx] = g_sums.get(idx, 0) + backend.matmul(backend.transpose(d), d)
                activation_counts[idx] = activation_counts.get(idx, 0) + count

    if n_examples == 0:
        raise ValueError("K-FAC cannot fit factors on an empty train_dataset.")
    if factors.n_batches is None:
        factors.n_batches = n_batches
    for info in partition:
        idx = info.layer_idx
        if idx in invoked:
            factors.A[idx] = a_sums[idx] / (activation_counts[idx] or 1)
            # The denominator includes examples on which a conditional layer was absent.
            factors.G[idx] = g_sums[idx] / n_examples
        elif backend.framework == Framework.TENSORFLOW:
            raise RuntimeError(
                f"Keras layer '{info.layer_name}' recorded zero invocations. "
                "Run the model eagerly so K-FAC can intercept layer calls."
            )
        else:
            weight, _ = backend.get_layer_weight_and_bias(info.layer)
            factors.A[idx] = backend.to_device(backend.zeros((info.n_in_eff, info.n_in_eff), weight.dtype), weight)
            factors.G[idx] = backend.to_device(backend.zeros((info.n_out, info.n_out), weight.dtype), weight)


def fit_ekfac_factors(
    model: BaseInfluenceModel,
    train_dataset: Optional[DatasetLike],
    layer_map: LayerParameterMap,
    n_ekfac_samples: Optional[int] = None,
    module_partition_size: Optional[int] = None,
    offload_activations_to_cpu: bool = False,
    fisher_type: Literal["empirical", "true"] = "empirical",
) -> FittedKroneckerFactors:
    """Fit the Kronecker eigenbasis and replay data to correct its spectrum."""
    if train_dataset is None:
        raise ValueError("Provide a train_dataset to fit EK-FAC factors.")
    if n_ekfac_samples is not None and (
        isinstance(n_ekfac_samples, bool) or not isinstance(n_ekfac_samples, Integral) or n_ekfac_samples <= 0
    ):
        raise ValueError("n_ekfac_samples must be a positive integer or None.")
    if is_one_shot(train_dataset):
        raise TypeError("EK-FAC fitting requires a re-iterable train_dataset.")
    factors = fit_kfac_factors(
        model, train_dataset, layer_map, module_partition_size, offload_activations_to_cpu, fisher_type,
    )
    factors.method = "ekfac"
    factors.n_ekfac_samples = n_ekfac_samples
    capture = _capture_module(model.backend)
    fisher_config = _fisher_config(model, fisher_type)
    corrected = {}
    with _without_autocast(model):
        for partition in _fit_partitions(layer_map, train_dataset, module_partition_size):
            corrected.update(_correct_spectrum(
                factors, model, train_dataset, partition, capture, offload_activations_to_cpu, fisher_config,
            ))
    factors.Lambda_corrected = corrected
    return factors


def _correct_spectrum(
    factors: FittedKroneckerFactors,
    model: BaseInfluenceModel,
    train_dataset: DatasetLike,
    partition: Sequence[LayerInfo],
    capture: Any,
    offload: bool,
    fisher_config: Optional[Dict[str, Any]],
) -> Dict[int, Tensor]:
    backend = model.backend
    n_samples = 0
    cap = factors.n_ekfac_samples
    sums: Dict[int, Tensor] = {}
    for batch in train_dataset:
        inputs, targets, sample_weight = model.process_batch_for_loss_fn(as_batch_tuple(batch))
        batch_size = _infer_batch_size(inputs, targets, backend)
        if cap is not None and batch_size > cap - n_samples:
            inputs, targets, sample_weight = slice_batch(
                (inputs, targets, sample_weight), 0, cap - n_samples, batch_size,
            )
            batch_size = cap - n_samples
        n_samples += batch_size
        calls = capture.capture_batch(
            model, inputs, targets, sample_weight, partition, offload, fisher_config,
        ) if partition else {}
        for info in partition:
            idx = info.layer_idx
            per_example = None
            for activation, delta in calls.get(idx, ()):
                a, d, _ = _invocation_rows(model, capture, info, activation, delta, batch_size)
                gradient = backend.matmul(_swap_matrix_axes(d, backend), a)
                per_example = gradient if per_example is None else per_example + gradient
            if per_example is not None:
                # All calls contribute to the same per-example gradient, including cross-call terms.
                q_g_t = backend.transpose(factors.Q_G[idx])
                rotated = backend.matmul(backend.matmul(q_g_t, per_example), factors.Q_A[idx])
                sums[idx] = sums.get(idx, 0) + backend.reduce_sum(rotated * rotated, axis=0)
        if n_samples == cap:
            break
    if n_samples == 0:
        raise ValueError("EK-FAC's correction pass received no samples; check that train_dataset can be replayed.")
    corrected = {}
    for info in partition:
        idx = info.layer_idx
        if idx in sums:
            corrected[idx] = sums[idx] / n_samples
        else:
            corrected[idx] = backend.zeros_like(backend.outer(factors.Lambda_G[idx], factors.Lambda_A[idx]))
    return corrected


def _safe_inverse_eigenvalues(
    values: Tensor,
    damping: Union[float, Tensor],
    block_width: int,
    policy: str,
    backend: BaseBackend,
) -> Tensor:
    flat = backend.reshape(values, (-1,))
    dtype = np.float64 if values.dtype == backend.float64_dtype() else np.float32
    finfo = np.finfo(dtype)
    eps = finfo.eps  # pylint: disable=no-member
    # Subnormals smaller than finfo.tiny overflow 1 / x to inf in float32/float64.
    min_inv = backend.to_device(
        backend.convert_to_tensor(float(finfo.tiny), dtype=values.dtype),  # pylint: disable=no-member
        values,
    )
    tolerance = backend.maximum(flat[backend.argmax(flat, axis=0)] * (eps * block_width), min_inv)
    damping_t = (
        backend.convert_to_tensor(damping, dtype=values.dtype)
        if isinstance(damping, (int, float, np.number))
        else backend.cast(damping, values.dtype)
    )
    damping_t = backend.to_device(damping_t, values)
    damped = values + damping_t
    keep = (damped >= min_inv) if bool(backend.to_numpy(damping_t >= min_inv)) else (values > tolerance)
    mask = backend.cast(keep, values.dtype)
    if policy == "raise" and bool(backend.to_numpy(backend.reduce_any(mask == 0))):
        raise ValueError("Singular K-FAC curvature block; use positive damping or singular_block_policy='zero'.")
    return mask / (damped * mask + (1 - mask))


class _KroneckerBlockOperator:
    """Apply a fixed, self-adjoint Kronecker inverse to rows of watched gradients."""

    def __init__(
        self, model: BaseInfluenceModel, factors: FittedKroneckerFactors, inv_eigs: Dict[int, Tensor],
    ):
        self.model = model
        self.backend = model.backend
        self.layer_map = factors.layer_map
        self.Q_A = factors.Q_A
        self.Q_G = factors.Q_G
        self.inv_eigs = inv_eigs

    def apply_layer(self, info: LayerInfo, matrix: Tensor) -> Tensor:
        """Apply one block to matrices in canonical output-by-input order."""
        backend = self.backend
        idx = info.layer_idx
        q_a, q_g = self.Q_A[idx], self.Q_G[idx]
        with _without_autocast(self.model):
            matrix_on_device = backend.to_device(backend.cast(matrix, q_a.dtype), q_a)
            rotated = backend.matmul(backend.matmul(backend.transpose(q_g), matrix_on_device), q_a)
            solved = backend.matmul(backend.matmul(q_g, rotated * self.inv_eigs[idx]), backend.transpose(q_a))
            return backend.to_device(backend.cast(solved, matrix.dtype), matrix)

    def apply_per_module(self, grads: Tensor) -> Dict[int, Tensor]:
        """Apply blocks to flat rows, returning canonical matrices by layer index."""
        return {
            info.layer_idx: self.apply_layer(info, pack_layer_gradient(grads, info, self.backend))
            for info in self.layer_map.layers_info
        }

    def apply_flat(self, grads: Tensor) -> Tensor:
        """Return flat solved rows with zero contributions from unmapped weights."""
        solved = self.apply_per_module(grads)
        spans = [
            span
            for info in self.layer_map.layers_info
            for span in unpack_layer_gradient(solved[info.layer_idx], info, self.backend)
        ]
        return assemble_flat_gradients(spans, grads, self.backend)
