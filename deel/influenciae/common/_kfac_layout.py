# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Map affine blocks to the influence model's watched parameter order."""
from dataclasses import dataclass, replace
from math import prod
from numbers import Integral
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
from warnings import warn

from .._optional_imports import import_optional_module
from ..types import Layer, Tensor
from .backend import BaseBackend, Framework
from .model_wrappers import BaseInfluenceModel

Span = Tuple[int, int]
GradientSpan = Tuple[int, int, Tensor]


@dataclass(frozen=True)
class LayerInfo:
    """A watched affine block, with separate offsets for its kernel and bias."""

    layer: Layer
    layer_idx: int
    layer_name: str
    weight_shape: Tuple[int, ...]
    bias_shape: Optional[Tuple[int, ...]]
    weight_span: Span
    bias_span: Optional[Span]
    n_in: int
    n_out: int

    @property
    def has_bias(self) -> bool:
        """Whether the bias is watched."""
        return self.bias_span is not None

    @property
    def n_in_eff(self) -> int:
        """Input width after adding the watched bias coordinate."""
        return self.n_in + int(self.has_bias)


def _watched_spans(model: BaseInfluenceModel) -> Dict[int, Tuple[Span, Tuple[int, ...]]]:
    backend = model.backend
    watched = {}
    offset = 0
    for weight in backend.normalize_weights_to_watch(model.weights):
        shape = backend.tensor_shape(weight)
        end = offset + prod(shape)
        if id(weight) in watched:
            raise ValueError("K-FAC cannot map a watched parameter that appears more than once.")
        watched[id(weight)] = (offset, end), shape
        offset = end
    return watched


def _selected_layers(
    layers: Sequence[Tuple[str, Layer]],
    target_layers: Optional[Iterable[int]],
) -> Iterator[Tuple[int, Tuple[str, Layer]]]:
    if target_layers is None:
        return iter(enumerate(layers))
    target_layers = tuple(target_layers)
    selected: Set[int] = set()
    for idx in target_layers:
        if (
            isinstance(idx, bool)
            or not isinstance(idx, Integral)
            or not 0 <= int(idx) < len(layers)
            or int(idx) in selected
        ):
            raise ValueError("target_layers must contain distinct indices in the selected layer collection.")
        selected.add(int(idx))
    return ((idx, layer) for idx, layer in enumerate(layers) if idx in selected)


class LayerParameterMap:
    """Select supported blocks and record uncovered flat spans in watched order."""

    def __init__(
        self,
        model: BaseInfluenceModel,
        target_layers: Optional[Iterable[int]] = None,
        layer_collection: str = "top_level",
    ):
        backend = model.backend
        if layer_collection not in ("top_level", "recursive"):
            raise ValueError("layer_collection must be 'top_level' or 'recursive'.")
        self.layer_collection = layer_collection
        self.nb_params = model.nb_params
        layers = backend.get_named_layers(model.model, recursive=layer_collection == "recursive")
        watched = _watched_spans(model)
        self.layers_info: List[LayerInfo] = []
        mapped = set()
        for idx, (name, layer) in _selected_layers(layers, target_layers):
            name = name or f"<layer_{idx}>"
            if not (backend.is_dense_linear_layer(layer) or backend.is_conv2d_layer(layer)):
                if target_layers is not None:
                    warn(f"Layer {idx} ('{name}') is unsupported by K-FAC and will be skipped.", stacklevel=2)
                continue
            weight, bias = backend.get_layer_weight_and_bias(layer)
            weight_id = id(backend.normalize_weights_to_watch([weight])[0])
            bias_id = id(backend.normalize_weights_to_watch([bias])[0]) if bias is not None else None
            bias_entry = watched.get(bias_id) if bias_id is not None else None
            if weight_id not in watched:
                if bias_entry is not None:
                    raise ValueError(f"Layer '{name}' has a watched bias without a watched kernel.")
                continue

            weight_span, shape = watched[weight_id]
            bias_span, bias_shape = bias_entry if bias_entry is not None else (None, None)
            n_out = shape[0] if backend.framework == Framework.PYTORCH else shape[-1]
            n_in = prod(shape[1:] if backend.framework == Framework.PYTORCH else shape[:-1])
            if weight_span in mapped or bias_span in mapped or weight_span == bias_span:
                raise ValueError(f"Layer '{name}' overlaps another K-FAC block's watched parameters.")
            if bias_shape is not None and bias_shape != (n_out,):
                raise ValueError(f"Layer '{name}' has a bias inconsistent with its output width.")
            mapped.add(weight_span)
            if bias_span is not None:
                mapped.add(bias_span)
            self.layers_info.append(
                LayerInfo(layer, idx, name, shape, bias_shape, weight_span, bias_span, n_in, n_out)
            )
        self.unmapped_spans = tuple(span for span, _ in watched.values() if span not in mapped)
        if not self.layers_info:
            warn("No watched affine layers selected for K-FAC; the inverse will return zeros.", stacklevel=2)


def _swap_matrix_axes(tensor: Tensor, backend: BaseBackend) -> Tensor:
    # TensorFlowBackend.transpose reverses all axes, whereas PyTorchBackend.transpose swaps (-2, -1).
    if backend.framework == Framework.TENSORFLOW:
        tf = import_optional_module("tensorflow", extra="tensorflow")
        return tf.transpose(tensor, (0, 2, 1))
    return backend.transpose(tensor)


def pack_layer_gradient(grads: Tensor, info: LayerInfo, backend: BaseBackend) -> Tensor:
    """Pack watched gradients as ``(batch, n_out, n_in_eff)`` for either backend."""
    weight_start, weight_end = info.weight_span
    batch_size = backend.get_batch_size(grads)
    if backend.framework == Framework.TENSORFLOW:
        kernel = backend.reshape(grads[:, weight_start:weight_end], (batch_size, info.n_in, info.n_out))
        kernel = _swap_matrix_axes(kernel, backend)
    else:
        kernel = backend.reshape(grads[:, weight_start:weight_end], (batch_size, info.n_out, info.n_in))
    if info.bias_span is not None:
        bias_start, bias_end = info.bias_span
        bias = backend.expand_dims(grads[:, bias_start:bias_end], 2)
        return backend.concat([kernel, bias], axis=2)
    return kernel


def unpack_layer_gradient(matrix: Tensor, info: LayerInfo, backend: BaseBackend) -> List[GradientSpan]:
    """Unpack a canonical matrix into its original watched spans."""
    batch_size = backend.get_batch_size(matrix)
    kernel = matrix[:, :, :info.n_in]
    if backend.framework == Framework.TENSORFLOW:
        kernel = _swap_matrix_axes(kernel, backend)
    spans = [(*info.weight_span, backend.reshape(kernel, (batch_size, info.n_in * info.n_out)))]
    if info.bias_span is not None:
        spans.append((*info.bias_span, matrix[:, :, info.n_in]))
    return spans


def assemble_flat_gradients(
    spans: Sequence[GradientSpan], reference: Tensor, backend: BaseBackend,
) -> Tensor:
    """Assemble flat gradient rows, filling all unmapped spans with zeros."""
    if not spans:
        return backend.zeros_like(reference)
    parts = []
    cursor = 0
    for start, end, values in sorted(spans, key=lambda span: span[0]):
        if start < cursor:
            raise ValueError("Overlapping spans in K-FAC gradient assembly.")
        if cursor < start:
            parts.append(backend.zeros_like(reference[:, cursor:start]))
        parts.append(values)
        cursor = end
    parts.append(backend.zeros_like(reference[:, cursor:]))
    return backend.concat(parts, axis=1)


def pack_partition_gradients(
    part_grads: Tensor, layer_infos: Sequence[LayerInfo], backend: BaseBackend,
) -> Dict[int, Tensor]:
    """Pack a Jacobian of only the selected spans, in original watched order."""
    spans = sorted(span for info in layer_infos for span in (info.weight_span, info.bias_span) if span is not None)
    local = {}
    offset = 0
    for start, end in spans:
        local[start, end] = (offset, offset + end - start)
        offset += end - start
    return {
        info.layer_idx: pack_layer_gradient(
            part_grads,
            replace(
                info,
                weight_span=local[info.weight_span],
                bias_span=local[info.bias_span] if info.bias_span is not None else None,
            ),
            backend,
        )
        for info in layer_infos
    }
