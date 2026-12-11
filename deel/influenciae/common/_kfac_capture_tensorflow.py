# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Capture eager Keras affine inputs and preactivation derivatives for K-FAC."""
from collections import defaultdict
from math import prod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import tensorflow as tf

from ._kfac_layout import LayerInfo
from .model_wrappers import BaseInfluenceModel


def _inline_activation(layer: Any) -> bool:
    return tf.keras.activations.serialize(layer.activation) != "linear"


def validate_layer(info: LayerInfo) -> None:
    """Check that the configured affine call matches the extraction rules."""
    layer = info.layer
    if layer.compute_dtype not in ("float32", "float64"):
        raise ValueError(f"Layer '{info.layer_name}' requires float32 or float64 compute dtype for K-FAC.")
    if getattr(layer, "lora_enabled", False) or getattr(layer, "quantization_mode", None):
        raise ValueError(f"Layer '{info.layer_name}' uses LoRA or quantization, unsupported by K-FAC.")
    if isinstance(layer, tf.keras.layers.Conv2D) and (layer.groups != 1 or layer.data_format != "channels_last"):
        raise ValueError(f"Layer '{info.layer_name}' requires groups=1 and channels_last for K-FAC.")
    if _inline_activation(layer) and type(layer) not in (tf.keras.layers.Dense, tf.keras.layers.Conv2D):
        raise ValueError(f"Layer '{info.layer_name}' is a custom layer with an inline activation; use a separate layer.")


def _preactivation(layer: Any, inputs: tf.Tensor) -> tf.Tensor:
    kernel = tf.cast(layer.kernel, inputs.dtype)
    if isinstance(layer, tf.keras.layers.Dense):
        result = tf.linalg.matmul(inputs, kernel)
    else:
        result = tf.nn.convolution(
            inputs, kernel, strides=layer.strides, padding=layer.padding.upper(), dilations=layer.dilation_rate,
        )
    return result if layer.bias is None else result + tf.cast(layer.bias, result.dtype)


def capture_batch(
    model: BaseInfluenceModel, inputs: Any, targets: Any, sample_weight: Any,
    layers: Sequence[LayerInfo], offload_activations_to_cpu: bool,
):
    """Return detached ``(activation, delta)`` pairs from one eager forward/backward."""
    recorded = []
    original_calls = []
    try:
        with tf.GradientTape() as tape:
            for info in layers:
                layer = info.layer
                original = layer.call
                original_calls.append((layer, "call" in vars(layer), original))

                def record(*args, idx=info.layer_idx, affine=layer, call=original, **kwargs):
                    if not tf.executing_eagerly():
                        raise RuntimeError("K-FAC capture requires eager Keras calls; remove traced @tf.function calls.")
                    activation = args[0] if args else kwargs["inputs"]
                    inline = _inline_activation(affine)
                    preact = _preactivation(affine, activation) if inline else call(*args, **kwargs)
                    tape.watch(preact)
                    detached = tf.stop_gradient(activation)
                    if offload_activations_to_cpu:
                        detached = model.backend.to_cpu(detached)
                    recorded.append((idx, detached, preact))
                    return affine.activation(preact) if inline else preact

                layer.call = record

            predictions = model.model(inputs, training=False)
            loss = (model.loss_function(targets, predictions) if sample_weight is None
                    else model.loss_function(targets, predictions, sample_weight))
            total = tf.reduce_sum(model.backend.ensure_per_sample_loss(loss))

        deltas = tape.gradient(total, [item[2] for item in recorded])
        captures: Dict[int, List[Tuple[tf.Tensor, tf.Tensor]]] = defaultdict(list)
        for (idx, activation, preact), delta in zip(recorded, deltas):
            delta = tf.zeros_like(preact) if delta is None else tf.stop_gradient(delta)
            captures[idx].append((activation, model.backend.to_cpu(delta) if offload_activations_to_cpu else delta))
        return captures
    finally:
        for layer, had_instance_call, original in original_calls:
            if had_instance_call:
                layer.call = original
            else:
                del layer.call


def invocation_rows(
    info: LayerInfo,
    activation: tf.Tensor,
    delta: tf.Tensor,
) -> Tuple[tf.Tensor, tf.Tensor, Tuple[int, ...]]:
    """Flatten each call's position axes in TensorFlow's native kernel order."""
    batch_size = activation.shape[0]
    if not isinstance(info.layer, tf.keras.layers.Conv2D):
        return tf.reshape(activation, (batch_size, -1, info.n_in)), tf.reshape(
            delta, (batch_size, -1, info.n_out),
        ), tuple(delta.shape[1:-1])
    layer = info.layer
    patches = tf.image.extract_patches(
        activation, sizes=(1, *layer.kernel_size, 1), strides=(1, *layer.strides, 1),
        rates=(1, *layer.dilation_rate, 1), padding=layer.padding.upper(),
    )
    return tf.reshape(patches, (batch_size, -1, info.n_in)), tf.reshape(
        delta, (batch_size, -1, info.n_out),
    ), tuple(delta.shape[1:3])
