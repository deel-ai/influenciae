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


def validate_layer(info: LayerInfo) -> None:
    """Check that the configured affine call matches the extraction rules."""
    layer = info.layer
    if layer.compute_dtype not in ("float32", "float64"):
        raise ValueError(f"Layer '{info.layer_name}' requires float32 or float64 compute dtype for K-FAC.")
    if getattr(layer, "lora_enabled", False) or getattr(layer, "quantization_mode", None):
        raise ValueError(f"Layer '{info.layer_name}' uses LoRA or quantization, unsupported by K-FAC.")
    if isinstance(layer, tf.keras.layers.Conv2D) and (layer.groups != 1 or layer.data_format != "channels_last"):
        raise ValueError(f"Layer '{info.layer_name}' requires groups=1 and channels_last for K-FAC.")
    base = tf.keras.layers.Conv2D if isinstance(layer, tf.keras.layers.Conv2D) else tf.keras.layers.Dense
    if type(layer).call is not base.call or "call" in vars(layer) or (
        base is tf.keras.layers.Conv2D
        and (type(layer).convolution_op is not base.convolution_op or "convolution_op" in vars(layer))
    ):
        raise ValueError(f"Layer '{info.layer_name}' overrides its affine call, unsupported by K-FAC.")


def _preactivation(layer: Any, inputs: tf.Tensor) -> tf.Tensor:
    # Cut only the captured parameter edges. Gradients still flow to earlier
    # activations, and any remaining path to a watched variable is uncaptured.
    kernel = tf.stop_gradient(tf.cast(layer.kernel, inputs.dtype))
    if isinstance(layer, tf.keras.layers.Dense):
        result = tf.linalg.matmul(inputs, kernel)
    else:
        result = tf.nn.convolution(
            inputs, kernel, strides=layer.strides, padding=layer.padding.upper(), dilations=layer.dilation_rate,
        )
    return result if layer.bias is None else result + tf.stop_gradient(tf.cast(layer.bias, result.dtype))


def true_fisher_config(loss: Any) -> Dict[str, Any]:
    """Return the v4 likelihood configuration for supported Keras losses."""
    # A custom loss subclass may no longer represent the same likelihood.
    # pylint: disable=unidiomatic-typecheck
    config = loss.get_config() if isinstance(loss, tf.keras.losses.Loss) else {}
    settings: Dict[str, Any] = {"axis": None, "ignore_class": None}
    if type(loss) is tf.keras.losses.MeanSquaredError:
        return dict(settings, family="gaussian", from_logits=None)
    if config.get("label_smoothing", 0):
        raise ValueError("True Fisher Keras losses must not use label smoothing.")
    if type(loss) in (tf.keras.losses.CategoricalCrossentropy, tf.keras.losses.SparseCategoricalCrossentropy):
        return dict(
            settings, family="categorical", from_logits=config.get("from_logits", False),
            axis=config.get("axis", -1), ignore_class=config.get("ignore_class"),
        )
    if type(loss) is tf.keras.losses.BinaryCrossentropy and config.get("axis", -1) == -1:
        return dict(settings, family="bernoulli", from_logits=config.get("from_logits", False))
    raise ValueError(f"fisher_type='true' does not support the {type(loss).__name__} configuration.")


def label_mask(loss: Any, targets: Any) -> Optional[tf.Tensor]:
    """Return the sparse categorical loss's ignore mask, if configured."""
    if isinstance(loss, tf.keras.losses.SparseCategoricalCrossentropy) and tf.is_tensor(targets):
        ignore_class = loss.get_config().get("ignore_class")
        if ignore_class is not None:
            return targets != ignore_class
    return None


def _categorical_nll(
    predictions: tf.Tensor,
    targets: Any,
    loss: Any,
    config: Dict[str, Any],
) -> tf.Tensor:
    rank = predictions.shape.rank
    axis = config["axis"]
    axis = axis + rank if axis < 0 else axis
    if not 0 < axis < rank:
        raise ValueError("True Fisher class axis must identify a non-batch prediction axis.")
    predictions = tf.transpose(predictions, [*(dim for dim in range(rank) if dim != axis), axis])
    n_classes = predictions.shape[-1]
    if config["from_logits"]:
        logits = predictions
    else:
        probabilities = predictions / tf.reduce_sum(predictions, axis=-1, keepdims=True)
        logits = tf.math.log(tf.maximum(probabilities, tf.cast(1e-12, predictions.dtype)))
    flat = tf.reshape(tf.stop_gradient(logits), (-1, n_classes))
    sampled = tf.reshape(tf.random.categorical(flat, 1), tf.shape(logits)[:-1])
    nll = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=sampled, logits=logits)
    mask = label_mask(loss, targets)
    if mask is not None:
        if mask.shape.rank == nll.shape.rank + 1 and mask.shape[-1] == 1:
            mask = tf.squeeze(mask, axis=-1)
        if mask.shape == nll.shape:
            nll *= tf.cast(mask, nll.dtype)
    return nll


def _sampled_nll(
    model: BaseInfluenceModel,
    predictions: tf.Tensor,
    targets: Any,
    sample_weight: Any,
    config: Dict[str, Any],
) -> tf.Tensor:
    detached = tf.stop_gradient(predictions)
    family = config["family"]
    if family == "gaussian":
        sampled = detached + tf.random.normal(tf.shape(detached), dtype=detached.dtype)
        nll = 0.5 * tf.square(predictions - sampled)
    elif family == "categorical":
        nll = _categorical_nll(predictions, targets, model.loss_function, config)
    else:
        logits = predictions
        if not config["from_logits"]:
            probabilities = tf.clip_by_value(predictions, 1e-7, 1 - 1e-7)
            logits = tf.math.log(probabilities) - tf.math.log1p(-probabilities)
        probs = tf.stop_gradient(tf.math.sigmoid(logits))
        uniform = tf.random.uniform(tf.shape(probs), dtype=probs.dtype)
        nll = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.cast(uniform < probs, logits.dtype), logits=logits)
    if sample_weight is not None:
        weights = tf.stop_gradient(tf.cast(sample_weight, nll.dtype))
        shape = tuple(weights.shape)
        rank = nll.shape.rank
        while len(shape) > rank and shape[-1] == 1:
            shape = shape[:-1]
        if len(shape) > rank or any(w not in (1, size) for w, size in zip(shape, nll.shape)):
            raise ValueError(f"sample_weight shape {weights.shape} cannot weight loss shape {nll.shape}.")
        if predictions.shape.rank == 2 and prod(shape[1:]) > 1:
            raise ValueError("True Fisher does not support per-output sample_weight on 2-D predictions.")
        if not bool(tf.reduce_all(tf.math.is_finite(weights) & (weights >= 0))):
            raise ValueError("True Fisher sample_weight must be finite and non-negative.")
        aligned_shape = (*shape, *((1,) * (rank - len(shape))))
        nll *= tf.sqrt(tf.reshape(weights, aligned_shape))
    return tf.reduce_sum(nll)


def capture_batch(
    model: BaseInfluenceModel,
    inputs: Any,
    targets: Any,
    sample_weight: Any,
    layers: Sequence[LayerInfo],
    offload_activations_to_cpu: bool,
    fisher_config: Optional[Dict[str, Any]] = None,
) -> Dict[int, List[Tuple[tf.Tensor, tf.Tensor]]]:
    """Return detached ``(activation, delta)`` pairs from one eager forward/backward."""
    recorded = []
    patched_layers = []
    watched = []
    owners = []
    try:
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            for info in layers:
                layer = info.layer
                parameters = [layer.kernel, layer.bias] if info.has_bias else [layer.kernel]
                watched.extend(model.backend.normalize_weights_to_watch(parameters))
                owners.extend([info.layer_name] * len(parameters))

                def record(*args, idx=info.layer_idx, affine=layer, **kwargs):
                    if not tf.executing_eagerly():
                        raise RuntimeError(
                            "K-FAC capture requires eager Keras calls; remove traced @tf.function calls."
                        )
                    activation = args[0] if args else kwargs["inputs"]
                    preact = _preactivation(affine, activation)
                    tape.watch(preact)
                    detached = tf.stop_gradient(activation)
                    if offload_activations_to_cpu:
                        detached = model.backend.to_cpu(detached)
                    recorded.append((idx, detached, preact))
                    return affine.activation(preact)

                layer.call = record
                patched_layers.append(layer)

            tape.watch(watched)
            predictions = model.model(inputs, training=False)
            if fisher_config is None:
                loss = (model.loss_function(targets, predictions) if sample_weight is None
                        else model.loss_function(targets, predictions, sample_weight))
                total = tf.reduce_sum(model.backend.ensure_per_sample_loss(loss))
            else:
                total = _sampled_nll(model, predictions, targets, sample_weight, fisher_config)

        deltas, residuals = tape.gradient(total, ([item[2] for item in recorded], watched))
        for name, residual in zip(owners, residuals):
            if residual is not None:
                raise RuntimeError(
                    f"Watched layer '{name}' contributes outside a captured affine invocation. "
                    "Use eager Keras calls and access parameters only through their layer."
                )
        captures: Dict[int, List[Tuple[tf.Tensor, tf.Tensor]]] = defaultdict(list)
        for (idx, activation, preact), delta in zip(recorded, deltas):
            delta = tf.zeros_like(preact) if delta is None else tf.stop_gradient(delta)
            captures[idx].append((activation, model.backend.to_cpu(delta) if offload_activations_to_cpu else delta))
        return captures
    finally:
        for layer in patched_layers:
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
