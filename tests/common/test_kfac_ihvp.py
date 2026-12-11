# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Independent TensorFlow checks for K-FAC's watched layout and curvature."""
import numpy as np
import pytest
import tensorflow as tf

from deel.influenciae.common import BaseInfluenceModel
from deel.influenciae.common._kfac_layout import (
    LayerParameterMap, assemble_flat_gradients, pack_layer_gradient, pack_partition_gradients, unpack_layer_gradient,
)

pytestmark = pytest.mark.tensorflow


def test_layout_partition_packing_and_unwatched_bias():
    conv = tf.keras.layers.Conv2D(2, 2, use_bias=False)
    norm = tf.keras.layers.LayerNormalization()
    dense1 = tf.keras.layers.Dense(2)
    dense2 = tf.keras.layers.Dense(2)
    core = tf.keras.Sequential([
        tf.keras.layers.Input((4, 4, 2)), conv, tf.keras.layers.Flatten(), norm, dense1, dense2,
    ])
    wrapped = BaseInfluenceModel(
        core, weights_to_watch=[dense2.bias, norm.gamma, conv.kernel, dense2.kernel, dense1.kernel],
    )
    layout = LayerParameterMap(wrapped)
    by_layer = {info.layer: info for info in layout.layers_info}
    assert by_layer[dense1].has_bias is False
    assert by_layer[dense1].bias_span is None
    assert by_layer[dense1].n_in_eff == by_layer[dense1].n_in
    assert by_layer[dense2].has_bias is True

    grads = tf.reshape(tf.range(2 * wrapped.nb_params, dtype=tf.float32), (2, -1))
    parts = []
    for info in layout.layers_info:
        matrix = pack_layer_gradient(grads, info, wrapped.backend)
        assert matrix.shape == (2, info.n_out, info.n_in_eff)
        parts.extend(unpack_layer_gradient(matrix, info, wrapped.backend))
    expected = grads.numpy().copy()
    for start, end in layout.unmapped_spans:
        expected[:, start:end] = 0
    np.testing.assert_array_equal(assemble_flat_gradients(parts, grads, wrapped.backend), expected)

    subset = [by_layer[conv], by_layer[dense2]]
    spans = sorted(span for info in subset for span in (info.weight_span, info.bias_span) if span is not None)
    part_grads = tf.concat([grads[:, start:end] for start, end in spans], axis=1)
    packed = pack_partition_gradients(part_grads, subset, wrapped.backend)
    assert set(packed) == {info.layer_idx for info in subset}
    for info in subset:
        np.testing.assert_array_equal(packed[info.layer_idx], pack_layer_gradient(grads, info, wrapped.backend))


def test_reordered_watched_spans():
    dense = tf.keras.layers.Dense(2)
    model = tf.keras.Sequential([tf.keras.layers.Input((3,)), dense])
    wrapped = BaseInfluenceModel(model, weights_to_watch=[dense.bias, dense.kernel])
    info, = LayerParameterMap(wrapped).layers_info
    flat = tf.reshape(tf.range(24), (3, 8))
    matrix = pack_layer_gradient(flat, info, wrapped.backend)
    np.testing.assert_array_equal(matrix[0], [[2, 4, 6, 0], [3, 5, 7, 1]])
    spans = unpack_layer_gradient(matrix, info, wrapped.backend)
    np.testing.assert_array_equal(assemble_flat_gradients(spans, flat, wrapped.backend), flat)
