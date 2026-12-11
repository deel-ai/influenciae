# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Independent TensorFlow checks for K-FAC's watched layout and curvature."""
import numpy as np
import pytest
import tensorflow as tf

from deel.influenciae.common import BaseInfluenceModel, KfacIHVP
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


def test_layout_target_layers_recursive_and_validation():
    d1 = tf.keras.layers.Dense(2, dtype="float64", kernel_initializer="ones")
    d2 = tf.keras.layers.Dense(2, dtype="float64", kernel_initializer="ones")
    core = tf.keras.Sequential([tf.keras.layers.Input((2,), dtype="float64"), d1, d2])
    wrapped = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))

    subset_list = LayerParameterMap(wrapped, target_layers=[1])
    subset_gen = LayerParameterMap(wrapped, target_layers=(idx for idx in [1]))
    assert [info.layer_idx for info in subset_list.layers_info] == [1]
    assert [info.layer_idx for info in subset_gen.layers_info] == [1]
    assert subset_list.unmapped_spans == subset_gen.unmapped_spans

    for bad_targets in ([-1], [99], [0, 0], [True], [0.5]):
        with pytest.raises(ValueError, match="target_layers"):
            LayerParameterMap(wrapped, target_layers=bad_targets)
    with pytest.raises(ValueError, match="layer_collection"):
        LayerParameterMap(wrapped, layer_collection="invalid")

    nested_dense = tf.keras.layers.Dense(2, dtype="float64", kernel_initializer="ones")
    nested = tf.keras.Sequential([
        tf.keras.layers.Input((2,), dtype="float64"),
        tf.keras.Sequential([nested_dense]),
    ])
    x = tf.constant([[1., 0.], [0., 1.]], dtype=tf.float64)
    nested(x, training=False)
    nested_model = BaseInfluenceModel(nested, loss_function=lambda y, f: tf.square(y - f))
    with pytest.warns(UserWarning, match="No watched affine layers"):
        assert LayerParameterMap(nested_model, layer_collection="top_level").layers_info == []
    recursive_map = LayerParameterMap(nested_model, layer_collection="recursive")
    assert [info.layer for info in recursive_map.layers_info] == [nested_dense]
    fit = KfacIHVP(nested_model, [(x, tf.zeros_like(x))], damping=0.2, layer_collection="recursive")
    assert len(fit.factors.A) == 1

    duplicate = BaseInfluenceModel(core, weights_to_watch=[d1.kernel, d1.kernel])
    with pytest.raises(ValueError, match="more than once"):
        LayerParameterMap(duplicate)
    bias_only = BaseInfluenceModel(core, weights_to_watch=[d1.bias])
    with pytest.raises(ValueError, match="watched bias without a watched kernel"):
        LayerParameterMap(bias_only)
    ref = tf.zeros((1, 6))
    with pytest.raises(ValueError, match="Overlapping spans"):
        assemble_flat_gradients([(0, 4, tf.ones((1, 4))), (2, 6, tf.ones((1, 4)))], ref, wrapped.backend)


@pytest.mark.parametrize(
    "strides,dilation_rate,padding",
    [((2, 2), (1, 1), "same"), ((1, 1), (2, 2), "same"), ((1, 1), (2, 2), "valid")],
)
def test_empirical_kfac_conv2d_oracle(strides, dilation_rate, padding):
    conv = tf.keras.layers.Conv2D(
        2, 3, strides=strides, dilation_rate=dilation_rate, padding=padding, dtype="float64",
    )
    core = tf.keras.Sequential([tf.keras.layers.Input((6, 6, 2), dtype="float64"), conv])
    k_np = np.linspace(-0.5, 0.6, 3 * 3 * 2 * 2, dtype=np.float64).reshape(3, 3, 2, 2)
    b_np = np.array([0.25, -0.4], dtype=np.float64)
    conv.set_weights([k_np, b_np])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))

    x_np = np.arange(2 * 6 * 6 * 2, dtype=np.float64).reshape(2, 6, 6, 2) / 10.0
    s, d = strides[0], dilation_rate[0]
    k_eff = (3 - 1) * d + 1
    if padding == "same":
        h_out = (6 + s - 1) // s
        pad = max((h_out - 1) * s + k_eff - 6, 0)
        x_pad = np.pad(x_np, ((0, 0), (pad // 2, pad - pad // 2), (pad // 2, pad - pad // 2), (0, 0)))
    else:
        h_out = (6 - k_eff) // s + 1
        x_pad = x_np
    patches = np.stack([
        x_pad[:, oy * s : oy * s + k_eff : d, ox * s : ox * s + k_eff : d, :].reshape(2, -1)
        for oy in range(h_out)
        for ox in range(h_out)
    ], axis=1)
    pred_np = (patches @ k_np.reshape(-1, 2) + b_np).reshape(2, h_out, h_out, 2)
    y_np = np.linspace(-0.3, 0.7, pred_np.size, dtype=np.float64).reshape(pred_np.shape)

    x = tf.constant(x_np)
    y = tf.constant(y_np)
    np.testing.assert_allclose(core(x, training=False).numpy(), pred_np, atol=1e-12)
    fit = KfacIHVP(model, [(x, y)], damping=0.2)
    info, = fit.layer_map.layers_info
    n_pos = h_out * h_out
    a_hom = np.concatenate([patches.reshape(2 * n_pos, -1), np.ones((2 * n_pos, 1))], axis=1)
    delta_np = (2.0 * (pred_np - y_np)).reshape(2 * n_pos, 2)
    a_oracle = (a_hom.T @ a_hom) / (2 * n_pos)
    g_oracle = (delta_np.T @ delta_np) / 2
    np.testing.assert_allclose(fit.factors.A[info.layer_idx], a_oracle, atol=1e-10)
    np.testing.assert_allclose(fit.factors.G[info.layer_idx], g_oracle, atol=1e-10)

    n_in, n_out, n_in_eff = info.n_in, info.n_out, info.n_in_eff
    native_to_canonical = (
        [o * n_in_eff + i for i in range(n_in) for o in range(n_out)]
        + [o * n_in_eff + n_in for o in range(n_out)]
    )
    curvature = np.kron(g_oracle, a_oracle)[np.ix_(native_to_canonical, native_to_canonical)]
    raw = tf.reshape(tf.range(2 * model.nb_params, dtype=tf.float64), (2, model.nb_params)) / 10.0
    expected = np.linalg.solve(curvature + 0.2 * np.eye(model.nb_params), raw.numpy().T)
    np.testing.assert_allclose(fit._compute_ihvp_single_batch((raw,), False), expected, atol=1e-10)


def test_keras_inline_activation_matches_separate_activation():
    conv_inline = tf.keras.layers.Conv2D(2, 3, padding="same", activation="relu", dtype="float64")
    dense_inline = tf.keras.layers.Dense(2, activation="relu", dtype="float64")
    inline_core = tf.keras.Sequential([
        tf.keras.layers.Input((5, 5, 2), dtype="float64"), conv_inline, tf.keras.layers.Flatten(), dense_inline,
    ])
    conv_sep = tf.keras.layers.Conv2D(2, 3, padding="same", dtype="float64")
    dense_sep = tf.keras.layers.Dense(2, dtype="float64")
    sep_core = tf.keras.Sequential([
        tf.keras.layers.Input((5, 5, 2), dtype="float64"),
        conv_sep, tf.keras.layers.ReLU(), tf.keras.layers.Flatten(), dense_sep, tf.keras.layers.ReLU(),
    ])
    conv_weights = [
        np.linspace(-0.4, 0.5, 3 * 3 * 2 * 2, dtype=np.float64).reshape(3, 3, 2, 2),
        np.array([0.1, -0.2], dtype=np.float64),
    ]
    dense_weights = [
        np.linspace(-0.3, 0.4, 5 * 5 * 2 * 2, dtype=np.float64).reshape(50, 2),
        np.array([0.2, -2.0], dtype=np.float64),
    ]
    conv_inline.set_weights(conv_weights)
    conv_sep.set_weights(conv_weights)
    dense_inline.set_weights(dense_weights)
    dense_sep.set_weights(dense_weights)

    x = tf.constant(np.linspace(-1.5, 1.5, 2 * 5 * 5 * 2, dtype=np.float64).reshape(2, 5, 5, 2))
    y = tf.constant([[0.5, -0.2], [-0.3, 0.8]], dtype=tf.float64)
    preds = inline_core(x, training=False).numpy()
    assert np.any(preds == 0) and np.any(preds > 0)
    np.testing.assert_allclose(preds, sep_core(x, training=False).numpy(), atol=1e-12)

    inline_model = BaseInfluenceModel(inline_core, loss_function=lambda t, p: tf.square(t - p))
    sep_model = BaseInfluenceModel(sep_core, loss_function=lambda t, p: tf.square(t - p))
    raw = tf.reshape(tf.range(inline_model.nb_params, dtype=tf.float64), (1, inline_model.nb_params)) / 10.0

    kfac_inline = KfacIHVP(inline_model, [(x, y)], damping=0.2)
    kfac_sep = KfacIHVP(sep_model, [(x, y)], damping=0.2)
    for info_a, info_b in zip(kfac_inline.layer_map.layers_info, kfac_sep.layer_map.layers_info):
        np.testing.assert_allclose(
            kfac_inline.factors.A[info_a.layer_idx], kfac_sep.factors.A[info_b.layer_idx], atol=1e-10,
        )
        np.testing.assert_allclose(
            kfac_inline.factors.G[info_a.layer_idx], kfac_sep.factors.G[info_b.layer_idx], atol=1e-10,
        )
    np.testing.assert_allclose(
        kfac_inline._compute_ihvp_single_batch((raw,), False),
        kfac_sep._compute_ihvp_single_batch((raw,), False),
        atol=1e-10,
    )

    class CustomInlineDense(tf.keras.layers.Dense):
        pass

    custom = tf.keras.Sequential([tf.keras.layers.Input((2,)), CustomInlineDense(2, activation="relu")])
    custom_model = BaseInfluenceModel(custom, loss_function=lambda t, p: tf.square(t - p))
    with pytest.raises(ValueError, match="inline activation"):
        KfacIHVP(custom_model, [(tf.eye(2), tf.eye(2))])


def test_precision_enforcement_and_eval_mode_restoration():
    fp16_core = tf.keras.Sequential([
        tf.keras.layers.Input((2,), dtype="float16"), tf.keras.layers.Dense(2, dtype="float16"),
    ])
    fp16_model = BaseInfluenceModel(fp16_core, loss_function=lambda y, f: tf.square(y - f))
    with pytest.raises(ValueError, match="float32 or float64"):
        KfacIHVP(fp16_model, [(tf.eye(2, dtype=tf.float16), tf.eye(2, dtype=tf.float16))])

    d1 = tf.keras.layers.Dense(4)
    bn = tf.keras.layers.BatchNormalization()
    dropout = tf.keras.layers.Dropout(0.5)
    d2 = tf.keras.layers.Dense(2)
    core = tf.keras.Sequential([tf.keras.layers.Input((3,)), d1, bn, dropout, d2])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[1., 2., 3.], [4., 5., 6.], [-1., 0., 2.]], dtype=tf.float32)
    y = tf.zeros((3, 2), dtype=tf.float32)
    moving_mean_before = bn.moving_mean.numpy().copy()

    fit1 = KfacIHVP(model, [(x, y)], damping=0.1)
    fit2 = KfacIHVP(model, [(x, y)], damping=0.1)
    np.testing.assert_array_equal(bn.moving_mean.numpy(), moving_mean_before)
    assert "call" not in vars(d1) and "call" not in vars(d2)
    for info in fit1.layer_map.layers_info:
        np.testing.assert_allclose(fit1.factors.A[info.layer_idx], fit2.factors.A[info.layer_idx], atol=1e-6)
        np.testing.assert_allclose(fit1.factors.G[info.layer_idx], fit2.factors.G[info.layer_idx], atol=1e-6)


def test_empirical_kfac_dense_oracle():
    dense = tf.keras.layers.Dense(2, dtype="float64", kernel_initializer="ones")
    core = tf.keras.Sequential([tf.keras.layers.Input((2,), dtype="float64"), dense])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[1., 0.], [2., 1.], [0., 1.]], dtype=tf.float64)
    y = tf.constant([[0., 1.], [1., 0.], [3., 2.]], dtype=tf.float64)
    fit = KfacIHVP(model, [(x, y)], damping=0.2)
    activation = np.column_stack((x, np.ones(3)))
    delta = 2 * (x.numpy() @ np.ones((2, 2)) - y.numpy())
    curvature = np.kron(delta.T @ delta / 3, activation.T @ activation / 3)
    native_to_canonical = [0, 3, 1, 4, 2, 5]
    curvature = curvature[np.ix_(native_to_canonical, native_to_canonical)]
    raw = tf.reshape(tf.range(12, dtype=tf.float64), (2, 6))
    expected = np.linalg.solve(curvature + 0.2 * np.eye(6), raw.numpy().T)
    np.testing.assert_allclose(fit._compute_ihvp_single_batch((raw,), False), expected, atol=1e-10)
