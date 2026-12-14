# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Independent TensorFlow checks for K-FAC's watched layout and curvature."""
import json

import numpy as np
import pytest
import tensorflow as tf

from deel.influenciae.common import (
    BaseInfluenceModel, EkfacIHVP, EkfacIHVPFactory, IHVPCalculator, KfacIHVP, KfacIHVPFactory,
)
from deel.influenciae.common._kfac_layout import (
    LayerParameterMap, assemble_flat_gradients, pack_layer_gradient, unpack_layer_gradient,
)
from deel.influenciae.influence import SecondOrderInfluenceCalculator

pytestmark = pytest.mark.tensorflow


def _apply_ihvp(ihvp, grads):
    return tf.transpose(ihvp._compute_ihvp_single_batch((grads,), use_gradient=False))


def test_layout_packing_and_unwatched_bias():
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
    np.testing.assert_allclose(fit._compute_ihvp_single_batch((raw,), False), expected, atol=1e-8)


def test_keras_inline_activation_matches_separate_activation():
    conv_inline = tf.keras.layers.Conv2D(2, 3, padding="same", activation="relu", dtype="float64")
    dense_inline = tf.keras.layers.Dense(2, activation="relu", dtype="float64")
    inline_core = tf.keras.Sequential([
        tf.keras.layers.Input((5, 5, 2), dtype="float64"),
        conv_inline,
        tf.keras.layers.Flatten(dtype="float64"),
        dense_inline,
    ])
    conv_sep = tf.keras.layers.Conv2D(2, 3, padding="same", dtype="float64")
    dense_sep = tf.keras.layers.Dense(2, dtype="float64")
    sep_core = tf.keras.Sequential([
        tf.keras.layers.Input((5, 5, 2), dtype="float64"),
        conv_sep,
        tf.keras.layers.ReLU(dtype="float64"),
        tf.keras.layers.Flatten(dtype="float64"),
        dense_sep,
        tf.keras.layers.ReLU(dtype="float64"),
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

@pytest.mark.parametrize("activation", ["linear", "relu"])
def test_rejects_non_affine_dense_call(activation):
    class DoubleDense(tf.keras.layers.Dense):
        def call(self, inputs):
            return 2 * super().call(inputs)

    custom = tf.keras.Sequential([
        tf.keras.layers.Input((2,)), DoubleDense(2, activation=activation, kernel_initializer="ones"),
    ])
    custom_model = BaseInfluenceModel(custom, loss_function=lambda t, p: tf.square(t - p))
    with pytest.raises(ValueError, match="overrides its affine call"):
        KfacIHVP(custom_model, [(tf.eye(2), tf.eye(2))])

    if activation == "linear":
        patched = tf.keras.layers.Dense(2, kernel_initializer="ones")
        patched_core = tf.keras.Sequential([tf.keras.layers.Input((2,)), patched])
        patched.call = lambda x: 2 * tf.keras.layers.Dense.call(patched, x)
        patched_model = BaseInfluenceModel(patched_core, loss_function=lambda t, p: tf.square(t - p))
        with pytest.raises(ValueError, match="overrides its affine call"):
            KfacIHVP(patched_model, [(tf.eye(2), tf.eye(2))])


@pytest.mark.parametrize("parameter", ["kernel", "bias"])
def test_rejects_uncaptured_parameter_path_and_restores_call(parameter):
    class DirectUse(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.dense = tf.keras.layers.Dense(1, kernel_initializer="ones")

        def call(self, inputs):
            output = self.dense(inputs)
            extra = inputs @ self.dense.kernel if parameter == "kernel" else self.dense.bias
            return output + extra

    core = DirectUse()
    x = tf.constant([[1.], [2.]])
    expected = core(x)
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    with pytest.raises(RuntimeError, match="outside a captured affine"):
        EkfacIHVP(model, [(x, tf.zeros_like(x))])
    assert "call" not in vars(core.dense)
    np.testing.assert_array_equal(core(x), expected)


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


def test_second_order_rejects_kfac_and_ekfac():
    class Unavailable:
        def __iter__(self):
            pytest.fail("SecondOrderInfluenceCalculator must reject K-FAC/EK-FAC before fitting")

    core = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(2)])
    model = BaseInfluenceModel(core, loss_function=tf.keras.losses.MeanSquaredError(reduction="none"))
    x = tf.constant([[1., 0.], [0., 1.], [1., 1.], [2., -1.]], dtype=tf.float32)
    y = tf.constant([[0., 1.], [1., 0.], [0., 0.], [1., 1.]], dtype=tf.float32)
    train_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(2)
    group_ds = tf.data.Dataset.from_tensor_slices((x[:2], y[:2])).batch(2)

    for spec in (
        "kfac", "ekfac", IHVPCalculator.Kfac, IHVPCalculator.Ekfac, KfacIHVPFactory(), EkfacIHVPFactory(),
    ):
        with pytest.raises(ValueError, match="SecondOrderInfluenceCalculator"):
            SecondOrderInfluenceCalculator(model, Unavailable(), ihvp_calculator=spec)

    for built in (KfacIHVP(model, [(x, y)]), EkfacIHVP(model, [(x, y)])):
        with pytest.raises(ValueError, match="SecondOrderInfluenceCalculator"):
            SecondOrderInfluenceCalculator(model, train_ds, ihvp_calculator=built)

    exact = SecondOrderInfluenceCalculator(model, train_ds, ihvp_calculator="exact")
    vec = exact.compute_influence_vector_group(group_ds)
    assert vec.shape == (1, model.nb_params)
    assert np.all(np.isfinite(vec.numpy()))


def test_ihvp_factories_round_trip():
    core = tf.keras.Sequential([
        tf.keras.layers.Input((2,), dtype="float64"),
        tf.keras.layers.Dense(2, dtype="float64"),
        tf.keras.layers.Dense(2, dtype="float64"),
    ])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[1., 0.], [0., 2.], [1., 1.]], dtype=tf.float64)
    y = tf.constant([[0., 1.], [1., 0.], [2., 1.]], dtype=tf.float64)
    raw = tf.reshape(tf.range(model.nb_params, dtype=tf.float64), (1, model.nb_params))

    kfac_built = KfacIHVPFactory(damping=0.25, target_layers=[1]).build(model, [(x, y)])
    kfac_direct = KfacIHVP(model, [(x, y)], damping=0.25, target_layers=[1])
    np.testing.assert_allclose(
        _apply_ihvp(kfac_built, raw), _apply_ihvp(kfac_direct, raw), atol=1e-10,
    )

    ekfac_rel = EkfacIHVPFactory(damping_mode="relative").build(model, [(x, y)])
    ekfac_rel_direct = EkfacIHVP(model, [(x, y)], damping_mode="relative")
    assert ekfac_rel.damping == 0.1
    assert ekfac_rel.damping_mode == "relative"
    np.testing.assert_allclose(
        _apply_ihvp(ekfac_rel, raw), _apply_ihvp(ekfac_rel_direct, raw), atol=1e-10,
    )

    ekfac_sub = EkfacIHVPFactory(damping=0.2, n_ekfac_samples=2).build(model, [(x, y)])
    ekfac_sub_direct = EkfacIHVP(model, [(x, y)], damping=0.2, n_ekfac_samples=2)
    np.testing.assert_allclose(
        _apply_ihvp(ekfac_sub, raw), _apply_ihvp(ekfac_sub_direct, raw), atol=1e-10,
    )


def test_module_partitioning_and_cpu_offload_parity():
    core = tf.keras.Sequential([
        tf.keras.layers.Input((2,), dtype="float64"),
        tf.keras.layers.Dense(2, dtype="float64"),
        tf.keras.layers.Dense(2, dtype="float64"),
    ])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    data = [
        (tf.constant([[1., 0.], [0., 2.]], dtype=tf.float64), tf.constant([[0., 1.], [1., 0.]], dtype=tf.float64)),
        (tf.constant([[1., 1.]], dtype=tf.float64), tf.constant([[2., 1.]], dtype=tf.float64)),
    ]
    raw = tf.reshape(tf.range(model.nb_params, dtype=tf.float64), (1, model.nb_params))

    with pytest.raises(TypeError, match="re-iterable"):
        KfacIHVP(model, iter(data), module_partition_size=1)
    single_pass = KfacIHVP(model, iter(data), damping=0.2, module_partition_size=2)
    assert single_pass.cardinality == 2

    for ihvp_cls in (KfacIHVP, EkfacIHVP):
        base = ihvp_cls(model, data, damping=0.2)
        partitioned = ihvp_cls(model, data, damping=0.2, module_partition_size=1)
        offloaded = ihvp_cls(model, data, damping=0.2, offload_activations_to_cpu=True)
        np.testing.assert_allclose(
            _apply_ihvp(partitioned, raw), _apply_ihvp(base, raw), atol=1e-10,
        )
        np.testing.assert_allclose(
            _apply_ihvp(offloaded, raw), _apply_ihvp(base, raw), atol=1e-10,
        )


def test_kfac_zero_damping_subnormal_and_bool_rejection():
    dense = tf.keras.layers.Dense(2, use_bias=False, dtype="float64", kernel_initializer="ones")
    core = tf.keras.Sequential([tf.keras.layers.Input((2,), dtype="float64"), dense])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[1., 2.], [2., 4.]], dtype=tf.float64)
    y = tf.constant([[0., 1.], [1., 0.]], dtype=tf.float64)
    fit_zero = KfacIHVP(model, [(x, y)], damping=0.0, singular_block_policy="zero")
    idx = fit_zero.layer_map.layers_info[0].layer_idx
    native_to_canonical = [0, 2, 1, 3]
    curvature = np.kron(fit_zero.factors.G[idx], fit_zero.factors.A[idx])[
        np.ix_(native_to_canonical, native_to_canonical)
    ]
    raw = tf.constant([[1., 2., 3., 4.]], dtype=tf.float64)
    expected = np.linalg.pinv(curvature) @ raw.numpy().T
    np.testing.assert_allclose(fit_zero._compute_ihvp_single_batch((raw,), False), expected, atol=1e-10)
    with pytest.raises(ValueError, match="Singular"):
        KfacIHVP(model, [(x, y)], damping=0.0, singular_block_policy="raise")

    zero_core = tf.keras.Sequential([
        tf.keras.layers.Input((2,), dtype="float32"),
        tf.keras.layers.Dense(2, use_bias=False, dtype="float32", kernel_initializer="zeros"),
    ])
    zero_model = BaseInfluenceModel(zero_core, loss_function=lambda t, p: tf.square(t - p))
    x32 = tf.eye(2, dtype=tf.float32)
    y32 = tf.zeros((2, 2), dtype=tf.float32)
    subnormal = KfacIHVP(zero_model, [(x32, y32)], damping=1e-45, singular_block_policy="zero")
    solved = _apply_ihvp(subnormal, tf.ones((1, zero_model.nb_params), dtype=tf.float32)).numpy()
    assert np.all(np.isfinite(solved))
    np.testing.assert_array_equal(solved, np.zeros((1, zero_model.nb_params), dtype=np.float32))
    with pytest.raises(ValueError, match="Singular"):
        KfacIHVP(zero_model, [(x32, y32)], damping=1e-45, singular_block_policy="raise")

    for bad_damping in (True, False):
        with pytest.raises(ValueError, match="damping"):
            KfacIHVP(zero_model, [(x32, y32)], damping=bad_damping)
        with pytest.raises(ValueError, match="damping"):
            EkfacIHVP(zero_model, [(x32, y32)], damping=bad_damping)


def test_nested_targets_batch_size():
    core = tf.keras.Sequential([
        tf.keras.layers.Input((2,), dtype="float64"), tf.keras.layers.Dense(2, dtype="float64"),
    ])
    x = tf.constant([[1., 0.], [0., 2.]], dtype=tf.float64)
    y = tf.constant([[0., 1.], [1., 0.]], dtype=tf.float64)
    flat_model = BaseInfluenceModel(core, loss_function=lambda t, p: tf.square(t - p))
    nested_model = BaseInfluenceModel(core, loss_function=lambda t, p: tf.square(t["main"] - p))
    raw = tf.reshape(tf.range(flat_model.nb_params, dtype=tf.float64), (1, flat_model.nb_params))
    for ihvp_cls in (KfacIHVP, EkfacIHVP):
        ref = ihvp_cls(flat_model, [(x, y)], damping=0.2)
        nested = ihvp_cls(nested_model, [(x, {"main": y})], damping=0.2)
        np.testing.assert_allclose(_apply_ihvp(nested, raw), _apply_ihvp(ref, raw), atol=1e-10)


def test_ekfac_correction_prefix_omitting_conditional_layer():
    class ConditionalBranch(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.always = tf.keras.layers.Dense(2, dtype="float64", kernel_initializer="ones")
            self.branch = tf.keras.layers.Dense(2, dtype="float64", kernel_initializer="ones")

        def call(self, inputs, training=False):
            out = self.always(inputs)
            if float(tf.reduce_sum(inputs[:, 0])) > 0.0:
                out = out + self.branch(inputs)
            return out

    x_off = tf.constant([[-1., 0.], [-2., 1.]], dtype=tf.float64)
    y_off = tf.constant([[0., 1.], [1., 0.]], dtype=tf.float64)
    x_on = tf.constant([[1., 0.], [2., 1.]], dtype=tf.float64)
    y_on = tf.constant([[0., 1.], [1., 2.]], dtype=tf.float64)
    core = ConditionalBranch()
    core(x_on, training=False)
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    data = [(x_off, y_off), (x_on, y_on)]

    omitted = EkfacIHVP(model, data, n_ekfac_samples=2, damping_mode="relative", singular_block_policy="zero")
    branch_info = next(info for info in omitted.layer_map.layers_info if info.layer is core.branch)
    branch_idx = branch_info.layer_idx
    np.testing.assert_array_equal(omitted.factors.Lambda_corrected[branch_idx], 0.0)
    ones = tf.ones((1, model.nb_params), dtype=tf.float64)
    w_start, w_end = branch_info.weight_span
    b_start, b_end = branch_info.bias_span
    rel_out = _apply_ihvp(omitted, ones).numpy()
    np.testing.assert_array_equal(rel_out[:, w_start:w_end], 0.0)
    np.testing.assert_array_equal(rel_out[:, b_start:b_end], 0.0)

    with pytest.raises(ValueError, match="Singular"):
        EkfacIHVP(model, data, n_ekfac_samples=2, damping_mode="relative", singular_block_policy="raise")

    scalar_omitted = EkfacIHVP(model, data, n_ekfac_samples=2, damping=0.5, damping_mode="scalar")
    scalar_out = _apply_ihvp(scalar_omitted, ones).numpy()
    np.testing.assert_allclose(scalar_out[:, w_start:w_end], 2.0, atol=1e-10)
    np.testing.assert_allclose(scalar_out[:, b_start:b_end], 2.0, atol=1e-10)

    partial = EkfacIHVP(model, data, n_ekfac_samples=3, damping=0.5)
    direct = pack_layer_gradient(model.batch_jacobian_tensor((x_on[:1], y_on[:1])), branch_info, model.backend)
    rotated = (
        np.asarray(partial.factors.Q_G[branch_idx]).T
        @ np.asarray(direct)
        @ np.asarray(partial.factors.Q_A[branch_idx])
    )
    np.testing.assert_allclose(
        partial.factors.Lambda_corrected[branch_idx], (rotated ** 2).sum(axis=0) / 3.0, atol=1e-10,
    )


def test_ekfac_unequal_layer_scales_scalar_vs_relative():
    inp = tf.keras.Input((2,), dtype="float64")
    small = tf.keras.layers.Dense(2, use_bias=False, dtype="float64", kernel_initializer="ones")
    large = tf.keras.layers.Dense(2, use_bias=False, dtype="float64", kernel_initializer="ones")
    core = tf.keras.Model(inp, small(inp * 0.01) + large(inp))
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[1., 0.], [0., 2.], [1., 1.]], dtype=tf.float64)
    y = tf.constant([[0., 1.], [2., 0.], [1., 3.]], dtype=tf.float64)

    scalar = EkfacIHVP(model, [(x, y)], damping=0.5, damping_mode="scalar")
    relative = EkfacIHVP(model, [(x, y)], damping=0.1, damping_mode="relative")
    by_layer = {info.layer: info.layer_idx for info in scalar.layer_map.layers_info}
    small_idx, large_idx = by_layer[small], by_layer[large]

    lam_small = np.asarray(scalar.factors.Lambda_corrected[small_idx])
    lam_large = np.asarray(scalar.factors.Lambda_corrected[large_idx])
    np.testing.assert_allclose(lam_large, 1e4 * lam_small, rtol=1e-10)
    np.testing.assert_allclose(scalar._operator.inv_eigs[small_idx], 1.0 / (lam_small + 0.5), rtol=1e-10)
    np.testing.assert_allclose(scalar._operator.inv_eigs[large_idx], 1.0 / (lam_large + 0.5), rtol=1e-10)
    np.testing.assert_allclose(
        relative._operator.inv_eigs[small_idx], 1.0 / (lam_small + 0.1 * np.mean(lam_small)), rtol=1e-10,
    )
    np.testing.assert_allclose(
        relative._operator.inv_eigs[large_idx], 1.0 / (lam_large + 0.1 * np.mean(lam_large)), rtol=1e-10,
    )
    np.testing.assert_allclose(
        np.asarray(relative._operator.inv_eigs[small_idx]) / np.asarray(relative._operator.inv_eigs[large_idx]),
        1e4,
        rtol=1e-10,
    )
    scalar_ratio = np.asarray(scalar._operator.inv_eigs[small_idx]) / np.asarray(scalar._operator.inv_eigs[large_idx])
    assert not np.allclose(scalar_ratio, 1e4, rtol=1e-2)


def test_ekfac_correction_sums_shared_calls_before_squaring():
    inputs = tf.keras.Input((2,), dtype="float64")
    shared = tf.keras.layers.Dense(2, dtype="float64", kernel_initializer="ones")
    core = tf.keras.Model(inputs, shared(inputs) + shared(inputs * 2))
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[1., 0.], [2., 1.], [0., 1.]], dtype=tf.float64)
    y = tf.zeros_like(x)
    fit = EkfacIHVP(model, [(x, y)], n_ekfac_samples=2, damping_mode="relative")
    info, = fit.layer_map.layers_info
    grads = model.batch_jacobian_tensor((x[:2], y[:2]))
    direct = pack_layer_gradient(grads, info, model.backend)
    idx = info.layer_idx
    rotated = np.asarray(fit.factors.Q_G[idx]).T @ np.asarray(direct) @ np.asarray(fit.factors.Q_A[idx])
    np.testing.assert_allclose(fit.factors.Lambda_corrected[idx], (rotated ** 2).mean(axis=0), atol=1e-10)
    assert fit.damping == 0.1


@pytest.mark.parametrize("from_logits", [True, False])
def test_true_fisher_bernoulli(from_logits):
    tf.random.set_seed(2026)
    dense = tf.keras.layers.Dense(2, use_bias=False, dtype="float64", kernel_initializer="zeros")
    layers = [tf.keras.layers.Input((1,), dtype="float64"), dense]
    if not from_logits:
        layers.append(tf.keras.layers.Activation("sigmoid", dtype="float64"))
    core = tf.keras.Sequential(layers)
    loss = tf.keras.losses.BinaryCrossentropy(from_logits=from_logits, reduction="none")
    model = BaseInfluenceModel(core, loss_function=loss)
    x = tf.tile(tf.constant([[1.], [2.]], dtype=tf.float64), (256, 1))
    y = tf.zeros((512, 2), dtype=tf.float64)
    weights = tf.tile(tf.constant([1., 3.], dtype=tf.float64), (256,))
    fit = KfacIHVP(model, [(x, y, weights)], fisher_type="true")
    idx = fit.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(fit.factors.A[idx], [[3.25]])
    np.testing.assert_allclose(fit.factors.G[idx], [[0.5, 0.], [0., 0.5]], atol=0.1)


def test_true_fisher_categorical_from_probs_and_ignore_class():
    tf.random.set_seed(2026)
    dense_prob = tf.keras.layers.Dense(2, use_bias=False, dtype="float64", kernel_initializer="zeros")
    prob_core = tf.keras.Sequential([
        tf.keras.layers.Input((1,), dtype="float64"), dense_prob, tf.keras.layers.Softmax(dtype="float64"),
    ])
    prob_model = BaseInfluenceModel(
        prob_core, loss_function=tf.keras.losses.CategoricalCrossentropy(from_logits=False, reduction="none"),
    )
    x = tf.tile(tf.constant([[1.], [2.]], dtype=tf.float64), (256, 1))
    y_oh = tf.tile(tf.constant([[1., 0.]], dtype=tf.float64), (512, 1))
    weights = tf.tile(tf.constant([1., 3.], dtype=tf.float64), (256,))
    prob_fit = KfacIHVP(prob_model, [(x, y_oh, weights)], fisher_type="true")
    idx = prob_fit.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(prob_fit.factors.A[idx], [[3.25]])
    np.testing.assert_allclose(prob_fit.factors.G[idx], [[0.5, -0.5], [-0.5, 0.5]], atol=1e-6)

    dense_ign = tf.keras.layers.Dense(2, use_bias=False, dtype="float64", kernel_initializer="zeros")
    ign_core = tf.keras.Sequential([tf.keras.layers.Input((1,), dtype="float64"), dense_ign])
    ign_model = BaseInfluenceModel(
        ign_core,
        loss_function=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, ignore_class=-100, reduction="none",
        ),
    )
    x_ign = tf.tile(tf.constant([[1.], [5.]], dtype=tf.float64), (256, 1))
    y_ign = tf.tile(tf.constant([0, -100], dtype=tf.int32), (256,))
    ign_fit = KfacIHVP(ign_model, [(x_ign, y_ign)], fisher_type="true")
    ign_idx = ign_fit.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(ign_fit.factors.A[ign_idx], [[1.0]])
    np.testing.assert_allclose(ign_fit.factors.G[ign_idx], [[0.125, -0.125], [-0.125, 0.125]], atol=1e-6)


def test_true_fisher_rejects_unsupported_options():
    core = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(2)])
    x = tf.eye(2)
    y = tf.eye(2)

    for bad_loss in (
        tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1, reduction="none"),
        tf.keras.losses.BinaryCrossentropy(from_logits=True, label_smoothing=0.1, reduction="none"),
    ):
        model = BaseInfluenceModel(core, loss_function=bad_loss)
        with pytest.raises(ValueError, match="label smoothing"):
            KfacIHVP(model, [(x, y)], fisher_type="true")

    for unsupported_loss in (
        tf.keras.losses.MeanAbsoluteError(reduction="none"),
        tf.keras.losses.BinaryCrossentropy(from_logits=True, axis=0, reduction="none"),
    ):
        model = BaseInfluenceModel(core, loss_function=unsupported_loss)
        with pytest.raises(ValueError, match="does not support"):
            KfacIHVP(model, [(x, y)], fisher_type="true")

    mse_model = BaseInfluenceModel(core, loss_function=tf.keras.losses.MeanSquaredError(reduction="none"))
    with pytest.raises(ValueError, match="per-output"):
        KfacIHVP(mse_model, [(x, y, tf.ones((2, 2)))], fisher_type="true")
    for bad_weight in (
        tf.constant([-1., 1.]),
        tf.constant([float("nan"), 1.]),
        tf.constant([float("inf"), 1.]),
    ):
        with pytest.raises(ValueError, match="finite and non-negative"):
            KfacIHVP(mse_model, [(x, y, bad_weight)], fisher_type="true")


@pytest.mark.parametrize("categorical", [True, False])
def test_true_fisher_covariance(categorical):
    tf.random.set_seed(2026)
    dense = tf.keras.layers.Dense(2, use_bias=False, dtype="float64", kernel_initializer="zeros")
    core = tf.keras.Sequential([tf.keras.layers.Input((1,), dtype="float64"), dense])
    loss = (tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")
            if categorical else tf.keras.losses.MeanSquaredError(reduction="none"))
    model = BaseInfluenceModel(core, loss_function=loss)
    x = tf.tile(tf.constant([[1.], [2.]], dtype=tf.float64), (256, 1))
    y = tf.zeros(512, dtype=tf.int32) if categorical else tf.zeros((512, 2), dtype=x.dtype)
    weights = tf.tile(tf.constant([1., 3.], dtype=x.dtype), (256,))
    fit = KfacIHVP(model, [(x, y, weights)], fisher_type="true")
    idx = fit.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(fit.factors.A[idx], [[3.25]])
    expected = [[0.5, -0.5], [-0.5, 0.5]] if categorical else [[2., 0.], [0., 2.]]
    np.testing.assert_allclose(fit.factors.G[idx], expected, atol=0.3)


def test_v4_rejects_stale_versions_and_corrupt_tensors(tmp_path):
    core = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(2)])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.eye(2)

    for version in (1, 2, 3):
        path = tmp_path / f"v{version}"
        KfacIHVP(model, [(x, x)], factors_path=path)
        meta_path = path / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["schema_version"] = version
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="recompute"):
            KfacIHVP(model, factors_path=path)

    bad_shape = tmp_path / "bad_shape"
    KfacIHVP(model, [(x, x)], factors_path=bad_shape)
    meta_path = bad_shape / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    a_entry = meta["layers"][0]["tensors"]["A"]
    np.save(bad_shape / a_entry["file"], np.zeros((1, 1), dtype=np.float32), allow_pickle=False)
    a_entry["shape"] = [1, 1]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="recompute"):
        KfacIHVP(model, factors_path=bad_shape)

    bad_dtype = tmp_path / "bad_dtype"
    KfacIHVP(model, [(x, x)], factors_path=bad_dtype)
    meta_path = bad_dtype / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    a_entry = meta["layers"][0]["tensors"]["A"]
    np.save(bad_dtype / a_entry["file"], np.zeros((3, 3), dtype=np.float64), allow_pickle=False)
    a_entry["dtype"] = "float64"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="recompute"):
        KfacIHVP(model, factors_path=bad_dtype)

    missing_file = tmp_path / "missing_file"
    KfacIHVP(model, [(x, x)], factors_path=missing_file)
    meta = json.loads((missing_file / "metadata.json").read_text(encoding="utf-8"))
    (missing_file / meta["layers"][0]["tensors"]["G"]["file"]).unlink()
    with pytest.raises(ValueError, match="recompute"):
        KfacIHVP(model, factors_path=missing_file)

    corrupt_json = tmp_path / "corrupt_json"
    KfacIHVP(model, [(x, x)], factors_path=corrupt_json)
    (corrupt_json / "metadata.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="recompute"):
        KfacIHVP(model, factors_path=corrupt_json)


def test_checkpoint_rollback_and_unrelated_dir_rejection(tmp_path, monkeypatch):
    from deel.influenciae.utils import partitioning

    path = tmp_path / "curvature"
    core = tf.keras.Sequential([tf.keras.layers.Input((1,)), tf.keras.layers.Dense(1)])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.ones((2, 1))
    KfacIHVP(model, [(x, x)], factors_path=path)
    initial = {file.name: file.read_bytes() for file in path.iterdir()}
    replace = partitioning.os.replace

    def fail_publish(src, dst):
        if ".stage-" in src.name:
            raise OSError("publish failed")
        replace(src, dst)

    monkeypatch.setattr(partitioning.os, "replace", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        KfacIHVP(model, [(x, x * 2)], factors_path=path, overwrite_factors=True)
    assert {file.name: file.read_bytes() for file in path.iterdir()} == initial

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    notes = unrelated / "notes.txt"
    notes.write_text("keep", encoding="utf-8")
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="unrelated"):
            KfacIHVP(model, [(x, x)], factors_path=unrelated, overwrite_factors=overwrite)
        assert notes.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("ihvp", [KfacIHVP, EkfacIHVP])
def test_v4_reuses_factors_without_accessing_dataset(ihvp, tmp_path):
    class Unavailable:
        def __iter__(self):
            pytest.fail("checkpoint loading must not iterate the dataset")

    core = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(2)])
    model = BaseInfluenceModel(core, loss_function=lambda y, f: tf.square(y - f))
    x = tf.eye(2)
    path = tmp_path / "curvature"
    ihvp(model, [(x, x)], factors_path=path)
    loaded = ihvp(model, Unavailable(), damping=0.2, factors_path=path)
    fresh = ihvp(model, [(x, x)], damping=0.2)
    raw = tf.reshape(tf.range(6, dtype=tf.float32), (1, 6))
    np.testing.assert_allclose(
        loaded._compute_ihvp_single_batch((raw,), False), fresh._compute_ihvp_single_batch((raw,), False),
    )


def test_empirical_sequence_masks():
    core = tf.keras.Sequential([
        tf.keras.layers.Input((2, 1)), tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
    ])

    def loss(targets, predictions, weights):
        return tf.squeeze(tf.square(targets - predictions), axis=2) * weights

    model = BaseInfluenceModel(core, loss_function=loss)
    x = tf.constant([[[1.], [2.]], [[3.], [4.]]])
    mask = tf.constant([[1., 0.], [0., 2.]])
    fit = KfacIHVP(model, [(x, tf.zeros_like(x), mask)])
    idx = fit.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(fit.factors.A[idx], [[8.5]])
    np.testing.assert_allclose(fit.factors.G[idx], [[130.]])


def test_traced_keras_reports_missing_capture():
    class Traced(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.dense = tf.keras.layers.Dense(2)

        @tf.function
        def call(self, inputs):
            return self.dense(inputs)

    core = Traced()
    x = tf.eye(2)
    core(x, training=False)
    model = BaseInfluenceModel(core, loss_function=lambda targets, predictions: tf.square(targets - predictions))
    with pytest.raises(RuntimeError, match="eager"):
        KfacIHVP(model, [(x, x)])
