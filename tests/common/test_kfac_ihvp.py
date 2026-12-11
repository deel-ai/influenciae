# tests/common/test_kfac_ihvp.py
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Tests for K-FAC and EK-FAC IHVP implementations (TensorFlow backend).

Test strategy
-------------
1. **LayerParameterMap**: verify correct enumeration and flat-index mapping.
2. **Loss scaling diagnostics**: validate expected A/G scaling behavior.
3. **K-FAC/EK-FAC implementation checks**: validate exact agreement with
   ExactIHVP on a linear setting where Hessian and empirical Fisher coincide.
4. **K-FAC/EK-FAC robustness checks**: smoke and determinism tests on a
   nonlinear model where exact Hessian and Fisher differ.
5. **Integration & factories**: verify enum/factory wiring and unsupported HVP behavior.
6. **Checkpointing & partitioning**: validate factor checkpoint and partition options.
"""
import os
import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, BatchNormalization, LayerNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.losses import Reduction, MeanSquaredError

from deel.influenciae.common import (
    InfluenceModel,
    ExactIHVP,
    KfacIHVP,
    EkfacIHVP,
    IHVPCalculator,
    KfacIHVPFactory,
)
from deel.influenciae.common.kfac_factors import LayerParameterMap, KroneckerFactors, EKFACFactors


pytestmark = pytest.mark.tensorflow


LINEAR_EXACT_TARGET = 1.0 / np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def seed():
    tf.random.set_seed(42)
    return 42


def _make_simple_mlp(seed=42):
    """Two-layer Dense model: Dense(3, no bias) -> Dense(2, no bias), float64."""
    tf.random.set_seed(seed)
    model = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        Dense(3, use_bias=False, dtype=tf.float64),
        Dense(2, use_bias=False, dtype=tf.float64),
    ])
    return model


def _make_simple_mlp_with_bias(seed=42):
    """Two-layer Dense model with bias."""
    tf.random.set_seed(seed)
    model = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        Dense(3, use_bias=True, dtype=tf.float64),
        Dense(2, use_bias=True, dtype=tf.float64),
    ])
    return model


def _make_nested_mlp(seed=42):
    """Nested Dense model where one supported layer is inside a submodel."""
    tf.random.set_seed(seed)
    inner_block = Sequential(
        [
            Dense(3, use_bias=False, dtype=tf.float64),
            LayerNormalization(dtype=tf.float64),
        ],
        name="inner_block",
    )
    model = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        inner_block,
        Dense(2, use_bias=False, dtype=tf.float64),
    ])
    return model


def _make_nonlinear_mlp(seed=42):
    """Two-layer nonlinear Dense model used for smoke/determinism tests."""
    tf.random.set_seed(seed)
    model = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        Dense(8, activation="tanh", use_bias=True, dtype=tf.float64),
        Dense(2, use_bias=True, dtype=tf.float64),
    ])
    return model


def _make_single_layer_linear_model(seed=42):
    """Single-layer linear model with zero weights for exact K-FAC checks."""
    tf.random.set_seed(seed)
    model = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        Dense(1, use_bias=False, dtype=tf.float64, kernel_initializer="zeros"),
    ])
    model.layers[0].set_weights([np.zeros((4, 1), dtype=np.float64)])
    return model


def _make_dataset(n_samples=20, n_features=4, n_outputs=2, seed=123, batch_size=5):
    """Create a simple regression dataset as a batched tf.data.Dataset."""
    tf.random.set_seed(seed)
    inputs = tf.random.normal((n_samples, n_features), dtype=tf.float64)
    targets = tf.random.normal((n_samples, n_outputs), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((inputs, targets))
    return ds.batch(batch_size)


def _make_linear_exact_dataset(n_samples=64, n_features=4, seed=123, batch_size=16):
    """Dataset where single-layer linear MSE satisfies Hessian == empirical Fisher."""
    inputs = tf.random.stateless_normal(
        (n_samples, n_features),
        seed=(seed, 0),
        dtype=tf.float64,
    )
    targets = tf.fill((n_samples, 1), tf.cast(LINEAR_EXACT_TARGET, tf.float64))
    ds = tf.data.Dataset.from_tensor_slices((inputs, targets))
    return ds.batch(batch_size)


def _assert_query_module_shapes(ihvp, influence_model, batch):
    """Assert that module reshape helpers preserve flat parameter counts."""
    grads = influence_model.batch_jacobian_tensor(tuple(batch))
    grads = tf.reshape(grads, (grads.shape[0], -1))

    reshaped = ihvp.reshape_gradient_per_module(grads)
    preconditioned = ihvp.precondition_gradient_per_module(grads)

    assert ihvp.supports_query_preconditioning is True
    assert reshaped.keys() == preconditioned.keys()
    assert reshaped, "Expected at least one supported module."

    for info in ihvp.layer_map.layers_info:
        layer_idx = info.layer_idx
        if layer_idx not in reshaped:
            continue
        expected_flat = info.flat_end - info.flat_start
        assert int(np.prod(reshaped[layer_idx].shape[1:])) == expected_flat
        assert int(np.prod(preconditioned[layer_idx].shape[1:])) == expected_flat
        assert int(reshaped[layer_idx].shape[0]) == grads.shape[0]
        assert int(preconditioned[layer_idx].shape[0]) == grads.shape[0]


def _sum_squared_error_per_sample(y_true, y_pred):
    """Return per-sample SSE, aligned with PyTorch MSE(reduction='none').sum(-1)."""
    sq_err = tf.math.squared_difference(y_true, y_pred)
    batch_size = tf.shape(sq_err)[0]
    sq_err = tf.reshape(sq_err, (batch_size, -1))
    return tf.reduce_sum(sq_err, axis=1)


def _cosine_similarity(a, b):
    """Compute cosine similarity between two flat vectors (numpy)."""
    a = a.flatten().astype(np.float64)
    b = b.flatten().astype(np.float64)
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


def _relative_error(reference, approx):
    """Relative L2 error between two vectors (numpy)."""
    reference = reference.flatten().astype(np.float64)
    approx = approx.flatten().astype(np.float64)
    denom = np.linalg.norm(reference)
    if denom < 1e-12:
        return np.linalg.norm(approx)
    return np.linalg.norm(approx - reference) / denom


def _compute_alignment_metrics(reference, approx):
    """Compute per-sample cosine similarity and relative error metrics."""
    reference_np = reference.numpy().T
    approx_np = approx.numpy().T

    cosine_scores = []
    relative_errors = []
    for ref_sample, approx_sample in zip(reference_np, approx_np):
        cosine_scores.append(_cosine_similarity(ref_sample, approx_sample))
        relative_errors.append(_relative_error(ref_sample, approx_sample))

    return {
        "median_cosine": float(np.median(cosine_scores)),
        "median_relative_error": float(np.median(relative_errors)),
    }


# ---------------------------------------------------------------------------
# 1. LayerParameterMap
# ---------------------------------------------------------------------------


def test_maps_all_dense_layers(seed):
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    layer_map = LayerParameterMap(influence_model, backend)

    # Two Dense layers, both should be supported
    assert layer_map.n_supported_layers == 2

    # First layer: Dense(4 -> 3, no bias)
    # TF Dense kernel shape is (n_in, n_out) = (4, 3) -> 12 params
    info0 = layer_map.layers_info[0]
    assert info0.flat_start == 0
    assert info0.flat_end == 12
    assert not info0.has_bias

    # Second layer: Dense(3 -> 2, no bias) -> 6 params
    info1 = layer_map.layers_info[1]
    assert info1.flat_start == 12
    assert info1.flat_end == 18
    assert not info1.has_bias

def test_target_layers_filter(seed):
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    all_layers = backend.get_layers(model)
    # Find the first Dense layer's index
    dense_indices = [
        i for i, l in enumerate(all_layers) if backend.is_linear_layer(l)
    ]
    assert len(dense_indices) >= 1

    layer_map = LayerParameterMap(influence_model, backend, target_layers=[dense_indices[0]])
    assert layer_map.n_supported_layers == 1

def test_warns_on_unsupported_target_layer(seed):
    """If target_layers includes a non-Dense layer, warn."""
    tf.random.set_seed(seed)
    model = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        Dense(3, use_bias=False, activation="relu", dtype=tf.float64),
        BatchNormalization(dtype=tf.float64),
        Dense(2, use_bias=False, dtype=tf.float64),
    ])
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    # Include all layer indices and verify that unsupported layers are warned/skipped.
    all_layers = backend.get_layers(model)
    all_indices = list(range(len(all_layers)))
    unsupported_indices = [
        i for i, layer in enumerate(all_layers)
        if not backend.is_linear_layer(layer) and not backend.is_conv2d_layer(layer)
    ]
    supported_indices = [
        i for i, layer in enumerate(all_layers)
        if backend.is_linear_layer(layer) or backend.is_conv2d_layer(layer)
    ]

    assert unsupported_indices

    with pytest.warns(UserWarning, match="not a Linear/Dense"):
        layer_map = LayerParameterMap(influence_model, backend, target_layers=all_indices)

    assert layer_map.n_supported_layers == len(supported_indices)
    assert {info.layer_idx for info in layer_map.layers_info} == set(supported_indices)

def test_recursive_collection_tracks_nested_supported_layers(seed):
    """Recursive collection should include supported nested Dense layers."""
    model = _make_nested_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    top_level_map = LayerParameterMap(influence_model, backend, layer_collection="top_level")
    recursive_map = LayerParameterMap(influence_model, backend, layer_collection="recursive")

    assert top_level_map.n_supported_layers == 1
    assert recursive_map.n_supported_layers >= 2

    recursive_flat_sizes = sorted(info.flat_end - info.flat_start for info in recursive_map.layers_info)
    assert 6 in recursive_flat_sizes
    assert 12 in recursive_flat_sizes

def test_recursive_target_layers_filter(seed):
    """target_layers should apply to recursive traversal indices in recursive mode."""
    model = _make_nested_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    recursive_named_layers = backend.get_named_layers(model, recursive=True)
    nested_dense_idx = None
    for idx, (_, layer) in enumerate(recursive_named_layers):
        if not backend.is_linear_layer(layer):
            continue
        weight, _ = backend.get_layer_weight_and_bias(layer)
        weight_shape = backend.tensor_shape(weight)
        if int(weight_shape[0]) == 4 and int(weight_shape[1]) == 3:
            nested_dense_idx = idx
            break

    assert nested_dense_idx is not None

    recursive_map = LayerParameterMap(
        influence_model,
        backend,
        target_layers=[nested_dense_idx],
        layer_collection="recursive",
    )
    assert recursive_map.n_supported_layers == 1
    assert recursive_map.layers_info[0].flat_end - recursive_map.layers_info[0].flat_start == 12

def test_invalid_layer_collection_raises(seed):
    """An invalid layer_collection value should raise ValueError."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    with pytest.raises(ValueError, match="layer_collection"):
        LayerParameterMap(influence_model, backend, layer_collection="invalid")


# ---------------------------------------------------------------------------
# 2. Loss scaling diagnostics
# ---------------------------------------------------------------------------


def test_sum_squared_error_alignment_with_mse_none():
    """SSE should be n_outputs times MeanSquaredError(reduction=NONE)."""
    y_true = tf.constant([[0.0, 1.0], [2.0, 3.0]], dtype=tf.float64)
    y_pred = tf.constant([[1.0, -1.0], [1.5, 2.5]], dtype=tf.float64)

    mse_none = MeanSquaredError(reduction=Reduction.NONE)(y_true, y_pred)
    sse = _sum_squared_error_per_sample(y_true, y_pred)

    n_outputs = y_true.shape[-1]
    assert n_outputs is not None
    assert np.allclose(
        sse.numpy(),
        float(n_outputs) * mse_none.numpy(),
        atol=1e-12,
    )

def test_kfac_factor_scaling_between_mean_and_sum_losses(seed):
    """A stays unchanged while G scales by n_outputs^2 between mean and SSE losses."""
    mean_loss = MeanSquaredError(reduction=Reduction.NONE)
    sum_loss = _sum_squared_error_per_sample

    # Use exactly the same initialized weights for both models so any
    # factor difference is only due to loss scaling.
    mean_keras_model = _make_simple_mlp(seed=seed)
    sum_keras_model = tf.keras.models.clone_model(mean_keras_model)
    sum_keras_model.set_weights(mean_keras_model.get_weights())

    for mean_w, sum_w in zip(
        mean_keras_model.get_weights(),
        sum_keras_model.get_weights(),
    ):
        assert np.array_equal(mean_w, sum_w)

    # Use the exact same tensors for both datasets.
    train_inputs = tf.random.stateless_normal(
        (12, 4),
        seed=(123, 0),
        dtype=tf.float64,
    )
    train_targets = tf.random.stateless_normal(
        (12, 2),
        seed=(456, 0),
        dtype=tf.float64,
    )
    mean_train_ds = tf.data.Dataset.from_tensor_slices((train_inputs, train_targets)).batch(4)
    sum_train_ds = tf.data.Dataset.from_tensor_slices((train_inputs, train_targets)).batch(4)

    mean_model = InfluenceModel(
        mean_keras_model,
        start_layer=0,
        last_layer=-1,
        loss_function=mean_loss,
    )
    sum_model = InfluenceModel(
        sum_keras_model,
        start_layer=0,
        last_layer=-1,
        loss_function=sum_loss,
    )

    mean_layer_map = LayerParameterMap(mean_model, mean_model.backend)
    sum_layer_map = LayerParameterMap(sum_model, sum_model.backend)

    mean_factors = KroneckerFactors(
        mean_model,
        mean_train_ds,
        mean_model.backend,
        mean_layer_map,
    )
    sum_factors = KroneckerFactors(
        sum_model,
        sum_train_ds,
        sum_model.backend,
        sum_layer_map,
    )

    assert len(mean_layer_map.layers_info) == len(sum_layer_map.layers_info)
    n_outputs = 2.0

    for mean_info, sum_info in zip(mean_layer_map.layers_info, sum_layer_map.layers_info):
        mean_idx = mean_info.layer_idx
        sum_idx = sum_info.layer_idx

        assert np.allclose(
            sum_factors.A[sum_idx].numpy(),
            mean_factors.A[mean_idx].numpy(),
            rtol=1e-6,
            atol=1e-8,
        )
        assert np.allclose(
            sum_factors.G[sum_idx].numpy(),
            (n_outputs ** 2) * mean_factors.G[mean_idx].numpy(),
            rtol=1e-5,
            atol=1e-7,
        )


# ---------------------------------------------------------------------------
# 3. K-FAC IHVP validation
# ---------------------------------------------------------------------------


def test_kfac_query_preconditioning_module_shapes(seed):
    """K-FAC should expose per-module reshape helpers for query batching."""
    model = _make_simple_mlp(seed)
    train_ds = _make_dataset(n_samples=12, seed=seed, batch_size=4)
    influence_model = InfluenceModel(
        model,
        start_layer=-1,
        loss_function=MeanSquaredError(reduction=Reduction.NONE),
    )

    kfac = KfacIHVP(influence_model, train_ds, damping=1e-3)
    batch = next(iter(train_ds))
    _assert_query_module_shapes(kfac, influence_model, batch)


def test_ekfac_query_preconditioning_module_shapes(seed):
    """EK-FAC should expose per-module reshape helpers for query batching."""
    model = _make_simple_mlp(seed)
    train_ds = _make_dataset(n_samples=12, seed=seed, batch_size=4)
    influence_model = InfluenceModel(
        model,
        start_layer=-1,
        loss_function=MeanSquaredError(reduction=Reduction.NONE),
    )

    ekfac = EkfacIHVP(influence_model, train_ds, damping=1e-3, n_ekfac_samples=None)
    batch = next(iter(train_ds))
    _assert_query_module_shapes(ekfac, influence_model, batch)


def test_kfac_matches_exact_on_linear_model(seed):
    """On a crafted linear setting, K-FAC should match ExactIHVP closely."""
    model = _make_single_layer_linear_model(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_linear_exact_dataset(n_samples=96, n_features=4, seed=123, batch_size=16)
    batch = next(iter(train_ds))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    exact_ihvp = ExactIHVP(influence_model, train_ds)
    kfac_ihvp = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-8,
        fisher_type="empirical",
    )

    exact_result = exact_ihvp._compute_ihvp_single_batch(batch)
    kfac_result = kfac_ihvp._compute_ihvp_single_batch(batch)
    metrics = _compute_alignment_metrics(exact_result, kfac_result)

    assert metrics["median_cosine"] > 0.995, metrics
    assert metrics["median_relative_error"] < 8e-2, metrics

@pytest.mark.slow
@pytest.mark.parametrize("fisher_type", ["empirical", "true"])
def test_kfac_ihvp_smoke_nonlinear(fisher_type, seed):
    """K-FAC should return finite, non-degenerate IHVPs on a nonlinear model."""
    model = _make_nonlinear_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=128, n_features=4, n_outputs=2, seed=321, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=654, batch_size=8)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac_ihvp = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        fisher_type=fisher_type,
    )

    result = kfac_ihvp._compute_ihvp_single_batch(batch)
    result_np = result.numpy()

    assert result.shape == (influence_model.nb_params, batch[0].shape[0])
    assert np.all(np.isfinite(result_np))
    assert np.median(np.linalg.norm(result_np, axis=0)) > 1e-10

def test_kfac_ihvp_deterministic(seed):
    """Empirical K-FAC should be deterministic for fixed data and seeds."""
    model = _make_nonlinear_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=96, n_features=4, n_outputs=2, seed=2024, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=18, n_features=4, n_outputs=2, seed=2025, batch_size=6)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    first = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        fisher_type="empirical",
    )
    second = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        fisher_type="empirical",
    )

    first_result = first._compute_ihvp_single_batch(batch).numpy()
    second_result = second._compute_ihvp_single_batch(batch).numpy()
    assert np.allclose(first_result, second_result, rtol=1e-10, atol=1e-12)

def test_kfac_enum_from_string():
    """IHVPCalculator.from_string('kfac') should return Kfac enum."""
    calc = IHVPCalculator.from_string('kfac')
    assert calc is IHVPCalculator.Kfac
    assert calc.value is KfacIHVP


@pytest.mark.parametrize("ihvp_cls,kwargs", [
    (KfacIHVP, {"damping": 1e-8, "fisher_type": "empirical"}),
    (EkfacIHVP, {"damping": 1e-8, "fisher_type": "empirical", "n_ekfac_samples": 96}),
])
def test_precondition_gradient_per_module_correctness(ihvp_cls, kwargs, seed):
    """precondition_gradient_per_module must agree with ExactIHVP on a linear model.

    On the single-layer linear + constant-target dataset the empirical Fisher
    equals the Hessian, so K-FAC / EK-FAC should match ExactIHVP closely.
    The per-module preconditioned gradients are concatenated and compared
    against the flat ExactIHVP result using cosine similarity and relative error.
    """
    model = _make_single_layer_linear_model(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_linear_exact_dataset(n_samples=96, n_features=4, seed=123, batch_size=16)
    batch = next(iter(train_ds))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    exact_ihvp = ExactIHVP(influence_model, train_ds)
    approx_ihvp = ihvp_cls(influence_model, train_ds, **kwargs)

    # Reference: flat IHVP from ExactIHVP — shape (n_params, batch_size)
    exact_result = exact_ihvp._compute_ihvp_single_batch(batch)

    # Compute flat gradients, then apply per-module preconditioning
    grads = influence_model.batch_jacobian_tensor(tuple(batch))
    grads_flat = tf.reshape(grads, (grads.shape[0], -1))
    per_module = approx_ihvp.precondition_gradient_per_module(grads_flat)

    # Re-assemble the per-module tensors into a single flat vector per sample.
    # layer_map.layers_info is ordered by flat_start; concatenate slices in order.
    ordered_infos = sorted(
        [info for info in approx_ihvp.layer_map.layers_info if info.layer_idx in per_module],
        key=lambda info: info.flat_start,
    )
    pieces = [
        tf.reshape(per_module[info.layer_idx], (grads_flat.shape[0], -1))
        for info in ordered_infos
    ]
    approx_flat = tf.concat(pieces, axis=1)  # (batch_size, n_params)
    # Transpose to (n_params, batch_size) to match exact_result convention
    approx_result = tf.transpose(approx_flat)

    metrics = _compute_alignment_metrics(exact_result, approx_result)
    assert metrics["median_cosine"] > 0.99, metrics
    assert metrics["median_relative_error"] < 1.5e-1, metrics


# ---------------------------------------------------------------------------
# 4. EK-FAC IHVP validation
# ---------------------------------------------------------------------------


def test_ekfac_matches_exact_on_linear_model(seed):
    """On a crafted linear setting, EK-FAC should match ExactIHVP closely."""
    model = _make_single_layer_linear_model(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_linear_exact_dataset(n_samples=96, n_features=4, seed=123, batch_size=16)
    batch = next(iter(train_ds))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    exact_ihvp = ExactIHVP(influence_model, train_ds)
    ekfac_ihvp = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-8,
        fisher_type="empirical",
        n_ekfac_samples=96,
    )

    exact_result = exact_ihvp._compute_ihvp_single_batch(batch)
    ekfac_result = ekfac_ihvp._compute_ihvp_single_batch(batch)
    metrics = _compute_alignment_metrics(exact_result, ekfac_result)

    assert metrics["median_cosine"] > 0.995, metrics
    assert metrics["median_relative_error"] < 1.2e-1, metrics

@pytest.mark.slow
@pytest.mark.parametrize("fisher_type", ["empirical", "true"])
def test_ekfac_ihvp_smoke_nonlinear(fisher_type, seed):
    """EK-FAC should return finite, non-degenerate IHVPs on a nonlinear model."""
    model = _make_nonlinear_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=128, n_features=4, n_outputs=2, seed=321, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=654, batch_size=8)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    ekfac_ihvp = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        fisher_type=fisher_type,
        n_ekfac_samples=128,
    )

    result = ekfac_ihvp._compute_ihvp_single_batch(batch)
    result_np = result.numpy()

    assert result.shape == (influence_model.nb_params, batch[0].shape[0])
    assert np.all(np.isfinite(result_np))
    assert np.median(np.linalg.norm(result_np, axis=0)) > 1e-10

def test_ekfac_ihvp_deterministic(seed):
    """Empirical EK-FAC should be deterministic for fixed data and seeds."""
    model = _make_nonlinear_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=96, n_features=4, n_outputs=2, seed=2024, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=18, n_features=4, n_outputs=2, seed=2025, batch_size=6)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    first = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        fisher_type="empirical",
        n_ekfac_samples=96,
    )
    second = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        fisher_type="empirical",
        n_ekfac_samples=96,
    )

    first_result = first._compute_ihvp_single_batch(batch).numpy()
    second_result = second._compute_ihvp_single_batch(batch).numpy()
    assert np.allclose(first_result, second_result, rtol=1e-10, atol=1e-12)

def test_ekfac_enum_from_string():
    """IHVPCalculator.from_string('ekfac') should return Ekfac enum."""
    calc = IHVPCalculator.from_string('ekfac')
    assert calc is IHVPCalculator.Ekfac
    assert calc.value is EkfacIHVP


# ---------------------------------------------------------------------------
# 5. Factor checkpointing
# ---------------------------------------------------------------------------


def test_kfac_factor_checkpoint_roundtrip(seed, tmp_path):
    """K-FAC checkpoint load should reproduce the same IHVP output."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=16, n_features=4, n_outputs=2, seed=123, batch_size=4)
    batch = next(iter(train_ds))
    checkpoint_dir = str(tmp_path / "kfac_factors")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    computed = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        factors_path=checkpoint_dir,
    )
    computed_result = computed._compute_ihvp_single_batch(batch)

    loaded = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        factors_path=checkpoint_dir,
    )
    loaded_result = loaded._compute_ihvp_single_batch(batch)

    assert np.allclose(computed_result.numpy(), loaded_result.numpy(), atol=1e-10, rtol=1e-8)

def test_kfac_checkpoint_load_skips_recompute(seed, tmp_path, monkeypatch):
    """Existing K-FAC checkpoint should avoid factor recomputation."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=123, batch_size=4)
    checkpoint_dir = str(tmp_path / "kfac_skip_recompute")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    _ = KfacIHVP(influence_model, train_ds, damping=1e-3, factors_path=checkpoint_dir)

    def _raise_if_recomputed(*_args, **_kwargs):
        raise AssertionError("K-FAC factors were recomputed instead of loaded from checkpoint")

    monkeypatch.setattr(KroneckerFactors, "_compute_factors", _raise_if_recomputed)

    loaded = KfacIHVP(influence_model, train_ds, damping=1e-3, factors_path=checkpoint_dir)
    assert isinstance(loaded, KfacIHVP)

def test_kfac_checkpoint_layer_mismatch_raises(seed, tmp_path):
    """Layer signature mismatch should raise a clear checkpoint error."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=321, batch_size=4)
    checkpoint_dir = str(tmp_path / "kfac_mismatch")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    _ = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        target_layers=[0],
        factors_path=checkpoint_dir,
    )

    with pytest.raises(ValueError, match="layer signature mismatch"):
        KfacIHVP(
            influence_model,
            train_ds,
            damping=1e-3,
            target_layers=[1],
            factors_path=checkpoint_dir,
        )

def test_ekfac_factor_checkpoint_roundtrip(seed, tmp_path):
    """EK-FAC checkpoint load should reproduce the same IHVP output."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=16, n_features=4, n_outputs=2, seed=456, batch_size=4)
    batch = next(iter(train_ds))
    checkpoint_dir = str(tmp_path / "ekfac_factors")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    computed = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )
    computed_result = computed._compute_ihvp_single_batch(batch)

    loaded = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )
    loaded_result = loaded._compute_ihvp_single_batch(batch)

    assert np.allclose(computed_result.numpy(), loaded_result.numpy(), atol=1e-10, rtol=1e-8)

def test_ekfac_checkpoint_load_skips_recompute(seed, tmp_path, monkeypatch):
    """Existing EK-FAC checkpoint should avoid corrected-eigenvalue recomputation."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=654, batch_size=4)
    checkpoint_dir = str(tmp_path / "ekfac_skip_recompute")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    _ = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )

    def _raise_if_recomputed(*_args, **_kwargs):
        raise AssertionError("EK-FAC factors were recomputed instead of loaded from checkpoint")

    monkeypatch.setattr(EKFACFactors, "_estimate_corrected_eigenvalues", _raise_if_recomputed)

    loaded = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )
    assert isinstance(loaded, EkfacIHVP)

def test_kfac_factory_uses_checkpoint(seed, tmp_path, monkeypatch):
    """Factory should pass checkpoint options through to K-FAC IHVP."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=777, batch_size=4)
    checkpoint_dir = str(tmp_path / "kfac_factory_checkpoint")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    factory = KfacIHVPFactory(damping=1e-3, factors_path=checkpoint_dir)
    _ = factory.build(influence_model, train_ds)
    assert (tmp_path / "kfac_factory_checkpoint" / "metadata.json").exists()

    def _raise_if_recomputed(*_args, **_kwargs):
        raise AssertionError("Factory build recomputed factors instead of loading checkpoint")

    monkeypatch.setattr(KroneckerFactors, "_compute_factors", _raise_if_recomputed)
    loaded = factory.build(influence_model, train_ds)
    assert isinstance(loaded, KfacIHVP)


# ---------------------------------------------------------------------------
# 6. Integration: HVP not supported
# ---------------------------------------------------------------------------


def test_kfac_hvp_raises(seed):
    """K-FAC compute_hvp should raise NotImplementedError."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=10, n_features=4, n_outputs=2, seed=123, batch_size=5)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac = KfacIHVP(influence_model, train_ds, damping=1e-3)

    batch = next(iter(train_ds))
    with pytest.raises(NotImplementedError):
        kfac._compute_hvp_single_batch(batch)

def test_ekfac_hvp_raises(seed):
    """EK-FAC compute_hvp should raise NotImplementedError."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=10, n_features=4, n_outputs=2, seed=123, batch_size=5)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    ekfac = EkfacIHVP(influence_model, train_ds, damping=1e-3)

    batch = next(iter(train_ds))
    with pytest.raises(NotImplementedError):
        ekfac._compute_hvp_single_batch(batch)


# ---------------------------------------------------------------------------
# 7. Model with bias
# ---------------------------------------------------------------------------


def test_kfac_with_bias_runs(seed):
    """K-FAC should work with biased layers without errors."""
    model = _make_simple_mlp_with_bias(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=10, n_features=4, n_outputs=2, seed=123, batch_size=5)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac = KfacIHVP(influence_model, train_ds, damping=1e-3)

    batch = next(iter(train_ds))
    result = kfac._compute_ihvp_single_batch(batch)
    # nb_params = 4*3 + 3 + 3*2 + 2 = 23
    assert result.shape[0] == influence_model.nb_params


# ---------------------------------------------------------------------------
# 8. Memory partitioning options
# ---------------------------------------------------------------------------


def test_invalid_partition_sizes_raise(seed):
    """Invalid partition sizes should raise explicit errors."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=123, batch_size=4)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    with pytest.raises(ValueError, match="module_partition_size"):
        KfacIHVP(
            influence_model,
            train_ds,
            module_partition_size=0,
        )

def test_kfac_memory_options_match_baseline(seed):
    """K-FAC memory partitioning options should preserve results."""
    model = _make_simple_mlp_with_bias(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=777, batch_size=4)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    baseline = KfacIHVP(influence_model, train_ds, damping=1e-3)
    partitioned = KfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        module_partition_size=1,
        offload_activations_to_cpu=True,
    )

    for info in baseline.layer_map.layers_info:
        idx = info.layer_idx
        assert np.allclose(
            baseline.factors.A[idx].numpy(),
            partitioned.factors.A[idx].numpy(),
            rtol=1e-6,
            atol=1e-8,
        )
        assert np.allclose(
            baseline.factors.G[idx].numpy(),
            partitioned.factors.G[idx].numpy(),
            rtol=1e-6,
            atol=1e-8,
        )

    batch = next(iter(train_ds))
    baseline_ihvp = baseline._compute_ihvp_single_batch(batch)
    partitioned_ihvp = partitioned._compute_ihvp_single_batch(batch)
    assert np.allclose(
        baseline_ihvp.numpy(),
        partitioned_ihvp.numpy(),
        rtol=1e-5,
        atol=1e-7,
    )

def test_ekfac_memory_options_match_baseline(seed):
    """EK-FAC memory partitioning options should preserve results."""
    model = _make_simple_mlp_with_bias(seed=seed)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    train_ds = _make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=999, batch_size=4)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    baseline = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        n_ekfac_samples=24,
    )
    partitioned = EkfacIHVP(
        influence_model,
        train_ds,
        damping=1e-3,
        n_ekfac_samples=24,
        module_partition_size=1,
        offload_activations_to_cpu=True,
    )

    for info in baseline.layer_map.layers_info:
        idx = info.layer_idx
        assert np.allclose(
            baseline.factors.Lambda_corrected[idx].numpy(),
            partitioned.factors.Lambda_corrected[idx].numpy(),
            rtol=1e-6,
            atol=1e-8,
        )

    batch = next(iter(train_ds))
    baseline_ihvp = baseline._compute_ihvp_single_batch(batch)
    partitioned_ihvp = partitioned._compute_ihvp_single_batch(batch)
    assert np.allclose(
        baseline_ihvp.numpy(),
        partitioned_ihvp.numpy(),
        rtol=1e-5,
        atol=1e-7,
    )


# ---------------------------------------------------------------------------
# 7. Independent-oracle merge-gate tests (Phases 1 & 2)
# ---------------------------------------------------------------------------

def _direct_per_example_param_grads_tf(model, weights, loss_fn, x_all, y_all):
    """Differentiate each example directly wrt *weights* (independent oracle)."""
    per_example = []
    for i in range(int(x_all.shape[0])):
        with tf.GradientTape() as tape:
            pred = model(x_all[i:i + 1], training=False)
            loss = tf.reduce_sum(loss_fn(y_all[i:i + 1], pred))
        grads = tape.gradient(loss, weights)
        per_example.append([g.numpy() for g in grads])
    return per_example


def test_biased_multi_output_dense_matches_independent_dense_oracle_tf():
    """K-FAC and EK-FAC must match dense solves on a biased multi-output Keras Dense layer."""
    tf.random.set_seed(17)
    dense = Dense(3, use_bias=True, dtype=tf.float64)
    model = Sequential([Input(shape=(4,), dtype=tf.float64), dense])
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)

    x = tf.random.normal((10, 4), dtype=tf.float64)
    y = tf.random.normal((10, 3), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(5)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    damping = 0.25
    kfac = KfacIHVP(inf_model, ds, damping=damping, fisher_type="empirical")
    ekfac = EkfacIHVP(inf_model, ds, damping=damping, fisher_type="empirical")

    # Independent oracle in TF flat order: (n_in + 1, n_out) row-major -> vec([K; b^T])
    x_np = x.numpy()
    x_aug = np.concatenate([x_np, np.ones((x_np.shape[0], 1), dtype=np.float64)], axis=1)
    preds = model(x, training=False).numpy()
    deltas = (2.0 / 3.0) * (preds - y.numpy())  # Keras MSE averages over last axis (3)

    A_oracle = (x_aug.T @ x_aug) / x_np.shape[0]
    G_oracle = (deltas.T @ deltas) / x_np.shape[0]
    _, q_a_oracle = np.linalg.eigh(A_oracle)
    _, q_g_oracle = np.linalg.eigh(G_oracle)

    direct_grads = _direct_per_example_param_grads_tf(model, [dense.kernel, dense.bias], loss_fn, x, y)
    # In TF, M_tf = [dK; db^T] of shape (n_in_eff, n_out), so M = M_tf^T of shape (n_out, n_in_eff)
    m_list = [np.concatenate([dk, db[None, :]], axis=0).T for dk, db in direct_grads]
    lam_ekfac_oracle = np.mean([(q_g_oracle.T @ m @ q_a_oracle) ** 2 for m in m_list], axis=0)

    # In TF flat order (n_in_eff, n_out), F_flat = A kron G!
    F_kfac_flat = np.kron(A_oracle, G_oracle)
    Q_kron_tf = np.kron(q_a_oracle, q_g_oracle)
    lam_tf_order = lam_ekfac_oracle.T.reshape(-1)
    F_ekfac_flat = Q_kron_tf @ np.diag(lam_tf_order) @ Q_kron_tf.T

    v = tf.random.normal((4, 15), dtype=tf.float64)
    v_np = v.numpy()

    kfac_out = kfac.precondition_gradient(v).numpy()
    ekfac_out = ekfac.precondition_gradient(v).numpy()

    kfac_expected = np.linalg.solve(F_kfac_flat + damping * np.eye(15), v_np.T)
    ekfac_expected = np.linalg.solve(F_ekfac_flat + damping * np.eye(15), v_np.T)

    np.testing.assert_allclose(kfac_out, kfac_expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ekfac_out, ekfac_expected, rtol=1e-10, atol=1e-10)


def test_frozen_unwatched_bias_tf():
    """Unwatched bias must be excluded from A; bias-only selection must raise."""
    from deel.influenciae.common import BaseInfluenceModel

    tf.random.set_seed(21)
    dense = Dense(3, use_bias=True, dtype=tf.float64)
    model = Sequential([Input(shape=(4,), dtype=tf.float64), dense])
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)

    x = tf.random.normal((8, 4), dtype=tf.float64)
    y = tf.random.normal((8, 3), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(4)

    kernel_only = BaseInfluenceModel(model, weights_to_watch=[dense.kernel], loss_function=loss_fn)
    kfac = KfacIHVP(kernel_only, ds, damping=0.1)
    assert kfac.layer_map.layers_info[0].has_bias is False
    assert tuple(kfac.factors.A[0].shape) == (4, 4)

    v = tf.random.normal((2, 12), dtype=tf.float64)
    out = kfac.precondition_gradient(v).numpy()
    F_oracle = np.kron(kfac.factors.A[0].numpy(), kfac.factors.G[0].numpy())
    expected = np.linalg.solve(F_oracle + 0.1 * np.eye(12), v.numpy().T)
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-10)

    bias_only = BaseInfluenceModel(model, weights_to_watch=[dense.bias], loss_function=loss_fn)
    with pytest.raises(ValueError, match="watched bias"):
        LayerParameterMap(bias_only, bias_only.backend)


def test_keras_fused_vs_separate_activations_match_tf():
    """Dense and Conv2D with inline activation must produce identical factors to separate Activation."""
    from tensorflow.keras.layers import Activation, Conv2D, Flatten

    tf.random.set_seed(33)
    # 1. Dense with inline tanh vs separate Activation('tanh')
    fused_dense = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        Dense(5, activation="tanh", use_bias=True, dtype=tf.float64),
        Dense(2, use_bias=True, dtype=tf.float64),
    ])
    sep_dense = Sequential([
        Input(shape=(4,), dtype=tf.float64),
        Dense(5, activation=None, use_bias=True, dtype=tf.float64),
        Activation("tanh", dtype=tf.float64),
        Dense(2, use_bias=True, dtype=tf.float64),
    ])
    sep_dense.set_weights(fused_dense.get_weights())

    x = tf.random.normal((10, 4), dtype=tf.float64)
    y = tf.random.normal((10, 2), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(5)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)

    inf_fused = InfluenceModel(fused_dense, start_layer=0, last_layer=-1, loss_function=loss_fn)
    inf_sep = InfluenceModel(sep_dense, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ek_fused = EkfacIHVP(inf_fused, ds, damping=0.1)
    ek_sep = EkfacIHVP(inf_sep, ds, damping=0.1)

    v = tf.random.normal((3, inf_fused.nb_params), dtype=tf.float64)
    np.testing.assert_allclose(
        ek_fused.precondition_gradient(v).numpy(),
        ek_sep.precondition_gradient(v).numpy(),
        rtol=1e-10,
        atol=1e-10,
    )

    # 2. Conv2D with inline relu vs separate Activation('relu')
    fused_conv = Sequential([
        Input(shape=(5, 5, 2), dtype=tf.float64),
        Conv2D(3, 3, activation="relu", use_bias=True, dtype=tf.float64),
        Flatten(dtype=tf.float64),
        Dense(2, use_bias=True, dtype=tf.float64),
    ])
    sep_conv = Sequential([
        Input(shape=(5, 5, 2), dtype=tf.float64),
        Conv2D(3, 3, activation=None, use_bias=True, dtype=tf.float64),
        Activation("relu", dtype=tf.float64),
        Flatten(dtype=tf.float64),
        Dense(2, use_bias=True, dtype=tf.float64),
    ])
    sep_conv.set_weights(fused_conv.get_weights())

    x_c = tf.random.normal((6, 5, 5, 2), dtype=tf.float64)
    y_c = tf.random.normal((6, 2), dtype=tf.float64)
    ds_c = tf.data.Dataset.from_tensor_slices((x_c, y_c)).batch(3)

    inf_fc = InfluenceModel(fused_conv, start_layer=0, last_layer=-1, loss_function=loss_fn)
    inf_sc = InfluenceModel(sep_conv, start_layer=0, last_layer=-1, loss_function=loss_fn)
    ek_fc = EkfacIHVP(inf_fc, ds_c, damping=0.1)
    ek_sc = EkfacIHVP(inf_sc, ds_c, damping=0.1)

    v_c = tf.random.normal((2, inf_fc.nb_params), dtype=tf.float64)
    np.testing.assert_allclose(
        ek_fc.precondition_gradient(v_c).numpy(),
        ek_sc.precondition_gradient(v_c).numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_sequence_dense_and_masked_positions_tf():
    """3-D sequence Dense must tie factors to kernel dims, include cross-terms, and honor masks."""
    tf.random.set_seed(41)
    dense = Dense(3, use_bias=True, dtype=tf.float64)
    model = Sequential([Input(shape=(5, 4), dtype=tf.float64), dense])
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)

    x = tf.random.normal((6, 5, 4), dtype=tf.float64)
    y = tf.random.normal((6, 5, 3), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(3)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, ds, damping=0.1)
    assert tuple(ekfac.factors.A[0].shape) == (5, 5)
    assert tuple(ekfac.factors.G[0].shape) == (3, 3)

    direct = _direct_per_example_param_grads_tf(model, [dense.kernel, dense.bias], loss_fn, x, y)
    q_a = ekfac.factors.Q_A[0].numpy()
    q_g = ekfac.factors.Q_G[0].numpy()
    lam_oracle = np.mean(
        [(q_g.T @ np.concatenate([dk, db[None, :]], axis=0).T @ q_a) ** 2 for dk, db in direct],
        axis=0,
    ).reshape(-1)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[0].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)

    # Mask last 2 tokens via sample_weight=0
    mask = tf.constant([[1.0, 1.0, 1.0, 0.0, 0.0]] * 6, dtype=tf.float64)
    x_pad = tf.concat([x[:, :3, :], tf.fill((6, 2, 4), tf.cast(50.0, tf.float64))], axis=1)
    masked_ds = tf.data.Dataset.from_tensor_slices((x_pad, y, mask)).batch(3)

    dense_prefix = Dense(3, use_bias=True, dtype=tf.float64)
    model_prefix = Sequential([Input(shape=(3, 4), dtype=tf.float64), dense_prefix])
    model_prefix.set_weights(model.get_weights())
    prefix_ds = tf.data.Dataset.from_tensor_slices((x[:, :3, :], y[:, :3, :])).batch(3)
    inf_prefix = InfluenceModel(model_prefix, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ek_masked = EkfacIHVP(inf_model, masked_ds, damping=0.1)
    ek_prefix = EkfacIHVP(inf_prefix, prefix_ds, damping=0.1)
    np.testing.assert_allclose(ek_masked.factors.A[0].numpy(), ek_prefix.factors.A[0].numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ek_masked.factors.G[0].numpy(), ek_prefix.factors.G[0].numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        ek_masked.factors.Lambda_corrected[0].numpy(),
        ek_prefix.factors.Lambda_corrected[0].numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_two_location_scalar_conv_and_conv_validation_tf():
    """Two-location scalar Conv2D must yield EK-FAC Lambda_corrected == 4 (not 1) and reject invalid convs."""
    from tensorflow.keras.layers import Conv2D

    conv = Conv2D(1, 1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)
    model = Sequential([Input(shape=(1, 2, 1), dtype=tf.float64), conv])
    loss_fn = lambda y_true, y_pred: (y_pred - y_true)  # noqa: E731

    x = tf.ones((1, 1, 2, 1), dtype=tf.float64)
    y = tf.zeros((1, 1, 2, 1), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(1)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, ds, damping=0.0)
    np.testing.assert_allclose(ekfac.factors.A[0].numpy(), np.array([[1.0]]), atol=1e-12)
    np.testing.assert_allclose(ekfac.factors.G[0].numpy(), np.array([[2.0]]), atol=1e-12)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[0].numpy(), np.array([4.0]), atol=1e-12)

    # Unsupported Conv2D configurations must raise clearly
    bad_grouped = Sequential([Input(shape=(3, 3, 2), dtype=tf.float64), Conv2D(2, 1, groups=2, dtype=tf.float64)])
    bad_inf = InfluenceModel(bad_grouped, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    bad_ds = tf.data.Dataset.from_tensor_slices((tf.ones((2, 3, 3, 2), dtype=tf.float64), tf.zeros((2, 3, 3, 2), dtype=tf.float64))).batch(2)
    with pytest.raises(ValueError, match="groups"):
        KfacIHVP(bad_inf, bad_ds, damping=1e-3)

    # Dilated Conv2D with bias must match direct per-example gradient oracle
    tf.random.set_seed(45)
    dil_conv = Conv2D(3, 3, padding="same", dilation_rate=(2, 2), use_bias=True, dtype=tf.float64)
    dil_model = Sequential([Input(shape=(6, 6, 2), dtype=tf.float64), dil_conv])
    x_d = tf.random.normal((4, 6, 6, 2), dtype=tf.float64)
    y_d = tf.random.normal((4, 6, 6, 3), dtype=tf.float64)
    dil_ds = tf.data.Dataset.from_tensor_slices((x_d, y_d)).batch(2)
    dil_inf = InfluenceModel(dil_model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    ek_dil = EkfacIHVP(dil_inf, dil_ds, damping=0.1)
    direct = _direct_per_example_param_grads_tf(dil_model, [dil_conv.kernel, dil_conv.bias], MeanSquaredError(reduction=Reduction.NONE), x_d, y_d)
    q_a = ek_dil.factors.Q_A[0].numpy()
    q_g = ek_dil.factors.Q_G[0].numpy()
    lam_oracle = np.mean(
        [(q_g.T @ np.concatenate([dk.reshape(-1, 3), db[None, :]], axis=0).T @ q_a) ** 2 for dk, db in direct],
        axis=0,
    ).reshape(-1)
    np.testing.assert_allclose(ek_dil.factors.Lambda_corrected[0].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)


def test_shared_layer_called_twice_matches_oracle_tf():
    """A Keras layer called twice in one forward pass must pair calls and match per-example oracle."""
    tf.random.set_seed(55)
    inp = Input(shape=(3,), dtype=tf.float64)
    shared = Dense(3, activation="tanh", use_bias=True, dtype=tf.float64, name="shared_dense")
    out = shared(shared(inp))
    model = tf.keras.Model(inputs=inp, outputs=out)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)

    x = tf.random.normal((8, 3), dtype=tf.float64)
    y = tf.random.normal((8, 3), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(4)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, ds, damping=0.1)
    layer_idx = ekfac.layer_map.layers_info[0].layer_idx
    direct = _direct_per_example_param_grads_tf(model, [shared.kernel, shared.bias], loss_fn, x, y)
    q_a = ekfac.factors.Q_A[layer_idx].numpy()
    q_g = ekfac.factors.Q_G[layer_idx].numpy()
    lam_oracle = np.mean(
        [(q_g.T @ np.concatenate([dk, db[None, :]], axis=0).T @ q_a) ** 2 for dk, db in direct],
        axis=0,
    ).reshape(-1)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[layer_idx].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)


def test_true_fisher_analytic_gaussian_and_categorical_tf():
    """True Fisher must match analytic Gaussian (0.5*sum(sq)) and enumerated Categorical Fisher."""
    from tensorflow.keras.losses import Huber, SparseCategoricalCrossentropy

    tf.random.set_seed(77)
    model_reg = Sequential([Input(shape=(3,), dtype=tf.float64), Dense(2, use_bias=False, dtype=tf.float64)])
    x_reg = tf.random.normal((4000, 3), dtype=tf.float64)
    y_reg = tf.random.normal((4000, 2), dtype=tf.float64)
    ds_reg = tf.data.Dataset.from_tensor_slices((x_reg, y_reg)).batch(500)
    inf_reg = InfluenceModel(model_reg, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    kfac_reg = KfacIHVP(inf_reg, ds_reg, damping=1e-3, fisher_type="true")
    np.testing.assert_allclose(kfac_reg.factors.G[0].numpy(), np.eye(2), atol=0.08)

    tf.random.set_seed(78)
    model_clf = Sequential([Input(shape=(3,), dtype=tf.float64), Dense(3, use_bias=True, dtype=tf.float64)])
    x_base = tf.random.normal((4, 3), dtype=tf.float64)
    x_rep = tf.tile(x_base, [1000, 1])
    y_rep = tf.zeros((4000,), dtype=tf.int32)
    ds_clf = tf.data.Dataset.from_tensor_slices((x_rep, y_rep)).batch(500)
    inf_clf = InfluenceModel(
        model_clf,
        start_layer=0,
        last_layer=-1,
        loss_function=SparseCategoricalCrossentropy(from_logits=True, reduction=Reduction.NONE),
    )
    kfac_clf = KfacIHVP(inf_clf, ds_clf, damping=1e-3, fisher_type="true")
    probs = tf.nn.softmax(model_clf(x_base, training=False), axis=-1).numpy()
    G_exact = np.mean([np.diag(p) - np.outer(p, p) for p in probs], axis=0)
    np.testing.assert_allclose(kfac_clf.factors.G[0].numpy(), G_exact, atol=0.03)

    # Unsupported loss must raise ValueError instead of falling back silently
    inf_huber = InfluenceModel(model_reg, start_layer=0, last_layer=-1, loss_function=Huber(reduction=Reduction.NONE))
    with pytest.raises(ValueError, match="fisher_type='true'"):
        KfacIHVP(inf_huber, ds_reg, fisher_type="true")


def test_ekfac_relative_damping_and_singular_block_tf():
    """Verify default scalar damping, relative 0.1*mean(Lambda_l) damping, and singular-block handling."""
    tf.random.set_seed(88)
    d1 = Dense(2, use_bias=False, dtype=tf.float64)
    d2 = Dense(2, use_bias=False, dtype=tf.float64)
    model = Sequential([Input(shape=(3,), dtype=tf.float64), d1, d2])
    d1.set_weights([d1.get_weights()[0] * 50.0])
    d2.set_weights([d2.get_weights()[0] * 0.05])

    x = tf.random.normal((12, 3), dtype=tf.float64)
    y = tf.random.normal((12, 2), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(4)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))

    ek_default = EkfacIHVP(inf_model, ds)
    assert ek_default.fisher_type == "empirical"
    assert ek_default.damping_mode == "scalar"
    assert ek_default.damping == pytest.approx(1e-4)

    ek_rel = EkfacIHVP(inf_model, ds, damping_mode="relative")
    assert ek_rel.damping == pytest.approx(0.1)
    v = tf.random.normal((2, inf_model.nb_params), dtype=tf.float64)
    out_rel = ek_rel.precondition_gradient(v).numpy()

    for info in ek_rel.layer_map.layers_info:
        idx = info.layer_idx
        lam = ek_rel.factors.Lambda_corrected[idx].numpy()
        expected_lam_l = 0.1 * np.mean(lam)
        assert float(ek_rel.layer_damping[idx].numpy()) == pytest.approx(expected_lam_l, rel=1e-12)
        q_a = ek_rel.factors.Q_A[idx].numpy()
        q_g = ek_rel.factors.Q_G[idx].numpy()
        Q_kron_tf = np.kron(q_a, q_g)
        lam_tf_order = lam.reshape(info.n_out, info.n_in_eff).T.reshape(-1)
        block = Q_kron_tf @ np.diag(lam_tf_order + expected_lam_l) @ Q_kron_tf.T
        v_slice = v[:, info.weight_flat_start:info.weight_flat_end].numpy().T
        np.testing.assert_allclose(
            out_rel[info.weight_flat_start:info.weight_flat_end],
            np.linalg.solve(block, v_slice),
            rtol=1e-10,
            atol=1e-10,
        )

    # Singular zero-curvature block
    d2.set_weights([np.zeros_like(d2.get_weights()[0])])
    ek_zero = EkfacIHVP(inf_model, ds, damping_mode="relative", singular_block_policy="zero")
    out_zero = ek_zero.precondition_gradient(v).numpy()
    assert np.all(np.isfinite(out_zero))
    np.testing.assert_allclose(out_zero[:6], 0.0, atol=1e-12)

    with pytest.raises(ValueError, match="Singular curvature block"):
        EkfacIHVP(inf_model, ds, damping_mode="relative", singular_block_policy="raise")


def test_checkpoint_schema_v1_rejected_tf(tmp_path):
    """Pre-fix schema v1-v3 checkpoints must be rejected; overwrite_factors=True writes v4."""
    import json

    model = _make_simple_mlp(seed=99)
    ds = _make_dataset(n_samples=8, n_features=4, n_outputs=2, seed=99, batch_size=4)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))

    for old_version in (1, 2, 3):
        ckpt_dir = tmp_path / f"old_v{old_version}_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_text(
            json.dumps({"schema_version": old_version, "method": "kfac"}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="schema version"):
            KfacIHVP(inf_model, ds, factors_path=str(ckpt_dir))
        with pytest.raises(ValueError, match="schema version"):
            EkfacIHVP(inf_model, ds, factors_path=str(ckpt_dir))

    v3_dir = tmp_path / "old_v3_ckpt"
    fresh = EkfacIHVP(inf_model, ds, damping=0.1, factors_path=str(v3_dir), overwrite_factors=True)
    reloaded = EkfacIHVP(inf_model, ds, damping=0.1, factors_path=str(v3_dir))
    v = tf.ones((1, inf_model.nb_params), dtype=inf_model.weights[0].dtype)
    np.testing.assert_allclose(
        fresh.precondition_gradient(v).numpy(),
        reloaded.precondition_gradient(v).numpy(),
        atol=0.0,
    )


# ---------------------------------------------------------------------------
# 8. Follow-up correctness & hygiene regression gates (TensorFlow)
# ---------------------------------------------------------------------------


def _direct_weighted_per_example_grads_tf(model, weights, loss_fn, x_all, y_all, sw_all=None):
    """Differentiate the explicitly weighted loss one example at a time (independent oracle)."""
    per_example = []
    for i in range(int(x_all.shape[0])):
        with tf.GradientTape() as tape:
            pred = model(x_all[i:i + 1], training=False)
            if sw_all is not None:
                loss = loss_fn(y_all[i:i + 1], pred, sw_all[i:i + 1])
            else:
                loss = loss_fn(y_all[i:i + 1], pred)
            total = tf.reduce_sum(loss)
        grads = tape.gradient(total, weights)
        per_example.append([
            (g.numpy() if g is not None else np.zeros(tuple(w.shape), dtype=np.float64))
            for g, w in zip(grads, weights)
        ])
    return per_example


def _collect_first_order_scores_tf(calc, train_ds, query_ds):
    """Collect public train-side and query-side influence score matrices of shape (n_query, n_train)."""
    train_rows = []
    for _query_batch, scores_ds in calc.estimate_influence_values_in_batches(query_ds, train_ds):
        per_train = [scores.numpy() for _train_batch, scores in scores_ds]
        train_rows.append(np.concatenate(per_train, axis=1))
    train_mat = np.concatenate(train_rows, axis=0)

    query_rows = []
    for _query_batch, scores_ds in calc.estimate_influence_values_query_batched(query_ds, train_ds):
        per_train = [scores.numpy() for _train_batch, scores in scores_ds]
        query_rows.append(np.concatenate(per_train, axis=1))
    query_mat = np.concatenate(query_rows, axis=0)
    return train_mat, query_mat


def test_masked_curvature_and_public_scoring_oracle_tf():
    """Aligned mask, reversed tokens (diag=64), and flattened-token rejection against independent oracle."""
    from deel.influenciae.influence import FirstOrderInfluenceCalculator

    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    damping = 0.25

    # 1. Aligned token mask on 3-scalar-token sequence: compare diagonal and public train/query scores
    dense = Dense(1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)
    model = Sequential([Input(shape=(3, 1), dtype=tf.float64), dense])
    x_train = tf.constant([[[1.0], [3.0], [5.0]], [[2.0], [4.0], [6.0]]], dtype=tf.float64)
    y_train = tf.zeros((2, 3, 1), dtype=tf.float64)
    sw_train = tf.constant([[1.0, 0.0, 0.0], [1.0, 0.5, 0.0]], dtype=tf.float64)
    x_query = tf.constant([[[1.0], [7.0], [9.0]]], dtype=tf.float64)
    y_query = tf.zeros((1, 3, 1), dtype=tf.float64)
    sw_query = tf.constant([[1.0, 0.0, 0.0]], dtype=tf.float64)

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train, sw_train)).batch(2)
    query_ds = tf.data.Dataset.from_tensor_slices((x_query, y_query, sw_query)).batch(1)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, train_ds, damping=damping)
    direct_train = _direct_weighted_per_example_grads_tf(model, [dense.kernel], loss_fn, x_train, y_train, sw_train)
    direct_query = _direct_weighted_per_example_grads_tf(model, [dense.kernel], loss_fn, x_query, y_query, sw_query)

    g_train_vec = np.array([g[0].reshape(-1) for g in direct_train])
    g_query_vec = np.array([g[0].reshape(-1) for g in direct_query])
    lam_oracle = np.mean(g_train_vec ** 2, axis=0)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[0].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)

    inv_h_oracle = 1.0 / (lam_oracle[0] + damping)
    expected_scores = g_query_vec @ (g_train_vec * inv_h_oracle).T

    calc = FirstOrderInfluenceCalculator(inf_model, train_ds, ekfac, normalize=False)
    train_scores, query_scores = _collect_first_order_scores_tf(calc, train_ds, query_ds)
    np.testing.assert_allclose(train_scores, expected_scores, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(query_scores, expected_scores, rtol=1e-10, atol=1e-10)

    # 2. Reversed tokens after scalar Dense layer: mask=[1, 0] selects token 1 (x=2) -> grad=8, diag=64
    inp_rev = Input(shape=(2, 1), dtype=tf.float64)
    dense_rev = Dense(1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)
    out_rev = tf.keras.layers.Lambda(lambda z: tf.reverse(z, axis=[1]), dtype=tf.float64)(dense_rev(inp_rev))
    rev_model = tf.keras.Model(inputs=inp_rev, outputs=out_rev)

    x_rev = tf.constant([[[1.0], [2.0]]], dtype=tf.float64)
    y_rev = tf.zeros((1, 2, 1), dtype=tf.float64)
    sw_rev = tf.constant([[1.0, 0.0]], dtype=tf.float64)
    rev_ds = tf.data.Dataset.from_tensor_slices((x_rev, y_rev, sw_rev)).batch(1)
    rev_inf = InfluenceModel(rev_model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ek_rev = EkfacIHVP(rev_inf, rev_ds, damping=damping)
    rev_idx = ek_rev.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(ek_rev.factors.Lambda_corrected[rev_idx].numpy(), np.array([64.0]), rtol=1e-10, atol=1e-10)

    direct_rev = _direct_weighted_per_example_grads_tf(rev_model, [dense_rev.kernel], loss_fn, x_rev, y_rev, sw_rev)
    g_rev = np.array([g[0].reshape(-1) for g in direct_rev])
    np.testing.assert_allclose(g_rev, np.array([[8.0]]), atol=1e-12)
    expected_rev_score = (g_rev / (64.0 + damping)) @ g_rev.T

    calc_rev = FirstOrderInfluenceCalculator(rev_inf, rev_ds, ek_rev, normalize=False)
    tr_rev, q_rev = _collect_first_order_scores_tf(calc_rev, rev_ds, rev_ds)
    np.testing.assert_allclose(tr_rev, expected_rev_score, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(q_rev, expected_rev_score, rtol=1e-10, atol=1e-10)

    # 3. Flattened (B*T, D) invocation must be rejected explicitly
    class FlattenedTokenModelTF(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.dense = Dense(1, use_bias=False, dtype=tf.float64)

        def call(self, inputs, training=False):
            _ = training
            shape = tf.shape(inputs)
            flat = tf.reshape(inputs, (shape[0] * shape[1], shape[2]))
            out = self.dense(flat)
            return tf.reshape(out, (shape[0], shape[1], 1))

    flat_model = FlattenedTokenModelTF()
    _ = flat_model(x_rev, training=False)
    flat_inf = InfluenceModel(flat_model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    with pytest.raises(ValueError, match="Flattened token invocations"):
        EkfacIHVP(flat_inf, rev_ds, damping=damping)
    with pytest.raises(ValueError, match="Flattened token invocations"):
        KfacIHVP(flat_inf, rev_ds, damping=damping)


def test_zero_active_weight_block_and_small_eig_stability_tf():
    """All-masked blocks must materialize zero curvature (scalar damping=0.25 -> IHVP=4) and handle relative damping."""
    from deel.influenciae.common.inverse_hessian_vector_product import _safe_inverse_eigenvalues

    dense = Dense(2, use_bias=True, dtype=tf.float64)
    model = Sequential([Input(shape=(2,), dtype=tf.float64), dense])
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    x = tf.random.normal((4, 2), dtype=tf.float64)
    y = tf.random.normal((4, 2), dtype=tf.float64)
    sw_zero = tf.zeros((4,), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y, sw_zero)).batch(2)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    v = tf.eye(inf_model.nb_params, dtype=tf.float64)

    kfac = KfacIHVP(inf_model, ds, damping=0.25)
    assert 0 in kfac.factors.A and 0 in kfac.factors.G
    np.testing.assert_allclose(kfac.factors.A[0].numpy(), np.zeros((3, 3)), atol=1e-12)
    np.testing.assert_allclose(kfac.factors.G[0].numpy(), np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(kfac.precondition_gradient(v).numpy(), 4.0 * np.eye(inf_model.nb_params), atol=1e-12)

    ekfac_scalar = EkfacIHVP(inf_model, ds, damping=0.25, damping_mode="scalar")
    assert 0 in ekfac_scalar.factors.Lambda_corrected
    np.testing.assert_allclose(ekfac_scalar.factors.Lambda_corrected[0].numpy(), np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(
        ekfac_scalar.precondition_gradient(v).numpy(),
        4.0 * np.eye(inf_model.nb_params),
        atol=1e-12,
    )

    # Scalar 0-D sample_weight materializes zero blocks and slices safely
    from deel.influenciae.common.kfac_factors import _slice_batch_leading_axis

    assert _slice_batch_leading_axis(0.0, 1) == 0.0
    scalar_ds = tf.data.Dataset.from_tensors((x, y, tf.constant(0.0, dtype=tf.float64)))
    ek_scalar_zero = EkfacIHVP(inf_model, scalar_ds, damping=0.25, n_ekfac_samples=1)
    np.testing.assert_allclose(ek_scalar_zero.factors.A[0].numpy(), np.zeros((3, 3)), atol=1e-12)
    np.testing.assert_allclose(ek_scalar_zero.factors.G[0].numpy(), np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(ek_scalar_zero.factors.Lambda_corrected[0].numpy(), np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(
        ek_scalar_zero.precondition_gradient(v).numpy(),
        4.0 * np.eye(inf_model.nb_params),
        atol=1e-12,
    )

    ekfac_rel_zero = EkfacIHVP(inf_model, ds, damping_mode="relative", singular_block_policy="zero")
    np.testing.assert_allclose(
        ekfac_rel_zero.precondition_gradient(v).numpy(),
        np.zeros((inf_model.nb_params, inf_model.nb_params)),
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="Singular curvature block"):
        EkfacIHVP(inf_model, ds, damping_mode="relative", singular_block_policy="raise")

    # Tiny numerical noise eigenvalue with damping=0 must not explode
    noisy = tf.constant([1.0, 1e-18], dtype=tf.float64)
    inv_zero = _safe_inverse_eigenvalues(
        noisy, inf_model.backend, layer_idx=0, singular_block_policy="zero", damping_is_zero=True, max_dim=2
    ).numpy()
    np.testing.assert_allclose(inv_zero, np.array([1.0, 0.0]), atol=1e-12)
    with pytest.raises(ValueError, match="Singular curvature block"):
        _safe_inverse_eigenvalues(
            noisy, inf_model.backend, layer_idx=0, singular_block_policy="raise", damping_is_zero=True, max_dim=2
        )

    # Wide float32 layer spectrum (1024 x 512): tolerance must scale with max_dim (linear), not size (quadratic)
    wide_eigs = np.full(1024 * 512, 0.01, dtype=np.float32)
    wide_eigs[0] = 1.0
    wide_eigs[-1] = 1e-7
    inv_wide = _safe_inverse_eigenvalues(
        tf.constant(wide_eigs, dtype=tf.float32),
        inf_model.backend,
        layer_idx=0,
        singular_block_policy="zero",
        damping_is_zero=True,
        max_dim=1024,
    ).numpy()
    np.testing.assert_allclose(inv_wide[0], 1.0, rtol=1e-5)
    np.testing.assert_allclose(inv_wide[1], 100.0, rtol=1e-5)
    assert inv_wide[-1] == 0.0
    with pytest.raises(ValueError, match="Singular curvature block"):
        _safe_inverse_eigenvalues(
            tf.constant(wide_eigs, dtype=tf.float32),
            inf_model.backend,
            layer_idx=0,
            singular_block_policy="raise",
            damping_is_zero=True,
            max_dim=1024,
        )


def test_per_output_2d_weights_and_conv2d_mask_guard_tf():
    """2-D per-output weights must raise on true Fisher / use active indicator on empirical; 2-D mask skips Conv2D."""
    from tensorflow.keras.layers import Conv2D

    tf.random.set_seed(205)
    dense = Dense(2, use_bias=False, dtype=tf.float64)
    model = Sequential([Input(shape=(3,), dtype=tf.float64), dense])
    x = tf.constant([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=tf.float64)
    y = tf.zeros((2, 2), dtype=tf.float64)
    sw_per_out = tf.constant([[1.0, 0.0], [0.0, 0.0]], dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y, sw_per_out)).batch(2)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))

    with pytest.raises(ValueError, match="per-output sample_weight"):
        KfacIHVP(inf_model, ds, damping=0.1, fisher_type="true")

    # Custom elementwise MSE so TF accepts (B, 2) per-output weights cleanly
    def elem_mse(y_true, y_pred, sample_weight=None):
        loss = tf.square(y_pred - y_true)
        if sample_weight is not None:
            loss = loss * tf.cast(sample_weight, loss.dtype)
        return loss

    inf_elem = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=elem_mse)
    kfac_emp = KfacIHVP(inf_elem, ds, damping=0.1, fisher_type="empirical")
    expected_a = np.outer(x[0].numpy(), x[0].numpy())
    np.testing.assert_allclose(kfac_emp.factors.A[0].numpy(), expected_a, atol=1e-12)

    # Conv2D with H'*W' == 4 and a 2-D (B, 4) sequence mask must NOT mask Conv2D spatial activations
    inp_c = Input(shape=(2, 2, 1), dtype=tf.float64)
    conv = Conv2D(1, 1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)
    out_c = tf.keras.layers.Reshape((4, 1), dtype=tf.float64)(conv(inp_c))
    conv_model = tf.keras.Model(inputs=inp_c, outputs=out_c)
    x_img = tf.constant([[[[1.0], [2.0]], [[3.0], [4.0]]]], dtype=tf.float64)
    y_seq = tf.zeros((1, 4, 1), dtype=tf.float64)
    seq_mask = tf.constant([[1.0, 0.0, 0.0, 0.0]], dtype=tf.float64)
    conv_ds = tf.data.Dataset.from_tensor_slices((x_img, y_seq, seq_mask)).batch(1)
    conv_inf = InfluenceModel(conv_model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    kfac_conv = KfacIHVP(conv_inf, conv_ds, damping=0.1, fisher_type="empirical")
    conv_idx = kfac_conv.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(kfac_conv.factors.A[conv_idx].numpy(), np.array([[7.5]]), atol=1e-12)


def test_traced_tf_function_raises_capture_error_vs_zero_grad_tf():
    """Pre-traced @tf.function bypassing layer.call must raise RuntimeError identifying the layer."""
    class TracedModel(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.hidden = Dense(2, use_bias=False, dtype=tf.float64, name="traced_dense")

        @tf.function
        def call(self, inputs, training=False):
            _ = training
            return self.hidden(inputs)

    x = tf.random.normal((4, 3), dtype=tf.float64)
    y = tf.random.normal((4, 2), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(2)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)

    # 1. Pre-traced @tf.function with matching batch shape bypasses layer.call completely
    traced_same = TracedModel()
    _ = traced_same(x[:2], training=False)
    traced_same_inf = InfluenceModel(traced_same, start_layer=0, last_layer=-1, loss_function=loss_fn)
    with pytest.raises(RuntimeError, match="traced_dense.*run_eagerly=True"):
        KfacIHVP(traced_same_inf, ds, damping=0.25)

    # 2. Pre-traced @tf.function with different shape retraces inside graph mode during capture
    traced_retrace = TracedModel()
    _ = traced_retrace(x[:1], training=False)
    traced_retrace_inf = InfluenceModel(traced_retrace, start_layer=0, last_layer=-1, loss_function=loss_fn)
    with pytest.raises(RuntimeError, match="traced_dense.*run_eagerly=True"):
        KfacIHVP(traced_retrace_inf, ds, damping=0.25)

    # Contrast: eager model with observed zero gradient (disconnected/stopped output) succeeds with zero curvature
    class ZeroGradEagerModel(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.hidden = Dense(2, use_bias=False, dtype=tf.float64, name="zero_grad_dense")

        def call(self, inputs, training=False):
            _ = training
            return tf.stop_gradient(self.hidden(inputs))

    eager_zero = ZeroGradEagerModel()
    _ = eager_zero(x[:1], training=False)
    eager_inf = InfluenceModel(eager_zero, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac_zero = KfacIHVP(eager_inf, ds, damping=0.25)
    v = tf.eye(eager_inf.nb_params, dtype=tf.float64)
    np.testing.assert_allclose(
        kfac_zero.precondition_gradient(v).numpy(),
        4.0 * np.eye(eager_inf.nb_params),
        atol=1e-12,
    )


def test_tf_categorical_true_fisher_scale_invariance_axis_ignore_class_and_bce():
    """Verify TF categorical scale-invariance, axis=1 logits, ignore_class, BCE, and EK-FAC true Fisher."""
    from tensorflow.keras.losses import (
        BinaryCrossentropy,
        CategoricalCrossentropy,
        SparseCategoricalCrossentropy,
    )

    # 1. Scale-invariance for CategoricalCrossentropy(from_logits=False): [0.2*w, 0.3*w] has 0 Fisher along w
    tf.random.set_seed(260)
    inp_s = Input(shape=(1,), dtype=tf.float64)
    scale_dense = Dense(1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)
    scaled_probs = tf.keras.layers.Lambda(
        lambda z: z * tf.constant([[0.2, 0.3]], dtype=tf.float64),
        dtype=tf.float64,
    )(scale_dense(inp_s))
    scale_model = tf.keras.Model(inputs=inp_s, outputs=scaled_probs)
    x_s = tf.ones((8, 1), dtype=tf.float64)
    y_s = tf.constant([[1.0, 0.0]] * 8, dtype=tf.float64)
    ds_s = tf.data.Dataset.from_tensor_slices((x_s, y_s)).batch(4)
    inf_s = InfluenceModel(
        scale_model,
        start_layer=0,
        last_layer=-1,
        loss_function=CategoricalCrossentropy(from_logits=False, reduction=Reduction.NONE),
    )
    ek_s = EkfacIHVP(inf_s, ds_s, damping=0.25, fisher_type="true")
    s_idx = ek_s.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(ek_s.factors.G[s_idx].numpy(), np.zeros((1, 1)), atol=1e-12)
    np.testing.assert_allclose(ek_s.factors.Lambda_corrected[s_idx].numpy(), np.zeros((1,)), atol=1e-12)

    # 2. Channels-first axis=1 categorical logits must match enumerated categorical Fisher
    tf.random.set_seed(261)
    inp_ax = Input(shape=(2, 3), dtype=tf.float64)
    ax_dense = Dense(3, use_bias=True, dtype=tf.float64)
    # (B, T=2, C=3) -> transpose to (B, C=3, T=2) so class axis is 1
    out_ax = tf.keras.layers.Permute((2, 1), dtype=tf.float64)(ax_dense(inp_ax))
    ax_model = tf.keras.Model(inputs=inp_ax, outputs=out_ax)

    x_base = tf.random.normal((2, 2, 3), dtype=tf.float64)
    x_rep = tf.tile(x_base, [1000, 1, 1])
    y_rep = tf.one_hot(tf.zeros((2000, 2), dtype=tf.int32), depth=3, axis=1, dtype=tf.float64)
    ds_ax = tf.data.Dataset.from_tensor_slices((x_rep, y_rep)).batch(500)
    inf_ax = InfluenceModel(
        ax_model,
        start_layer=0,
        last_layer=-1,
        loss_function=CategoricalCrossentropy(from_logits=True, axis=1, reduction=Reduction.NONE),
    )
    kfac_ax = KfacIHVP(inf_ax, ds_ax, damping=1e-3, fisher_type="true")
    ax_idx = kfac_ax.layer_map.layers_info[0].layer_idx
    logits_base = ax_dense(x_base).numpy()  # (2, 2, 3)
    probs_base = tf.nn.softmax(logits_base, axis=-1).numpy()
    # K-FAC-expand sums over T=2 positions per example and averages over examples
    G_exact_ax = np.mean(
        [sum(np.diag(p) - np.outer(p, p) for p in sample_probs) for sample_probs in probs_base],
        axis=0,
    )
    np.testing.assert_allclose(kfac_ax.factors.G[ax_idx].numpy(), G_exact_ax, atol=0.06)

    # 3. TF ignore_class (including trailing singleton y_true) on SparseCategoricalCrossentropy
    tf.random.set_seed(262)
    seq_dense = Dense(3, use_bias=True, dtype=tf.float64)
    seq_model = Sequential([Input(shape=(4, 2), dtype=tf.float64), seq_dense])
    x_seq = tf.random.normal((6, 4, 2), dtype=tf.float64)
    x_seq_pad = tf.concat([x_seq[:, :2, :], tf.fill((6, 2, 2), tf.cast(50.0, tf.float64))], axis=1)
    y_prefix = tf.constant([[0, 1], [2, 0], [1, 2], [0, 2], [2, 1], [1, 0]], dtype=tf.int32)
    y_pad = tf.concat([y_prefix, tf.fill((6, 2), -1)], axis=1)
    y_pad_singleton = tf.expand_dims(y_pad, axis=-1)

    seq_prefix_model = Sequential([Input(shape=(2, 2), dtype=tf.float64), Dense(3, use_bias=True, dtype=tf.float64)])
    seq_prefix_model.set_weights(seq_model.get_weights())

    loss_ign = SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1, reduction=Reduction.NONE)
    inf_seq = InfluenceModel(seq_model, start_layer=0, last_layer=-1, loss_function=loss_ign)
    inf_prefix = InfluenceModel(seq_prefix_model, start_layer=0, last_layer=-1, loss_function=loss_ign)

    ds_prefix = tf.data.Dataset.from_tensor_slices((x_seq[:, :2, :], y_prefix)).batch(3)
    ds_pad = tf.data.Dataset.from_tensor_slices((x_seq_pad, y_pad)).batch(3)
    ds_pad_sing = tf.data.Dataset.from_tensor_slices((x_seq_pad, y_pad_singleton)).batch(3)

    ek_prefix = EkfacIHVP(inf_prefix, ds_prefix, damping=0.1, fisher_type="empirical")
    ek_pad = EkfacIHVP(inf_seq, ds_pad, damping=0.1, fisher_type="empirical")
    ek_pad_sing = EkfacIHVP(inf_seq, ds_pad_sing, damping=0.1, fisher_type="empirical")
    for ek_test in (ek_pad, ek_pad_sing):
        np.testing.assert_allclose(ek_test.factors.A[0].numpy(), ek_prefix.factors.A[0].numpy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ek_test.factors.G[0].numpy(), ek_prefix.factors.G[0].numpy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            ek_test.factors.Lambda_corrected[0].numpy(),
            ek_prefix.factors.Lambda_corrected[0].numpy(),
            rtol=1e-10,
            atol=1e-10,
        )

    # Also verify trailing singleton y_true works under fisher_type="true" (padded tokens stay excluded from A and G)
    kfac_true_pad_sing = KfacIHVP(inf_seq, ds_pad_sing, damping=0.1, fisher_type="true")
    np.testing.assert_allclose(
        kfac_true_pad_sing.factors.A[0].numpy(),
        ek_prefix.factors.A[0].numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    # If ignore_class failed to mask the 2 padded positions in true Fisher, trace(G) would be ~2x larger
    probs_pref = tf.nn.softmax(seq_prefix_model(x_seq[:, :2, :], training=False), axis=-1).numpy()
    expected_g_pref = np.mean(
        [sum(np.diag(p) - np.outer(p, p) for p in sp) for sp in probs_pref],
        axis=0,
    )
    assert np.all(np.isfinite(kfac_true_pad_sing.factors.G[0].numpy()))
    assert np.trace(kfac_true_pad_sing.factors.G[0].numpy()) < 3.0 * np.trace(expected_g_pref) + 1.0

    # 4. BinaryCrossentropy (from_logits=True and False) true Fisher + EK-FAC true Fisher
    tf.random.set_seed(263)
    bce_dense = Dense(2, use_bias=True, dtype=tf.float64)
    bce_logits_model = Sequential([Input(shape=(3,), dtype=tf.float64), bce_dense])
    x_b_base = tf.random.normal((4, 3), dtype=tf.float64)
    x_b_rep = tf.tile(x_b_base, [1000, 1])
    y_b_rep = tf.zeros((4000, 2), dtype=tf.float64)
    ds_bce = tf.data.Dataset.from_tensor_slices((x_b_rep, y_b_rep)).batch(500)

    inf_bce_logits = InfluenceModel(
        bce_logits_model,
        start_layer=0,
        last_layer=-1,
        loss_function=BinaryCrossentropy(from_logits=True, reduction=Reduction.NONE),
    )
    kfac_bce_logits = KfacIHVP(inf_bce_logits, ds_bce, damping=1e-3, fisher_type="true")
    p_b = tf.math.sigmoid(bce_logits_model(x_b_base, training=False)).numpy()
    expected_bce_g = np.diag(np.mean(p_b * (1.0 - p_b), axis=0))
    np.testing.assert_allclose(kfac_bce_logits.factors.G[0].numpy(), expected_bce_g, atol=0.03)

    tf.random.set_seed(264)
    bce_probs_model = Sequential([
        Input(shape=(3,), dtype=tf.float64),
        Dense(2, activation="sigmoid", use_bias=True, dtype=tf.float64),
    ])
    bce_probs_model.set_weights(bce_logits_model.get_weights())
    inf_bce_probs = InfluenceModel(
        bce_probs_model,
        start_layer=0,
        last_layer=-1,
        loss_function=BinaryCrossentropy(from_logits=False, reduction=Reduction.NONE),
    )
    kfac_bce_probs = KfacIHVP(inf_bce_probs, ds_bce, damping=1e-3, fisher_type="true")
    np.testing.assert_allclose(kfac_bce_probs.factors.G[0].numpy(), expected_bce_g, atol=0.03)

    # EK-FAC with fisher_type='true' on Gaussian regression
    tf.random.set_seed(265)
    reg_model = Sequential([Input(shape=(2,), dtype=tf.float64), Dense(1, use_bias=False, dtype=tf.float64)])
    x_g = tf.tile(tf.constant([[1.0, 0.0], [0.0, 2.0]], dtype=tf.float64), [4000, 1])
    y_g = tf.zeros((8000, 1), dtype=tf.float64)
    ds_g = tf.data.Dataset.from_tensor_slices((x_g, y_g)).batch(1000)
    inf_g = InfluenceModel(reg_model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    ek_true = EkfacIHVP(inf_g, ds_g, damping=1e-3, fisher_type="true")
    np.testing.assert_allclose(
        np.sort(ek_true.factors.Lambda_corrected[0].numpy()),
        np.array([0.5, 2.0]),
        atol=0.2,
    )


def test_checkpoint_v3_true_fisher_likelihood_validation_tf(tmp_path):
    """Checkpoint v3 must round-trip true Fisher and reject likelihood changes with identical shapes."""
    from tensorflow.keras.losses import BinaryCrossentropy

    tf.random.set_seed(270)
    model = Sequential([Input(shape=(3,), dtype=tf.float64), Dense(2, use_bias=True, dtype=tf.float64)])
    x = tf.random.normal((8, 3), dtype=tf.float64)
    y = tf.zeros((8, 2), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(4)

    inf_gauss = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    ckpt_dir = tmp_path / "true_fisher_gauss_tf"
    ek_saved = EkfacIHVP(inf_gauss, ds, damping=0.1, fisher_type="true", factors_path=str(ckpt_dir))

    ek_loaded = EkfacIHVP(inf_gauss, ds, damping=0.1, fisher_type="true", factors_path=str(ckpt_dir))
    np.testing.assert_allclose(
        ek_saved.factors.Lambda_corrected[0].numpy(),
        ek_loaded.factors.Lambda_corrected[0].numpy(),
        atol=0.0,
    )

    inf_bern = InfluenceModel(
        model,
        start_layer=0,
        last_layer=-1,
        loss_function=BinaryCrossentropy(from_logits=True, reduction=Reduction.NONE),
    )
    with pytest.raises(ValueError, match="true_fisher_loss_config"):
        EkfacIHVP(inf_bern, ds, damping=0.1, fisher_type="true", factors_path=str(ckpt_dir))


def test_exact_n_ekfac_samples_invariance_across_batch_sizes_tf():
    """n_ekfac_samples=1 must produce identical results for batch_size=1, batch_size=2, and partitioned modules."""
    model = _make_simple_mlp_with_bias(seed=280)
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    x = tf.constant(
        [
            [1.0, 0.5, -0.2, 0.3],
            [10.0, -8.0, 6.0, -4.0],
            [-3.0, 2.0, 1.0, -1.0],
            [0.2, -0.4, 0.6, -0.8],
        ],
        dtype=tf.float64,
    )
    y = tf.constant([[1.0, -1.0], [20.0, -15.0], [2.0, 3.0], [-1.0, 0.5]], dtype=tf.float64)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ds_bs1 = tf.data.Dataset.from_tensor_slices((x, y)).batch(1)
    ds_bs2 = tf.data.Dataset.from_tensor_slices((x, y)).batch(2)

    ek_bs1 = EkfacIHVP(inf_model, ds_bs1, damping=0.1, n_ekfac_samples=1)
    ek_bs2 = EkfacIHVP(inf_model, ds_bs2, damping=0.1, n_ekfac_samples=1)
    ek_bs2_mp1 = EkfacIHVP(inf_model, ds_bs2, damping=0.1, n_ekfac_samples=1, module_partition_size=1)

    kfac_full = KfacIHVP(inf_model, ds_bs2, damping=0.1)
    for info in ek_bs1.layer_map.layers_info:
        idx = info.layer_idx
        np.testing.assert_allclose(ek_bs1.factors.A[idx].numpy(), kfac_full.factors.A[idx].numpy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ek_bs2.factors.A[idx].numpy(), kfac_full.factors.A[idx].numpy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            ek_bs1.factors.Lambda_corrected[idx].numpy(),
            ek_bs2.factors.Lambda_corrected[idx].numpy(),
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            ek_bs1.factors.Lambda_corrected[idx].numpy(),
            ek_bs2_mp1.factors.Lambda_corrected[idx].numpy(),
            rtol=1e-10,
            atol=1e-10,
        )

    first_grads = _direct_weighted_per_example_grads_tf(model, inf_model.weights, loss_fn, x[:1], y[:1])[0]
    for pos, info in enumerate(ek_bs1.layer_map.layers_info):
        idx = info.layer_idx
        dk = first_grads[2 * pos]
        db = first_grads[2 * pos + 1]
        m_first = np.concatenate([dk, db[None, :]], axis=0).T
        q_a = ek_bs1.factors.Q_A[idx].numpy()
        q_g = ek_bs1.factors.Q_G[idx].numpy()
        expected_lam = ((q_g.T @ m_first @ q_a) ** 2).reshape(-1)
        np.testing.assert_allclose(
            ek_bs2.factors.Lambda_corrected[idx].numpy(),
            expected_lam,
            rtol=1e-10,
            atol=1e-10,
        )


def test_ekfac_correction_prefix_can_skip_a_fitted_layer_tf():
    class ConditionalModel(tf.keras.Model):
        def __init__(self):
            super().__init__(dtype=tf.float64)
            self.base = Dense(1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)
            self.branch = Dense(1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)

        def call(self, inputs):
            output = self.base(inputs)
            if inputs[0, 0] > 0:
                output = output + self.branch(inputs)
            return output

    model = ConditionalModel()
    inputs = tf.constant([[-1.0], [1.0], [2.0]], dtype=tf.float64)
    model(inputs[1:2])
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    dataset = tf.data.Dataset.from_tensor_slices((inputs, tf.zeros_like(inputs))).batch(1)

    for sample_limit, expected_diagonal in ((1, 0.0), (2, 8.0)):
        ihvp = EkfacIHVP(
            inf_model, dataset, damping=0.25, n_ekfac_samples=sample_limit,
            module_partition_size=1,
        )
        branch_idx = next(info.layer_idx for info in ihvp.layer_map.layers_info if info.layer is model.branch)
        assert branch_idx in ihvp.factors.A
        # G must average over all 3 dataset examples (0 + 4^2 + 8^2) / 3 = 80 / 3, not 80 / 2.
        np.testing.assert_allclose(ihvp.factors.G[branch_idx].numpy(), [[80.0 / 3.0]], rtol=1e-10)
        np.testing.assert_allclose(ihvp.factors.Lambda_corrected[branch_idx].numpy(), [expected_diagonal])
        if sample_limit == 1:
            branch_only = tf.constant([[0.0, 1.0]], dtype=tf.float64)
            np.testing.assert_allclose(ihvp.precondition_gradient(branch_only).numpy(), [[0.0], [4.0]])


def test_tf_true_fisher_sample_weight_broadcast_and_validation_tf():
    """Shared (1, T) masks broadcast cleanly on TF true Fisher; shapes expanding the loss raise ValueError."""
    dense_seq = Dense(1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)
    seq_model = Sequential([Input(shape=(3, 1), dtype=tf.float64), dense_seq])
    x_seq = tf.constant([[[1.0], [3.0], [5.0]], [[2.0], [4.0], [6.0]]], dtype=tf.float64)
    y_seq = tf.zeros_like(x_seq)
    shared_mask = tf.constant([[1.0, 0.0, 0.0]], dtype=tf.float64)
    seq_inf = InfluenceModel(seq_model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    shared_ds = tf.data.Dataset.from_tensors((x_seq, y_seq, shared_mask))
    kfac_shared = KfacIHVP(seq_inf, shared_ds, damping=0.25, fisher_type="true")
    np.testing.assert_allclose(kfac_shared.factors.A[0].numpy(), [[2.5]], atol=1e-12)

    # Higher-rank weights and enlarged dimensions must be rejected instead of expanding the loss
    x_2 = tf.ones((2, 2, 1), dtype=tf.float64)
    y_2 = tf.zeros((2, 2, 1), dtype=tf.float64)
    seq_2 = Sequential([Input(shape=(2, 1), dtype=tf.float64), Dense(1, use_bias=False, kernel_initializer="ones", dtype=tf.float64)])
    inf_2 = InfluenceModel(seq_2, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))

    higher_rank_ds = tf.data.Dataset.from_tensors((x_2, y_2, tf.ones((2, 2, 2, 2), dtype=tf.float64)))
    with pytest.raises(ValueError, match="higher rank"):
        KfacIHVP(inf_2, higher_rank_ds, damping=0.25, fisher_type="true")

    enlarged_dim_ds = tf.data.Dataset.from_tensors((x_2, y_2, tf.ones((2, 2, 4), dtype=tf.float64)))
    with pytest.raises(ValueError, match="incompatible"):
        KfacIHVP(inf_2, enlarged_dim_ds, damping=0.25, fisher_type="true")


def test_tf_factor_dataset_passes():
    model = Sequential([Input(shape=(2,), dtype=tf.float32), Dense(1, use_bias=False, dtype=tf.float32)])
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    ds = tf.data.Dataset.from_tensors((tf.ones((2, 2), dtype=tf.float32), tf.zeros((2, 1), dtype=tf.float32)))

    fitted = KfacIHVP(inf_model, iter(ds), damping=0.25)
    baseline = KfacIHVP(inf_model, ds, damping=0.25)
    assert fitted.cardinality == 1
    probe = tf.eye(inf_model.nb_params)
    np.testing.assert_allclose(fitted.precondition_gradient(probe).numpy(), baseline.precondition_gradient(probe).numpy())

    consumed = 0

    def _gen():
        nonlocal consumed
        consumed += 1
        yield (tf.ones((2, 2), dtype=tf.float32), tf.zeros((2, 1), dtype=tf.float32))

    with pytest.raises(TypeError, match="re-iterable"):
        EkfacIHVP(inf_model, iter(ds), damping=0.25)
    with pytest.raises(TypeError, match="re-iterable"):
        EkfacIHVP(inf_model, _gen(), damping=0.25)
    assert consumed == 0


def test_tf_rejects_low_precision():
    for bad_dtype in (tf.float16, tf.bfloat16):
        low_model = Sequential([Input(shape=(2,), dtype=bad_dtype), Dense(1, use_bias=False, dtype=bad_dtype)])
        low_inf = InfluenceModel(low_model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
        low_ds = tf.data.Dataset.from_tensors((tf.ones((2, 2), dtype=bad_dtype), tf.zeros((2, 1), dtype=bad_dtype)))
        with pytest.raises(ValueError, match="float32 and float64"):
            KfacIHVP(low_inf, low_ds, damping=0.25)
        with pytest.raises(ValueError, match="float32 and float64"):
            EkfacIHVP(low_inf, low_ds, damping=0.25)


def test_ekfac_unequal_block_scales_scalar_and_relative_damping_tf():
    """Verify both scalar and relative damping against dense solves on 50x / 0.05x block scales."""
    tf.random.set_seed(290)
    d1 = Dense(2, use_bias=False, dtype=tf.float64)
    d2 = Dense(2, use_bias=False, dtype=tf.float64)
    model = Sequential([Input(shape=(3,), dtype=tf.float64), d1, d2])
    d1.set_weights([d1.get_weights()[0] * 50.0])
    d2.set_weights([d2.get_weights()[0] * 0.05])

    x = tf.random.normal((10, 3), dtype=tf.float64)
    y = tf.random.normal((10, 2), dtype=tf.float64)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(5)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=MeanSquaredError(reduction=Reduction.NONE))
    v = tf.random.normal((2, inf_model.nb_params), dtype=tf.float64)

    for damping_mode, damping_val in (("scalar", 0.25), ("relative", 0.1)):
        ek = EkfacIHVP(inf_model, ds, damping=damping_val, damping_mode=damping_mode)
        out = ek.precondition_gradient(v).numpy()
        for info in ek.layer_map.layers_info:
            idx = info.layer_idx
            lam = ek.factors.Lambda_corrected[idx].numpy()
            expected_lam_l = damping_val if damping_mode == "scalar" else damping_val * np.mean(lam)
            q_a = ek.factors.Q_A[idx].numpy()
            q_g = ek.factors.Q_G[idx].numpy()
            Q_kron_tf = np.kron(q_a, q_g)
            lam_tf_order = lam.reshape(info.n_out, info.n_in_eff).T.reshape(-1)
            block = Q_kron_tf @ np.diag(lam_tf_order + expected_lam_l) @ Q_kron_tf.T
            v_slice = v[:, info.weight_flat_start:info.weight_flat_end].numpy().T
            np.testing.assert_allclose(
                out[info.weight_flat_start:info.weight_flat_end],
                np.linalg.solve(block, v_slice),
                rtol=1e-10,
                atol=1e-10,
            )
