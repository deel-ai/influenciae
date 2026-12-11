# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Integration tests for query-batched influence computation (TensorFlow backend).

The key invariant under test:
  For ExactIHVP, the scores produced by ``estimate_influence_values_query_batched``
  must match those produced by the standard ``estimate_influence_values_in_batches``
  path up to numerical precision.
"""
import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.losses import MeanSquaredError, Reduction

from deel.influenciae.common import InfluenceModel, ExactIHVP, KfacIHVP, EkfacIHVP, CACHE
from deel.influenciae.common import ConjugateGradientDescentIHVP
from deel.influenciae.common.query_batching import QueryBatchingConfig, PreconditioningMode
from deel.influenciae.influence import FirstOrderInfluenceCalculator
from deel.influenciae.utils.sorted_dict import ORDER
from ..utils_test import set_seed_tf


pytestmark = pytest.mark.tensorflow

set_seed = set_seed_tf
_ATOL = 1e-4


def _make_calc(normalize=False):
    """Build a tiny linear regression setup and return the calculator + datasets."""
    set_seed()
    model = Sequential([Input(shape=(3,)), Dense(2, use_bias=False)])
    loss = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=-1, loss_function=loss)

    rng = np.random.default_rng(0)
    x_train = rng.standard_normal((20, 3)).astype(np.float32)
    y_train = rng.standard_normal((20, 2)).astype(np.float32)
    x_test = rng.standard_normal((6, 3)).astype(np.float32)
    y_test = rng.standard_normal((6, 2)).astype(np.float32)

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(5)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(3)

    ihvp = ExactIHVP(influence_model, train_ds)
    calc = FirstOrderInfluenceCalculator(
        influence_model, train_ds, ihvp, normalize=normalize
    )
    return calc, train_ds, test_ds


def _make_factorized_calc(ihvp_cls, normalize=False):
    """Build a small two-layer setup for K-FAC/EK-FAC query-side tests."""
    set_seed()
    model = Sequential([
        Input(shape=(4,), dtype=tf.float32),
        Dense(3, use_bias=False),
        Dense(2, use_bias=False),
    ])
    loss = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss)

    rng = np.random.default_rng(4)
    x_train = rng.standard_normal((24, 4)).astype(np.float32)
    y_train = rng.standard_normal((24, 2)).astype(np.float32)
    x_test = rng.standard_normal((6, 4)).astype(np.float32)
    y_test = rng.standard_normal((6, 2)).astype(np.float32)

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(6)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(3)

    ihvp = ihvp_cls(influence_model, train_ds, damping=1e-3)
    calc = FirstOrderInfluenceCalculator(influence_model, train_ds, ihvp, normalize=normalize)
    return calc, train_ds, test_ds


# ---------------------------------------------------------------------------
# supports_query_preconditioning
# ---------------------------------------------------------------------------

def test_exact_ihvp_supports_query_preconditioning():
    calc, _, _ = _make_calc()
    assert calc.ihvp_calculator.supports_query_preconditioning is True


def test_iterative_ihvp_does_not_support_query_preconditioning():
    set_seed()
    # Two layers are required: IterativeIHVP splits the model at extractor_layer so
    # layers[:extractor_layer_idx] must be non-empty (otherwise the feature extractor
    # is an empty Sequential and Keras raises on the first forward pass).
    model = Sequential([Input(shape=(3,)), Dense(4, use_bias=False), Dense(2, use_bias=False)])
    loss = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss)
    rng = np.random.default_rng(1)
    x_train = rng.standard_normal((10, 3)).astype(np.float32)
    y_train = rng.standard_normal((10, 2)).astype(np.float32)
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(5)
    cgd = ConjugateGradientDescentIHVP(influence_model, -1, train_ds)
    assert cgd.supports_query_preconditioning is False


# ---------------------------------------------------------------------------
# query-batched scores match standard scores (full-rank, no compression)
# ---------------------------------------------------------------------------

def _collect_standard_scores(calc, test_ds, train_ds):
    """Collect all influence scores using the standard train-side path."""
    all_scores = []
    train_batches = [tuple(batch) if isinstance(batch, (list, tuple)) else (batch,) for batch in train_ds]
    for test_batch in test_ds:
        test_tuple = tuple(test_batch) if isinstance(test_batch, (list, tuple)) else (test_batch,)
        preproc = calc._preprocess_samples(test_tuple)
        row_scores = []
        for train_batch in train_batches:
            inf_vect = calc._compute_influence_vector(train_batch)
            scores = calc._estimate_influence_value_from_influence_vector(preproc, inf_vect)
            row_scores.append(scores.numpy())
        all_scores.append(np.concatenate(row_scores, axis=1))
    return np.concatenate(all_scores, axis=0)  # (n_test, n_train)


def _collect_query_batched_scores(calc, test_ds, train_ds, config=None):
    """Collect all influence scores using the query-batched path."""
    all_scores = []
    for query_batch, scores_ds in calc.estimate_influence_values_query_batched(
        test_ds, train_ds, config
    ):
        batch_scores = []
        for _train_batch, scores in scores_ds:
            batch_scores.append(scores.numpy())
        all_scores.append(np.concatenate(batch_scores, axis=1))
    return np.concatenate(all_scores, axis=0)  # (n_test, n_train)


def _collect_public_query_mode_scores(calc, test_ds, train_ds, config=None):
    """Collect full scores through the public QUERY-mode API."""
    all_scores = []
    eval_inf_ds = calc.estimate_influence_values_in_batches(
        test_ds,
        train_ds,
        preconditioning_mode=PreconditioningMode.QUERY,
        query_batching_config=config,
    )
    for _query_batch, scores_ds in eval_inf_ds:
        batch_scores = []
        for _train_batch, scores in scores_ds:
            batch_scores.append(scores.numpy())
        all_scores.append(np.concatenate(batch_scores, axis=1))
    return np.concatenate(all_scores, axis=0)


def _collect_train_inputs(train_ds):
    """Collect the training inputs tensor from a batched dataset."""
    return np.concatenate([batch_x.numpy() for batch_x, _ in train_ds], axis=0)


def _collect_top_k_query_mode(calc, test_ds, train_ds, k, config=None, order=ORDER.DESCENDING):
    """Collect top-k values and samples through the public QUERY-mode API."""
    values = []
    samples = []
    top_k_ds = calc.top_k(
        test_ds,
        train_ds,
        k=k,
        order=order,
        preconditioning_mode=PreconditioningMode.QUERY,
        query_batching_config=config,
    )
    for _query_batch, influence_values, training_samples in top_k_ds:
        values.append(influence_values.numpy())
        samples.append(training_samples.numpy())
    return np.concatenate(values, axis=0), np.concatenate(samples, axis=0)


def test_query_batched_matches_standard_full_rank():
    calc, train_ds, test_ds = _make_calc(normalize=False)
    standard = _collect_standard_scores(calc, test_ds, train_ds)
    query_batched = _collect_query_batched_scores(calc, test_ds, train_ds)
    np.testing.assert_allclose(query_batched, standard, atol=_ATOL)


def test_query_batched_matches_standard_normalized():
    calc, train_ds, test_ds = _make_calc(normalize=True)
    standard = _collect_standard_scores(calc, test_ds, train_ds)
    query_batched = _collect_query_batched_scores(calc, test_ds, train_ds)
    np.testing.assert_allclose(query_batched, standard, atol=_ATOL)


# ---------------------------------------------------------------------------
# Query gradient accumulation steps
# ---------------------------------------------------------------------------

def test_accumulation_steps_match_no_accumulation():
    """Scores should be identical regardless of query_gradient_accumulation_steps."""
    calc, train_ds, test_ds = _make_calc(normalize=False)
    config_1 = QueryBatchingConfig(query_gradient_accumulation_steps=1)
    config_3 = QueryBatchingConfig(query_gradient_accumulation_steps=3)
    scores_1 = _collect_query_batched_scores(calc, test_ds, train_ds, config_1)
    scores_3 = _collect_query_batched_scores(calc, test_ds, train_ds, config_3)
    np.testing.assert_allclose(scores_1, scores_3, atol=_ATOL)


def test_data_partitions_match_unpartitioned_scores():
    """TensorFlow partitioned scoring should match the unpartitioned path."""
    calc, train_ds, test_ds = _make_calc(normalize=False)
    baseline = _collect_query_batched_scores(calc, test_ds, train_ds)
    partitioned = _collect_query_batched_scores(
        calc,
        test_ds,
        train_ds,
        QueryBatchingConfig(score_data_partitions=2),
    )
    np.testing.assert_allclose(partitioned, baseline, atol=_ATOL)


def test_public_query_mode_matches_standard_full_rank():
    calc, train_ds, test_ds = _make_calc(normalize=False)
    standard = _collect_standard_scores(calc, test_ds, train_ds)
    query_mode = _collect_public_query_mode_scores(calc, test_ds, train_ds)
    np.testing.assert_allclose(query_mode, standard, atol=_ATOL)


def test_public_query_mode_matches_standard_normalized():
    calc, train_ds, test_ds = _make_calc(normalize=True)
    standard = _collect_standard_scores(calc, test_ds, train_ds)
    query_mode = _collect_public_query_mode_scores(calc, test_ds, train_ds)
    np.testing.assert_allclose(query_mode, standard, atol=_ATOL)


def test_public_top_k_query_mode_matches_full_matrix():
    calc, train_ds, test_ds = _make_calc(normalize=False)
    full_scores = _collect_standard_scores(calc, test_ds, train_ds)
    train_inputs = _collect_train_inputs(train_ds)

    indices = np.argsort(-full_scores, axis=1)[:, :3]
    expected_values = np.take_along_axis(full_scores, indices, axis=1)
    expected_samples = train_inputs[indices]

    values, samples = _collect_top_k_query_mode(calc, test_ds, train_ds, k=3)
    np.testing.assert_allclose(values, expected_values, atol=_ATOL)
    np.testing.assert_allclose(samples, expected_samples, atol=_ATOL)


def test_public_query_mode_rejects_train_side_vector_args():
    calc, train_ds, test_ds = _make_calc(normalize=False)

    with pytest.raises(ValueError, match="load_influence_vector_path"):
        calc.estimate_influence_values_in_batches(
            test_ds,
            train_ds,
            preconditioning_mode=PreconditioningMode.QUERY,
            load_influence_vector_path="ignored",
        )

    with pytest.raises(ValueError, match="save_influence_vector_path"):
        calc.estimate_influence_values_in_batches(
            test_ds,
            train_ds,
            preconditioning_mode=PreconditioningMode.QUERY,
            save_influence_vector_path="ignored",
        )

    with pytest.raises(ValueError, match="influence_vector_in_cache"):
        calc.estimate_influence_values_in_batches(
            test_ds,
            train_ds,
            preconditioning_mode=PreconditioningMode.QUERY,
            influence_vector_in_cache=CACHE.DISK,
        )

    with pytest.raises(ValueError, match="load_influence_vector_ds_path"):
        calc.top_k(
            test_ds,
            train_ds,
            preconditioning_mode=PreconditioningMode.QUERY,
            load_influence_vector_ds_path="ignored",
        )

    with pytest.raises(ValueError, match="save_influence_vector_ds_path"):
        calc.top_k(
            test_ds,
            train_ds,
            preconditioning_mode=PreconditioningMode.QUERY,
            save_influence_vector_ds_path="ignored",
        )

    with pytest.raises(ValueError, match="influence_vector_in_cache"):
        calc.top_k(
            test_ds,
            train_ds,
            preconditioning_mode=PreconditioningMode.QUERY,
            influence_vector_in_cache=CACHE.NO_CACHE,
        )


# ---------------------------------------------------------------------------
# Low-rank compression does not crash and produces reasonable approximation
# ---------------------------------------------------------------------------

def test_low_rank_compression_runs():
    """Low-rank compression must run without error and return finite scores."""
    calc, train_ds, test_ds = _make_calc(normalize=False)
    config = QueryBatchingConfig(query_gradient_low_rank=2)
    scores = _collect_query_batched_scores(calc, test_ds, train_ds, config)
    assert np.all(np.isfinite(scores)), "Scores contain inf/nan"


def test_low_rank_compression_shape():
    """Output shape must be (n_test, n_train) regardless of rank."""
    calc, train_ds, test_ds = _make_calc(normalize=False)
    config = QueryBatchingConfig(query_gradient_low_rank=1)
    scores = _collect_query_batched_scores(calc, test_ds, train_ds, config)
    assert scores.shape == (6, 20), f"Unexpected shape {scores.shape}"


# ---------------------------------------------------------------------------
# K-FAC / EK-FAC factorized query batching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ihvp_cls", [KfacIHVP, EkfacIHVP])
def test_factorized_query_batching_matches_standard_full_rank(ihvp_cls):
    """Query-batched scores with K-FAC/EK-FAC must match the standard train-side path."""
    calc, train_ds, test_ds = _make_factorized_calc(ihvp_cls, normalize=False)
    standard = _collect_standard_scores(calc, test_ds, train_ds)
    query_batched = _collect_query_batched_scores(calc, test_ds, train_ds)
    np.testing.assert_allclose(query_batched, standard, atol=_ATOL)


@pytest.mark.parametrize("ihvp_cls", [KfacIHVP, EkfacIHVP])
def test_factorized_low_rank_and_partitioning_match_unpartitioned(ihvp_cls):
    """Low-rank + partitioned scoring must match the unpartitioned baseline for K-FAC/EK-FAC."""
    calc, train_ds, test_ds = _make_factorized_calc(ihvp_cls, normalize=False)
    baseline = _collect_query_batched_scores(calc, test_ds, train_ds)
    config = QueryBatchingConfig(
        query_gradient_low_rank=3,
        score_data_partitions=2,
        score_module_partitions=2,
    )
    partitioned = _collect_query_batched_scores(calc, test_ds, train_ds, config)
    # Low-rank compression (rank=3) introduces an approximation error that exceeds
    # the module-level _ATOL; use a per-test tolerance appropriate for the approximation.
    np.testing.assert_allclose(partitioned, baseline, atol=1e-2)


# ---------------------------------------------------------------------------
# Error raised when IHVP does not support preconditioning
# ---------------------------------------------------------------------------

def test_raises_when_ihvp_not_supported():
    set_seed()
    # Two layers are required: same reason as test_iterative_ihvp_does_not_support_query_preconditioning.
    model = Sequential([Input(shape=(3,)), Dense(4, use_bias=False), Dense(2, use_bias=False)])
    loss = MeanSquaredError(reduction=Reduction.NONE)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss)
    rng = np.random.default_rng(2)
    x_train = rng.standard_normal((10, 3)).astype(np.float32)
    y_train = rng.standard_normal((10, 2)).astype(np.float32)
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(5)
    test_ds = tf.data.Dataset.from_tensor_slices(
        (rng.standard_normal((4, 3)).astype(np.float32),
         rng.standard_normal((4, 2)).astype(np.float32))
    ).batch(4)
    cgd = ConjugateGradientDescentIHVP(influence_model, -1, train_ds)
    calc = FirstOrderInfluenceCalculator(influence_model, train_ds, cgd)
    with pytest.raises(ValueError, match="does not support query-side preconditioning"):
        list(calc.estimate_influence_values_query_batched(test_ds, train_ds))


# ---------------------------------------------------------------------------
# QueryBatchingConfig validation
# ---------------------------------------------------------------------------

def test_query_batching_config_validation_accumulation():
    with pytest.raises(ValueError, match="accumulation_steps"):
        QueryBatchingConfig(query_gradient_accumulation_steps=0).validate()


def test_query_batching_config_validation_rank():
    with pytest.raises(ValueError, match="low_rank"):
        QueryBatchingConfig(query_gradient_low_rank=0).validate()


def test_query_batching_config_valid_defaults():
    QueryBatchingConfig().validate()  # should not raise


# ---------------------------------------------------------------------------
# Merge Gates 3 & 4: TF tail batches, SVD dtype, instrumentation, streaming & memory
# ---------------------------------------------------------------------------

def test_tf_tail_batches_with_data_partitions_and_accumulation():
    """Short final training and query batches must work with score_data_partitions > 1 and accumulation > 1."""
    set_seed()
    model = Sequential([
        Input(shape=(4,), dtype=tf.float32),
        Dense(3, use_bias=True, dtype=tf.float32),
        Dense(2, use_bias=True, dtype=tf.float32),
    ])
    loss = MeanSquaredError(reduction=Reduction.NONE)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss)

    rng = np.random.default_rng(12)
    x_train = rng.standard_normal((11, 4)).astype(np.float32)  # batches: 4, 4, 3
    y_train = rng.standard_normal((11, 2)).astype(np.float32)
    x_test = rng.standard_normal((5, 4)).astype(np.float32)    # batches: 2, 2, 1
    y_test = rng.standard_normal((5, 2)).astype(np.float32)

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(4)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(2)

    ihvp = EkfacIHVP(inf_model, train_ds, damping=1e-2)
    calc = FirstOrderInfluenceCalculator(inf_model, train_ds, ihvp, normalize=False)

    standard = _collect_standard_scores(calc, test_ds, train_ds)
    cfg = QueryBatchingConfig(query_gradient_accumulation_steps=2, score_data_partitions=2)
    query_scores = _collect_public_query_mode_scores(calc, test_ds, train_ds, cfg)
    np.testing.assert_allclose(query_scores, standard, atol=1e-4)

    # Verify sample alignment through public API
    seen_train_x = []
    first_query_batch, first_scores_ds = next(iter(
        calc.estimate_influence_values_in_batches(
            test_ds,
            train_ds,
            preconditioning_mode=PreconditioningMode.QUERY,
            query_batching_config=cfg,
        )
    ))
    np.testing.assert_allclose(first_query_batch[0].numpy(), x_test[:2], atol=1e-6)
    for train_batch, _scores in first_scores_ds:
        seen_train_x.append(train_batch[0].numpy())
    np.testing.assert_allclose(np.concatenate(seen_train_x, axis=0), x_train, atol=1e-6)

    # Disk-backed nested storage must also match
    cfg_disk = QueryBatchingConfig(
        query_gradient_accumulation_steps=2,
        score_data_partitions=2,
        nested_score_storage="disk",
    )
    disk_scores = _collect_public_query_mode_scores(calc, test_ds, train_ds, cfg_disk)
    np.testing.assert_allclose(disk_scores, standard, atol=1e-4)


def test_svd_dtype_upcast_and_rank_saturation_tf():
    """query_gradient_svd_dtype must factorize in float64, cast back to float32, and match dense at full rank."""
    calc_exact, train_ds, test_ds = _make_calc(normalize=False)
    dense_exact = _collect_query_batched_scores(calc_exact, test_ds, train_ds)
    cfg_global = QueryBatchingConfig(query_gradient_low_rank=10, query_gradient_svd_dtype=tf.float64)
    lowrank_exact = _collect_query_batched_scores(calc_exact, test_ds, train_ds, cfg_global)
    np.testing.assert_allclose(lowrank_exact, dense_exact, atol=1e-4)

    _, first_scores_ds = next(iter(calc_exact.estimate_influence_values_query_batched(test_ds, train_ds, cfg_global)))
    _, first_score_tensor = next(iter(first_scores_ds))
    assert first_score_tensor.dtype == tf.float32

    calc_ek, train_ds_f, test_ds_f = _make_factorized_calc(EkfacIHVP, normalize=False)
    dense_ek = _collect_query_batched_scores(calc_ek, test_ds_f, train_ds_f)
    cfg_mod = QueryBatchingConfig(query_gradient_low_rank=10, query_gradient_svd_dtype=tf.float64)
    lowrank_ek = _collect_query_batched_scores(calc_ek, test_ds_f, train_ds_f, cfg_mod)
    np.testing.assert_allclose(lowrank_ek, dense_ek, atol=1e-4)

    _, first_scores_ds_m = next(iter(calc_ek.estimate_influence_values_query_batched(test_ds_f, train_ds_f, cfg_mod)))
    _, first_score_tensor_m = next(iter(first_scores_ds_m))
    assert first_score_tensor_m.dtype == tf.float32


def test_single_ihvp_per_query_and_single_train_grad_for_normalized_tf(monkeypatch):
    """Verify 1 IHVP per query batch, gradient reuse across query group, and no double train grad under normalize=True."""
    calc, train_ds, test_ds = _make_factorized_calc(EkfacIHVP, normalize=True)
    standard = _collect_standard_scores(calc, test_ds, train_ds)

    ihvp_flat_calls = 0
    ihvp_mod_calls = 0
    jac_calls = 0

    orig_flat = calc.ihvp_calculator.precondition_gradient
    orig_mod = calc.ihvp_calculator.precondition_gradient_per_module
    orig_jac = calc.model.batch_jacobian_tensor

    def spy_flat(*args, **kwargs):
        nonlocal ihvp_flat_calls
        ihvp_flat_calls += 1
        return orig_flat(*args, **kwargs)

    def spy_mod(*args, **kwargs):
        nonlocal ihvp_mod_calls
        ihvp_mod_calls += 1
        return orig_mod(*args, **kwargs)

    def spy_jac(*args, **kwargs):
        nonlocal jac_calls
        jac_calls += 1
        return orig_jac(*args, **kwargs)

    monkeypatch.setattr(calc.ihvp_calculator, "precondition_gradient", spy_flat)
    monkeypatch.setattr(calc.ihvp_calculator, "precondition_gradient_per_module", spy_mod)
    monkeypatch.setattr(calc.model, "batch_jacobian_tensor", spy_jac)

    cfg = QueryBatchingConfig(query_gradient_low_rank=10, query_gradient_accumulation_steps=2)
    streamed_scores = []
    for _q_batches, _t_batch, s in calc.stream_influence_values_query_batched(test_ds, train_ds, cfg):
        streamed_scores.append(s.numpy())
    full_streamed = np.concatenate(streamed_scores, axis=1)
    np.testing.assert_allclose(full_streamed, standard, atol=1e-4)

    assert ihvp_flat_calls == 0
    assert ihvp_mod_calls == 2
    assert jac_calls == 2 + 4


def test_module_partitioning_avoids_full_jacobian_allocation_tf(monkeypatch):
    """score_module_partitions > 1 must call compute_jacobian on weight subsets."""
    calc, train_ds, test_ds = _make_factorized_calc(EkfacIHVP, normalize=True)
    baseline = _collect_query_batched_scores(calc, test_ds, train_ds)

    subset_weight_counts = []
    orig_compute_jac = calc._backend.compute_jacobian

    def spy_compute_jac(model, weights, *args, **kwargs):
        subset_weight_counts.append(len(weights))
        return orig_compute_jac(model, weights, *args, **kwargs)

    monkeypatch.setattr(calc._backend, "compute_jacobian", spy_compute_jac)

    cfg = QueryBatchingConfig(query_gradient_low_rank=10, score_module_partitions=2)
    scores = _collect_query_batched_scores(calc, test_ds, train_ds, cfg)
    np.testing.assert_allclose(scores, baseline, atol=1e-4)

    total_watched = len(calc.model.weights)
    train_subset_calls = [c for c in subset_weight_counts if c < total_watched]
    assert len(train_subset_calls) == 2 * 4 * 2


def test_top_k_both_orders_and_streaming_memory_bound_tf():
    """Top-k must match full sorting for both DESCENDING and ASCENDING; streaming peak RAM must stay flat."""
    import tracemalloc

    calc, train_ds, test_ds = _make_factorized_calc(KfacIHVP, normalize=False)
    full_scores = _collect_standard_scores(calc, test_ds, train_ds)
    train_inputs = _collect_train_inputs(train_ds)

    for order in (ORDER.DESCENDING, ORDER.ASCENDING):
        if order == ORDER.DESCENDING:
            indices = np.argsort(-full_scores, axis=1)[:, :3]
        else:
            indices = np.argsort(full_scores, axis=1)[:, :3]
        expected_vals = np.take_along_axis(full_scores, indices, axis=1)
        expected_samples = train_inputs[indices]

        vals, samples = _collect_top_k_query_mode(
            calc,
            test_ds,
            train_ds,
            k=3,
            config=QueryBatchingConfig(query_gradient_accumulation_steps=2),
            order=order,
        )
        np.testing.assert_allclose(vals, expected_vals, atol=1e-4)
        np.testing.assert_allclose(samples, expected_samples, atol=1e-4)

    # Streaming must retain at most one training batch at a time (flat memory as batches grow)
    import gc

    def _make_stream_train_ds(n_batches: int):
        rng = np.random.default_rng(99)

        def _gen():
            for _ in range(n_batches):
                yield (
                    tf.constant(rng.standard_normal((4, 4)).astype(np.float32)),
                    tf.constant(rng.standard_normal((4, 2)).astype(np.float32)),
                )

        return tf.data.Dataset.from_generator(
            _gen,
            output_signature=(
                tf.TensorSpec(shape=(None, 4), dtype=tf.float32),
                tf.TensorSpec(shape=(None, 2), dtype=tf.float32),
            ),
        )

    def _measure_stream_peak(n_batches: int) -> int:
        ds = _make_stream_train_ds(n_batches)
        gc.collect()
        tracemalloc.start()
        try:
            count = 0
            for _qb, _tb, _s in calc.stream_influence_values_query_batched(test_ds, ds):
                count += 1
            assert count == 2 * n_batches
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak

    _measure_stream_peak(2)  # warmup
    peak_small = _measure_stream_peak(5)
    peak_large = _measure_stream_peak(25)
    # 5x more training batches must stay well below linear growth (within GC noise floor)
    assert peak_large < max(peak_small * 2.5, peak_small + 1024 * 1024)


# ---------------------------------------------------------------------------
# Tier 1 regression tests: RelatIF normalization, disk retry, SVD dtype spy
# ---------------------------------------------------------------------------

def test_relatif_normalization_tiny_and_zero_gradients_tf(monkeypatch):
    """Train-side, dense query-side, and module-partitioned query-side must agree on tiny and zero grads."""
    calc, _, _ = _make_factorized_calc(EkfacIHVP, normalize=True)

    rng = np.random.default_rng(123)
    x_normal_0 = rng.standard_normal((1, 4)).astype(np.float32)
    y_normal_0 = rng.standard_normal((1, 2)).astype(np.float32)
    x_tiny = (np.array([[1.0, -0.5, 0.25, -0.75]], dtype=np.float32) * np.float32(1e-15))
    y_tiny = np.array([[1.0, -1.0]], dtype=np.float32)
    x_zero = np.zeros((1, 4), dtype=np.float32)
    y_zero = np.zeros((1, 2), dtype=np.float32)
    x_normal_1 = rng.standard_normal((1, 4)).astype(np.float32)
    y_normal_1 = rng.standard_normal((1, 2)).astype(np.float32)

    x_special = np.concatenate([x_normal_0, x_tiny, x_zero, x_normal_1], axis=0)
    y_special = np.concatenate([y_normal_0, y_tiny, y_zero, y_normal_1], axis=0)
    special_train_ds = tf.data.Dataset.from_tensor_slices((x_special, y_special)).batch(4)

    x_test = rng.standard_normal((4, 4)).astype(np.float32)
    y_test = rng.standard_normal((4, 2)).astype(np.float32)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(2)

    # Confirm sample 1 truly has 0 < ||H^{-1} g|| < 1e-12 and sample 2 has exact 0 norm.
    raw_ihvp = calc.ihvp_calculator._compute_ihvp_single_batch(
        (tf.constant(x_special), tf.constant(y_special))
    )
    raw_norms = tf.norm(raw_ihvp, axis=0).numpy()
    assert 0.0 < raw_norms[1] < 1e-12
    assert raw_norms[2] == 0.0

    standard = _collect_standard_scores(calc, test_ds, special_train_ds)

    # Dense query-side: check agreement and no repeated differentiation
    jac_calls = 0
    orig_jac = calc.model.batch_jacobian_tensor

    def spy_jac(*args, **kwargs):
        nonlocal jac_calls
        jac_calls += 1
        return orig_jac(*args, **kwargs)

    monkeypatch.setattr(calc.model, "batch_jacobian_tensor", spy_jac)
    cfg_dense = QueryBatchingConfig(query_gradient_accumulation_steps=2)
    dense_query = _collect_query_batched_scores(calc, test_ds, special_train_ds, cfg_dense)
    assert jac_calls == 2 + 1  # 2 query batches + 1 train batch (reused for norm)
    monkeypatch.setattr(calc.model, "batch_jacobian_tensor", orig_jac)

    # Module-partitioned query-side: check agreement and no repeated differentiation
    subset_calls = []
    orig_compute_jac = calc._backend.compute_jacobian

    def spy_compute_jac(model, weights, *args, **kwargs):
        subset_calls.append(len(weights))
        return orig_compute_jac(model, weights, *args, **kwargs)

    monkeypatch.setattr(calc._backend, "compute_jacobian", spy_compute_jac)
    cfg_part = QueryBatchingConfig(
        query_gradient_low_rank=10,
        query_gradient_accumulation_steps=2,
        score_module_partitions=2,
    )
    partitioned_query = _collect_query_batched_scores(calc, test_ds, special_train_ds, cfg_part)
    total_watched = len(calc.model.weights)
    assert len([c for c in subset_calls if c < total_watched]) == 1 * 2  # 1 train batch * 2 partitions

    for mat in (standard, dense_query, partitioned_query):
        assert np.all(np.isfinite(mat))
        np.testing.assert_array_equal(mat[:, 2], 0.0)
        assert np.max(np.abs(mat[:, 1])) > 1e-2

    np.testing.assert_allclose(dense_query, standard, atol=_ATOL, rtol=1e-4)
    np.testing.assert_allclose(partitioned_query, standard, atol=_ATOL, rtol=1e-4)

    # Also verify the non-per-module precondition_gradient norm branch via ExactIHVP
    calc_exact, _, _ = _make_calc(normalize=True)
    x_sp_ex = np.concatenate([
        rng.standard_normal((1, 3)).astype(np.float32),
        np.array([[1.0, -0.5, 0.25]], dtype=np.float32) * np.float32(1e-15),
        np.zeros((1, 3), dtype=np.float32),
    ], axis=0)
    y_sp_ex = np.concatenate([
        rng.standard_normal((1, 2)).astype(np.float32),
        np.array([[1.0, -1.0]], dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32),
    ], axis=0)
    sp_ex_ds = tf.data.Dataset.from_tensor_slices((x_sp_ex, y_sp_ex)).batch(3)
    test_ex_ds = tf.data.Dataset.from_tensor_slices((
        rng.standard_normal((4, 3)).astype(np.float32),
        rng.standard_normal((4, 2)).astype(np.float32),
    )).batch(2)

    raw_ex_norms = tf.norm(
        calc_exact.ihvp_calculator._compute_ihvp_single_batch((tf.constant(x_sp_ex), tf.constant(y_sp_ex))),
        axis=0,
    ).numpy()
    assert 0.0 < raw_ex_norms[1] < 1e-12
    assert raw_ex_norms[2] == 0.0

    std_ex = _collect_standard_scores(calc_exact, test_ex_ds, sp_ex_ds)
    qry_ex = _collect_query_batched_scores(calc_exact, test_ex_ds, sp_ex_ds)
    assert np.all(np.isfinite(std_ex))
    assert np.all(np.isfinite(qry_ex))
    np.testing.assert_array_equal(std_ex[:, 2], 0.0)
    np.testing.assert_array_equal(qry_ex[:, 2], 0.0)
    assert np.max(np.abs(std_ex[:, 1])) > 1e-2
    np.testing.assert_allclose(qry_ex, std_ex, atol=_ATOL, rtol=1e-4)


def test_grouped_score_backing_disk_retry_after_failure_tf(tmp_path):
    """Disk-backed _GroupedScoreBacking must clean up failed temp files and replay cleanly on retry."""
    calc, full_train_ds, test_ds = _make_factorized_calc(EkfacIHVP, normalize=False)
    train_batches = list(full_train_ds.take(2))
    assert len(train_batches) == 2

    clean_train_ds = full_train_ds.take(2)
    standard = _collect_standard_scores(calc, test_ds, clean_train_ds)

    class _FlakyTrainDataset:
        def __init__(self, batches, element_spec):
            self._batches = batches
            self.element_spec = element_spec
            self.attempts = 0

        def __iter__(self):
            self.attempts += 1
            yield self._batches[0]
            if self.attempts == 1:
                raise RuntimeError("simulated mid-scan failure")
            yield self._batches[1]

    flaky_train_ds = _FlakyTrainDataset(train_batches, full_train_ds.element_spec)
    cfg = QueryBatchingConfig(
        query_gradient_accumulation_steps=2,
        nested_score_storage="disk",
        score_storage_dir=str(tmp_path),
    )

    views = list(calc.estimate_influence_values_query_batched(test_ds, flaky_train_ds, cfg))
    assert len(views) == 2
    assert flaky_train_ds.attempts == 0

    # First attempt fails after writing batch 0 -> temp artifacts must be removed
    with pytest.raises((RuntimeError, tf.errors.UnknownError), match="simulated mid-scan failure"):
        list(views[0][1])
    assert flaky_train_ds.attempts == 1
    assert list(tmp_path.iterdir()) == []

    # Second attempt succeeds and populates disk backing; second view replays without rescanning
    view0_entries = list(views[0][1])
    view1_entries = list(views[1][1])
    assert flaky_train_ds.attempts == 2
    assert len(view0_entries) == 2
    assert len(view1_entries) == 2

    for batch_idx, (expected_x, expected_y) in enumerate(train_batches):
        for view_entries in (view0_entries, view1_entries):
            got_batch, _ = view_entries[batch_idx]
            np.testing.assert_allclose(got_batch[0].numpy(), expected_x.numpy(), atol=1e-6)
            np.testing.assert_allclose(got_batch[1].numpy(), expected_y.numpy(), atol=1e-6)

    view0_scores = np.concatenate([s.numpy() for _, s in view0_entries], axis=1)
    view1_scores = np.concatenate([s.numpy() for _, s in view1_entries], axis=1)
    np.testing.assert_allclose(np.concatenate([view0_scores, view1_scores], axis=0), standard, atol=_ATOL)

    temp_dirs = list(tmp_path.iterdir())
    assert len(temp_dirs) == 1
    assert len(list(temp_dirs[0].glob("*.npz"))) == 2


def test_svd_lowrank_input_dtype_spy_tf(monkeypatch):
    """backend.svd_lowrank must receive query_gradient_svd_dtype while scores return to float32."""
    # Global low-rank compression (ExactIHVP)
    calc_exact, train_ds, test_ds = _make_calc(normalize=False)
    global_input_dtypes = []
    orig_global_svd = calc_exact._backend.svd_lowrank

    def spy_global_svd(matrix, rank):
        global_input_dtypes.append(matrix.dtype)
        return orig_global_svd(matrix, rank)

    monkeypatch.setattr(calc_exact._backend, "svd_lowrank", spy_global_svd)
    cfg_global = QueryBatchingConfig(query_gradient_low_rank=2, query_gradient_svd_dtype=tf.float64)
    global_score_dtypes = []
    for _qb, scores_ds in calc_exact.estimate_influence_values_query_batched(test_ds, train_ds, cfg_global):
        for _tb, scores in scores_ds:
            global_score_dtypes.append(scores.dtype)

    assert len(global_input_dtypes) == 2
    assert all(dtype == tf.float64 for dtype in global_input_dtypes)
    assert len(global_score_dtypes) > 0
    assert all(dtype == tf.float32 for dtype in global_score_dtypes)

    # Per-module low-rank compression (EkfacIHVP)
    calc_ek, train_ds_f, test_ds_f = _make_factorized_calc(EkfacIHVP, normalize=False)
    module_input_dtypes = []
    orig_module_svd = calc_ek._backend.svd_lowrank

    def spy_module_svd(matrix, rank):
        module_input_dtypes.append(matrix.dtype)
        return orig_module_svd(matrix, rank)

    monkeypatch.setattr(calc_ek._backend, "svd_lowrank", spy_module_svd)
    cfg_mod = QueryBatchingConfig(query_gradient_low_rank=2, query_gradient_svd_dtype=tf.float64)
    module_score_dtypes = []
    for _qb, scores_ds in calc_ek.estimate_influence_values_query_batched(test_ds_f, train_ds_f, cfg_mod):
        for _tb, scores in scores_ds:
            module_score_dtypes.append(scores.dtype)

    assert len(module_input_dtypes) == 6 * 2  # 6 query samples * 2 layers
    assert all(dtype == tf.float64 for dtype in module_input_dtypes)
    assert len(module_score_dtypes) > 0
    assert all(dtype == tf.float32 for dtype in module_score_dtypes)
