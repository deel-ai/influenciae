# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Exercise TensorFlow query scoring, including exact zero-norm handling."""
import numpy as np
import pytest
import tensorflow as tf

from deel.influenciae.common import CACHE, EkfacIHVP, ExactIHVP, InfluenceModel, KfacIHVP, QueryBatchingConfig
from deel.influenciae.influence import FirstOrderInfluenceCalculator
from deel.influenciae.utils.nearest_neighbors import LinearNearestNeighbors

pytestmark = pytest.mark.tensorflow


@pytest.mark.parametrize("ihvp_class", [ExactIHVP, KfacIHVP, EkfacIHVP])
@pytest.mark.parametrize("normalize", [False, True])
def test_query_scores_match_train_side(ihvp_class, normalize):
    core = tf.keras.Sequential([
        tf.keras.layers.Input((1,)), tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
    ])
    model = InfluenceModel(core, start_layer=0, loss_function=lambda y, f: tf.square(y - f))
    train = (tf.constant([[2.], [1.], [3.]]), tf.constant([[0.], [1.], [5.]]))
    query = (tf.constant([[1.], [2.]]), tf.zeros((2, 1)))
    ihvp = ihvp_class(model, train_hessian=tf.constant([[2.]])) if ihvp_class is ExactIHVP else ihvp_class(model, [train])
    calculator = FirstOrderInfluenceCalculator(model, [train], ihvp, normalize=normalize)
    expected = calculator._estimate_individual_influence_values_from_batch(train, query)
    queries, stream = next(calculator.stream_influence_values_query_batched(
        [query, query], [train], QueryBatchingConfig(2, 2),
    ))
    assert len(queries) == 2
    chunks = list(stream)
    np.testing.assert_array_equal(tf.concat([batch[0] for batch, _ in chunks], axis=0), train[0])
    np.testing.assert_allclose(tf.concat([scores for _, scores in chunks], axis=1), tf.tile(expected, (2, 1)))
    top = calculator.top_k([query], [train], k=2, preconditioning_mode="query")
    _, scores, samples = next(iter(top))
    np.testing.assert_allclose(scores, tf.sort(expected, axis=1, direction="DESCENDING")[:, :2])
    np.testing.assert_array_equal(samples[0, :, 0], [2., 1.])


def test_ranking_uses_training_processor_and_preserves_structured_samples():
    core = tf.keras.Sequential([
        tf.keras.layers.Input((1,)), tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
    ])
    training = InfluenceModel(
        core, start_layer=0, loss_function=lambda y, f: tf.square(y - f),
        process_batch_for_loss_fn=lambda batch: (batch[0]["x"], batch[1], None),
    )
    evaluation = InfluenceModel(core, start_layer=0, loss_function=lambda y, f: tf.abs(y - f))
    fit = ExactIHVP(training, train_hessian=tf.constant([[2.]]))
    train = ({"x": tf.constant([[2.], [1.]]), "id": tf.constant([101, 102])}, tf.constant([[1.75], [-1.]]))
    queries = [(tf.ones((1, 1)), tf.zeros((1, 1))), (tf.ones((1, 1)), tf.constant([[2.]]))]
    calculator = FirstOrderInfluenceCalculator(evaluation, [train], fit)
    first, second = calculator.top_k(
        queries, [train], k=5, preconditioning_mode="query", query_batching_config=QueryBatchingConfig(2, 2),
    )
    # Query derivatives are +1 and -1; training derivatives are 1 and 4.
    np.testing.assert_allclose(first[1], [[2., 0.5]])
    np.testing.assert_allclose(second[1], [[-0.5, -2.]])
    np.testing.assert_array_equal(first[2]["id"], [[102, 101]])
    np.testing.assert_array_equal(second[2]["id"], [[101, 102]])
    np.testing.assert_array_equal(first[2]["x"], [[[1.], [2.]]])
    assert first[2]["id"].dtype == tf.int32


def test_exact_query_preconditioning_on_sequence_hessian():
    core = tf.keras.Sequential([tf.keras.layers.Input((2, 1)), tf.keras.layers.Dense(1, use_bias=False)])
    model = InfluenceModel(core, start_layer=0, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[[1.], [2.]], [[3.], [4.]]])
    dataset = tf.data.Dataset.from_tensor_slices((x, tf.zeros_like(x))).batch(2)
    ihvp = ExactIHVP(model, dataset)
    # Hessian of mean example loss, each example summing both positions.
    np.testing.assert_allclose(ihvp.precondition_gradient(tf.ones((1, 1))), [[1 / 30]], rtol=1e-6)


def test_nested_query_public_path_matches_tf_dataset_map():
    core = tf.keras.Sequential([
        tf.keras.layers.Input((1,)), tf.keras.layers.Dense(1, kernel_initializer="ones"),
    ])
    model = InfluenceModel(core, start_layer=0, loss_function=lambda y, f: tf.square(y - f))
    x = tf.constant([[1.], [2.], [3.]])
    data = tf.data.Dataset.from_tensor_slices((x, tf.zeros_like(x))).batch(2)
    calculator = FirstOrderInfluenceCalculator(model, data, "ekfac")
    _, train_scores = next(iter(calculator.estimate_influence_values_in_batches(data, data)))
    _, query_scores = next(iter(calculator.estimate_influence_values_in_batches(
        data, data, preconditioning_mode="query",
    )))
    for (train_batch, expected), (query_batch, actual) in zip(train_scores, query_scores):
        np.testing.assert_array_equal(train_batch[0], query_batch[0])
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)


def _scalar_tf_case(normalize=False):
    core = tf.keras.Sequential([
        tf.keras.layers.Input((1,)), tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
    ])
    model = InfluenceModel(core, start_layer=0, loss_function=lambda y, f: tf.square(y - f))
    train = (tf.constant([[2.], [1.], [3.]], dtype=tf.float32), tf.constant([[0.], [1.], [5.]], dtype=tf.float32))
    query = (tf.constant([[1.], [2.]], dtype=tf.float32), tf.zeros((2, 1), dtype=tf.float32))
    ihvp = ExactIHVP(model, train_hessian=tf.constant([[2.]], dtype=tf.float32))
    return FirstOrderInfluenceCalculator(model, [train], ihvp, normalize=normalize), train, query


def test_query_invalid_options_and_unsupported_ihvp():
    calculator, train, query = _scalar_tf_case()
    for method in (
        lambda **kw: calculator.estimate_influence_values_in_batches([query], [train], **kw),
        lambda **kw: calculator.top_k([query], [train], k=2, **kw),
    ):
        with pytest.raises(ValueError, match="Unknown preconditioning_mode"):
            method(preconditioning_mode="invalid")
        with pytest.raises(ValueError, match="preconditioning_mode='query'"):
            method(query_batching_config=QueryBatchingConfig())
        with pytest.raises(TypeError, match="QueryBatchingConfig"):
            method(preconditioning_mode="query", query_batching_config="bad")
        with pytest.raises(ValueError, match="influence_vector_in_cache"):
            method(preconditioning_mode="query", influence_vector_in_cache=CACHE.MEMORY)

    with pytest.raises(ValueError, match="train-vector paths"):
        calculator.estimate_influence_values_in_batches(
            [query], [train], load_influence_vector_path="unused", preconditioning_mode="query",
        )
    with pytest.raises(ValueError, match="train-vector paths"):
        calculator.estimate_influence_values_in_batches(
            [query], [train], save_influence_vector_path="unused", preconditioning_mode="query",
        )
    with pytest.raises(ValueError, match="train-vector paths"):
        calculator.top_k([query], [train], k=2, load_influence_vector_ds_path="unused", preconditioning_mode="query")
    with pytest.raises(ValueError, match="train-vector paths"):
        calculator.top_k([query], [train], k=2, save_influence_vector_ds_path="unused", preconditioning_mode="query")
    with pytest.raises(ValueError, match="nearest_neighbors"):
        calculator.top_k(
            [query], [train], k=2, nearest_neighbors=LinearNearestNeighbors(backend=calculator._backend),
            preconditioning_mode="query",
        )
    with pytest.raises(ValueError, match="one batch"):
        calculator.estimate_influence_values_query_batched([query], [train], QueryBatchingConfig(2))

    # Positional device slot remains intact.
    nested = calculator.estimate_influence_values_in_batches(
        [query], [train], None, None, None, None, "/CPU:0", preconditioning_mode="query",
    )
    _, scores = next(iter(nested))
    assert len(list(scores)) == 1

    seq_core = tf.keras.Sequential([
        tf.keras.layers.Input((1,)),
        tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
        tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
    ])
    seq_model = InfluenceModel(seq_core, start_layer=1, loss_function=lambda y, f: tf.square(y - f))
    train_ds = tf.data.Dataset.from_tensor_slices(train).batch(2)
    for ihvp_name in ("cgd", "lissa"):
        unsupported = FirstOrderInfluenceCalculator(seq_model, train_ds, ihvp_name)
        assert not unsupported.ihvp_calculator.supports_query_preconditioning
        with pytest.raises(ValueError, match="fixed IHVP"):
            unsupported.stream_influence_values_query_batched([query], train_ds)
        with pytest.raises(ValueError, match="fixed IHVP"):
            unsupported.estimate_influence_values_in_batches([query], train_ds, preconditioning_mode="query")
        with pytest.raises(ValueError, match="fixed IHVP"):
            unsupported.top_k([query], train_ds, k=2, preconditioning_mode="query")


def test_exact_ihvp_symmetry_and_compute_hvp():
    core = tf.keras.Sequential([
        tf.keras.layers.Input((2,)),
        tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
    ])
    model = InfluenceModel(core, start_layer=0, loss_function=lambda y, f: tf.square(y - f))
    train = (
        tf.constant([[1.0, 2.0], [3.0, 1.0], [2.0, 4.0]], dtype=tf.float32),
        tf.constant([[0.5], [1.5], [2.5]], dtype=tf.float32),
    )
    query = (tf.constant([[1.0, -1.0]], dtype=tf.float32), tf.zeros((1, 1), dtype=tf.float32))

    nonsym = ExactIHVP(model, train_hessian=tf.constant([[2.0, 1.0], [0.0, 2.0]], dtype=tf.float32))
    assert not nonsym.supports_query_preconditioning
    calc_nonsym = FirstOrderInfluenceCalculator(model, [train], nonsym)
    with pytest.raises(ValueError, match="fixed IHVP"):
        calc_nonsym.stream_influence_values_query_batched([query], [train])

    near_sym_h = tf.constant([[2.0, 0.5], [0.5 + 2e-7, 3.0]], dtype=tf.float32)
    assert float(near_sym_h[0, 1]) != float(near_sym_h[1, 0])
    near_sym = ExactIHVP(model, train_hessian=near_sym_h)
    assert near_sym.supports_query_preconditioning
    calc_near = FirstOrderInfluenceCalculator(model, [train], near_sym)
    _, stream = next(calc_near.stream_influence_values_query_batched([query], [train]))
    assert len(list(stream)) == 1

    train_ds = tf.data.Dataset.from_tensor_slices(train).batch(2)
    ihvp_ds = ExactIHVP(model, train_ds)
    assert ihvp_ds.supports_query_preconditioning
    list(ihvp_ds.compute_hvp(train_ds))
    assert ihvp_ds.hessian is not None
    assert ihvp_ds.supports_query_preconditioning
    calc_ds = FirstOrderInfluenceCalculator(model, train_ds, ihvp_ds)
    _, ds_stream = next(calc_ds.stream_influence_values_query_batched([query], train_ds))
    assert len(list(ds_stream)) == 2


def test_multi_group_top_k_bottom_k_and_dtype():
    calculator, train, q1 = _scalar_tf_case()
    q2 = (tf.constant([[-1.0]], dtype=tf.float32), tf.constant([[0.5]], dtype=tf.float32))
    q3 = (tf.constant([[0.5], [3.0]], dtype=tf.float32), tf.constant([[1.0], [-1.0]], dtype=tf.float32))
    queries = [q1, q2, q3]
    config = QueryBatchingConfig(query_gradient_accumulation_steps=2, score_data_partitions=2)

    top_results = list(calculator.top_k(
        queries, [train], k=2, preconditioning_mode="query", query_batching_config=config,
    ))
    bot_results = list(calculator.bottom_k(
        queries, [train], k=2, preconditioning_mode="query", query_batching_config=config,
    ))
    assert len(top_results) == len(bot_results) == 3

    for query, (top_q, top_scores, top_samples), (bot_q, bot_scores, bot_samples) in zip(
        queries, top_results, bot_results,
    ):
        expected = calculator._estimate_individual_influence_values_from_batch(train, query)
        np.testing.assert_array_equal(top_q[0], query[0])
        np.testing.assert_array_equal(bot_q[0], query[0])

        desc_idx = tf.argsort(expected, axis=1, direction="DESCENDING")[:, :2]
        np.testing.assert_allclose(top_scores, tf.gather(expected, desc_idx, batch_dims=1))
        np.testing.assert_array_equal(top_samples, tf.gather(train[0], desc_idx))

        asc_idx = tf.argsort(expected, axis=1, direction="ASCENDING")[:, :2]
        np.testing.assert_allclose(bot_scores, tf.gather(expected, asc_idx, batch_dims=1))
        np.testing.assert_array_equal(bot_samples, tf.gather(train[0], asc_idx))

    _, scores_f64, samples_f64 = next(iter(calculator.top_k(
        [q1], [train], k=2, d_type=tf.float64, preconditioning_mode="query",
    )))
    assert scores_f64.dtype == tf.float64
    assert samples_f64.dtype == tf.float64


def test_query_save_top_k_and_nested_scores_no_recompute(tmp_path, monkeypatch):
    calculator, train, q1 = _scalar_tf_case()
    q2 = (tf.constant([[-1.0]], dtype=tf.float32), tf.constant([[0.5]], dtype=tf.float32))
    q3 = (tf.constant([[0.5], [3.0]], dtype=tf.float32), tf.constant([[1.0], [-1.0]], dtype=tf.float32))
    queries = [q1, q2, q3]
    expected_by_q = [calculator._estimate_individual_influence_values_from_batch(train, q) for q in queries]

    counts = {"jacobian": 0}
    orig_jacobian = calculator.model.batch_jacobian_tensor

    def count_jacobian(batch):
        counts["jacobian"] += 1
        return orig_jacobian(batch)

    monkeypatch.setattr(calculator.model, "batch_jacobian_tensor", count_jacobian)

    saved_top = calculator.top_k(
        queries, [train], k=2, save_top_k_ds_path=str(tmp_path / "top_k"),
        preconditioning_mode="query", query_batching_config=QueryBatchingConfig(2, 1),
    )
    calls_after_top = counts["jacobian"]
    assert calls_after_top > 0
    for _ in range(2):
        loaded_top = list(saved_top)
        assert len(loaded_top) == 3
        for (_, scores, _), expected in zip(loaded_top, expected_by_q):
            np.testing.assert_allclose(scores, tf.sort(expected, axis=1, direction="DESCENDING")[:, :2])
    assert counts["jacobian"] == calls_after_top

    counts["jacobian"] = 0
    scores_dir = tmp_path / "nested_scores"
    saved_nested = calculator.estimate_influence_values_in_batches(
        [q1, q2], [train], save_influence_value_path=str(scores_dir),
        preconditioning_mode="query", query_batching_config=QueryBatchingConfig(1, 2),
    )
    calls_after_nested = counts["jacobian"]
    assert calls_after_nested > 0
    assert (scores_dir / "batch_000000").exists()
    assert (scores_dir / "batch_000001").exists()
    for _ in range(2):
        loaded_nested = [(q, list(s)) for q, s in saved_nested]
        assert len(loaded_nested) == 2
        for (query_batch, chunks), q_ref, expected in zip(loaded_nested, [q1, q2], expected_by_q[:2]):
            np.testing.assert_array_equal(query_batch[0], q_ref[0])
            np.testing.assert_array_equal(tf.concat([c[0] for c, _ in chunks], axis=0), train[0])
            np.testing.assert_allclose(tf.concat([sc for _, sc in chunks], axis=1), expected)
    assert counts["jacobian"] == calls_after_nested

    # Single query batch can save from one-shot iterators; multiple query batches reject one-shot train_set.
    one_shot_saved = calculator.estimate_influence_values_in_batches(
        iter([q1]), iter([train]), save_influence_value_path=str(tmp_path / "one_shot_ok"),
        preconditioning_mode="query",
    )
    _, one_shot_chunks = next(iter(one_shot_saved))
    np.testing.assert_allclose(next(iter(one_shot_chunks))[1], expected_by_q[0])

    with pytest.raises(TypeError, match="re-iterable"):
        calculator.estimate_influence_values_in_batches(
            [q1, q2], iter([train]), save_influence_value_path=str(tmp_path / "one_shot_fail"),
            preconditioning_mode="query",
        )


def test_nested_targets_partitioned_scoring():
    class _NestedTargetModel(InfluenceModel):
        def batch_jacobian_tensor(self, batch):
            inputs, targets, _ = self.process_batch_for_loss_fn(batch)
            y = targets["y"] if isinstance(targets, dict) else tf.zeros_like(inputs)
            return self.backend.compute_jacobian(self.model, self.weights, self.loss_function, inputs, y)

    core = tf.keras.Sequential([
        tf.keras.layers.Input((1,)), tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones"),
    ])
    train_x = tf.constant([[2.0], [1.0], [3.0]], dtype=tf.float32)
    train_y = tf.constant([[0.0], [1.0], [5.0]], dtype=tf.float32)
    query_x = tf.constant([[1.0], [2.0]], dtype=tf.float32)

    model_dict = _NestedTargetModel(core, start_layer=0, loss_function=lambda y, f: tf.square(y - f))
    ihvp = ExactIHVP(model_dict, train_hessian=tf.constant([[2.0]], dtype=tf.float32))
    calc_dict = FirstOrderInfluenceCalculator(model_dict, [(train_x, {"y": train_y})], ihvp)
    _, stream = next(calc_dict.stream_influence_values_query_batched(
        [(query_x, {"y": tf.zeros_like(query_x)})], [(train_x, {"y": train_y})], QueryBatchingConfig(1, 2),
    ))
    chunks = list(stream)
    assert [int(c[0].shape[0]) for c, _ in chunks] == [2, 1]
    expected = calc_dict._estimate_individual_influence_values_from_batch(
        (train_x, {"y": train_y}), (query_x, {"y": tf.zeros_like(query_x)}),
    )
    np.testing.assert_allclose(tf.concat([sc for _, sc in chunks], axis=1), expected)

    model_none = _NestedTargetModel(
        core, start_layer=0, loss_function=lambda y, f: tf.square(y - f),
        process_batch_for_loss_fn=lambda batch: (batch[0], None, None),
    )
    ihvp_none = ExactIHVP(model_none, train_hessian=tf.constant([[2.0]], dtype=tf.float32))
    calc_none = FirstOrderInfluenceCalculator(model_none, [(train_x,)], ihvp_none)
    _, none_stream = next(calc_none.stream_influence_values_query_batched(
        [(query_x,)], [(train_x,)], QueryBatchingConfig(1, 2),
    ))
    none_chunks = list(none_stream)
    assert [int(c[0].shape[0]) for c, _ in none_chunks] == [2, 1]
