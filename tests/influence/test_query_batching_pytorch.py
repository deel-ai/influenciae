# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Exercise the dense grouped score producer and its first-order consumers."""
import pytest
import torch

from deel.influenciae.common import CACHE, EkfacIHVP, ExactIHVP, InfluenceModel, KfacIHVP, QueryBatchingConfig
from deel.influenciae.influence import FirstOrderInfluenceCalculator
from deel.influenciae.utils.nearest_neighbors import LinearNearestNeighbors

pytestmark = pytest.mark.pytorch


def _case(ihvp_class, normalize):
    dense = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.fill_(1)
    model = InfluenceModel(dense, start_layer=0, loss_function=torch.nn.MSELoss(reduction="none"))
    train = (torch.tensor([[2.], [1.], [3.]], dtype=torch.float64), torch.tensor([[0.], [1.], [5.]], dtype=torch.float64))
    query = (torch.tensor([[1.], [2.]], dtype=torch.float64), torch.zeros((2, 1), dtype=torch.float64))
    fit = ihvp_class(model, train_hessian=torch.tensor([[2.]], dtype=torch.float64)) if ihvp_class is ExactIHVP else (
        ihvp_class(model, [train])
    )
    return FirstOrderInfluenceCalculator(model, [train], fit, normalize=normalize), train, query


@pytest.mark.parametrize("ihvp_class", [ExactIHVP, KfacIHVP, EkfacIHVP])
@pytest.mark.parametrize("normalize", [False, True])
def test_query_scores_match_train_side(ihvp_class, normalize):
    calculator, train, query = _case(ihvp_class, normalize)
    # Compare by sample identity; the dataset is allowed to change order between iterations.
    reordered = tuple(part[[2, 0, 1]] for part in train)
    expected = calculator._estimate_individual_influence_values_from_batch(reordered, query)
    groups = calculator.stream_influence_values_query_batched(
        [query, query], [reordered], QueryBatchingConfig(2, 2),
    )
    queries, stream = next(groups)
    assert len(queries) == 2
    pairings = list(stream)
    assert [len(batch[0]) for batch, _ in pairings] == [2, 1]
    torch.testing.assert_close(torch.cat([batch[0] for batch, _ in pairings]), reordered[0])
    torch.testing.assert_close(torch.cat([scores for _, scores in pairings], dim=1), expected.repeat(2, 1))
    with pytest.raises(StopIteration):
        next(groups)
    _, descending, samples = next(iter(calculator.top_k(
        [query], [train], k=2, preconditioning_mode="query", query_batching_config=QueryBatchingConfig(1, 2),
    )))
    _, ascending, _ = next(iter(calculator.bottom_k([query], [train], k=2, preconditioning_mode="query")))
    torch.testing.assert_close(descending, expected.sort(dim=1, descending=True).values[:, :2])
    torch.testing.assert_close(ascending, expected.sort(dim=1).values[:, :2])
    torch.testing.assert_close(samples[0, :, 0], torch.tensor([2., 1.], dtype=train[0].dtype))


@pytest.mark.parametrize("ihvp_class", [ExactIHVP, KfacIHVP, EkfacIHVP])
def test_query_uses_training_loss_for_training_gradients(ihvp_class):
    dense = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        dense.weight.fill_(1)
    training = InfluenceModel(dense, start_layer=0, loss_function=torch.nn.MSELoss(reduction="none"))
    evaluation = InfluenceModel(dense, start_layer=0, loss_function=torch.nn.L1Loss(reduction="none"))
    train = (torch.tensor([[2.], [1.]]), torch.tensor([[1.75], [-1.]]))
    query = (torch.ones(1, 1), torch.zeros(1, 1))
    calculator = FirstOrderInfluenceCalculator(evaluation, [train], ihvp_class(training, [train]))
    # MSE gives training derivatives [1, 4], whereas L1 would reverse the ranking with [2, 1].
    expected = calculator._estimate_individual_influence_values_from_batch(train, query)
    _, stream = next(calculator.stream_influence_values_query_batched([query], [train]))
    _, scores = next(stream)
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(scores[:, 1], 4 * scores[:, 0])
    assert scores[0, 0] > 0


def test_query_counts_options_and_one_shot(monkeypatch):
    calculator, train, query = _case(ExactIHVP, True)
    counts = {"jacobian": 0, "train_apply": 0, "query_apply": 0}
    jacobian = calculator.model.batch_jacobian_tensor
    train_apply = calculator.ihvp_calculator.precondition_gradient
    query_apply = calculator.ihvp_calculator.precondition_query_gradient

    def count_jacobian(batch):
        counts["jacobian"] += 1
        return jacobian(batch)

    def count_train_apply(grads):
        counts["train_apply"] += 1
        return train_apply(grads)

    def count_query_apply(grads):
        counts["query_apply"] += 1
        return query_apply(grads)

    monkeypatch.setattr(calculator.model, "batch_jacobian_tensor", count_jacobian)
    monkeypatch.setattr(calculator.ihvp_calculator, "precondition_gradient", count_train_apply)
    monkeypatch.setattr(calculator.ihvp_calculator, "precondition_query_gradient", count_query_apply)
    groups = calculator.stream_influence_values_query_batched(
        [query, query, query], iter([train]), QueryBatchingConfig(2, 2),
    )
    _, scores = next(groups)
    assert len(list(scores)) == 2
    assert counts == {"jacobian": 4, "train_apply": 2, "query_apply": 2}
    with pytest.raises(TypeError, match="re-iterable"):
        next(groups)
    with pytest.raises(ValueError, match="one batch"):
        calculator.estimate_influence_values_query_batched([query], [train], QueryBatchingConfig(2))
    with pytest.raises(ValueError, match="influence_vector_in_cache"):
        calculator.top_k([query], [train], preconditioning_mode="query", influence_vector_in_cache=CACHE.MEMORY)
    nested = calculator.estimate_influence_values_in_batches(
        [query], [train], None, None, None, None, "cpu", preconditioning_mode="query",
    )
    _, scores = next(iter(nested))
    assert len(list(scores)) == 1


def test_query_invalid_options_and_unsupported_ihvp():
    calculator, train, query = _case(ExactIHVP, False)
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

    seq_core = torch.nn.Sequential(
        torch.nn.Linear(1, 1, bias=False, dtype=torch.float32),
        torch.nn.Linear(1, 1, bias=False, dtype=torch.float32),
    )
    seq_model = InfluenceModel(seq_core, start_layer=1, loss_function=torch.nn.MSELoss(reduction="none"))
    train_f32 = tuple(t.to(torch.float32) for t in train)
    query_f32 = tuple(t.to(torch.float32) for t in query)
    for ihvp_name in ("cgd", "lissa"):
        unsupported = FirstOrderInfluenceCalculator(seq_model, [train_f32], ihvp_name)
        assert not unsupported.ihvp_calculator.supports_query_preconditioning
        with pytest.raises(ValueError, match="fixed IHVP"):
            unsupported.stream_influence_values_query_batched([query_f32], [train_f32])
        with pytest.raises(ValueError, match="fixed IHVP"):
            unsupported.estimate_influence_values_in_batches([query_f32], [train_f32], preconditioning_mode="query")
        with pytest.raises(ValueError, match="fixed IHVP"):
            unsupported.top_k([query_f32], [train_f32], k=2, preconditioning_mode="query")


def test_exact_ihvp_symmetry_and_compute_hvp():
    dense = torch.nn.Linear(2, 1, bias=False, dtype=torch.float32)
    with torch.no_grad():
        dense.weight.fill_(1.0)
    model = InfluenceModel(dense, start_layer=0, loss_function=torch.nn.MSELoss(reduction="none"))
    train = (
        torch.tensor([[1.0, 2.0], [3.0, 1.0], [2.0, 4.0]], dtype=torch.float32),
        torch.tensor([[0.5], [1.5], [2.5]], dtype=torch.float32),
    )
    query = (torch.tensor([[1.0, -1.0]], dtype=torch.float32), torch.zeros((1, 1), dtype=torch.float32))

    nonsym = ExactIHVP(model, train_hessian=torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32))
    assert not nonsym.supports_query_preconditioning
    calc_nonsym = FirstOrderInfluenceCalculator(model, [train], nonsym)
    with pytest.raises(ValueError, match="fixed IHVP"):
        calc_nonsym.stream_influence_values_query_batched([query], [train])

    near_sym_h = torch.tensor([[2.0, 0.5], [0.5 + 2e-7, 3.0]], dtype=torch.float32)
    assert float(near_sym_h[0, 1]) != float(near_sym_h[1, 0])
    near_sym = ExactIHVP(model, train_hessian=near_sym_h)
    assert near_sym.supports_query_preconditioning
    calc_near = FirstOrderInfluenceCalculator(model, [train], near_sym)
    _, stream = next(calc_near.stream_influence_values_query_batched([query], [train]))
    assert len(list(stream)) == 1

    ihvp_ds = ExactIHVP(model, [train])
    assert ihvp_ds.supports_query_preconditioning
    list(ihvp_ds.compute_hvp([train]))
    assert ihvp_ds.hessian is not None
    assert ihvp_ds.supports_query_preconditioning
    calc_ds = FirstOrderInfluenceCalculator(model, [train], ihvp_ds)
    _, ds_stream = next(calc_ds.stream_influence_values_query_batched([query], [train]))
    assert len(list(ds_stream)) == 1


@pytest.mark.parametrize("normalize", [False, True])
def test_query_uses_adjoint_of_nearly_symmetric_exact_inverse(normalize):
    dense = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.zero_()
    model = InfluenceModel(dense, start_layer=0, loss_function=torch.nn.MSELoss(reduction="none"))
    target = torch.tensor([[-0.5]], dtype=torch.float64)
    # These inputs yield the training and query gradient rows [0, 1] and [1, 0].
    train = (torch.tensor([[0.0, 1.0]], dtype=torch.float64), target)
    query = (torch.tensor([[1.0, 0.0]], dtype=torch.float64), target)
    hessian = torch.tensor([[1e-8, 5e-7], [0.0, 1e-8]], dtype=torch.float64)
    fit = ExactIHVP(model, train_hessian=hessian)
    calculator = FirstOrderInfluenceCalculator(model, [train], fit, normalize=normalize)

    expected = -5e9 / (5e9**2 + 1e8**2)**0.5 if normalize else -5e9
    for mode in ("train", "query"):
        batches = calculator.estimate_influence_values_in_batches([query], [train], preconditioning_mode=mode)
        _, scores = next(iter(batches))
        _, score = next(iter(scores))
        assert score.item() == pytest.approx(expected)


def test_multi_group_top_k_bottom_k_and_dtype():
    calculator, train, q1 = _case(ExactIHVP, False)
    q2 = (torch.tensor([[-1.0]], dtype=torch.float64), torch.tensor([[0.5]], dtype=torch.float64))
    q3 = (torch.tensor([[0.5], [3.0]], dtype=torch.float64), torch.tensor([[1.0], [-1.0]], dtype=torch.float64))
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
        torch.testing.assert_close(top_q[0], query[0])
        torch.testing.assert_close(bot_q[0], query[0])

        desc_vals, desc_idx = expected.sort(dim=1, descending=True)
        torch.testing.assert_close(top_scores, desc_vals[:, :2])
        torch.testing.assert_close(top_samples, train[0][desc_idx[:, :2]])

        asc_vals, asc_idx = expected.sort(dim=1, descending=False)
        torch.testing.assert_close(bot_scores, asc_vals[:, :2])
        torch.testing.assert_close(bot_samples, train[0][asc_idx[:, :2]])

    _, scores_f32, samples_f32 = next(iter(calculator.top_k(
        [q1], [train], k=2, d_type=torch.float32, preconditioning_mode="query",
    )))
    assert scores_f32.dtype == torch.float32
    assert samples_f32.dtype == torch.float32


def test_query_save_top_k_and_nested_scores_no_recompute(tmp_path, monkeypatch):
    calculator, train, q1 = _case(ExactIHVP, False)
    q2 = (torch.tensor([[-1.0]], dtype=torch.float64), torch.tensor([[0.5]], dtype=torch.float64))
    q3 = (torch.tensor([[0.5], [3.0]], dtype=torch.float64), torch.tensor([[1.0], [-1.0]], dtype=torch.float64))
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
            torch.testing.assert_close(scores, expected.sort(dim=1, descending=True).values[:, :2])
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
            torch.testing.assert_close(query_batch[0], q_ref[0])
            torch.testing.assert_close(torch.cat([c[0] for c, _ in chunks], dim=0), train[0])
            torch.testing.assert_close(torch.cat([sc for _, sc in chunks], dim=1), expected)
    assert counts["jacobian"] == calls_after_nested

    # Single query batch can save from one-shot iterators; multiple query batches reject one-shot train_set.
    one_shot_saved = calculator.estimate_influence_values_in_batches(
        iter([q1]), iter([train]), save_influence_value_path=str(tmp_path / "one_shot_ok"),
        preconditioning_mode="query",
    )
    _, one_shot_chunks = next(iter(one_shot_saved))
    torch.testing.assert_close(next(iter(one_shot_chunks))[1], expected_by_q[0])

    with pytest.raises(TypeError, match="re-iterable"):
        calculator.estimate_influence_values_in_batches(
            [q1, q2], iter([train]), save_influence_value_path=str(tmp_path / "one_shot_fail"),
            preconditioning_mode="query",
        )


def test_nested_list_inputs_preserved_on_cpu_and_nested_targets_partitioned():
    dense = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.fill_(1.0)
    seen_types = []

    def process_list_batch(batch):
        seen_types.append(type(batch[0]))
        assert isinstance(batch[0], list)
        return batch[0][0] + batch[0][1], batch[1], None

    model = InfluenceModel(
        dense, start_layer=0, loss_function=torch.nn.MSELoss(reduction="none"),
        process_batch_for_loss_fn=process_list_batch,
    )
    x1 = torch.tensor([[1.0], [0.5], [2.0]], dtype=torch.float64)
    x2 = torch.tensor([[1.0], [0.5], [1.0]], dtype=torch.float64)
    y = torch.tensor([[0.0], [1.0], [5.0]], dtype=torch.float64)
    train_list = ([x1, x2], y)
    query_list = (
        [torch.tensor([[0.5], [1.0]], dtype=torch.float64), torch.tensor([[0.5], [1.0]], dtype=torch.float64)],
        torch.zeros((2, 1), dtype=torch.float64),
    )
    ihvp = ExactIHVP(model, train_hessian=torch.tensor([[2.0]], dtype=torch.float64))
    calculator = FirstOrderInfluenceCalculator(model, [train_list], ihvp)
    expected = calculator._estimate_individual_influence_values_from_batch(train_list, query_list)

    queries, stream = next(calculator.stream_influence_values_query_batched(
        [query_list], [train_list], QueryBatchingConfig(1, 2), device="cpu",
    ))
    assert isinstance(queries[0][0], list)
    chunks = list(stream)
    assert all(isinstance(chunk[0], list) for chunk, _ in chunks)
    assert [len(chunk[0][0]) for chunk, _ in chunks] == [2, 1]
    torch.testing.assert_close(torch.cat([sc for _, sc in chunks], dim=1), expected)
    assert seen_types and all(t is list for t in seen_types)
    _, ranked, samples = next(iter(calculator.bottom_k(
        [query_list], [train_list], k=5, preconditioning_mode="query",
        query_batching_config=QueryBatchingConfig(1, 2),
    )))
    scores, order = expected.sort(dim=1)
    torch.testing.assert_close(ranked, scores)
    assert isinstance(samples, list)
    torch.testing.assert_close(samples[0], x1[order])
    torch.testing.assert_close(samples[1], x2[order])

    class _NestedTargetModel(InfluenceModel):
        def batch_jacobian_tensor(self, batch):
            inputs, targets, _ = self.process_batch_for_loss_fn(batch)
            target_tensor = targets["y"] if isinstance(targets, dict) else torch.zeros_like(inputs)
            return self.backend.compute_jacobian(self.model, self.weights, self.loss_function, inputs, target_tensor)

    train_x = torch.tensor([[2.0], [1.0], [3.0]], dtype=torch.float64)
    query_x = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    model_dict = _NestedTargetModel(dense, start_layer=0, loss_function=torch.nn.MSELoss(reduction="none"))
    ihvp_dict = ExactIHVP(model_dict, train_hessian=torch.tensor([[2.0]], dtype=torch.float64))
    calc_dict = FirstOrderInfluenceCalculator(model_dict, [(train_x, {"y": y})], ihvp_dict)
    _, dict_stream = next(calc_dict.stream_influence_values_query_batched(
        [(query_x, {"y": torch.zeros_like(query_x)})], [(train_x, {"y": y})], QueryBatchingConfig(1, 2),
    ))
    dict_chunks = list(dict_stream)
    assert [len(c[0]) for c, _ in dict_chunks] == [2, 1]
    expected_dict = calc_dict._estimate_individual_influence_values_from_batch(
        (train_x, {"y": y}), (query_x, {"y": torch.zeros_like(query_x)}),
    )
    torch.testing.assert_close(torch.cat([sc for _, sc in dict_chunks], dim=1), expected_dict)

    model_none = _NestedTargetModel(
        dense, start_layer=0, loss_function=torch.nn.MSELoss(reduction="none"),
        process_batch_for_loss_fn=lambda batch: (batch[0], None, None),
    )
    ihvp_none = ExactIHVP(model_none, train_hessian=torch.tensor([[2.0]], dtype=torch.float64))
    calc_none = FirstOrderInfluenceCalculator(model_none, [(train_x,)], ihvp_none)
    _, none_stream = next(calc_none.stream_influence_values_query_batched(
        [(query_x,)], [(train_x,)], QueryBatchingConfig(1, 2),
    ))
    none_chunks = list(none_stream)
    assert [len(c[0]) for c, _ in none_chunks] == [2, 1]
