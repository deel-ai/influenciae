# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Integration tests for query-batched influence computation (PyTorch backend).
"""
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from deel.influenciae.common import InfluenceModel, ExactIHVP, KfacIHVP, EkfacIHVP, CACHE
from deel.influenciae.common.query_batching import QueryBatchingConfig, PreconditioningMode
from deel.influenciae.influence import FirstOrderInfluenceCalculator
from deel.influenciae.utils.sorted_dict import ORDER
from ..utils_test import set_seed_torch


pytestmark = pytest.mark.pytorch

set_seed = set_seed_torch
_ATOL = 1e-4


def _make_calc(normalize=False):
    """Build a tiny linear regression setup and return the calculator + data loaders."""
    set_seed(0)
    model = nn.Sequential(nn.Linear(4, 2, bias=False))
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=-1, loss_function=loss_fn)

    torch.manual_seed(1)
    x_train = torch.randn(20, 4)
    y_train = torch.randn(20, 2)
    x_test = torch.randn(6, 4)
    y_test = torch.randn(6, 2)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=5)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=3)

    ihvp = ExactIHVP(influence_model, train_loader)
    calc = FirstOrderInfluenceCalculator(
        influence_model, train_loader, ihvp, normalize=normalize
    )
    return calc, train_loader, test_loader


def _make_factorized_calc(ihvp_cls, normalize=False):
    """Build a small two-layer setup for K-FAC/EK-FAC query-side tests."""
    set_seed(0)
    model = nn.Sequential(nn.Linear(4, 3, bias=False), nn.Linear(3, 2, bias=False))
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=0, loss_function=loss_fn)

    torch.manual_seed(4)
    x_train = torch.randn(24, 4)
    y_train = torch.randn(24, 2)
    x_test = torch.randn(6, 4)
    y_test = torch.randn(6, 2)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=6)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=3)

    ihvp = ihvp_cls(influence_model, train_loader, damping=1e-3)
    calc = FirstOrderInfluenceCalculator(influence_model, train_loader, ihvp, normalize=normalize)
    return calc, train_loader, test_loader


# ---------------------------------------------------------------------------
# supports_query_preconditioning
# ---------------------------------------------------------------------------

def test_exact_ihvp_supports_query_preconditioning():
    calc, _, _ = _make_calc()
    assert calc.ihvp_calculator.supports_query_preconditioning is True


def test_cgd_does_not_support_query_preconditioning():
    from deel.influenciae.common import ConjugateGradientDescentIHVP
    set_seed(0)
    model = nn.Sequential(nn.Linear(4, 2, bias=False))
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=-1, loss_function=loss_fn)
    torch.manual_seed(2)
    x_train = torch.randn(10, 4)
    y_train = torch.randn(10, 2)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=5)
    cgd = ConjugateGradientDescentIHVP(influence_model, -1, train_loader)
    assert cgd.supports_query_preconditioning is False


# ---------------------------------------------------------------------------
# Helper: collect scores from the two paths
# ---------------------------------------------------------------------------

def _collect_standard_scores(calc, test_loader, train_loader):
    """Collect full score matrix using the standard (train-side) path."""
    inf_vect_ds = calc.compute_influence_vector(train_loader)
    all_scores = []
    for test_batch in test_loader:
        test_tuple = tuple(test_batch)
        preproc = calc._preprocess_samples(test_tuple)
        row_scores = []
        for item in inf_vect_ds:
            inf_vect = item[-1]
            scores = calc._estimate_influence_value_from_influence_vector(preproc, inf_vect)
            row_scores.append(scores.detach().numpy())
        all_scores.append(np.concatenate(row_scores, axis=1))
    return np.concatenate(all_scores, axis=0)


def _collect_query_batched_scores(calc, test_loader, train_loader, config=None):
    """Collect full score matrix using the query-batched path."""
    all_scores = []
    for _query_batch, scores_ds in calc.estimate_influence_values_query_batched(
        test_loader, train_loader, config
    ):
        batch_scores = []
        for _train_batch, scores in scores_ds:
            batch_scores.append(scores.detach().numpy())
        all_scores.append(np.concatenate(batch_scores, axis=1))
    return np.concatenate(all_scores, axis=0)


def _collect_public_query_mode_scores(calc, test_loader, train_loader, config=None):
    """Collect full scores through the public QUERY-mode API."""
    all_scores = []
    eval_inf_ds = calc.estimate_influence_values_in_batches(
        test_loader,
        train_loader,
        preconditioning_mode=PreconditioningMode.QUERY,
        query_batching_config=config,
    )
    for _query_batch, scores_ds in eval_inf_ds:
        batch_scores = []
        for _train_batch, scores in scores_ds:
            batch_scores.append(scores.detach().numpy())
        all_scores.append(np.concatenate(batch_scores, axis=1))
    return np.concatenate(all_scores, axis=0)


def _collect_train_inputs(train_loader):
    """Collect the training inputs tensor from a data loader."""
    return torch.cat([batch_x for batch_x, _ in train_loader], dim=0).numpy()


def _collect_top_k_query_mode(calc, test_loader, train_loader, k, config=None, order=ORDER.DESCENDING):
    """Collect top-k values and samples through the public QUERY-mode API."""
    values = []
    samples = []
    top_k_ds = calc.top_k(
        test_loader,
        train_loader,
        k=k,
        order=order,
        preconditioning_mode=PreconditioningMode.QUERY,
        query_batching_config=config,
    )
    for _query_batch, influence_values, training_samples in top_k_ds:
        values.append(influence_values.detach().numpy())
        samples.append(training_samples.detach().numpy())
    return np.concatenate(values, axis=0), np.concatenate(samples, axis=0)


# ---------------------------------------------------------------------------
# Query-batched scores match standard scores
# ---------------------------------------------------------------------------

def test_query_batched_matches_standard_full_rank():
    calc, train_loader, test_loader = _make_calc(normalize=False)
    standard = _collect_standard_scores(calc, test_loader, train_loader)
    query_batched = _collect_query_batched_scores(calc, test_loader, train_loader)
    np.testing.assert_allclose(query_batched, standard, atol=_ATOL)


def test_query_batched_matches_standard_normalized():
    calc, train_loader, test_loader = _make_calc(normalize=True)
    standard = _collect_standard_scores(calc, test_loader, train_loader)
    query_batched = _collect_query_batched_scores(calc, test_loader, train_loader)
    np.testing.assert_allclose(query_batched, standard, atol=_ATOL)


def test_accumulation_steps_match_no_accumulation():
    calc, train_loader, test_loader = _make_calc(normalize=False)
    config_1 = QueryBatchingConfig(query_gradient_accumulation_steps=1)
    config_3 = QueryBatchingConfig(query_gradient_accumulation_steps=3)
    scores_1 = _collect_query_batched_scores(calc, test_loader, train_loader, config_1)
    scores_3 = _collect_query_batched_scores(calc, test_loader, train_loader, config_3)
    np.testing.assert_allclose(scores_1, scores_3, atol=_ATOL)


def test_data_partitions_match_unpartitioned_scores():
    """Partitioning train-batch scoring should preserve ExactIHVP scores."""
    calc, train_loader, test_loader = _make_calc(normalize=False)
    baseline = _collect_query_batched_scores(calc, test_loader, train_loader)
    partitioned = _collect_query_batched_scores(
        calc,
        test_loader,
        train_loader,
        QueryBatchingConfig(score_data_partitions=2),
    )
    np.testing.assert_allclose(partitioned, baseline, atol=_ATOL)


def test_public_query_mode_matches_standard_full_rank():
    calc, train_loader, test_loader = _make_calc(normalize=False)
    standard = _collect_standard_scores(calc, test_loader, train_loader)
    query_mode = _collect_public_query_mode_scores(calc, test_loader, train_loader)
    np.testing.assert_allclose(query_mode, standard, atol=_ATOL)


def test_public_query_mode_matches_standard_normalized():
    calc, train_loader, test_loader = _make_calc(normalize=True)
    standard = _collect_standard_scores(calc, test_loader, train_loader)
    query_mode = _collect_public_query_mode_scores(calc, test_loader, train_loader)
    np.testing.assert_allclose(query_mode, standard, atol=_ATOL)


def test_public_top_k_query_mode_matches_full_matrix():
    calc, train_loader, test_loader = _make_calc(normalize=False)
    full_scores = _collect_standard_scores(calc, test_loader, train_loader)
    train_inputs = _collect_train_inputs(train_loader)

    indices = np.argsort(-full_scores, axis=1)[:, :3]
    expected_values = np.take_along_axis(full_scores, indices, axis=1)
    expected_samples = train_inputs[indices]

    values, samples = _collect_top_k_query_mode(calc, test_loader, train_loader, k=3)
    np.testing.assert_allclose(values, expected_values, atol=_ATOL)
    np.testing.assert_allclose(samples, expected_samples, atol=_ATOL)


def test_public_query_mode_rejects_train_side_vector_args():
    calc, train_loader, test_loader = _make_calc(normalize=False)

    with pytest.raises(ValueError, match="load_influence_vector_path"):
        calc.estimate_influence_values_in_batches(
            test_loader,
            train_loader,
            preconditioning_mode=PreconditioningMode.QUERY,
            load_influence_vector_path="ignored",
        )

    with pytest.raises(ValueError, match="save_influence_vector_path"):
        calc.estimate_influence_values_in_batches(
            test_loader,
            train_loader,
            preconditioning_mode=PreconditioningMode.QUERY,
            save_influence_vector_path="ignored",
        )

    with pytest.raises(ValueError, match="influence_vector_in_cache"):
        calc.estimate_influence_values_in_batches(
            test_loader,
            train_loader,
            preconditioning_mode=PreconditioningMode.QUERY,
            influence_vector_in_cache=CACHE.DISK,
        )

    with pytest.raises(ValueError, match="load_influence_vector_ds_path"):
        calc.top_k(
            test_loader,
            train_loader,
            preconditioning_mode=PreconditioningMode.QUERY,
            load_influence_vector_ds_path="ignored",
        )

    with pytest.raises(ValueError, match="save_influence_vector_ds_path"):
        calc.top_k(
            test_loader,
            train_loader,
            preconditioning_mode=PreconditioningMode.QUERY,
            save_influence_vector_ds_path="ignored",
        )

    with pytest.raises(ValueError, match="influence_vector_in_cache"):
        calc.top_k(
            test_loader,
            train_loader,
            preconditioning_mode=PreconditioningMode.QUERY,
            influence_vector_in_cache=CACHE.NO_CACHE,
        )


# ---------------------------------------------------------------------------
# Low-rank compression
# ---------------------------------------------------------------------------

def test_low_rank_compression_runs():
    calc, train_loader, test_loader = _make_calc(normalize=False)
    config = QueryBatchingConfig(query_gradient_low_rank=2)
    scores = _collect_query_batched_scores(calc, test_loader, train_loader, config)
    assert np.all(np.isfinite(scores)), "Scores contain inf/nan"


def test_low_rank_compression_shape():
    calc, train_loader, test_loader = _make_calc(normalize=False)
    config = QueryBatchingConfig(query_gradient_low_rank=1)
    scores = _collect_query_batched_scores(calc, test_loader, train_loader, config)
    assert scores.shape == (6, 20), f"Unexpected shape {scores.shape}"


@pytest.mark.parametrize("ihvp_cls", [KfacIHVP, EkfacIHVP])
def test_factorized_query_batching_matches_standard_full_rank(ihvp_cls):
    calc, train_loader, test_loader = _make_factorized_calc(ihvp_cls, normalize=False)
    standard = _collect_standard_scores(calc, test_loader, train_loader)
    query_batched = _collect_query_batched_scores(calc, test_loader, train_loader)
    np.testing.assert_allclose(query_batched, standard, atol=_ATOL)


@pytest.mark.parametrize("ihvp_cls", [KfacIHVP, EkfacIHVP])
def test_factorized_low_rank_and_partitioning_match_unpartitioned(ihvp_cls):
    calc, train_loader, test_loader = _make_factorized_calc(ihvp_cls, normalize=False)
    baseline = _collect_query_batched_scores(calc, test_loader, train_loader)
    config = QueryBatchingConfig(
        query_gradient_low_rank=3,
        score_data_partitions=2,
        score_module_partitions=2,
    )
    partitioned = _collect_query_batched_scores(calc, test_loader, train_loader, config)
    np.testing.assert_allclose(partitioned, baseline, atol=_ATOL)


# ---------------------------------------------------------------------------
# Error when IHVP does not support preconditioning
# ---------------------------------------------------------------------------

def test_raises_when_ihvp_not_supported():
    from deel.influenciae.common import ConjugateGradientDescentIHVP
    set_seed(0)
    model = nn.Sequential(nn.Linear(4, 2, bias=False))
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=-1, loss_function=loss_fn)
    torch.manual_seed(3)
    x_train = torch.randn(10, 4)
    y_train = torch.randn(10, 2)
    x_test = torch.randn(4, 4)
    y_test = torch.randn(4, 2)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=5)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=4)
    cgd = ConjugateGradientDescentIHVP(influence_model, -1, train_loader)
    calc = FirstOrderInfluenceCalculator(influence_model, train_loader, cgd)
    with pytest.raises(ValueError, match="does not support query-side preconditioning"):
        list(calc.estimate_influence_values_query_batched(test_loader, train_loader))


# ---------------------------------------------------------------------------
# Merge Gates 3 & 4: tail batches, SVD dtype, instrumentation, streaming & memory
# ---------------------------------------------------------------------------

def test_tail_batches_with_data_partitions_and_accumulation_pytorch():
    """Uneven training and query tail batches with accumulation and data partitions."""
    set_seed(11)
    model = nn.Sequential(nn.Linear(4, 3, bias=True), nn.Linear(3, 2, bias=True))
    loss_fn = nn.MSELoss(reduction="none")
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    gen = torch.Generator().manual_seed(12)
    x_train = torch.randn(11, 4, generator=gen)  # 4, 4, 3
    y_train = torch.randn(11, 2, generator=gen)
    x_test = torch.randn(5, 4, generator=gen)    # 2, 2, 1
    y_test = torch.randn(5, 2, generator=gen)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=False)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=2, shuffle=False)

    ihvp = EkfacIHVP(inf_model, train_loader, damping=1e-2)
    calc = FirstOrderInfluenceCalculator(inf_model, train_loader, ihvp, normalize=False)

    standard = _collect_standard_scores(calc, test_loader, train_loader)
    cfg = QueryBatchingConfig(query_gradient_accumulation_steps=2, score_data_partitions=2)
    query_scores = _collect_public_query_mode_scores(calc, test_loader, train_loader, cfg)
    np.testing.assert_allclose(query_scores, standard, atol=1e-4)

    # Also verify disk-backed nested storage matches memory storage
    cfg_disk = QueryBatchingConfig(
        query_gradient_accumulation_steps=2,
        score_data_partitions=2,
        nested_score_storage="disk",
    )
    disk_scores = _collect_public_query_mode_scores(calc, test_loader, train_loader, cfg_disk)
    np.testing.assert_allclose(disk_scores, standard, atol=1e-4)


def test_svd_dtype_upcast_and_rank_saturation_pytorch():
    """query_gradient_svd_dtype must factorize in float64, cast back to float32, and match dense at full rank."""
    # Global low-rank (ExactIHVP)
    calc_exact, train_loader, test_loader = _make_calc(normalize=False)
    dense_exact = _collect_query_batched_scores(calc_exact, test_loader, train_loader)
    cfg_global = QueryBatchingConfig(query_gradient_low_rank=10, query_gradient_svd_dtype=torch.float64)
    lowrank_exact = _collect_query_batched_scores(calc_exact, test_loader, train_loader, cfg_global)
    np.testing.assert_allclose(lowrank_exact, dense_exact, atol=1e-4)

    # Check returned score tensor stays float32
    _, first_scores_ds = next(iter(calc_exact.estimate_influence_values_query_batched(test_loader, train_loader, cfg_global)))
    _, first_score_tensor = next(iter(first_scores_ds))
    assert first_score_tensor.dtype == torch.float32

    # Per-module low-rank (EkfacIHVP)
    calc_ek, train_loader_f, test_loader_f = _make_factorized_calc(EkfacIHVP, normalize=False)
    dense_ek = _collect_query_batched_scores(calc_ek, test_loader_f, train_loader_f)
    cfg_mod = QueryBatchingConfig(query_gradient_low_rank=10, query_gradient_svd_dtype=torch.float64)
    lowrank_ek = _collect_query_batched_scores(calc_ek, test_loader_f, train_loader_f, cfg_mod)
    np.testing.assert_allclose(lowrank_ek, dense_ek, atol=1e-4)

    _, first_scores_ds_m = next(iter(calc_ek.estimate_influence_values_query_batched(test_loader_f, train_loader_f, cfg_mod)))
    _, first_score_tensor_m = next(iter(first_scores_ds_m))
    assert first_score_tensor_m.dtype == torch.float32


def test_single_ihvp_per_query_and_single_train_grad_for_normalized_pytorch(monkeypatch):
    """Verify 1 IHVP per query batch, gradient reuse across query group, and no double train grad under normalize=True."""
    calc, train_loader, test_loader = _make_factorized_calc(EkfacIHVP, normalize=True)
    standard = _collect_standard_scores(calc, test_loader, train_loader)

    # Count IHVP calls during query preconditioning and batch_jacobian calls during training scan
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

    # 2 test batches (size 3 each), 4 train batches (size 6 each), accumulated into 1 query group
    cfg = QueryBatchingConfig(query_gradient_low_rank=10, query_gradient_accumulation_steps=2)
    streamed_scores = []
    for _q_batches, _t_batch, s in calc.stream_influence_values_query_batched(test_loader, train_loader, cfg):
        streamed_scores.append(s.detach().cpu().numpy())
    full_streamed = np.concatenate(streamed_scores, axis=1)
    np.testing.assert_allclose(full_streamed, standard, atol=1e-4)

    # 2 query batches -> exactly 2 per-module IHVP calls and 0 flat IHVP calls!
    assert ihvp_flat_calls == 0
    assert ihvp_mod_calls == 2
    # 2 query batches + 4 train batches (1 scan for the accumulated group, NOT 2x for normalize!) = 6
    assert jac_calls == 2 + 4


def test_module_partitioning_avoids_full_jacobian_allocation_pytorch(monkeypatch):
    """score_module_partitions > 1 must call compute_jacobian on weight subsets, never full batch_jacobian_tensor."""
    set_seed(0)
    model = nn.Sequential(nn.Linear(4, 3, bias=True), nn.Linear(3, 2, bias=True))
    loss_fn = nn.MSELoss(reduction="none")
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    gen = torch.Generator().manual_seed(4)
    train_loader = DataLoader(TensorDataset(torch.randn(24, 4, generator=gen), torch.randn(24, 2, generator=gen)), batch_size=6)
    test_loader = DataLoader(TensorDataset(torch.randn(6, 4, generator=gen), torch.randn(6, 2, generator=gen)), batch_size=3)
    ihvp = EkfacIHVP(inf_model, train_loader, damping=1e-3)
    calc = FirstOrderInfluenceCalculator(inf_model, train_loader, ihvp, normalize=True)

    baseline = _collect_query_batched_scores(calc, test_loader, train_loader)

    subset_weight_counts = []
    orig_compute_jac = calc._backend.compute_jacobian

    def spy_compute_jac(model, weights, *args, **kwargs):
        subset_weight_counts.append(len(weights))
        return orig_compute_jac(model, weights, *args, **kwargs)

    monkeypatch.setattr(calc._backend, "compute_jacobian", spy_compute_jac)

    cfg = QueryBatchingConfig(query_gradient_low_rank=10, score_module_partitions=2)
    scores = _collect_query_batched_scores(calc, test_loader, train_loader, cfg)
    np.testing.assert_allclose(scores, baseline, atol=1e-4)

    total_watched = len(calc.model.weights)
    assert total_watched == 4
    # Query batches (2) use full weights; train batches (2*4*2 partitions=16) must use strict subsets!
    train_subset_calls = [c for c in subset_weight_counts if c < total_watched]
    assert len(train_subset_calls) == 2 * len(train_loader) * 2


def test_top_k_both_orders_and_streaming_memory_bound_pytorch():
    """Top-k must match full sorting for both DESCENDING and ASCENDING; streaming peak RAM must stay flat."""
    import tracemalloc

    calc, train_loader, test_loader = _make_factorized_calc(KfacIHVP, normalize=False)
    full_scores = _collect_standard_scores(calc, test_loader, train_loader)
    train_inputs = _collect_train_inputs(train_loader)

    for order in (ORDER.DESCENDING, ORDER.ASCENDING):
        if order == ORDER.DESCENDING:
            indices = np.argsort(-full_scores, axis=1)[:, :3]
        else:
            indices = np.argsort(full_scores, axis=1)[:, :3]
        expected_vals = np.take_along_axis(full_scores, indices, axis=1)
        expected_samples = train_inputs[indices]

        vals, samples = _collect_top_k_query_mode(
            calc,
            test_loader,
            train_loader,
            k=3,
            config=QueryBatchingConfig(query_gradient_accumulation_steps=2),
            order=order,
        )
        np.testing.assert_allclose(vals, expected_vals, atol=1e-4)
        np.testing.assert_allclose(samples, expected_samples, atol=1e-4)

    # Shuffled loader alignment in stream_influence_values_query_batched and disk-backed nested API
    x_tr = torch.randn(24, 4)
    y_tr = torch.randn(24, 2)
    shuffled_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=6, shuffle=True)
    cfg_stream = QueryBatchingConfig(query_gradient_accumulation_steps=2, nested_score_storage="disk")
    for q_batches, t_batch, s in calc.stream_influence_values_query_batched(test_loader, shuffled_loader, cfg_stream):
        # Independently verify scores against the EXACT yielded t_batch
        q_all = (torch.cat([qb[0] for qb in q_batches], dim=0), torch.cat([qb[1] for qb in q_batches], dim=0))
        ref = calc._estimate_individual_influence_values_from_batch(t_batch, q_all)
        np.testing.assert_allclose(s.detach().numpy(), ref.detach().numpy(), atol=1e-4)

    # Streaming peak Python memory stays bounded as train batches grow 10x
    def _measure_stream_peak(n_batches: int) -> int:
        gen = torch.Generator().manual_seed(99)
        ds = DataLoader(
            TensorDataset(torch.randn(n_batches * 4, 4, generator=gen), torch.randn(n_batches * 4, 2, generator=gen)),
            batch_size=4,
            shuffle=False,
        )
        tracemalloc.start()
        try:
            for _qb, _tb, _s in calc.stream_influence_values_query_batched(test_loader, ds):
                pass
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak

    peak_small = _measure_stream_peak(5)
    peak_large = _measure_stream_peak(50)
    # 10x more training batches must not cause anywhere near 10x peak memory growth
    assert peak_large < max(peak_small * 2.5, peak_small + 256 * 1024)


# ---------------------------------------------------------------------------
# Tier 1 regression tests: RelatIF normalization, disk retry, SVD dtype spy
# ---------------------------------------------------------------------------

def test_relatif_normalization_tiny_and_zero_gradients_pytorch(monkeypatch):
    """Train-side, dense query-side, and module-partitioned query-side must agree on tiny and zero grads."""
    set_seed(0)
    model = nn.Sequential(nn.Linear(4, 3, bias=False), nn.Linear(3, 2, bias=False))
    loss_fn = nn.MSELoss(reduction="none")
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    fit_gen = torch.Generator().manual_seed(4)
    fit_loader = DataLoader(
        TensorDataset(torch.randn(24, 4, generator=fit_gen), torch.randn(24, 2, generator=fit_gen)),
        batch_size=6,
        shuffle=False,
    )
    ihvp = EkfacIHVP(inf_model, fit_loader, damping=1e-3)
    calc = FirstOrderInfluenceCalculator(inf_model, fit_loader, ihvp, normalize=True)

    gen = torch.Generator().manual_seed(123)
    x_normal_0 = torch.randn(1, 4, generator=gen)
    y_normal_0 = torch.randn(1, 2, generator=gen)
    x_tiny = torch.tensor([[1.0, -0.5, 0.25, -0.75]], dtype=torch.float32) * 1e-15
    y_tiny = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    x_zero = torch.zeros(1, 4, dtype=torch.float32)
    y_zero = torch.zeros(1, 2, dtype=torch.float32)
    x_normal_1 = torch.randn(1, 4, generator=gen)
    y_normal_1 = torch.randn(1, 2, generator=gen)

    x_special = torch.cat([x_normal_0, x_tiny, x_zero, x_normal_1], dim=0)
    y_special = torch.cat([y_normal_0, y_tiny, y_zero, y_normal_1], dim=0)
    special_train_loader = DataLoader(TensorDataset(x_special, y_special), batch_size=4, shuffle=False)

    x_test = torch.randn(4, 4, generator=gen)
    y_test = torch.randn(4, 2, generator=gen)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=2, shuffle=False)

    # Confirm sample 1 truly has 0 < ||H^{-1} g|| < 1e-12 and sample 2 has exact 0 norm.
    raw_ihvp = calc.ihvp_calculator._compute_ihvp_single_batch((x_special, y_special))
    raw_norms = torch.linalg.norm(raw_ihvp, dim=0).detach().numpy()
    assert 0.0 < raw_norms[1] < 1e-12
    assert raw_norms[2] == 0.0

    standard = _collect_standard_scores(calc, test_loader, special_train_loader)

    # Dense query-side: check agreement and no repeated differentiation
    jac_calls = 0
    orig_jac = calc.model.batch_jacobian_tensor

    def spy_jac(*args, **kwargs):
        nonlocal jac_calls
        jac_calls += 1
        return orig_jac(*args, **kwargs)

    monkeypatch.setattr(calc.model, "batch_jacobian_tensor", spy_jac)
    cfg_dense = QueryBatchingConfig(query_gradient_accumulation_steps=2)
    dense_query = _collect_query_batched_scores(calc, test_loader, special_train_loader, cfg_dense)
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
    partitioned_query = _collect_query_batched_scores(calc, test_loader, special_train_loader, cfg_part)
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
    x_sp_ex = torch.cat([
        torch.randn(1, 4, generator=gen),
        torch.tensor([[1.0, -0.5, 0.25, -0.75]], dtype=torch.float32) * 1e-15,
        torch.zeros(1, 4, dtype=torch.float32),
    ], dim=0)
    y_sp_ex = torch.cat([
        torch.randn(1, 2, generator=gen),
        torch.tensor([[1.0, -1.0]], dtype=torch.float32),
        torch.zeros(1, 2, dtype=torch.float32),
    ], dim=0)
    sp_ex_loader = DataLoader(TensorDataset(x_sp_ex, y_sp_ex), batch_size=3, shuffle=False)
    test_ex_loader = DataLoader(
        TensorDataset(torch.randn(4, 4, generator=gen), torch.randn(4, 2, generator=gen)),
        batch_size=2,
        shuffle=False,
    )

    raw_ex_norms = torch.linalg.norm(
        calc_exact.ihvp_calculator._compute_ihvp_single_batch((x_sp_ex, y_sp_ex)),
        dim=0,
    ).detach().numpy()
    assert 0.0 < raw_ex_norms[1] < 1e-12
    assert raw_ex_norms[2] == 0.0

    std_ex = _collect_standard_scores(calc_exact, test_ex_loader, sp_ex_loader)
    qry_ex = _collect_query_batched_scores(calc_exact, test_ex_loader, sp_ex_loader)
    assert np.all(np.isfinite(std_ex))
    assert np.all(np.isfinite(qry_ex))
    np.testing.assert_array_equal(std_ex[:, 2], 0.0)
    np.testing.assert_array_equal(qry_ex[:, 2], 0.0)
    assert np.max(np.abs(std_ex[:, 1])) > 1e-2
    np.testing.assert_allclose(qry_ex, std_ex, atol=_ATOL, rtol=1e-4)


def test_grouped_score_backing_disk_retry_after_failure_pytorch(tmp_path):
    """Disk-backed _GroupedScoreBacking must clean up failed temp files and replay cleanly on retry."""
    calc, full_train_loader, test_loader = _make_factorized_calc(EkfacIHVP, normalize=False)
    train_batches = [tuple(batch) for idx, batch in enumerate(full_train_loader) if idx < 2]
    assert len(train_batches) == 2

    clean_train_loader = DataLoader(
        TensorDataset(
            torch.cat([b[0] for b in train_batches], dim=0),
            torch.cat([b[1] for b in train_batches], dim=0),
        ),
        batch_size=6,
        shuffle=False,
    )
    standard = _collect_standard_scores(calc, test_loader, clean_train_loader)

    class _FlakyTrainLoader:
        def __init__(self, batches):
            self._batches = batches
            self.attempts = 0

        def __iter__(self):
            self.attempts += 1
            yield self._batches[0]
            if self.attempts == 1:
                raise RuntimeError("simulated mid-scan failure")
            yield self._batches[1]

    flaky_train_loader = _FlakyTrainLoader(train_batches)
    cfg = QueryBatchingConfig(
        query_gradient_accumulation_steps=2,
        nested_score_storage="disk",
        score_storage_dir=str(tmp_path),
    )

    views = list(calc.estimate_influence_values_query_batched(test_loader, flaky_train_loader, cfg))
    assert len(views) == 2
    assert flaky_train_loader.attempts == 0

    # First attempt fails after writing batch 0 -> temp artifacts must be removed
    with pytest.raises(RuntimeError, match="simulated mid-scan failure"):
        list(views[0][1])
    assert flaky_train_loader.attempts == 1
    assert list(tmp_path.iterdir()) == []

    # Second attempt succeeds and populates disk backing; second view replays without rescanning
    view0_entries = list(views[0][1])
    view1_entries = list(views[1][1])
    assert flaky_train_loader.attempts == 2
    assert len(view0_entries) == 2
    assert len(view1_entries) == 2

    for batch_idx, (expected_x, expected_y) in enumerate(train_batches):
        for view_entries in (view0_entries, view1_entries):
            got_batch, _ = view_entries[batch_idx]
            np.testing.assert_allclose(got_batch[0].detach().numpy(), expected_x.detach().numpy(), atol=1e-6)
            np.testing.assert_allclose(got_batch[1].detach().numpy(), expected_y.detach().numpy(), atol=1e-6)

    view0_scores = np.concatenate([s.detach().numpy() for _, s in view0_entries], axis=1)
    view1_scores = np.concatenate([s.detach().numpy() for _, s in view1_entries], axis=1)
    np.testing.assert_allclose(np.concatenate([view0_scores, view1_scores], axis=0), standard, atol=_ATOL)

    temp_dirs = list(tmp_path.iterdir())
    assert len(temp_dirs) == 1
    assert len(list(temp_dirs[0].glob("*.npz"))) == 2


def test_svd_lowrank_input_dtype_spy_pytorch(monkeypatch):
    """backend.svd_lowrank must receive query_gradient_svd_dtype while scores return to float32."""
    # Global low-rank compression (ExactIHVP)
    calc_exact, train_loader, test_loader = _make_calc(normalize=False)
    global_input_dtypes = []
    orig_global_svd = calc_exact._backend.svd_lowrank

    def spy_global_svd(matrix, rank):
        global_input_dtypes.append(matrix.dtype)
        return orig_global_svd(matrix, rank)

    monkeypatch.setattr(calc_exact._backend, "svd_lowrank", spy_global_svd)
    cfg_global = QueryBatchingConfig(query_gradient_low_rank=2, query_gradient_svd_dtype=torch.float64)
    global_score_dtypes = []
    for _qb, scores_ds in calc_exact.estimate_influence_values_query_batched(test_loader, train_loader, cfg_global):
        for _tb, scores in scores_ds:
            global_score_dtypes.append(scores.dtype)

    assert len(global_input_dtypes) == 2
    assert all(dtype == torch.float64 for dtype in global_input_dtypes)
    assert len(global_score_dtypes) > 0
    assert all(dtype == torch.float32 for dtype in global_score_dtypes)

    # Per-module low-rank compression (EkfacIHVP across 2 watched layers)
    set_seed(0)
    model_f = nn.Sequential(nn.Linear(4, 3, bias=False), nn.Linear(3, 2, bias=False))
    loss_fn_f = nn.MSELoss(reduction="none")
    inf_model_f = InfluenceModel(model_f, start_layer=0, last_layer=-1, loss_function=loss_fn_f)
    gen_f = torch.Generator().manual_seed(4)
    train_loader_f = DataLoader(
        TensorDataset(torch.randn(24, 4, generator=gen_f), torch.randn(24, 2, generator=gen_f)),
        batch_size=6,
        shuffle=False,
    )
    test_loader_f = DataLoader(
        TensorDataset(torch.randn(6, 4, generator=gen_f), torch.randn(6, 2, generator=gen_f)),
        batch_size=3,
        shuffle=False,
    )
    ihvp_ek = EkfacIHVP(inf_model_f, train_loader_f, damping=1e-3)
    calc_ek = FirstOrderInfluenceCalculator(inf_model_f, train_loader_f, ihvp_ek, normalize=False)
    module_input_dtypes = []
    orig_module_svd = calc_ek._backend.svd_lowrank

    def spy_module_svd(matrix, rank):
        module_input_dtypes.append(matrix.dtype)
        return orig_module_svd(matrix, rank)

    monkeypatch.setattr(calc_ek._backend, "svd_lowrank", spy_module_svd)
    cfg_mod = QueryBatchingConfig(query_gradient_low_rank=2, query_gradient_svd_dtype=torch.float64)
    module_score_dtypes = []
    for _qb, scores_ds in calc_ek.estimate_influence_values_query_batched(test_loader_f, train_loader_f, cfg_mod):
        for _tb, scores in scores_ds:
            module_score_dtypes.append(scores.dtype)

    assert len(module_input_dtypes) == 6 * 2  # 6 query samples * 2 layers
    assert all(dtype == torch.float64 for dtype in module_input_dtypes)
    assert len(module_score_dtypes) > 0
    assert all(dtype == torch.float32 for dtype in module_score_dtypes)
