# tests/common/test_kfac_ihvp_pytorch.py
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""
Tests for K-FAC and EK-FAC IHVP implementations (PyTorch backend).

Test strategy
-------------
1. **LayerParameterMap**: verify correct enumeration and flat-index mapping.
2. **K-FAC/EK-FAC implementation checks**: validate exact agreement with
   ExactIHVP on a linear setting where Hessian and empirical Fisher coincide.
3. **K-FAC/EK-FAC robustness checks**: smoke and determinism tests on a
   nonlinear model where exact Hessian and Fisher differ.
4. **Integration & factories**: verify enum/factory wiring and unsupported HVP behavior.
5. **Checkpointing & partitioning**: validate factor checkpoint and partition options.
"""
import os
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from deel.influenciae.common import (
    InfluenceModel,
    ExactIHVP,
    KfacIHVP,
    EkfacIHVP,
    IHVPCalculator,
    KfacIHVPFactory,
)
from deel.influenciae.common.kfac_factors import LayerParameterMap, KroneckerFactors, EKFACFactors


pytestmark = pytest.mark.pytorch


LINEAR_EXACT_TARGET = 1.0 / np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def seed():
    torch.manual_seed(42)
    return 42


def _make_simple_mlp(seed=42):
    """Two-layer linear model: Linear(4,3) -> Linear(3,2), no bias, float64."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(4, 3, bias=False, dtype=torch.float64),
        nn.Linear(3, 2, bias=False, dtype=torch.float64),
    )
    return model


def _make_simple_mlp_with_bias(seed=42):
    """Two-layer linear model with bias."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(4, 3, bias=True, dtype=torch.float64),
        nn.Linear(3, 2, bias=True, dtype=torch.float64),
    )
    return model


def _make_nested_mlp(seed=42):
    """Nested model where one supported linear layer is inside a submodule."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Sequential(
            nn.Linear(4, 3, bias=False, dtype=torch.float64),
            nn.ReLU(),
        ),
        nn.Linear(3, 2, bias=False, dtype=torch.float64),
    )
    return model


def _make_nonlinear_mlp(seed=42):
    """Two-layer nonlinear model used for smoke/determinism tests."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(4, 8, bias=True, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(8, 2, bias=True, dtype=torch.float64),
    )
    return model


def _make_single_layer_linear_model(seed=42):
    """Single-layer linear model with zero weights for exact K-FAC checks."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(4, 1, bias=False, dtype=torch.float64),
    )
    with torch.no_grad():
        model[0].weight.zero_()
    return model


def _make_dataset(n_samples=20, n_features=4, n_outputs=2, seed=123, batch_size=5):
    """Create a simple regression dataset."""
    gen = torch.Generator().manual_seed(seed)
    inputs = torch.randn(n_samples, n_features, generator=gen, dtype=torch.float64)
    targets = torch.randn(n_samples, n_outputs, generator=gen, dtype=torch.float64)
    ds = TensorDataset(inputs, targets)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def _make_linear_exact_dataset(n_samples=64, n_features=4, seed=123, batch_size=16):
    """Dataset where single-layer linear MSE satisfies Hessian == empirical Fisher."""
    gen = torch.Generator().manual_seed(seed)
    inputs = torch.randn(n_samples, n_features, generator=gen, dtype=torch.float64)
    targets = torch.full((n_samples, 1), fill_value=LINEAR_EXACT_TARGET, dtype=torch.float64)
    ds = TensorDataset(inputs, targets)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def _assert_query_module_shapes(ihvp, influence_model, batch):
    """Assert that module reshape helpers preserve flat parameter counts."""
    grads = influence_model.batch_jacobian_tensor(tuple(batch))
    grads = grads.reshape(grads.shape[0], -1)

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
        assert int(np.prod(tuple(reshaped[layer_idx].shape[1:]))) == expected_flat
        assert int(np.prod(tuple(preconditioned[layer_idx].shape[1:]))) == expected_flat
        assert int(reshaped[layer_idx].shape[0]) == grads.shape[0]
        assert int(preconditioned[layer_idx].shape[0]) == grads.shape[0]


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
    reference_np = reference.detach().cpu().numpy().T
    approx_np = approx.detach().cpu().numpy().T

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


def test_maps_all_linear_layers(seed):
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    layer_map = LayerParameterMap(influence_model, backend)

    # Two linear layers, both should be supported
    assert layer_map.n_supported_layers == 2

    # First layer: Linear(4,3) -> 12 params
    info0 = layer_map.layers_info[0]
    assert info0.flat_start == 0
    assert info0.flat_end == 12  # 4*3
    assert not info0.has_bias

    # Second layer: Linear(3,2) -> 6 params
    info1 = layer_map.layers_info[1]
    assert info1.flat_start == 12
    assert info1.flat_end == 18  # 3*2
    assert not info1.has_bias

def test_target_layers_filter(seed):
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    # Only include layer 0
    layer_map = LayerParameterMap(influence_model, backend, target_layers=[0])
    assert layer_map.n_supported_layers == 1
    assert layer_map.layers_info[0].layer_idx == 0

def test_warns_on_unsupported_target_layer(seed):
    """If target_layers includes a non-linear layer, warn."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(4, 3, bias=False, dtype=torch.float64),
        nn.BatchNorm1d(3, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(3, 2, bias=False, dtype=torch.float64),
    )
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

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
    """Recursive collection should include supported nested layers."""
    model = _make_nested_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    top_level_map = LayerParameterMap(influence_model, backend, layer_collection="top_level")
    recursive_map = LayerParameterMap(influence_model, backend, layer_collection="recursive")

    assert top_level_map.n_supported_layers == 1
    assert recursive_map.n_supported_layers == 2

    recursive_names = {info.layer_name for info in recursive_map.layers_info}
    assert "0.0" in recursive_names
    assert "1" in recursive_names

def test_recursive_target_layers_filter(seed):
    """target_layers should apply to recursive traversal indices when recursive mode is used."""
    model = _make_nested_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    recursive_named_layers = backend.get_named_layers(model, recursive=True)
    nested_linear_idx = next(
        idx for idx, (name, layer) in enumerate(recursive_named_layers)
        if name == "0.0" and backend.is_linear_layer(layer)
    )

    recursive_map = LayerParameterMap(
        influence_model,
        backend,
        target_layers=[nested_linear_idx],
        layer_collection="recursive",
    )
    assert recursive_map.n_supported_layers == 1
    assert recursive_map.layers_info[0].layer_name == "0.0"

def test_invalid_layer_collection_raises(seed):
    """An invalid layer_collection value should raise ValueError."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = influence_model.backend

    with pytest.raises(ValueError, match="layer_collection"):
        LayerParameterMap(influence_model, backend, layer_collection="invalid")


# ---------------------------------------------------------------------------
# 2. K-FAC IHVP validation
# ---------------------------------------------------------------------------


def test_kfac_query_preconditioning_module_shapes(seed):
    """K-FAC should expose per-module reshape helpers for query batching."""
    model = _make_simple_mlp(seed)
    train_loader = _make_dataset(n_samples=12, seed=seed, batch_size=4)
    influence_model = InfluenceModel(model, start_layer=-1, loss_function=nn.MSELoss(reduction="none"))

    kfac = KfacIHVP(influence_model, train_loader, damping=1e-3)
    batch = next(iter(train_loader))
    _assert_query_module_shapes(kfac, influence_model, batch)


def test_ekfac_query_preconditioning_module_shapes(seed):
    """EK-FAC should expose per-module reshape helpers for query batching."""
    model = _make_simple_mlp(seed)
    train_loader = _make_dataset(n_samples=12, seed=seed, batch_size=4)
    influence_model = InfluenceModel(model, start_layer=-1, loss_function=nn.MSELoss(reduction="none"))

    ekfac = EkfacIHVP(influence_model, train_loader, damping=1e-3, n_ekfac_samples=None)
    batch = next(iter(train_loader))
    _assert_query_module_shapes(ekfac, influence_model, batch)


def test_kfac_matches_exact_on_linear_model(seed):
    """On a crafted linear setting, K-FAC should match ExactIHVP closely."""
    model = _make_single_layer_linear_model(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_linear_exact_dataset(n_samples=96, n_features=4, seed=123, batch_size=16)
    batch = next(iter(train_loader))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    exact_ihvp = ExactIHVP(influence_model, train_loader)
    kfac_ihvp = KfacIHVP(
        influence_model,
        train_loader,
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
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=128, n_features=4, n_outputs=2, seed=321, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=654, batch_size=8)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac_ihvp = KfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        fisher_type=fisher_type,
    )

    result = kfac_ihvp._compute_ihvp_single_batch(batch)
    result_np = result.detach().cpu().numpy()

    assert result.shape == (influence_model.nb_params, batch[0].shape[0])
    assert np.all(np.isfinite(result_np))
    assert np.median(np.linalg.norm(result_np, axis=0)) > 1e-10

def test_kfac_ihvp_deterministic(seed):
    """Empirical K-FAC should be deterministic for fixed data and seeds."""
    model = _make_nonlinear_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=96, n_features=4, n_outputs=2, seed=2024, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=18, n_features=4, n_outputs=2, seed=2025, batch_size=6)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    first = KfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        fisher_type="empirical",
    )
    second = KfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        fisher_type="empirical",
    )

    first_result = first._compute_ihvp_single_batch(batch).detach().cpu().numpy()
    second_result = second._compute_ihvp_single_batch(batch).detach().cpu().numpy()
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
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_linear_exact_dataset(n_samples=96, n_features=4, seed=123, batch_size=16)
    batch = next(iter(train_loader))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    exact_ihvp = ExactIHVP(influence_model, train_loader)
    approx_ihvp = ihvp_cls(influence_model, train_loader, **kwargs)

    # Reference: flat IHVP from ExactIHVP — shape (n_params, batch_size)
    exact_result = exact_ihvp._compute_ihvp_single_batch(batch)

    # Compute flat gradients, then apply per-module preconditioning
    grads = influence_model.batch_jacobian_tensor(tuple(batch))
    grads_flat = grads.reshape(grads.shape[0], -1)
    per_module = approx_ihvp.precondition_gradient_per_module(grads_flat)

    # Re-assemble the per-module tensors into a single flat vector per sample.
    # layer_map.layers_info is ordered by flat_start; concatenate slices in order.
    ordered_infos = sorted(
        [info for info in approx_ihvp.layer_map.layers_info if info.layer_idx in per_module],
        key=lambda info: info.flat_start,
    )
    pieces = [
        per_module[info.layer_idx].reshape(grads_flat.shape[0], -1)
        for info in ordered_infos
    ]
    approx_flat = torch.cat(pieces, dim=1)  # (batch_size, n_params)
    # Transpose to (n_params, batch_size) to match exact_result convention
    approx_result = approx_flat.T

    metrics = _compute_alignment_metrics(exact_result, approx_result)
    assert metrics["median_cosine"] > 0.99, metrics
    assert metrics["median_relative_error"] < 1.5e-1, metrics


# ---------------------------------------------------------------------------
# 3. EK-FAC IHVP validation
# ---------------------------------------------------------------------------


def test_ekfac_matches_exact_on_linear_model(seed):
    """On a crafted linear setting, EK-FAC should match ExactIHVP closely."""
    model = _make_single_layer_linear_model(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_linear_exact_dataset(n_samples=96, n_features=4, seed=123, batch_size=16)
    batch = next(iter(train_loader))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    exact_ihvp = ExactIHVP(influence_model, train_loader)
    ekfac_ihvp = EkfacIHVP(
        influence_model,
        train_loader,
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
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=128, n_features=4, n_outputs=2, seed=321, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=654, batch_size=8)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    ekfac_ihvp = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        fisher_type=fisher_type,
        n_ekfac_samples=128,
    )

    result = ekfac_ihvp._compute_ihvp_single_batch(batch)
    result_np = result.detach().cpu().numpy()

    assert result.shape == (influence_model.nb_params, batch[0].shape[0])
    assert np.all(np.isfinite(result_np))
    assert np.median(np.linalg.norm(result_np, axis=0)) > 1e-10

def test_ekfac_ihvp_deterministic(seed):
    """Empirical EK-FAC should be deterministic for fixed data and seeds."""
    model = _make_nonlinear_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=96, n_features=4, n_outputs=2, seed=2024, batch_size=16)
    batch = next(iter(_make_dataset(n_samples=18, n_features=4, n_outputs=2, seed=2025, batch_size=6)))

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    first = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        fisher_type="empirical",
        n_ekfac_samples=96,
    )
    second = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        fisher_type="empirical",
        n_ekfac_samples=96,
    )

    first_result = first._compute_ihvp_single_batch(batch).detach().cpu().numpy()
    second_result = second._compute_ihvp_single_batch(batch).detach().cpu().numpy()
    assert np.allclose(first_result, second_result, rtol=1e-10, atol=1e-12)

def test_ekfac_enum_from_string():
    """IHVPCalculator.from_string('ekfac') should return Ekfac enum."""
    calc = IHVPCalculator.from_string('ekfac')
    assert calc is IHVPCalculator.Ekfac
    assert calc.value is EkfacIHVP


# ---------------------------------------------------------------------------
# 4. Factor checkpointing
# ---------------------------------------------------------------------------


def test_kfac_factor_checkpoint_roundtrip(seed, tmp_path):
    """K-FAC checkpoint load should reproduce the same IHVP output."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=16, n_features=4, n_outputs=2, seed=123, batch_size=4)
    batch = next(iter(train_loader))
    checkpoint_dir = str(tmp_path / "kfac_factors")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    computed = KfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        factors_path=checkpoint_dir,
    )
    computed_result = computed._compute_ihvp_single_batch(batch)

    loaded = KfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        factors_path=checkpoint_dir,
    )
    loaded_result = loaded._compute_ihvp_single_batch(batch)

    assert np.allclose(
        computed_result.detach().cpu().numpy(),
        loaded_result.detach().cpu().numpy(),
        atol=1e-10,
        rtol=1e-8,
    )

def test_kfac_checkpoint_load_skips_recompute(seed, tmp_path, monkeypatch):
    """Existing K-FAC checkpoint should avoid factor recomputation."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=123, batch_size=4)
    checkpoint_dir = str(tmp_path / "kfac_skip_recompute")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    _ = KfacIHVP(influence_model, train_loader, damping=1e-3, factors_path=checkpoint_dir)

    def _raise_if_recomputed(*_args, **_kwargs):
        raise AssertionError("K-FAC factors were recomputed instead of loaded from checkpoint")

    monkeypatch.setattr(KroneckerFactors, "_compute_factors", _raise_if_recomputed)

    loaded = KfacIHVP(influence_model, train_loader, damping=1e-3, factors_path=checkpoint_dir)
    assert isinstance(loaded, KfacIHVP)

def test_kfac_checkpoint_layer_mismatch_raises(seed, tmp_path):
    """Layer signature mismatch should raise a clear checkpoint error."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=321, batch_size=4)
    checkpoint_dir = str(tmp_path / "kfac_mismatch")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    _ = KfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        target_layers=[0],
        factors_path=checkpoint_dir,
    )

    with pytest.raises(ValueError, match="layer signature mismatch"):
        KfacIHVP(
            influence_model,
            train_loader,
            damping=1e-3,
            target_layers=[1],
            factors_path=checkpoint_dir,
        )

def test_ekfac_factor_checkpoint_roundtrip(seed, tmp_path):
    """EK-FAC checkpoint load should reproduce the same IHVP output."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=16, n_features=4, n_outputs=2, seed=456, batch_size=4)
    batch = next(iter(train_loader))
    checkpoint_dir = str(tmp_path / "ekfac_factors")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    computed = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )
    computed_result = computed._compute_ihvp_single_batch(batch)

    loaded = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )
    loaded_result = loaded._compute_ihvp_single_batch(batch)

    assert np.allclose(
        computed_result.detach().cpu().numpy(),
        loaded_result.detach().cpu().numpy(),
        atol=1e-10,
        rtol=1e-8,
    )

def test_ekfac_checkpoint_load_skips_recompute(seed, tmp_path, monkeypatch):
    """Existing EK-FAC checkpoint should avoid corrected-eigenvalue recomputation."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=654, batch_size=4)
    checkpoint_dir = str(tmp_path / "ekfac_skip_recompute")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    _ = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )

    def _raise_if_recomputed(*_args, **_kwargs):
        raise AssertionError("EK-FAC factors were recomputed instead of loaded from checkpoint")

    monkeypatch.setattr(EKFACFactors, "_estimate_corrected_eigenvalues", _raise_if_recomputed)

    loaded = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        factors_path=checkpoint_dir,
        n_ekfac_samples=None,
    )
    assert isinstance(loaded, EkfacIHVP)

def test_kfac_factory_uses_checkpoint(seed, tmp_path, monkeypatch):
    """Factory should pass checkpoint options through to K-FAC IHVP."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=777, batch_size=4)
    checkpoint_dir = str(tmp_path / "kfac_factory_checkpoint")

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    factory = KfacIHVPFactory(damping=1e-3, factors_path=checkpoint_dir)
    _ = factory.build(influence_model, train_loader)
    assert (tmp_path / "kfac_factory_checkpoint" / "metadata.json").exists()

    def _raise_if_recomputed(*_args, **_kwargs):
        raise AssertionError("Factory build recomputed factors instead of loading checkpoint")

    monkeypatch.setattr(KroneckerFactors, "_compute_factors", _raise_if_recomputed)
    loaded = factory.build(influence_model, train_loader)
    assert isinstance(loaded, KfacIHVP)


# ---------------------------------------------------------------------------
# 5. Integration: HVP not supported
# ---------------------------------------------------------------------------


def test_kfac_hvp_raises(seed):
    """K-FAC compute_hvp should raise NotImplementedError."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=10, n_features=4, n_outputs=2, seed=123, batch_size=5)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac = KfacIHVP(influence_model, train_loader, damping=1e-3)

    batch = next(iter(train_loader))
    with pytest.raises(NotImplementedError):
        kfac._compute_hvp_single_batch(batch)

def test_ekfac_hvp_raises(seed):
    """EK-FAC compute_hvp should raise NotImplementedError."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=10, n_features=4, n_outputs=2, seed=123, batch_size=5)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    ekfac = EkfacIHVP(influence_model, train_loader, damping=1e-3)

    batch = next(iter(train_loader))
    with pytest.raises(NotImplementedError):
        ekfac._compute_hvp_single_batch(batch)


# ---------------------------------------------------------------------------
# 6. Model with bias
# ---------------------------------------------------------------------------


def test_kfac_with_bias_runs(seed):
    """K-FAC should work with biased layers without errors."""
    model = _make_simple_mlp_with_bias(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=10, n_features=4, n_outputs=2, seed=123, batch_size=5)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac = KfacIHVP(influence_model, train_loader, damping=1e-3)

    batch = next(iter(train_loader))
    result = kfac._compute_ihvp_single_batch(batch)
    # nb_params = 4*3 + 3 + 3*2 + 2 = 23
    assert result.shape[0] == influence_model.nb_params


# ---------------------------------------------------------------------------
# 7. Memory partitioning options
# ---------------------------------------------------------------------------


def test_invalid_partition_sizes_raise(seed):
    """Invalid partition sizes should raise explicit errors."""
    model = _make_simple_mlp(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=12, n_features=4, n_outputs=2, seed=123, batch_size=4)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    with pytest.raises(ValueError, match="module_partition_size"):
        KfacIHVP(
            influence_model,
            train_loader,
            module_partition_size=0,
        )

def test_kfac_memory_options_match_baseline(seed):
    """K-FAC memory partitioning options should preserve results."""
    model = _make_simple_mlp_with_bias(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=777, batch_size=4)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    baseline = KfacIHVP(influence_model, train_loader, damping=1e-3)
    partitioned = KfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        module_partition_size=1,
        offload_activations_to_cpu=True,
    )

    for info in baseline.layer_map.layers_info:
        idx = info.layer_idx
        assert torch.allclose(
            baseline.factors.A[idx],
            partitioned.factors.A[idx],
            rtol=1e-6,
            atol=1e-8,
        )
        assert torch.allclose(
            baseline.factors.G[idx],
            partitioned.factors.G[idx],
            rtol=1e-6,
            atol=1e-8,
        )

    batch = next(iter(train_loader))
    baseline_ihvp = baseline._compute_ihvp_single_batch(batch)
    partitioned_ihvp = partitioned._compute_ihvp_single_batch(batch)
    assert torch.allclose(
        baseline_ihvp,
        partitioned_ihvp,
        rtol=1e-5,
        atol=1e-7,
    )

def test_ekfac_memory_options_match_baseline(seed):
    """EK-FAC memory partitioning options should preserve results."""
    model = _make_simple_mlp_with_bias(seed=seed)
    loss_fn = nn.MSELoss(reduction="none")
    train_loader = _make_dataset(n_samples=24, n_features=4, n_outputs=2, seed=999, batch_size=4)

    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    baseline = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        n_ekfac_samples=24,
    )
    partitioned = EkfacIHVP(
        influence_model,
        train_loader,
        damping=1e-3,
        n_ekfac_samples=24,
        module_partition_size=1,
        offload_activations_to_cpu=True,
    )

    for info in baseline.layer_map.layers_info:
        idx = info.layer_idx
        assert torch.allclose(
            baseline.factors.Lambda_corrected[idx],
            partitioned.factors.Lambda_corrected[idx],
            rtol=1e-6,
            atol=1e-8,
        )

    batch = next(iter(train_loader))
    baseline_ihvp = baseline._compute_ihvp_single_batch(batch)
    partitioned_ihvp = partitioned._compute_ihvp_single_batch(batch)
    assert torch.allclose(
        baseline_ihvp,
        partitioned_ihvp,
        rtol=1e-5,
        atol=1e-7,
    )


# ---------------------------------------------------------------------------
# 6. Independent-oracle merge-gate tests (Phases 1 & 2)
# ---------------------------------------------------------------------------

def _direct_per_example_param_grads_pytorch(model, params, loss_fn, x_all, y_all):
    """Differentiate each example directly wrt *params* (independent oracle)."""
    per_example = []
    for i in range(x_all.shape[0]):
        model.zero_grad(set_to_none=True)
        pred = model(x_all[i:i + 1])
        loss = loss_fn(pred, y_all[i:i + 1]).sum()
        grads = torch.autograd.grad(loss, params)
        per_example.append([g.detach().cpu().numpy() for g in grads])
    return per_example


def test_biased_multi_output_linear_matches_independent_dense_oracle_pytorch():
    """K-FAC and EK-FAC must match dense solves on a biased multi-output layer."""
    torch.manual_seed(17)
    layer = nn.Linear(4, 3, bias=True, dtype=torch.float64)
    model = nn.Sequential(layer)
    loss_fn = nn.MSELoss(reduction="none")

    x = torch.randn(10, 4, dtype=torch.float64)
    y = torch.randn(10, 3, dtype=torch.float64)
    train_loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
    influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    damping = 0.25
    kfac = KfacIHVP(influence_model, train_loader, damping=damping, fisher_type="empirical")
    ekfac = EkfacIHVP(influence_model, train_loader, damping=damping, fisher_type="empirical")

    # Build independent oracles directly from inputs, outputs, and direct autograd grads
    x_np = x.detach().numpy()
    x_aug = np.concatenate([x_np, np.ones((x_np.shape[0], 1), dtype=np.float64)], axis=1)
    preds = layer(x).detach().numpy()
    deltas = 2.0 * (preds - y.detach().numpy())  # d/dz sum((z - y)^2)

    A_oracle = (x_aug.T @ x_aug) / x_np.shape[0]
    G_oracle = (deltas.T @ deltas) / x_np.shape[0]
    _, q_a_oracle = np.linalg.eigh(A_oracle)
    _, q_g_oracle = np.linalg.eigh(G_oracle)

    # Independent per-example parameter gradients -> augmented matrix M_s = [dW, db]
    direct_grads = _direct_per_example_param_grads_pytorch(model, [layer.weight, layer.bias], loss_fn, x, y)
    m_list = [np.concatenate([dw, db[:, None]], axis=1) for dw, db in direct_grads]
    lam_ekfac_oracle = np.mean([(q_g_oracle.T @ m @ q_a_oracle) ** 2 for m in m_list], axis=0)

    # Permutation from row-major augmented [W(n_out, n_in), b(n_out, 1)] to flat [vec(W), b]
    n_out, n_in = 3, 4
    n_in_eff = n_in + 1
    perm_aug_to_flat = []
    for r in range(n_out):
        for c in range(n_in):
            perm_aug_to_flat.append(r * n_in_eff + c)
    for r in range(n_out):
        perm_aug_to_flat.append(r * n_in_eff + n_in)

    F_kfac_aug = np.kron(G_oracle, A_oracle)
    F_kfac_flat = F_kfac_aug[np.ix_(perm_aug_to_flat, perm_aug_to_flat)]

    Q_kron = np.kron(q_g_oracle, q_a_oracle)
    F_ekfac_aug = Q_kron @ np.diag(lam_ekfac_oracle.reshape(-1)) @ Q_kron.T
    F_ekfac_flat = F_ekfac_aug[np.ix_(perm_aug_to_flat, perm_aug_to_flat)]

    v = torch.randn(4, n_out * n_in_eff, dtype=torch.float64)
    v_np = v.numpy()

    kfac_out = kfac.precondition_gradient(v).detach().numpy()
    ekfac_out = ekfac.precondition_gradient(v).detach().numpy()

    kfac_expected = np.linalg.solve(F_kfac_flat + damping * np.eye(n_out * n_in_eff), v_np.T)
    ekfac_expected = np.linalg.solve(F_ekfac_flat + damping * np.eye(n_out * n_in_eff), v_np.T)

    np.testing.assert_allclose(kfac_out, kfac_expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ekfac_out, ekfac_expected, rtol=1e-10, atol=1e-10)


def test_frozen_bias_and_reordered_watched_params_pytorch():
    """Frozen bias must be excluded from A; bias-only selection must raise; reordered weights must work."""
    from deel.influenciae.common import BaseInfluenceModel

    torch.manual_seed(21)
    layer = nn.Linear(4, 3, bias=True, dtype=torch.float64)
    layer.bias.requires_grad_(False)
    model = nn.Sequential(layer)
    loss_fn = nn.MSELoss(reduction="none")

    x = torch.randn(8, 4, dtype=torch.float64)
    y = torch.randn(8, 3, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    kfac = KfacIHVP(inf_model, loader, damping=0.1)
    assert kfac.layer_map.layers_info[0].has_bias is False
    assert tuple(kfac.factors.A[0].shape) == (4, 4)

    v = torch.randn(2, 12, dtype=torch.float64)
    out = kfac.precondition_gradient(v).detach().numpy()
    F_oracle = np.kron(kfac.factors.G[0].numpy(), kfac.factors.A[0].numpy())
    expected = np.linalg.solve(F_oracle + 0.1 * np.eye(12), v.numpy().T)
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-10)

    # Bias-only watched parameter must raise at mapping time
    layer2 = nn.Linear(4, 3, bias=True, dtype=torch.float64)
    model2 = nn.Sequential(layer2)
    bias_only_model = BaseInfluenceModel(model2, weights_to_watch=[layer2.bias], loss_function=loss_fn)
    with pytest.raises(ValueError, match="watched bias"):
        LayerParameterMap(bias_only_model, bias_only_model.backend)

    # Reordered [bias, weight] must match canonical [weight, bias] after permutation
    canon_model = BaseInfluenceModel(model2, weights_to_watch=[layer2.weight, layer2.bias], loss_function=loss_fn)
    rev_model = BaseInfluenceModel(model2, weights_to_watch=[layer2.bias, layer2.weight], loss_function=loss_fn)
    ek_canon = EkfacIHVP(canon_model, loader, damping=0.1)
    ek_rev = EkfacIHVP(rev_model, loader, damping=0.1)
    v_w = torch.randn(3, 12, dtype=torch.float64)
    v_b = torch.randn(3, 3, dtype=torch.float64)
    out_canon = ek_canon.precondition_gradient(torch.cat([v_w, v_b], dim=1)).detach().numpy()
    out_rev = ek_rev.precondition_gradient(torch.cat([v_b, v_w], dim=1)).detach().numpy()
    np.testing.assert_allclose(out_rev[:3], out_canon[12:], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out_rev[3:], out_canon[:12], rtol=1e-10, atol=1e-10)


def test_sequence_linear_and_masked_positions_pytorch():
    """3-D sequence Linear must tie factors to kernel dims, include cross-terms, and honor masks."""
    torch.manual_seed(31)
    layer = nn.Linear(4, 3, bias=True, dtype=torch.float64)
    model = nn.Sequential(layer)
    loss_fn = nn.MSELoss(reduction="none")

    x = torch.randn(6, 5, 4, dtype=torch.float64)
    y = torch.randn(6, 5, 3, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, loader, damping=0.1)
    assert tuple(ekfac.factors.A[0].shape) == (5, 5)
    assert tuple(ekfac.factors.G[0].shape) == (3, 3)

    # Independent per-example oracle
    direct_grads = _direct_per_example_param_grads_pytorch(model, [layer.weight, layer.bias], loss_fn, x, y)
    q_a = ekfac.factors.Q_A[0].numpy()
    q_g = ekfac.factors.Q_G[0].numpy()
    lam_oracle = np.mean(
        [(q_g.T @ np.concatenate([dw, db[:, None]], axis=1) @ q_a) ** 2 for dw, db in direct_grads],
        axis=0,
    ).reshape(-1)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[0].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)

    # Masked positions (last 2 tokens masked via sample_weight=0) must match unmasked 3-token prefix
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]] * 6, dtype=torch.float64)
    x_pad = x.clone()
    x_pad[:, 3:, :] = 50.0  # Huge values on masked tokens must NOT pollute A
    masked_loader = DataLoader(TensorDataset(x_pad, y, mask), batch_size=3, shuffle=False)
    prefix_loader = DataLoader(TensorDataset(x[:, :3, :], y[:, :3, :]), batch_size=3, shuffle=False)

    ek_masked = EkfacIHVP(inf_model, masked_loader, damping=0.1)
    ek_prefix = EkfacIHVP(inf_model, prefix_loader, damping=0.1)
    np.testing.assert_allclose(ek_masked.factors.A[0].numpy(), ek_prefix.factors.A[0].numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ek_masked.factors.G[0].numpy(), ek_prefix.factors.G[0].numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        ek_masked.factors.Lambda_corrected[0].numpy(),
        ek_prefix.factors.Lambda_corrected[0].numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_two_location_scalar_conv_and_conv_validation_pytorch():
    """Two-location scalar conv must yield EK-FAC Lambda_corrected == 4 (not 1) and reject invalid convs."""
    conv = nn.Conv2d(1, 1, kernel_size=1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        conv.weight.fill_(1.0)
    model = nn.Sequential(conv)
    # Linear loss sum(pred) -> dL/dz = 1 at both spatial locations
    loss_fn = lambda pred, target: (pred - target)  # noqa: E731

    x = torch.ones(1, 1, 1, 2, dtype=torch.float64)
    y = torch.zeros(1, 1, 1, 2, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=1, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, loader, damping=0.0)
    np.testing.assert_allclose(ekfac.factors.A[0].numpy(), np.array([[1.0]]), atol=1e-12)
    np.testing.assert_allclose(ekfac.factors.G[0].numpy(), np.array([[2.0]]), atol=1e-12)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[0].numpy(), np.array([4.0]), atol=1e-12)

    # Unsupported Conv2d configurations must fail at boundary
    bad_grouped = nn.Sequential(nn.Conv2d(2, 2, kernel_size=1, groups=2, dtype=torch.float64))
    bad_model = InfluenceModel(bad_grouped, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    bad_loader = DataLoader(TensorDataset(torch.ones(2, 2, 3, 3, dtype=torch.float64), torch.zeros(2, 2, 3, 3, dtype=torch.float64)), batch_size=2)
    with pytest.raises(ValueError, match="groups"):
        KfacIHVP(bad_model, bad_loader, damping=1e-3)

    bad_pad = nn.Sequential(nn.Conv2d(1, 1, kernel_size=3, padding=1, padding_mode="reflect", dtype=torch.float64))
    bad_pad_model = InfluenceModel(bad_pad, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    bad_pad_loader = DataLoader(TensorDataset(torch.ones(2, 1, 4, 4, dtype=torch.float64), torch.zeros(2, 1, 4, 4, dtype=torch.float64)), batch_size=2)
    with pytest.raises(ValueError, match="padding_mode"):
        KfacIHVP(bad_pad_model, bad_pad_loader, damping=1e-3)

    # padding='same' Conv2d with bias must match direct per-example parameter gradient oracle
    torch.manual_seed(44)
    same_conv = nn.Conv2d(2, 3, kernel_size=3, padding="same", bias=True, dtype=torch.float64)
    same_model = nn.Sequential(same_conv)
    x_c = torch.randn(4, 2, 5, 5, dtype=torch.float64)
    y_c = torch.randn(4, 3, 5, 5, dtype=torch.float64)
    same_loader = DataLoader(TensorDataset(x_c, y_c), batch_size=2, shuffle=False)
    same_inf = InfluenceModel(same_model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    ek_same = EkfacIHVP(same_inf, same_loader, damping=0.1)
    direct = _direct_per_example_param_grads_pytorch(same_model, [same_conv.weight, same_conv.bias], nn.MSELoss(reduction="none"), x_c, y_c)
    q_a = ek_same.factors.Q_A[0].numpy()
    q_g = ek_same.factors.Q_G[0].numpy()
    lam_oracle = np.mean(
        [(q_g.T @ np.concatenate([dw.reshape(3, -1), db[:, None]], axis=1) @ q_a) ** 2 for dw, db in direct],
        axis=0,
    ).reshape(-1)
    np.testing.assert_allclose(ek_same.factors.Lambda_corrected[0].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)


def test_shared_module_called_twice_matches_oracle_pytorch():
    """A module invoked twice per forward pass must pair each call and sum gradients per example."""
    class SharedTwice(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Linear(3, 3, bias=True, dtype=torch.float64)

        def forward(self, x):
            h = torch.tanh(self.shared(x))
            return self.shared(h)

    torch.manual_seed(55)
    model = SharedTwice()
    loss_fn = nn.MSELoss(reduction="none")
    x = torch.randn(8, 3, dtype=torch.float64)
    y = torch.randn(8, 3, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, loader, damping=0.1)
    direct = _direct_per_example_param_grads_pytorch(model, [model.shared.weight, model.shared.bias], loss_fn, x, y)
    q_a = ekfac.factors.Q_A[0].numpy()
    q_g = ekfac.factors.Q_G[0].numpy()
    lam_oracle = np.mean(
        [(q_g.T @ np.concatenate([dw, db[:, None]], axis=1) @ q_a) ** 2 for dw, db in direct],
        axis=0,
    ).reshape(-1)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[0].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)


def test_pytorch_factors_detached_from_autograd_graph():
    """Retained factors, eigendecompositions, and IHVP outputs must not retain autograd graphs."""
    model = _make_nonlinear_mlp(seed=66)
    loss_fn = nn.MSELoss(reduction="none")
    loader = _make_dataset(n_samples=20, n_features=4, n_outputs=2, seed=66, batch_size=2)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, loader, damping=1e-2)
    for info in ekfac.layer_map.layers_info:
        idx = info.layer_idx
        for tensor in (
            ekfac.factors.A[idx],
            ekfac.factors.G[idx],
            ekfac.factors.Q_A[idx],
            ekfac.factors.Q_G[idx],
            ekfac.factors.Lambda_corrected[idx],
        ):
            assert tensor.requires_grad is False
            assert tensor.grad_fn is None

    v = torch.randn(3, inf_model.nb_params, dtype=torch.float64)
    out = ekfac.precondition_gradient(v)
    assert out.requires_grad is False
    assert out.grad_fn is None


def test_true_fisher_analytic_gaussian_and_categorical_pytorch():
    """True Fisher must match analytic Gaussian (0.5*sum(sq)) and enumerated Categorical Fisher."""
    # 1. Analytic Gaussian Fisher: G -> I_d
    torch.manual_seed(77)
    lin = nn.Linear(3, 2, bias=False, dtype=torch.float64)
    model_reg = nn.Sequential(lin)
    x_reg = torch.randn(4000, 3, dtype=torch.float64)
    y_reg = torch.randn(4000, 2, dtype=torch.float64)
    loader_reg = DataLoader(TensorDataset(x_reg, y_reg), batch_size=500, shuffle=False)
    inf_reg = InfluenceModel(model_reg, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    kfac_reg = KfacIHVP(inf_reg, loader_reg, damping=1e-3, fisher_type="true")
    np.testing.assert_allclose(kfac_reg.factors.G[0].numpy(), np.eye(2), atol=0.08)

    # 2. Enumerated Categorical Fisher: G -> E[diag(p) - p p^T]
    torch.manual_seed(78)
    clf = nn.Linear(3, 3, bias=True, dtype=torch.float64)
    model_clf = nn.Sequential(clf)
    x_base = torch.randn(4, 3, dtype=torch.float64)
    x_rep = x_base.repeat(1000, 1)
    y_rep = torch.zeros(4000, dtype=torch.long)
    loader_clf = DataLoader(TensorDataset(x_rep, y_rep), batch_size=500, shuffle=False)
    inf_clf = InfluenceModel(model_clf, start_layer=0, last_layer=-1, loss_function=nn.CrossEntropyLoss(reduction="none"))
    kfac_clf = KfacIHVP(inf_clf, loader_clf, damping=1e-3, fisher_type="true")

    with torch.no_grad():
        probs = torch.softmax(clf(x_base), dim=-1).numpy()
    G_exact = np.mean([np.diag(p) - np.outer(p, p) for p in probs], axis=0)
    np.testing.assert_allclose(kfac_clf.factors.G[0].numpy(), G_exact, atol=0.03)

    # 3. Unsupported losses must raise instead of falling back silently
    inf_l1 = InfluenceModel(model_reg, start_layer=0, last_layer=-1, loss_function=nn.L1Loss(reduction="none"))
    with pytest.raises(ValueError, match="fisher_type='true'"):
        KfacIHVP(inf_l1, loader_reg, fisher_type="true")

    inf_smooth = InfluenceModel(
        model_clf, start_layer=0, last_layer=-1, loss_function=nn.CrossEntropyLoss(reduction="none", label_smoothing=0.1)
    )
    with pytest.raises(ValueError, match="label_smoothing"):
        KfacIHVP(inf_smooth, loader_clf, fisher_type="true")


def test_ekfac_relative_damping_and_singular_block_pytorch():
    """Verify default scalar damping, relative 0.1*mean(Lambda_l) damping, and singular-block handling."""
    torch.manual_seed(88)
    l1 = nn.Linear(3, 2, bias=False, dtype=torch.float64)
    l2 = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        l1.weight.mul_(50.0)
        l2.weight.mul_(0.05)
    model = nn.Sequential(l1, l2)
    x = torch.randn(12, 3, dtype=torch.float64)
    y = torch.randn(12, 2, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))

    # Defaults remain empirical Fisher and scalar damping=1e-4
    ek_default = EkfacIHVP(inf_model, loader)
    assert ek_default.fisher_type == "empirical"
    assert ek_default.damping_mode == "scalar"
    assert ek_default.damping == pytest.approx(1e-4)

    # Relative damping lambda_l = 0.1 * mean(Lambda_l)
    ek_rel = EkfacIHVP(inf_model, loader, damping_mode="relative")
    assert ek_rel.damping == pytest.approx(0.1)
    v = torch.randn(2, inf_model.nb_params, dtype=torch.float64)
    out_rel = ek_rel.precondition_gradient(v).detach().numpy()

    for info in ek_rel.layer_map.layers_info:
        idx = info.layer_idx
        lam = ek_rel.factors.Lambda_corrected[idx].numpy()
        expected_lam_l = 0.1 * np.mean(lam)
        assert float(ek_rel.layer_damping[idx].numpy()) == pytest.approx(expected_lam_l, rel=1e-12)
        q_a = ek_rel.factors.Q_A[idx].numpy()
        q_g = ek_rel.factors.Q_G[idx].numpy()
        Q_kron = np.kron(q_g, q_a)
        block = Q_kron @ np.diag(lam + expected_lam_l) @ Q_kron.T
        v_slice = v[:, info.weight_flat_start:info.weight_flat_end].numpy().T
        np.testing.assert_allclose(
            out_rel[info.weight_flat_start:info.weight_flat_end],
            np.linalg.solve(block, v_slice),
            rtol=1e-10,
            atol=1e-10,
        )

    # Singular zero-curvature block under relative damping
    with torch.no_grad():
        l2.weight.zero_()
    ek_zero = EkfacIHVP(inf_model, loader, damping_mode="relative", singular_block_policy="zero")
    out_zero = ek_zero.precondition_gradient(v).detach().numpy()
    assert np.all(np.isfinite(out_zero))
    # First layer has zero gradient -> zero curvature -> zeroed by pseudoinverse policy
    np.testing.assert_allclose(out_zero[:6], 0.0, atol=1e-12)

    with pytest.raises(ValueError, match="Singular curvature block"):
        EkfacIHVP(inf_model, loader, damping_mode="relative", singular_block_policy="raise")


def test_checkpoint_schema_v1_rejected_pytorch(tmp_path):
    """Pre-fix schema v1-v3 checkpoints must be rejected; overwrite_factors=True writes v4."""
    import json

    model = _make_simple_mlp(seed=99)
    loader = _make_dataset(n_samples=8, n_features=4, n_outputs=2, seed=99, batch_size=4)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))

    for old_version in (1, 2, 3):
        ckpt_dir = tmp_path / f"old_v{old_version}_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_text(
            json.dumps({"schema_version": old_version, "method": "kfac"}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="schema version"):
            KfacIHVP(inf_model, loader, factors_path=str(ckpt_dir))
        with pytest.raises(ValueError, match="schema version"):
            EkfacIHVP(inf_model, loader, factors_path=str(ckpt_dir))

    # overwrite_factors=True replaces a stale v3 checkpoint with v4 and reloads cleanly
    v3_dir = tmp_path / "old_v3_ckpt"
    fresh = EkfacIHVP(inf_model, loader, damping=0.1, factors_path=str(v3_dir), overwrite_factors=True)
    reloaded = EkfacIHVP(inf_model, loader, damping=0.1, factors_path=str(v3_dir))
    v = torch.ones((1, inf_model.nb_params), dtype=next(model.parameters()).dtype)
    np.testing.assert_allclose(
        fresh.precondition_gradient(v).detach().numpy(),
        reloaded.precondition_gradient(v).detach().numpy(),
        atol=0.0,
    )


# ---------------------------------------------------------------------------
# 8. Follow-up correctness & hygiene regression gates (PyTorch)
# ---------------------------------------------------------------------------


def _direct_weighted_per_example_grads_pytorch(model, weights, loss_fn, x_all, y_all, sw_all=None):
    """Differentiate the explicitly left-aligned weighted loss one example at a time."""
    per_example = []
    for i in range(x_all.shape[0]):
        pred = model(x_all[i:i + 1])
        loss = loss_fn(pred, y_all[i:i + 1])
        if sw_all is not None:
            w = sw_all[i:i + 1].to(device=loss.device, dtype=loss.dtype)
            while w.ndim < loss.ndim:
                w = w.unsqueeze(-1)
            loss = loss * w
        grads = torch.autograd.grad(loss.sum(), weights, allow_unused=True)
        per_example.append([
            (g.detach().cpu().numpy() if g is not None else np.zeros(p.shape, dtype=np.float64))
            for g, p in zip(grads, weights)
        ])
    return per_example


def _collect_first_order_scores_pytorch(calc, train_loader, query_loader):
    """Collect public train-side and query-side influence score matrices of shape (n_query, n_train)."""
    train_rows = []
    for _query_batch, scores_ds in calc.estimate_influence_values_in_batches(query_loader, train_loader):
        per_train = [scores.detach().cpu().numpy() for _train_batch, scores in scores_ds]
        train_rows.append(np.concatenate(per_train, axis=1))
    train_mat = np.concatenate(train_rows, axis=0)

    query_rows = []
    for _query_batch, scores_ds in calc.estimate_influence_values_query_batched(query_loader, train_loader):
        per_train = [scores.detach().cpu().numpy() for _train_batch, scores in scores_ds]
        query_rows.append(np.concatenate(per_train, axis=1))
    query_mat = np.concatenate(query_rows, axis=0)
    return train_mat, query_mat


@pytest.mark.parametrize("shared_mask", [False, True])
def test_left_aligned_sample_weight_broadcasting_pytorch(shared_mask):
    """Per-example and shared token masks agree across the batch and Jacobian paths."""
    layer = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    model = nn.Sequential(layer)
    loss_fn = nn.MSELoss(reduction="none")
    x = torch.tensor([[[1.0], [3.0], [5.0]], [[2.0], [4.0], [6.0]]], dtype=torch.float64)
    y = torch.zeros_like(x)
    mask = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    if not shared_mask:
        mask = mask.repeat(2, 1)

    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    backend = inf_model.backend
    weights = inf_model.weights

    # Differentiate each example with its first token selected: d(x*w)^2/dw = 2*x^2.
    per_example_loss = (loss_fn(model(x), y) * mask.unsqueeze(-1)).sum(dim=(1, 2))
    direct_jac = np.array([
        torch.autograd.grad(loss, weights, retain_graph=True)[0].item()
        for loss in per_example_loss
    ]).reshape(-1, 1)
    np.testing.assert_allclose(direct_jac, np.array([[2.0], [8.0]]), atol=1e-12)

    loss_val = backend.compute_loss(model, loss_fn, x, y, mask)
    assert tuple(loss_val.shape) == (2, 3, 1)
    np.testing.assert_allclose(loss_val.sum().detach().numpy(), 5.0, atol=1e-12)

    grad_val = backend.compute_gradient(model, weights, loss_fn, x, y, mask).detach().numpy()
    jac_public = backend.compute_jacobian(model, weights, loss_fn, x, y, mask).detach().numpy()
    jac_vmap = backend._compute_jacobian_vmap(model, weights, loss_fn, x, y, mask).detach().numpy()
    jac_loop = backend._compute_jacobian_loop(model, weights, loss_fn, x, y, mask).detach().numpy()

    np.testing.assert_allclose(grad_val, direct_jac.sum(axis=0), atol=1e-12)
    np.testing.assert_allclose(jac_public, direct_jac, atol=1e-12)
    np.testing.assert_allclose(jac_vmap, direct_jac, atol=1e-12)
    np.testing.assert_allclose(jac_loop, direct_jac, atol=1e-12)

    # Incompatible leading dimensions must raise ValueError
    bad_mask = torch.ones(1, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="incompatible"):
        backend.compute_loss(model, loss_fn, x, y, bad_mask)

    bad_batch = torch.ones(3, 3, dtype=torch.float64)
    for differentiate in (backend.compute_jacobian, backend._compute_jacobian_loop):
        with pytest.raises(ValueError, match="input batch size"):
            differentiate(model, weights, loss_fn, x, y, bad_batch)


def test_masked_curvature_and_public_scoring_oracle_pytorch():
    """Aligned mask, reversed tokens (diag=64), and flattened-token rejection against independent oracle."""
    from deel.influenciae.influence import FirstOrderInfluenceCalculator

    loss_fn = nn.MSELoss(reduction="none")
    damping = 0.25

    # 1. Aligned token mask on 3-scalar-token sequence: compare diagonal and public train/query scores
    torch.manual_seed(201)
    layer = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    model = nn.Sequential(layer)
    x_train = torch.tensor([[[1.0], [3.0], [5.0]], [[2.0], [4.0], [6.0]]], dtype=torch.float64)
    y_train = torch.zeros(2, 3, 1, dtype=torch.float64)
    sw_train = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.5, 0.0]], dtype=torch.float64)
    x_query = torch.tensor([[[1.0], [7.0], [9.0]]], dtype=torch.float64)
    y_query = torch.zeros(1, 3, 1, dtype=torch.float64)
    sw_query = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)

    train_loader = DataLoader(TensorDataset(x_train, y_train, sw_train), batch_size=2, shuffle=False)
    query_loader = DataLoader(TensorDataset(x_query, y_query, sw_query), batch_size=1, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ekfac = EkfacIHVP(inf_model, train_loader, damping=damping)
    direct_train = _direct_weighted_per_example_grads_pytorch(model, [layer.weight], loss_fn, x_train, y_train, sw_train)
    direct_query = _direct_weighted_per_example_grads_pytorch(model, [layer.weight], loss_fn, x_query, y_query, sw_query)

    g_train_vec = np.array([g[0].reshape(-1) for g in direct_train])  # (2, 1)
    g_query_vec = np.array([g[0].reshape(-1) for g in direct_query])  # (1, 1)
    lam_oracle = np.mean(g_train_vec ** 2, axis=0)
    np.testing.assert_allclose(ekfac.factors.Lambda_corrected[0].numpy(), lam_oracle, rtol=1e-10, atol=1e-10)

    inv_h_oracle = 1.0 / (lam_oracle[0] + damping)
    expected_scores = g_query_vec @ (g_train_vec * inv_h_oracle).T

    calc = FirstOrderInfluenceCalculator(inf_model, train_loader, ekfac, normalize=False)
    train_scores, query_scores = _collect_first_order_scores_pytorch(calc, train_loader, query_loader)
    np.testing.assert_allclose(train_scores, expected_scores, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(query_scores, expected_scores, rtol=1e-10, atol=1e-10)

    # A shared (1, T) mask must also select the first activation for every example.
    shared_mask = sw_train[:1]
    kfac_shared = KfacIHVP(inf_model, [(x_train, y_train, shared_mask)], damping=damping)
    np.testing.assert_allclose(kfac_shared.factors.A[0].numpy(), [[2.5]], atol=1e-12)

    # 2. Reversed tokens after scalar linear layer: mask=[1, 0] selects token 1 (x=2) -> grad=8, diag=64
    class ReversedTokenModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.lin.weight.fill_(1.0)

        def forward(self, inp):
            return torch.flip(self.lin(inp), dims=[1])

    rev_model = ReversedTokenModel()
    x_rev = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
    y_rev = torch.zeros(1, 2, 1, dtype=torch.float64)
    sw_rev = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    rev_loader = DataLoader(TensorDataset(x_rev, y_rev, sw_rev), batch_size=1, shuffle=False)
    rev_inf = InfluenceModel(rev_model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    ek_rev = EkfacIHVP(rev_inf, rev_loader, damping=damping)
    np.testing.assert_allclose(ek_rev.factors.Lambda_corrected[0].numpy(), np.array([64.0]), rtol=1e-10, atol=1e-10)

    direct_rev = _direct_weighted_per_example_grads_pytorch(rev_model, [rev_model.lin.weight], loss_fn, x_rev, y_rev, sw_rev)
    g_rev = np.array([g[0].reshape(-1) for g in direct_rev])  # [[8.0]]
    np.testing.assert_allclose(g_rev, np.array([[8.0]]), atol=1e-12)
    expected_rev_score = (g_rev / (64.0 + damping)) @ g_rev.T

    calc_rev = FirstOrderInfluenceCalculator(rev_inf, rev_loader, ek_rev, normalize=False)
    tr_rev, q_rev = _collect_first_order_scores_pytorch(calc_rev, rev_loader, rev_loader)
    np.testing.assert_allclose(tr_rev, expected_rev_score, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(q_rev, expected_rev_score, rtol=1e-10, atol=1e-10)

    # 3. Flattened (B*T, D) invocation must be rejected explicitly
    class FlattenedTokenModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(1, 1, bias=False, dtype=torch.float64)

        def forward(self, inp):
            b, t, d = inp.shape
            out = self.lin(inp.reshape(b * t, d))
            return out.reshape(b, t, 1)

    flat_model = FlattenedTokenModel()
    flat_inf = InfluenceModel(flat_model, start_layer=0, last_layer=-1, loss_function=loss_fn)
    with pytest.raises(ValueError, match="Flattened token invocations"):
        EkfacIHVP(flat_inf, rev_loader, damping=damping)
    with pytest.raises(ValueError, match="Flattened token invocations"):
        KfacIHVP(flat_inf, rev_loader, damping=damping)


def test_zero_active_weight_block_and_small_eig_stability_pytorch():
    """All-masked blocks must materialize zero curvature (scalar damping=0.25 -> IHVP=4) and handle relative damping."""
    from deel.influenciae.common.inverse_hessian_vector_product import _safe_inverse_eigenvalues

    layer = nn.Linear(2, 2, bias=True, dtype=torch.float64)
    model = nn.Sequential(layer)
    loss_fn = nn.MSELoss(reduction="none")
    x = torch.randn(4, 2, dtype=torch.float64)
    y = torch.randn(4, 2, dtype=torch.float64)
    sw_zero = torch.zeros(4, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y, sw_zero), batch_size=2, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    v = torch.eye(inf_model.nb_params, dtype=torch.float64)

    kfac = KfacIHVP(inf_model, loader, damping=0.25)
    assert 0 in kfac.factors.A and 0 in kfac.factors.G
    np.testing.assert_allclose(kfac.factors.A[0].numpy(), np.zeros((3, 3)), atol=1e-12)
    np.testing.assert_allclose(kfac.factors.G[0].numpy(), np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(kfac.precondition_gradient(v).numpy(), 4.0 * np.eye(inf_model.nb_params), atol=1e-12)

    ekfac_scalar = EkfacIHVP(inf_model, loader, damping=0.25, damping_mode="scalar")
    assert 0 in ekfac_scalar.factors.Lambda_corrected
    np.testing.assert_allclose(ekfac_scalar.factors.Lambda_corrected[0].numpy(), np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(
        ekfac_scalar.precondition_gradient(v).numpy(),
        4.0 * np.eye(inf_model.nb_params),
        atol=1e-12,
    )

    # Scalar 0-D sample_weight (both tensor and Python float) also materializes zero blocks and slices safely
    for scalar_zero in (torch.tensor(0.0, dtype=torch.float64), 0.0):
        scalar_ds = [(x, y, scalar_zero)]
        ek_scalar_zero = EkfacIHVP(inf_model, scalar_ds, damping=0.25, n_ekfac_samples=1)
        np.testing.assert_allclose(ek_scalar_zero.factors.A[0].numpy(), np.zeros((3, 3)), atol=1e-12)
        np.testing.assert_allclose(ek_scalar_zero.factors.G[0].numpy(), np.zeros((2, 2)), atol=1e-12)
        np.testing.assert_allclose(ek_scalar_zero.factors.Lambda_corrected[0].numpy(), np.zeros(6), atol=1e-12)
        np.testing.assert_allclose(
            ek_scalar_zero.precondition_gradient(v).numpy(),
            4.0 * np.eye(inf_model.nb_params),
            atol=1e-12,
        )

    ekfac_rel_zero = EkfacIHVP(inf_model, loader, damping_mode="relative", singular_block_policy="zero")
    np.testing.assert_allclose(
        ekfac_rel_zero.precondition_gradient(v).numpy(),
        np.zeros((inf_model.nb_params, inf_model.nb_params)),
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="Singular curvature block"):
        EkfacIHVP(inf_model, loader, damping_mode="relative", singular_block_policy="raise")

    # Tiny numerical noise eigenvalue with damping=0 must not explode
    noisy = torch.tensor([1.0, 1e-18], dtype=torch.float64)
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
        torch.from_numpy(wide_eigs),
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
            torch.from_numpy(wide_eigs),
            inf_model.backend,
            layer_idx=0,
            singular_block_policy="raise",
            damping_is_zero=True,
            max_dim=1024,
        )


def test_per_output_2d_weights_and_conv2d_mask_guard_pytorch():
    """2-D per-output weights must raise on true Fisher / use active indicator on empirical; 2-D mask skips Conv2d."""
    torch.manual_seed(205)
    lin = nn.Linear(3, 2, bias=False, dtype=torch.float64)
    model = nn.Sequential(lin)
    x = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float64)
    y = torch.zeros(2, 2, dtype=torch.float64)
    sw_per_out = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y, sw_per_out), batch_size=2, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))

    # True Fisher must reject per-output feature weights on a 2-D layer
    with pytest.raises(ValueError, match="per-output sample_weight"):
        KfacIHVP(inf_model, loader, damping=0.1, fisher_type="true")

    # Empirical Fisher uses active indicator (sw > 0).any(dim=1) -> example 0 active, example 1 excluded
    kfac_emp = KfacIHVP(inf_model, loader, damping=0.1, fisher_type="empirical")
    expected_a = np.outer(x[0].numpy(), x[0].numpy())
    np.testing.assert_allclose(kfac_emp.factors.A[0].numpy(), expected_a, atol=1e-12)

    # Conv2d with H'*W' == 4 and a 2-D (B, 4) mask must NOT mask Conv2d spatial activations
    class ConvThenHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 1, kernel_size=1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.conv.weight.fill_(1.0)

        def forward(self, inp):
            h = self.conv(inp)
            return h.reshape(inp.shape[0], 4, 1)

    conv_model = ConvThenHead()
    x_img = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float64)
    y_seq = torch.zeros(1, 4, 1, dtype=torch.float64)
    seq_mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    conv_loader = DataLoader(TensorDataset(x_img, y_seq, seq_mask), batch_size=1, shuffle=False)
    conv_inf = InfluenceModel(conv_model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    kfac_conv = KfacIHVP(conv_inf, conv_loader, damping=0.1, fisher_type="empirical")
    # Mean of x^2 across all 4 spatial locations = (1 + 4 + 9 + 16) / 4 = 7.5 (not 1.0)
    np.testing.assert_allclose(kfac_conv.factors.A[0].numpy(), np.array([[7.5]]), atol=1e-12)


def test_true_fisher_bce_and_ekfac_pytorch():
    """Verify BCEWithLogitsLoss, BCELoss, and EK-FAC with fisher_type='true' on PyTorch."""
    # 1. BCEWithLogitsLoss true Fisher: G -> E[p(1-p)]
    torch.manual_seed(210)
    lin_logits = nn.Linear(3, 2, bias=True, dtype=torch.float64)
    model_logits = nn.Sequential(lin_logits)
    x_base = torch.randn(4, 3, dtype=torch.float64)
    x_rep = x_base.repeat(1000, 1)
    y_rep = torch.zeros(4000, 2, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x_rep, y_rep), batch_size=500, shuffle=False)
    inf_logits = InfluenceModel(
        model_logits, start_layer=0, last_layer=-1, loss_function=nn.BCEWithLogitsLoss(reduction="none")
    )
    kfac_bce = KfacIHVP(inf_logits, loader, damping=1e-3, fisher_type="true")
    with torch.no_grad():
        p = torch.sigmoid(lin_logits(x_base)).numpy()
    expected_g_diag = np.mean(p * (1.0 - p), axis=0)
    np.testing.assert_allclose(kfac_bce.factors.G[0].numpy(), np.diag(expected_g_diag), atol=0.03)

    # 2. BCELoss (with Sigmoid output) true Fisher: G at pre-sigmoid Linear also -> E[p(1-p)]
    torch.manual_seed(211)
    model_probs = nn.Sequential(lin_logits, nn.Sigmoid())
    inf_probs = InfluenceModel(
        model_probs, start_layer=0, last_layer=-1, loss_function=nn.BCELoss(reduction="none")
    )
    kfac_bce_probs = KfacIHVP(inf_probs, loader, damping=1e-3, fisher_type="true")
    np.testing.assert_allclose(kfac_bce_probs.factors.G[0].numpy(), np.diag(expected_g_diag), atol=0.03)

    # 3. EK-FAC with fisher_type='true' on Gaussian regression matches exact E[(g_i a_j)^2]
    torch.manual_seed(212)
    lin_g = nn.Linear(2, 1, bias=False, dtype=torch.float64)
    model_g = nn.Sequential(lin_g)
    x_g = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float64).repeat(4000, 1)
    y_g = torch.zeros(8000, 1, dtype=torch.float64)
    loader_g = DataLoader(TensorDataset(x_g, y_g), batch_size=1000, shuffle=False)
    inf_g = InfluenceModel(model_g, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    ek_true = EkfacIHVP(inf_g, loader_g, damping=1e-3, fisher_type="true")
    # True Fisher for Gaussian NLL: E[(eps * a)^2] = E[a^2] = [0.5, 2.0] (eigenvalues sorted ascending)
    np.testing.assert_allclose(
        np.sort(ek_true.factors.Lambda_corrected[0].numpy()),
        np.array([0.5, 2.0]),
        atol=0.2,
    )


def test_checkpoint_v3_true_fisher_likelihood_validation_pytorch(tmp_path):
    """Checkpoint v3 must round-trip true Fisher and reject likelihood changes with identical shapes."""
    torch.manual_seed(220)
    model = nn.Sequential(nn.Linear(3, 2, bias=True, dtype=torch.float64))
    x = torch.randn(8, 3, dtype=torch.float64)
    y = torch.zeros(8, 2, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    inf_gauss = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    ckpt_dir = tmp_path / "true_fisher_gauss"
    ek_saved = EkfacIHVP(inf_gauss, loader, damping=0.1, fisher_type="true", factors_path=str(ckpt_dir))

    # Same-configuration reload succeeds and reproduces exact factors
    ek_loaded = EkfacIHVP(inf_gauss, loader, damping=0.1, fisher_type="true", factors_path=str(ckpt_dir))
    np.testing.assert_allclose(
        ek_saved.factors.Lambda_corrected[0].numpy(),
        ek_loaded.factors.Lambda_corrected[0].numpy(),
        atol=0.0,
    )

    # Identical model/shapes with Bernoulli likelihood must be rejected on reload
    inf_bern = InfluenceModel(
        model, start_layer=0, last_layer=-1, loss_function=nn.BCEWithLogitsLoss(reduction="none")
    )
    with pytest.raises(ValueError, match="true_fisher_loss_config"):
        EkfacIHVP(inf_bern, loader, damping=0.1, fisher_type="true", factors_path=str(ckpt_dir))


def test_exact_n_ekfac_samples_invariance_across_batch_sizes_pytorch():
    """n_ekfac_samples=1 must produce identical results for batch_size=1, batch_size=2, and partitioned modules."""
    torch.manual_seed(230)
    model = _make_simple_mlp_with_bias(seed=230)
    loss_fn = nn.MSELoss(reduction="none")
    x = torch.tensor(
        [
            [1.0, 0.5, -0.2, 0.3],
            [10.0, -8.0, 6.0, -4.0],
            [-3.0, 2.0, 1.0, -1.0],
            [0.2, -0.4, 0.6, -0.8],
        ],
        dtype=torch.float64,
    )
    y = torch.tensor([[1.0, -1.0], [20.0, -15.0], [2.0, 3.0], [-1.0, 0.5]], dtype=torch.float64)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss_fn)

    loader_bs1 = DataLoader(TensorDataset(x, y), batch_size=1, shuffle=False)
    loader_bs2 = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    ek_bs1 = EkfacIHVP(inf_model, loader_bs1, damping=0.1, n_ekfac_samples=1)
    ek_bs2 = EkfacIHVP(inf_model, loader_bs2, damping=0.1, n_ekfac_samples=1)
    ek_bs2_mp1 = EkfacIHVP(
        inf_model, loader_bs2, damping=0.1, n_ekfac_samples=1, module_partition_size=1
    )

    # K-FAC basis still uses the full 4-sample fitting set
    kfac_full = KfacIHVP(inf_model, loader_bs2, damping=0.1)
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

    # Verify against direct first-example gradient oracle
    first_grads = _direct_weighted_per_example_grads_pytorch(
        model, inf_model.weights, loss_fn, x[:1], y[:1]
    )[0]
    for pos, info in enumerate(ek_bs1.layer_map.layers_info):
        idx = info.layer_idx
        dw = first_grads[2 * pos]
        db = first_grads[2 * pos + 1]
        m_first = np.concatenate([dw, db[:, None]], axis=1)
        q_a = ek_bs1.factors.Q_A[idx].numpy()
        q_g = ek_bs1.factors.Q_G[idx].numpy()
        expected_lam = ((q_g.T @ m_first @ q_a) ** 2).reshape(-1)
        np.testing.assert_allclose(
            ek_bs2.factors.Lambda_corrected[idx].numpy(),
            expected_lam,
            rtol=1e-10,
            atol=1e-10,
        )


def test_ekfac_correction_prefix_can_skip_a_fitted_layer_pytorch():
    class ConditionalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Linear(1, 1, bias=False, dtype=torch.float64)
            self.branch = nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.base.weight.fill_(1)
                self.branch.weight.fill_(1)

        def forward(self, inputs):
            output = self.base(inputs)
            if inputs[0, 0] > 0:
                output = output + self.branch(inputs)
            return output

    model = ConditionalModel()
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    inputs = torch.tensor([[-1.0], [1.0], [2.0]], dtype=torch.float64)
    loader = DataLoader(TensorDataset(inputs, torch.zeros_like(inputs)), batch_size=1)

    for sample_limit, expected_diagonal in ((1, 0.0), (2, 8.0)):
        ihvp = EkfacIHVP(inf_model, loader, damping=0.25, n_ekfac_samples=sample_limit, module_partition_size=1)
        branch_idx = next(info.layer_idx for info in ihvp.layer_map.layers_info if info.layer is model.branch)
        assert branch_idx in ihvp.factors.A
        # G must average over all 3 dataset examples (0 + 4^2 + 8^2) / 3 = 80 / 3, not 80 / 2.
        np.testing.assert_allclose(ihvp.factors.G[branch_idx].numpy(), [[80.0 / 3.0]], rtol=1e-10)
        np.testing.assert_allclose(ihvp.factors.Lambda_corrected[branch_idx].numpy(), [expected_diagonal])
        if sample_limit == 1:
            branch_only = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
            np.testing.assert_allclose(ihvp.precondition_gradient(branch_only).numpy(), [[0.0], [4.0]])

    # A watched layer never invoked across the entire dataset must materialize zero A/G blocks
    neg_inputs = torch.tensor([[-1.0], [-2.0]], dtype=torch.float64)
    neg_loader = DataLoader(TensorDataset(neg_inputs, torch.zeros_like(neg_inputs)), batch_size=1, shuffle=False)
    kfac_unused = KfacIHVP(inf_model, neg_loader, damping=0.25)
    branch_idx = next(info.layer_idx for info in kfac_unused.layer_map.layers_info if info.layer is model.branch)
    assert branch_idx in kfac_unused.factors.A and branch_idx in kfac_unused.factors.G
    np.testing.assert_allclose(kfac_unused.factors.A[branch_idx].numpy(), [[0.0]], atol=1e-12)
    np.testing.assert_allclose(kfac_unused.factors.G[branch_idx].numpy(), [[0.0]], atol=1e-12)
    branch_only = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    np.testing.assert_allclose(kfac_unused.precondition_gradient(branch_only).numpy(), [[0.0], [4.0]])
    kfac_unused_undamped = KfacIHVP(inf_model, neg_loader, damping=0.0, singular_block_policy="zero")
    np.testing.assert_allclose(kfac_unused_undamped.precondition_gradient(branch_only).numpy(), [[0.0], [0.0]])
    with pytest.raises(ValueError, match="Singular curvature block"):
        KfacIHVP(inf_model, neg_loader, damping=0.0, singular_block_policy="raise")


def test_pytorch_capture_hygiene_grads_eval_hooks_and_retention():
    """Verify caller .grad preservation, eval() enforcement, inplace ReLU, hook cleanup, and batch-count retention."""
    import gc
    import weakref

    torch.manual_seed(240)
    model = nn.Sequential(
        nn.Linear(4, 6, bias=True, dtype=torch.float64),
        nn.BatchNorm1d(6, dtype=torch.float64),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(6, 2, bias=True, dtype=torch.float64),
    )
    model.train()
    # Mixed training state: explicitly put final linear in eval mode while outer model is train
    model[4].eval()
    bn = model[1]
    mean_before = bn.running_mean.clone()
    var_before = bn.running_var.clone()
    tracked_before = bn.num_batches_tracked.clone()

    # Pre-existing caller gradients: nonzero sentinel on layer 0 weight, None on layer 0 bias & layer 4
    sentinel = torch.full_like(model[0].weight, 7.25)
    model[0].weight.grad = sentinel.clone()
    model[0].bias.grad = None
    model[4].weight.grad = None
    model[4].bias.grad = None

    x = torch.randn(12, 4, dtype=torch.float64)
    y = torch.randn(12, 2, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))

    ek1 = EkfacIHVP(inf_model, loader, damping=0.1)
    ek2 = EkfacIHVP(inf_model, loader, damping=0.1)

    # 1. Caller .grad buffers are completely untouched
    assert model[0].weight.grad is not None
    assert torch.equal(model[0].weight.grad, sentinel)
    assert model[0].bias.grad is None
    assert model[4].weight.grad is None
    assert model[4].bias.grad is None

    # 2. BatchNorm running stats unchanged, Dropout disabled (deterministic), training states restored
    assert torch.equal(bn.running_mean, mean_before)
    assert torch.equal(bn.running_var, var_before)
    assert torch.equal(bn.num_batches_tracked, tracked_before)
    assert model.training is True
    assert bn.training is True
    assert model[3].training is True
    assert model[4].training is False
    for info in ek1.layer_map.layers_info:
        idx = info.layer_idx
        np.testing.assert_allclose(ek1.factors.Lambda_corrected[idx].numpy(), ek2.factors.Lambda_corrected[idx].numpy(), atol=0.0)
        assert len(info.layer._forward_hooks) == 0  # pylint: disable=protected-access

    # 3. inplace=True ReLU produces identical factors to inplace=False ReLU
    model_non_inplace = nn.Sequential(
        nn.Linear(4, 6, bias=True, dtype=torch.float64),
        nn.BatchNorm1d(6, dtype=torch.float64),
        nn.ReLU(inplace=False),
        nn.Dropout(p=0.5),
        nn.Linear(6, 2, bias=True, dtype=torch.float64),
    )
    model_non_inplace.load_state_dict(model.state_dict())
    inf_non_inplace = InfluenceModel(
        model_non_inplace, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none")
    )
    ek_non_inplace = EkfacIHVP(inf_non_inplace, loader, damping=0.1)
    for info in ek1.layer_map.layers_info:
        idx = info.layer_idx
        np.testing.assert_allclose(
            ek1.factors.Lambda_corrected[idx].numpy(),
            ek_non_inplace.factors.Lambda_corrected[idx].numpy(),
            rtol=1e-10,
            atol=1e-10,
        )

    # 4. Retained state is independent of batch count and batch tensors are not retained
    weak_refs = []

    class TrackingDataset:
        def __init__(self, n_batches):
            self._n_batches = n_batches

        def __iter__(self):
            for _ in range(self._n_batches):
                bx = torch.randn(3, 4, dtype=torch.float64)
                by = torch.randn(3, 2, dtype=torch.float64)
                weak_refs.append(weakref.ref(bx))
                yield bx, by

    ek_small = EkfacIHVP(inf_model, TrackingDataset(2), damping=0.1)
    ek_large = EkfacIHVP(inf_model, TrackingDataset(10), damping=0.1)
    gc.collect()
    assert all(ref() is None for ref in weak_refs)

    def _factor_nbytes(ek):
        total = 0
        for d in (ek.factors.A, ek.factors.G, ek.factors.Q_A, ek.factors.Q_G, ek.factors.Lambda_corrected):
            for t in d.values():
                total += t.numel() * t.element_size()
        return total

    assert _factor_nbytes(ek_small) == _factor_nbytes(ek_large)


def test_ekfac_unequal_block_scales_scalar_and_relative_damping_pytorch():
    """Verify both scalar and relative damping against dense solves on 50x / 0.05x block scales."""
    torch.manual_seed(250)
    l1 = nn.Linear(3, 2, bias=False, dtype=torch.float64)
    l2 = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        l1.weight.mul_(50.0)
        l2.weight.mul_(0.05)
    model = nn.Sequential(l1, l2)
    x = torch.randn(10, 3, dtype=torch.float64)
    y = torch.randn(10, 2, dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    v = torch.randn(2, inf_model.nb_params, dtype=torch.float64)

    for damping_mode, damping_val in (("scalar", 0.25), ("relative", 0.1)):
        ek = EkfacIHVP(inf_model, loader, damping=damping_val, damping_mode=damping_mode)
        out = ek.precondition_gradient(v).detach().numpy()
        for info in ek.layer_map.layers_info:
            idx = info.layer_idx
            lam = ek.factors.Lambda_corrected[idx].numpy()
            expected_lam_l = damping_val if damping_mode == "scalar" else damping_val * np.mean(lam)
            q_a = ek.factors.Q_A[idx].numpy()
            q_g = ek.factors.Q_G[idx].numpy()
            Q_kron = np.kron(q_g, q_a)
            block = Q_kron @ np.diag(lam + expected_lam_l) @ Q_kron.T
            v_slice = v[:, info.weight_flat_start:info.weight_flat_end].numpy().T
            np.testing.assert_allclose(
                out[info.weight_flat_start:info.weight_flat_end],
                np.linalg.solve(block, v_slice),
                rtol=1e-10,
                atol=1e-10,
            )


def test_pytorch_capture_no_grad_and_inference_mode():
    """Verify no_grad recovery and inference_mode rejection."""
    class DirectLinearModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.fc.weight.fill_(1.0)

        def forward(self, x):
            return self.fc(x)

    x = torch.tensor([[1.0]], dtype=torch.float64)
    y = torch.tensor([[0.0]], dtype=torch.float64)
    loader = [(x, y)]
    probe = torch.tensor([[1.0]], dtype=torch.float64)
    expected = np.array([[1.0 / (2.0 ** 2 + 0.25)]], dtype=np.float64)

    direct = DirectLinearModel()
    sentinel = torch.tensor([[7.0]], dtype=torch.float64)
    direct.fc.weight.grad = sentinel.clone()
    direct_inf = InfluenceModel(direct, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))

    # Inside torch.no_grad(): both estimators must match the exact reference and restore caller state
    with torch.no_grad():
        kfac_ng = KfacIHVP(direct_inf, loader, damping=0.25)
        assert not torch.is_grad_enabled()
        ekfac_ng = EkfacIHVP(direct_inf, loader, damping=0.25)
        assert not torch.is_grad_enabled()
    assert torch.equal(direct.fc.weight.grad, sentinel)
    assert direct.training is True
    np.testing.assert_allclose(kfac_ng.precondition_gradient(probe).detach().numpy(), expected, rtol=1e-10)
    np.testing.assert_allclose(ekfac_ng.precondition_gradient(probe).detach().numpy(), expected, rtol=1e-10)

    # Inside torch.inference_mode(): fail clearly before fitting
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="inference_mode"):
            KfacIHVP(direct_inf, loader, damping=0.25)
        with pytest.raises(RuntimeError, match="inference_mode"):
            EkfacIHVP(direct_inf, loader, damping=0.25)


def test_pytorch_checkpoint_roundtrip_preserves_unused_zero_block(tmp_path):
    """Checkpoint round-trip preserves genuinely unused zero blocks."""
    class UnusedBranchModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Linear(1, 1, bias=False, dtype=torch.float64)
            self.branch = nn.Linear(1, 1, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.base.weight.fill_(1.0)
                self.branch.weight.fill_(1.0)

        def forward(self, inp):
            out = self.base(inp)
            if float(inp[0, 0]) > 0.0:
                out = out + self.branch(inp)
            return out

    unused_model = UnusedBranchModel()
    unused_inf = InfluenceModel(unused_model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    neg_loader = [(torch.tensor([[-1.0]], dtype=torch.float64), torch.tensor([[0.0]], dtype=torch.float64))]
    ckpt_dir = tmp_path / "unused_v4"
    fresh_kfac = KfacIHVP(unused_inf, neg_loader, damping=0.25, factors_path=str(ckpt_dir))
    loaded_kfac = KfacIHVP(unused_inf, neg_loader, damping=0.25, factors_path=str(ckpt_dir))
    branch_probe = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    np.testing.assert_allclose(
        fresh_kfac.precondition_gradient(branch_probe).detach().numpy(),
        loaded_kfac.precondition_gradient(branch_probe).detach().numpy(),
        atol=0.0,
    )
    np.testing.assert_allclose(loaded_kfac.precondition_gradient(branch_probe).detach().numpy(), [[0.0], [4.0]])


@pytest.mark.parametrize("ihvp_cls, curvature", [(KfacIHVP, 32.0), (EkfacIHVP, 64.0)])
def test_pytorch_rejects_uncaptured_parameter_use(ihvp_cls, curvature):
    class RepeatedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1, 1, bias=False, dtype=torch.float64)
            nn.init.ones_(self.fc.weight)

        def forward(self, x):
            return self.fc(x) + self.fc(x)

    class FunctionalOnly(RepeatedLinear):
        def forward(self, x):
            return nn.functional.linear(x, self.fc.weight)

    class MixedLinear(RepeatedLinear):
        def forward(self, x):
            return self.fc(x) + nn.functional.linear(x, self.fc.weight)

    class FunctionalInput(RepeatedLinear):
        def forward(self, x):
            return self.fc(nn.functional.linear(x, self.fc.weight))

    x = torch.ones((1, 1), dtype=torch.float64)
    batches = [(x, torch.zeros_like(x))]
    loss = nn.MSELoss(reduction="none")
    repeated = InfluenceModel(RepeatedLinear(), start_layer=0, last_layer=-1, loss_function=loss)
    ihvp = ihvp_cls(repeated, batches, damping=0.25)
    # Each call gives delta=4: K-FAC sums 4² + 4²; EK-FAC squares (4+4).
    np.testing.assert_allclose(ihvp.precondition_gradient(x).numpy(), [[1.0 / (curvature + 0.25)]])

    for model in (FunctionalOnly(), MixedLinear(), FunctionalInput()):
        influence_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=loss)
        with pytest.raises(RuntimeError, match="fc.*outside a captured module invocation"):
            ihvp_cls(influence_model, batches, damping=0.25)


@pytest.mark.parametrize("ihvp_cls", [KfacIHVP, EkfacIHVP])
def test_pytorch_curvature_fit_ignores_ambient_autocast(ihvp_cls):
    model = nn.Sequential(nn.Linear(1, 1, bias=False, dtype=torch.float32))
    nn.init.ones_(model[0].weight)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    x = torch.full((1, 1), 20.0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ihvp = ihvp_cls(inf_model, [(x, torch.zeros_like(x))], damping=0.25)
        precond_in_autocast = ihvp.precondition_gradient(torch.ones_like(x))
        assert (x @ x).dtype == torch.bfloat16

    assert ihvp.factors.A[0].dtype == ihvp.factors.G[0].dtype == torch.float32
    assert precond_in_autocast.dtype == torch.float32
    expected = 1.0 / (800.0 ** 2 + 0.25)
    np.testing.assert_allclose(precond_in_autocast.numpy(), [[expected]], rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(
        ihvp.precondition_gradient(torch.ones_like(x)).numpy(), [[expected]], rtol=1e-6, atol=0.0
    )


def test_pytorch_factor_dataset_passes(tmp_path):
    """Only fresh fits that replay the data require a re-iterable source."""
    from deel.influenciae.common.pytorch_lazy_dataset import to_lazy_dataset

    model = nn.Sequential(nn.Linear(1, 1, bias=False, dtype=torch.float64))
    nn.init.ones_(model[0].weight)
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    x = torch.tensor([[1.0]], dtype=torch.float64)
    y = torch.tensor([[0.0]], dtype=torch.float64)

    passes = 0

    class UnsizedBatches(torch.utils.data.IterableDataset):
        def __iter__(self):
            nonlocal passes
            passes += 1
            yield x, y

    unsized_loader = DataLoader(UnsizedBatches(), batch_size=None)
    kfac = KfacIHVP(inf_model, iter([(x, y)]), damping=0.25, module_partition_size=1)
    expected = [[1.0 / (4.0 + 0.25)]]
    np.testing.assert_allclose(kfac.precondition_gradient(x).numpy(), expected)
    assert kfac.cardinality == 1

    consumed = 0

    def _gen():
        nonlocal consumed
        consumed += 1
        yield (x, y)

    for one_shot in (_gen(), to_lazy_dataset(_gen())):
        with pytest.raises(TypeError, match="re-iterable"):
            EkfacIHVP(inf_model, one_shot, damping=0.25)
    two_layers = nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1))
    partitioned_model = InfluenceModel(two_layers, start_layer=0, last_layer=-1, loss_function=inf_model.loss_function)
    with pytest.raises(TypeError, match="re-iterable"):
        KfacIHVP(partitioned_model, _gen(), damping=0.25, module_partition_size=1)
    assert consumed == 0

    class UnusedDataset:
        def __len__(self):
            raise AssertionError("checkpoint load inspected dataset length")

        def __iter__(self):
            raise AssertionError("checkpoint load iterated over training data")

    for ihvp_cls, fit_passes in ((KfacIHVP, 1), (EkfacIHVP, 2)):
        passes = 0
        path = str(tmp_path / ihvp_cls.__name__)
        fitted = ihvp_cls(inf_model, unsized_loader, damping=0.25, factors_path=path)
        assert fitted.cardinality == 1
        assert passes == fit_passes
        loaded = ihvp_cls(inf_model, UnusedDataset(), damping=0.25, factors_path=path)
        np.testing.assert_allclose(fitted.precondition_gradient(x).numpy(), expected)
        np.testing.assert_allclose(loaded.precondition_gradient(x).numpy(), expected)


def test_pytorch_rejects_low_precision():
    for bad_dtype in (torch.float16, torch.bfloat16):
        low_model = nn.Sequential(nn.Linear(4, 2, bias=False, dtype=bad_dtype))
        low_inf = InfluenceModel(low_model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
        low_data = [(torch.ones((2, 4), dtype=bad_dtype), torch.zeros((2, 2), dtype=bad_dtype))]
        with pytest.raises(ValueError, match="float32 and float64"):
            KfacIHVP(low_inf, low_data, damping=0.25)
        with pytest.raises(ValueError, match="float32 and float64"):
            EkfacIHVP(low_inf, low_data, damping=0.25)


def test_pytorch_true_fisher_rejects_weights_expanding_loss():
    model = nn.Sequential(nn.Linear(1, 1, bias=False, dtype=torch.float64))
    inf_model = InfluenceModel(model, start_layer=0, last_layer=-1, loss_function=nn.MSELoss(reduction="none"))
    x_seq = torch.ones((2, 2, 1), dtype=torch.float64)
    y_seq = torch.zeros((2, 2, 1), dtype=torch.float64)
    bad_w = torch.ones((2, 2, 2, 2), dtype=torch.float64)
    with pytest.raises(ValueError, match="higher rank"):
        KfacIHVP(inf_model, [(x_seq, y_seq, bad_w)], damping=0.25, fisher_type="true")
