# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Independent PyTorch checks for K-FAC's watched layout and curvature."""
import json

import pytest
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from deel.influenciae.common import (
    BaseInfluenceModel, EkfacIHVP, EkfacIHVPFactory, IHVPCalculator, KfacIHVP, KfacIHVPFactory,
)
from deel.influenciae.common._kfac_layout import (
    LayerParameterMap, assemble_flat_gradients, pack_layer_gradient, pack_partition_gradients, unpack_layer_gradient,
)
from deel.influenciae.influence import SecondOrderInfluenceCalculator

pytestmark = pytest.mark.pytorch


@pytest.mark.parametrize("fallback", [False, True])
def test_jacobian_sample_weights(fallback, monkeypatch):
    layer = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.fill_(1)
    wrapped = BaseInfluenceModel(layer, loss_function=torch.nn.MSELoss(reduction="none"))
    if fallback:
        def unavailable(*args, **kwargs):
            raise NotImplementedError
        monkeypatch.setattr(wrapped.backend, "_compute_jacobian_vmap", unavailable)
    x = torch.tensor([[2.], [3.], [4.]], dtype=torch.float64)
    y = torch.zeros((3, 2), dtype=x.dtype)
    for weight, expected in (
        (torch.tensor(2.), 4 * x.square().expand(-1, 2)),
        (torch.tensor([1., 0., 2.]), 2 * x.square() * torch.tensor([[1.], [0.], [2.]])),
        (torch.tensor([[1.], [0.], [2.]]), 2 * x.square() * torch.tensor([[1.], [0.], [2.]])),
        (torch.tensor([[1., 0.]]), 2 * x.square() * torch.tensor([[1., 0.]])),
    ):
        result = wrapped.batch_jacobian_tensor((x, y, weight))
        torch.testing.assert_close(result, expected.expand(-1, 2))
    with pytest.raises(ValueError, match="sample_weight"):
        wrapped.batch_jacobian_tensor((x, y, torch.ones((3, 4))))


def test_layout_partition_packing_and_unwatched_bias():
    conv = torch.nn.Conv2d(2, 2, 2, bias=False)
    norm = torch.nn.LayerNorm(4)
    dense1 = torch.nn.Linear(4, 2)
    dense1.bias.requires_grad_(False)
    dense2 = torch.nn.Linear(2, 2)
    core = torch.nn.Sequential(conv, norm, dense1, dense2)
    wrapped = BaseInfluenceModel(
        core, weights_to_watch=[dense2.bias, norm.weight, conv.weight, dense2.weight, dense1.weight],
    )
    layout = LayerParameterMap(wrapped)
    by_layer = {info.layer: info for info in layout.layers_info}
    assert by_layer[dense1].has_bias is False
    assert by_layer[dense1].bias_span is None
    assert by_layer[dense1].n_in_eff == by_layer[dense1].n_in
    assert by_layer[dense2].has_bias is True

    grads = torch.arange(2 * wrapped.nb_params, dtype=torch.float32).reshape(2, -1)
    subset = [by_layer[conv], by_layer[dense2]]
    spans = sorted(span for info in subset for span in (info.weight_span, info.bias_span) if span is not None)
    part_grads = torch.cat([grads[:, start:end] for start, end in spans], dim=1)
    packed = pack_partition_gradients(part_grads, subset, wrapped.backend)
    assert set(packed) == {info.layer_idx for info in subset}
    for info in subset:
        torch.testing.assert_close(packed[info.layer_idx], pack_layer_gradient(grads, info, wrapped.backend))

    frozen_only = BaseInfluenceModel(dense1)
    frozen_info, = LayerParameterMap(frozen_only).layers_info
    assert frozen_info.has_bias is False
    assert frozen_info.n_in_eff == 4


def test_reordered_watched_spans():
    conv = torch.nn.Conv2d(2, 3, 2, bias=False)
    norm = torch.nn.LayerNorm(4)
    dense = torch.nn.Linear(4, 2)
    wrapped = BaseInfluenceModel(
        torch.nn.Sequential(conv, norm, dense),
        weights_to_watch=[dense.bias, norm.weight, conv.weight, dense.weight],
    )
    layout = LayerParameterMap(wrapped)
    grads = torch.arange(2 * wrapped.nb_params).reshape(2, -1)
    parts = []
    for info in layout.layers_info:
        matrix = pack_layer_gradient(grads, info, wrapped.backend)
        assert matrix.shape == (2, info.n_out, info.n_in_eff)
        parts.extend(unpack_layer_gradient(matrix, info, wrapped.backend))
    expected = grads.clone()
    expected[:, 2:6] = 0
    torch.testing.assert_close(assemble_flat_gradients(parts, grads, wrapped.backend), expected)


def test_layout_target_layers_recursive_and_validation():
    d1 = torch.nn.Linear(2, 2, dtype=torch.float64)
    d2 = torch.nn.Linear(2, 2, dtype=torch.float64)
    core = torch.nn.Sequential(d1, d2)
    wrapped = BaseInfluenceModel(core, loss_function=torch.nn.MSELoss(reduction="none"))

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

    nested_dense = torch.nn.Linear(2, 2, dtype=torch.float64)
    nested = torch.nn.Sequential(torch.nn.Sequential(nested_dense))
    nested_model = BaseInfluenceModel(nested, loss_function=torch.nn.MSELoss(reduction="none"))
    with pytest.warns(UserWarning, match="No watched affine layers"):
        assert LayerParameterMap(nested_model, layer_collection="top_level").layers_info == []
    recursive_map = LayerParameterMap(nested_model, layer_collection="recursive")
    assert [info.layer for info in recursive_map.layers_info] == [nested_dense]
    x = torch.eye(2, dtype=torch.float64)
    fit = KfacIHVP(nested_model, [(x, torch.zeros_like(x))], damping=0.2, layer_collection="recursive")
    assert len(fit.factors.A) == 1

    duplicate = BaseInfluenceModel(core, weights_to_watch=[d1.weight, d1.weight])
    with pytest.raises(ValueError, match="more than once"):
        LayerParameterMap(duplicate)
    bias_only = BaseInfluenceModel(core, weights_to_watch=[d1.bias])
    with pytest.raises(ValueError, match="watched bias without a watched kernel"):
        LayerParameterMap(bias_only)

    a = torch.nn.Linear(2, 2)
    b = torch.nn.Linear(2, 2)
    b.weight = a.weight
    shared_weight = BaseInfluenceModel(
        torch.nn.Sequential(a, b), weights_to_watch=[a.weight, a.bias, b.bias],
    )
    with pytest.raises(ValueError, match="overlaps"):
        LayerParameterMap(shared_weight)

    ref = torch.zeros((1, 6))
    with pytest.raises(ValueError, match="Overlapping spans"):
        assemble_flat_gradients([(0, 4, torch.ones((1, 4))), (2, 6, torch.ones((1, 4)))], ref, wrapped.backend)


@pytest.mark.parametrize("stride,padding,dilation", [(2, 1, 2), (1, "same", 2)])
def test_empirical_kfac_conv2d_oracle(stride, padding, dilation):
    conv = torch.nn.Conv2d(
        2, 2, kernel_size=3, stride=stride, padding=padding, dilation=dilation, bias=True, dtype=torch.float64,
    )
    w_np = np.linspace(-0.5, 0.6, 2 * 2 * 3 * 3, dtype=np.float64).reshape(2, 2, 3, 3)
    b_np = np.array([0.25, -0.4], dtype=np.float64)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w_np))
        conv.bias.copy_(torch.from_numpy(b_np))
    model = BaseInfluenceModel(conv, loss_function=torch.nn.MSELoss(reduction="none"))

    x_np = np.arange(2 * 2 * 7 * 7, dtype=np.float64).reshape(2, 2, 7, 7) / 10.0
    k_eff = (3 - 1) * dilation + 1
    if padding == "same":
        h_out = (7 + stride - 1) // stride
        pad_total = max((h_out - 1) * stride + k_eff - 7, 0)
        pad_before, pad_after = pad_total // 2, pad_total - pad_total // 2
    else:
        pad_before = pad_after = padding
        h_out = (7 + 2 * padding - k_eff) // stride + 1
    x_pad = np.pad(x_np, ((0, 0), (0, 0), (pad_before, pad_after), (pad_before, pad_after)))
    patches = np.stack([
        x_pad[:, :, oy * stride : oy * stride + k_eff : dilation, ox * stride : ox * stride + k_eff : dilation]
        .reshape(2, -1)
        for oy in range(h_out)
        for ox in range(h_out)
    ], axis=1)
    pred_np = (patches @ w_np.reshape(2, -1).T + b_np).transpose(0, 2, 1).reshape(2, 2, h_out, h_out)
    y_np = np.linspace(-0.3, 0.7, pred_np.size, dtype=np.float64).reshape(pred_np.shape)

    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    np.testing.assert_allclose(conv(x).detach().numpy(), pred_np, atol=1e-12)
    fit = KfacIHVP(model, [(x, y)], damping=0.2)
    info, = fit.layer_map.layers_info
    n_pos = h_out * h_out
    a_hom = np.concatenate([patches.reshape(2 * n_pos, -1), np.ones((2 * n_pos, 1))], axis=1)
    delta_np = (2.0 * (pred_np - y_np)).transpose(0, 2, 3, 1).reshape(2 * n_pos, 2)
    a_oracle = (a_hom.T @ a_hom) / (2 * n_pos)
    g_oracle = (delta_np.T @ delta_np) / 2
    np.testing.assert_allclose(fit.factors.A[info.layer_idx], a_oracle, atol=1e-10)
    np.testing.assert_allclose(fit.factors.G[info.layer_idx], g_oracle, atol=1e-10)

    n_in, n_out, n_in_eff = info.n_in, info.n_out, info.n_in_eff
    native_to_canonical = (
        [o * n_in_eff + i for o in range(n_out) for i in range(n_in)]
        + [o * n_in_eff + n_in for o in range(n_out)]
    )
    curvature = np.kron(g_oracle, a_oracle)[np.ix_(native_to_canonical, native_to_canonical)]
    raw = torch.arange(2 * model.nb_params, dtype=torch.float64).reshape(2, model.nb_params) / 10.0
    expected = np.linalg.solve(curvature + 0.2 * np.eye(model.nb_params), raw.numpy().T)
    np.testing.assert_allclose(fit._compute_ihvp_single_batch((raw,), False), expected, atol=1e-10)


def test_precision_autocast_and_eval_mode_restoration():
    fp16 = torch.nn.Linear(2, 2, dtype=torch.float16)
    fp16_model = BaseInfluenceModel(fp16, loss_function=torch.nn.MSELoss(reduction="none"))
    with pytest.raises(ValueError, match="float32 or float64"):
        KfacIHVP(fp16_model, [(torch.eye(2, dtype=torch.float16), torch.eye(2, dtype=torch.float16))])

    linear = torch.nn.Linear(3, 2)
    lin_model = BaseInfluenceModel(linear, loss_function=torch.nn.MSELoss(reduction="none"))
    x_ac = torch.tensor([[1.1, -0.3, 0.7], [-0.5, 1.4, 0.2], [0.8, 0.9, -1.2]])
    y_ac = torch.tensor([[0.5, -0.4], [-0.2, 0.9], [0.1, 0.3]])
    raw_ac = torch.arange(lin_model.nb_params, dtype=torch.float32).reshape(1, lin_model.nb_params) / 10.0
    ref_fit = KfacIHVP(lin_model, [(x_ac, y_ac)], damping=0.2)
    ref_solve = ref_fit._compute_ihvp_single_batch((x_ac, y_ac), use_gradient=True)
    ref_precond = ref_fit.precondition_gradient(raw_ac)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ac_fit = KfacIHVP(lin_model, [(x_ac, y_ac)], damping=0.2)
        ac_solve = ac_fit._compute_ihvp_single_batch((x_ac, y_ac), use_gradient=True)
        ac_precond = ac_fit.precondition_gradient(raw_ac)
    assert ac_fit.factors.A[0].dtype == torch.float32
    assert ac_fit.factors.G[0].dtype == torch.float32
    assert ac_fit.factors.Q_A[0].dtype == torch.float32
    assert ac_solve.dtype == torch.float32
    torch.testing.assert_close(ac_fit.factors.A[0], ref_fit.factors.A[0])
    torch.testing.assert_close(ac_fit.factors.G[0], ref_fit.factors.G[0])
    torch.testing.assert_close(ac_solve, ref_solve)
    torch.testing.assert_close(ac_precond, ref_precond)

    class StatefulNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(3, 4)
            self.bn = torch.nn.BatchNorm1d(4)
            self.dropout = torch.nn.Dropout(0.5)
            self.eval_sub = torch.nn.Dropout(0.5)
            self.eval_sub.eval()
            self.fc2 = torch.nn.Linear(4, 2)

        def forward(self, inputs):
            return self.fc2(self.eval_sub(self.dropout(self.bn(self.fc1(inputs)))))

    core = StatefulNet()
    core.train()
    core.eval_sub.eval()
    running_mean_before = core.bn.running_mean.clone()
    tracked_before = core.bn.num_batches_tracked.clone()
    model = BaseInfluenceModel(core, loss_function=torch.nn.MSELoss(reduction="none"))

    fit1 = KfacIHVP(model, [(x_ac, y_ac)], damping=0.1)
    fit2 = KfacIHVP(model, [(x_ac, y_ac)], damping=0.1)
    assert core.training and core.bn.training and core.dropout.training and not core.eval_sub.training
    assert not core.fc1._forward_hooks and not core.fc2._forward_hooks
    assert torch.equal(core.bn.running_mean, running_mean_before)
    assert torch.equal(core.bn.num_batches_tracked, tracked_before)
    for info in fit1.layer_map.layers_info:
        torch.testing.assert_close(fit1.factors.A[info.layer_idx], fit2.factors.A[info.layer_idx])
        torch.testing.assert_close(fit1.factors.G[info.layer_idx], fit2.factors.G[info.layer_idx])


def test_empirical_kfac_dense_oracle():
    dense = torch.nn.Linear(2, 2, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.fill_(1)
        dense.bias.zero_()
    model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.tensor([[1., 0.], [2., 1.], [0., 1.]], dtype=torch.float64)
    y = torch.tensor([[0., 1.], [1., 0.], [3., 2.]], dtype=torch.float64)
    dense.weight.grad = torch.ones_like(dense.weight)
    previous_grad = dense.weight.grad
    with torch.no_grad():
        fit = KfacIHVP(model, iter([(x, y)]), damping=0.2)
    assert fit.cardinality == 1
    assert dense.weight.grad is previous_grad
    assert dense.training
    activation = np.column_stack((x, np.ones(3)))
    delta = 2 * (x.numpy() @ np.ones((2, 2)) - y.numpy())
    curvature = np.kron(delta.T @ delta / 3, activation.T @ activation / 3)
    native_to_canonical = [0, 1, 3, 4, 2, 5]
    curvature = curvature[np.ix_(native_to_canonical, native_to_canonical)]
    raw = torch.arange(12, dtype=x.dtype).reshape(2, 6)
    expected = np.linalg.solve(curvature + 0.2 * np.eye(6), raw.numpy().T)
    np.testing.assert_allclose(fit._compute_ihvp_single_batch((raw,), False), expected, atol=1e-10)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        KfacIHVP(model, [(x, y)])


def test_second_order_rejects_kfac_and_ekfac():
    class Unavailable:
        def __iter__(self):
            pytest.fail("SecondOrderInfluenceCalculator must reject K-FAC/EK-FAC before fitting")

    dense = torch.nn.Linear(2, 2)
    model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
    y = torch.tensor([[0., 1.], [1., 0.], [0., 0.], [1., 1.]])
    train_loader = DataLoader(TensorDataset(x, y), batch_size=2)
    group_loader = DataLoader(TensorDataset(x[:2], y[:2]), batch_size=2)

    for spec in (
        "kfac", "ekfac", IHVPCalculator.Kfac, IHVPCalculator.Ekfac, KfacIHVPFactory(), EkfacIHVPFactory(),
    ):
        with pytest.raises(ValueError, match="SecondOrderInfluenceCalculator"):
            SecondOrderInfluenceCalculator(model, Unavailable(), ihvp_calculator=spec)

    for built in (KfacIHVP(model, [(x, y)]), EkfacIHVP(model, [(x, y)])):
        with pytest.raises(ValueError, match="SecondOrderInfluenceCalculator"):
            SecondOrderInfluenceCalculator(model, train_loader, ihvp_calculator=built)

    exact = SecondOrderInfluenceCalculator(model, train_loader, ihvp_calculator="exact")
    vec = exact.compute_influence_vector_group(group_loader)
    assert vec.shape == (1, model.nb_params)
    assert torch.isfinite(vec).all()


def test_ihvp_factories_round_trip():
    core = torch.nn.Sequential(torch.nn.Linear(2, 2, dtype=torch.float64), torch.nn.Linear(2, 2, dtype=torch.float64))
    model = BaseInfluenceModel(core, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.tensor([[1., 0.], [0., 2.], [1., 1.]], dtype=torch.float64)
    y = torch.tensor([[0., 1.], [1., 0.], [2., 1.]], dtype=torch.float64)
    raw = torch.arange(model.nb_params, dtype=torch.float64).reshape(1, model.nb_params)

    kfac_built = KfacIHVPFactory(damping=0.25, target_layers=[1]).build(model, [(x, y)])
    kfac_direct = KfacIHVP(model, [(x, y)], damping=0.25, target_layers=[1])
    torch.testing.assert_close(kfac_built.precondition_gradient(raw), kfac_direct.precondition_gradient(raw))

    ekfac_rel = EkfacIHVPFactory(damping_mode="relative").build(model, [(x, y)])
    ekfac_rel_direct = EkfacIHVP(model, [(x, y)], damping_mode="relative")
    assert ekfac_rel.damping == 0.1
    assert ekfac_rel.damping_mode == "relative"
    torch.testing.assert_close(ekfac_rel.precondition_gradient(raw), ekfac_rel_direct.precondition_gradient(raw))

    ekfac_sub = EkfacIHVPFactory(damping=0.2, n_ekfac_samples=2).build(model, [(x, y)])
    ekfac_sub_direct = EkfacIHVP(model, [(x, y)], damping=0.2, n_ekfac_samples=2)
    torch.testing.assert_close(ekfac_sub.precondition_gradient(raw), ekfac_sub_direct.precondition_gradient(raw))


def test_module_partitioning_and_cpu_offload_parity():
    core = torch.nn.Sequential(torch.nn.Linear(2, 2, dtype=torch.float64), torch.nn.Linear(2, 2, dtype=torch.float64))
    model = BaseInfluenceModel(core, loss_function=torch.nn.MSELoss(reduction="none"))
    data = [
        (
            torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64),
            torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64),
        ),
        (torch.tensor([[1., 1.]], dtype=torch.float64), torch.tensor([[2., 1.]], dtype=torch.float64)),
    ]
    raw = torch.arange(model.nb_params, dtype=torch.float64).reshape(1, model.nb_params)

    with pytest.raises(TypeError, match="re-iterable"):
        KfacIHVP(model, iter(data), module_partition_size=1)
    single_pass = KfacIHVP(model, iter(data), damping=0.2, module_partition_size=2)
    assert single_pass.cardinality == 2

    for ihvp_cls in (KfacIHVP, EkfacIHVP):
        base = ihvp_cls(model, data, damping=0.2)
        partitioned = ihvp_cls(model, data, damping=0.2, module_partition_size=1)
        offloaded = ihvp_cls(model, data, damping=0.2, offload_activations_to_cpu=True)
        torch.testing.assert_close(partitioned.precondition_gradient(raw), base.precondition_gradient(raw))
        torch.testing.assert_close(offloaded.precondition_gradient(raw), base.precondition_gradient(raw))


def test_kfac_zero_damping_subnormal_and_bool_rejection():
    dense = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.fill_(1)
    model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.tensor([[1., 2.], [2., 4.]], dtype=torch.float64)
    y = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64)
    fit_zero = KfacIHVP(model, [(x, y)], damping=0.0, singular_block_policy="zero")
    curvature = np.kron(fit_zero.factors.G[0].numpy(), fit_zero.factors.A[0].numpy())
    raw = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64)
    expected = np.linalg.pinv(curvature) @ raw.numpy().T
    np.testing.assert_allclose(fit_zero._compute_ihvp_single_batch((raw,), False), expected, atol=1e-10)
    with pytest.raises(ValueError, match="Singular"):
        KfacIHVP(model, [(x, y)], damping=0.0, singular_block_policy="raise")

    class Conditional(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(2, 2)
            self.unused = torch.nn.Linear(2, 2)

        def forward(self, inputs):
            return self.used(inputs)

    cond_model = BaseInfluenceModel(Conditional(), loss_function=torch.nn.MSELoss(reduction="none"))
    x32 = torch.eye(2)
    subnormal = KfacIHVP(cond_model, [(x32, x32)], damping=1e-45, singular_block_policy="zero")
    solved = subnormal.precondition_gradient(torch.ones((1, cond_model.nb_params)))
    assert torch.isfinite(solved).all()
    torch.testing.assert_close(solved[:, 6:], torch.zeros((1, 6)))
    with pytest.raises(ValueError, match="Singular"):
        KfacIHVP(cond_model, [(x32, x32)], damping=1e-45, singular_block_policy="raise")

    for bad_damping in (True, False):
        with pytest.raises(ValueError, match="damping"):
            KfacIHVP(cond_model, [(x32, x32)], damping=bad_damping)
        with pytest.raises(ValueError, match="damping"):
            EkfacIHVP(cond_model, [(x32, x32)], damping=bad_damping)


def test_nested_targets_batch_size():
    dense = torch.nn.Linear(2, 2, dtype=torch.float64)
    x = torch.tensor([[1., 0.], [0., 2.]], dtype=torch.float64)
    y = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64)
    flat_model = BaseInfluenceModel(dense, loss_function=lambda p, t: (p - t).square())
    nested_model = BaseInfluenceModel(dense, loss_function=lambda p, t: (p - t["main"]).square())
    raw = torch.arange(flat_model.nb_params, dtype=torch.float64).reshape(1, flat_model.nb_params)
    for ihvp_cls in (KfacIHVP, EkfacIHVP):
        ref = ihvp_cls(flat_model, [(x, y)], damping=0.2)
        nested = ihvp_cls(nested_model, [(x, {"main": y})], damping=0.2)
        torch.testing.assert_close(nested.precondition_gradient(raw), ref.precondition_gradient(raw))


def test_ekfac_correction_prefix_omitting_conditional_layer():
    class ConditionalBranch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.always = torch.nn.Linear(2, 2, dtype=torch.float64)
            self.branch = torch.nn.Linear(2, 2, dtype=torch.float64)
            with torch.no_grad():
                self.always.weight.fill_(1)
                self.always.bias.zero_()
                self.branch.weight.fill_(1)
                self.branch.bias.zero_()

        def forward(self, inputs):
            out = self.always(inputs)
            if float(inputs[:, 0].sum()) > 0.0:
                out = out + self.branch(inputs)
            return out

    core = ConditionalBranch()
    model = BaseInfluenceModel(core, loss_function=torch.nn.MSELoss(reduction="none"))
    x_off = torch.tensor([[-1., 0.], [-2., 1.]], dtype=torch.float64)
    y_off = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64)
    x_on = torch.tensor([[1., 0.], [2., 1.]], dtype=torch.float64)
    y_on = torch.tensor([[0., 1.], [1., 2.]], dtype=torch.float64)
    data = [(x_off, y_off), (x_on, y_on)]

    omitted = EkfacIHVP(model, data, n_ekfac_samples=2, damping_mode="relative", singular_block_policy="zero")
    branch_info = next(info for info in omitted.layer_map.layers_info if info.layer is core.branch)
    branch_idx = branch_info.layer_idx
    torch.testing.assert_close(
        omitted.factors.Lambda_corrected[branch_idx], torch.zeros_like(omitted.factors.Lambda_corrected[branch_idx]),
    )
    ones = torch.ones((1, model.nb_params), dtype=torch.float64)
    w_start, w_end = branch_info.weight_span
    b_start, b_end = branch_info.bias_span
    rel_out = omitted.precondition_gradient(ones)
    torch.testing.assert_close(rel_out[:, w_start:w_end], torch.zeros((1, w_end - w_start), dtype=torch.float64))
    torch.testing.assert_close(rel_out[:, b_start:b_end], torch.zeros((1, b_end - b_start), dtype=torch.float64))

    with pytest.raises(ValueError, match="Singular"):
        EkfacIHVP(model, data, n_ekfac_samples=2, damping_mode="relative", singular_block_policy="raise")

    scalar_omitted = EkfacIHVP(model, data, n_ekfac_samples=2, damping=0.5, damping_mode="scalar")
    scalar_out = scalar_omitted.precondition_gradient(ones)
    torch.testing.assert_close(scalar_out[:, w_start:w_end], torch.full((1, w_end - w_start), 2.0, dtype=torch.float64))
    torch.testing.assert_close(scalar_out[:, b_start:b_end], torch.full((1, b_end - b_start), 2.0, dtype=torch.float64))

    partial = EkfacIHVP(model, data, n_ekfac_samples=3, damping=0.5)
    direct = pack_layer_gradient(model.batch_jacobian_tensor((x_on[:1], y_on[:1])), branch_info, model.backend)
    rotated = partial.factors.Q_G[branch_idx].T @ direct @ partial.factors.Q_A[branch_idx]
    torch.testing.assert_close(partial.factors.Lambda_corrected[branch_idx], rotated.square().sum(dim=0) / 3.0)


def test_ekfac_unequal_layer_scales_scalar_vs_relative():
    class ParallelScales(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.small = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
            self.large = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
            with torch.no_grad():
                self.small.weight.fill_(1)
                self.large.weight.fill_(1)

        def forward(self, inputs):
            return self.small(inputs * 0.01) + self.large(inputs)

    core = ParallelScales()
    model = BaseInfluenceModel(core, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.tensor([[1., 0.], [0., 2.], [1., 1.]], dtype=torch.float64)
    y = torch.tensor([[0., 1.], [2., 0.], [1., 3.]], dtype=torch.float64)

    scalar = EkfacIHVP(model, [(x, y)], damping=0.5, damping_mode="scalar")
    relative = EkfacIHVP(model, [(x, y)], damping=0.1, damping_mode="relative")
    by_layer = {info.layer: info.layer_idx for info in scalar.layer_map.layers_info}
    small_idx, large_idx = by_layer[core.small], by_layer[core.large]

    lam_small = scalar.factors.Lambda_corrected[small_idx]
    lam_large = scalar.factors.Lambda_corrected[large_idx]
    torch.testing.assert_close(lam_large, 1e4 * lam_small)
    torch.testing.assert_close(scalar._operator.inv_eigs[small_idx], 1.0 / (lam_small + 0.5))
    torch.testing.assert_close(scalar._operator.inv_eigs[large_idx], 1.0 / (lam_large + 0.5))
    torch.testing.assert_close(
        relative._operator.inv_eigs[small_idx], 1.0 / (lam_small + 0.1 * lam_small.mean()),
    )
    torch.testing.assert_close(
        relative._operator.inv_eigs[large_idx], 1.0 / (lam_large + 0.1 * lam_large.mean()),
    )
    torch.testing.assert_close(
        relative._operator.inv_eigs[small_idx] / relative._operator.inv_eigs[large_idx],
        torch.full_like(lam_small, 1e4),
    )
    scalar_ratio = scalar._operator.inv_eigs[small_idx] / scalar._operator.inv_eigs[large_idx]
    assert not torch.allclose(scalar_ratio, torch.full_like(lam_small, 1e4), rtol=1e-2)


def test_ekfac_correction_sums_shared_calls_before_squaring():
    class Shared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Linear(2, 2, dtype=torch.float64)

        def forward(self, inputs):
            return self.dense(inputs) + self.dense(inputs * 2)

    model = BaseInfluenceModel(Shared(), loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.tensor([[1., 0.], [2., 1.], [0., 1.]], dtype=torch.float64)
    y = torch.zeros_like(x)
    with pytest.raises(TypeError, match="re-iterable"):
        EkfacIHVP(model, iter([(x, y)]))
    fit = EkfacIHVP(model, [(x, y)], n_ekfac_samples=2, damping_mode="relative")
    info, = fit.layer_map.layers_info
    grads = model.batch_jacobian_tensor((x[:2], y[:2]))
    direct = pack_layer_gradient(grads, info, model.backend)
    rotated = fit.factors.Q_G[0].T @ direct @ fit.factors.Q_A[0]
    torch.testing.assert_close(fit.factors.Lambda_corrected[0], rotated.square().mean(dim=0))
    assert fit.damping == 0.1


@pytest.mark.parametrize("from_logits", [True, False])
def test_true_fisher_bernoulli(from_logits):
    torch.manual_seed(2026)
    dense = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.zero_()
    core = dense if from_logits else torch.nn.Sequential(dense, torch.nn.Sigmoid())
    loss = torch.nn.BCEWithLogitsLoss(reduction="none") if from_logits else torch.nn.BCELoss(reduction="none")
    model = BaseInfluenceModel(core, loss_function=loss)
    x = torch.tensor([[1.], [2.]], dtype=torch.float64).repeat(256, 1)
    y = torch.zeros(512, 2, dtype=torch.float64)
    weights = torch.tensor([1., 3.], dtype=torch.float64).repeat(256)
    fit = KfacIHVP(model, [(x, y, weights)], fisher_type="true")
    idx = fit.layer_map.layers_info[0].layer_idx
    np.testing.assert_allclose(fit.factors.A[idx], [[3.25]])
    np.testing.assert_allclose(fit.factors.G[idx], [[0.5, 0.], [0., 0.5]], atol=0.1)


def test_true_fisher_ignore_index():
    torch.manual_seed(2026)
    dense = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.zero_()
    model = BaseInfluenceModel(dense, loss_function=torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="none"))
    x = torch.tensor([[1.], [5.]], dtype=torch.float64).repeat(256, 1)
    y = torch.tensor([0, -100], dtype=torch.long).repeat(256)
    fit = KfacIHVP(model, [(x, y)], fisher_type="true")
    np.testing.assert_allclose(fit.factors.A[0], [[1.0]])
    np.testing.assert_allclose(fit.factors.G[0], [[0.125, -0.125], [-0.125, 0.125]], atol=1e-6)


def test_true_fisher_rejects_unsupported_options():
    dense = torch.nn.Linear(2, 2)
    x = torch.eye(2)
    y_cls = torch.tensor([0, 1], dtype=torch.long)
    y_flt = torch.eye(2)

    for loss, match in (
        (torch.nn.CrossEntropyLoss(reduction="none", label_smoothing=0.1), "label smoothing"),
        (torch.nn.CrossEntropyLoss(reduction="none", weight=torch.ones(2)), "class weights"),
        (torch.nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.ones(2)), "pos_weight"),
        (torch.nn.BCELoss(reduction="none", weight=torch.ones(2)), "weight"),
        (torch.nn.L1Loss(reduction="none"), "does not support"),
    ):
        model = BaseInfluenceModel(dense, loss_function=loss)
        y = y_cls if isinstance(loss, torch.nn.CrossEntropyLoss) else y_flt
        with pytest.raises(ValueError, match=match):
            KfacIHVP(model, [(x, y)], fisher_type="true")

    mse_model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    with pytest.raises(ValueError, match="per-output"):
        KfacIHVP(mse_model, [(x, y_flt, torch.ones((2, 2)))], fisher_type="true")
    for bad_weight in (
        torch.tensor([-1., 1.]),
        torch.tensor([float("nan"), 1.]),
        torch.tensor([float("inf"), 1.]),
    ):
        with pytest.raises(ValueError, match="finite and non-negative"):
            KfacIHVP(mse_model, [(x, y_flt, bad_weight)], fisher_type="true")


@pytest.mark.parametrize("categorical", [True, False])
def test_true_fisher_covariance(categorical):
    torch.manual_seed(2026)
    dense = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        dense.weight.zero_()
    loss = torch.nn.CrossEntropyLoss(reduction="none") if categorical else torch.nn.MSELoss(reduction="none")
    model = BaseInfluenceModel(dense, loss_function=loss)
    x = torch.tensor([[1.], [2.]], dtype=torch.float64).repeat(256, 1)
    y = torch.zeros(512, dtype=torch.long) if categorical else torch.zeros(512, 2, dtype=x.dtype)
    weights = torch.tensor([1., 3.], dtype=x.dtype).repeat(256)
    fit = KfacIHVP(model, [(x, y, weights)], fisher_type="true")
    np.testing.assert_allclose(fit.factors.A[0], [[3.25]])
    expected = [[0.5, -0.5], [-0.5, 0.5]] if categorical else [[2., 0.], [0., 2.]]
    np.testing.assert_allclose(fit.factors.G[0], expected, atol=0.3)


def test_v4_rejects_stale_versions_and_corrupt_tensors(tmp_path):
    dense = torch.nn.Linear(2, 2)
    model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.eye(2)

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


@pytest.mark.parametrize("ihvp", [KfacIHVP, EkfacIHVP])
def test_v4_reuses_factors_without_accessing_dataset(ihvp, tmp_path):
    class Unavailable:
        def __iter__(self):
            pytest.fail("checkpoint loading must not iterate the dataset")

        def __len__(self):
            pytest.fail("checkpoint loading must not inspect cardinality")

    dense = torch.nn.Linear(2, 2, dtype=torch.float64)
    model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.eye(2, dtype=torch.float64)
    data = [(x, x)]
    path = tmp_path / "curvature"
    ihvp(model, data, factors_path=path)
    fresh = ihvp(model, data, damping=0.5)
    loaded = ihvp(model, Unavailable(), damping=0.5, factors_path=path)
    raw = torch.arange(6, dtype=x.dtype).reshape(1, 6)
    torch.testing.assert_close(
        loaded._compute_ihvp_single_batch((raw,), False), fresh._compute_ihvp_single_batch((raw,), False),
    )
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["layers"][0].pop("tensors")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="recompute"):
        ihvp(model, factors_path=path)


def test_checkpoint_rollback_preserves_prior_checkpoint(tmp_path, monkeypatch):
    from deel.influenciae.utils import partitioning

    path = tmp_path / "curvature"
    dense = torch.nn.Linear(1, 1)
    model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.ones(2, 1)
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


def test_rejects_uncaptured_weight_path_and_restores_state():
    class DirectUse(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(2, 2)
            self.dropout = torch.nn.Dropout()
            self.dropout.eval()

        def forward(self, inputs):
            return self.layer(self.dropout(inputs)) + inputs @ self.layer.weight.T

    core = DirectUse()
    model = BaseInfluenceModel(core, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.eye(2)
    with pytest.raises(RuntimeError, match="outside a captured affine"):
        KfacIHVP(model, [(x, x)])
    assert core.training and not core.dropout.training
    assert not core.layer._forward_hooks


def test_unused_block_singular_handling():
    class Conditional(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(2, 2)
            self.unused = torch.nn.Linear(2, 2)

        def forward(self, inputs):
            return self.used(inputs)

    model = BaseInfluenceModel(Conditional(), loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.eye(2)
    fit = KfacIHVP(model, [(x, x)], damping=0.25)
    grads = torch.ones(1, model.nb_params)
    torch.testing.assert_close(fit.precondition_gradient(grads)[:, 6:], torch.full((1, 6), 4.))
    fit = EkfacIHVP(model, [(x, x)], damping_mode="relative")
    torch.testing.assert_close(fit.precondition_gradient(grads)[:, 6:], torch.zeros((1, 6)))
    with pytest.raises(ValueError, match="Singular"):
        EkfacIHVP(model, [(x, x)], damping_mode="relative", singular_block_policy="raise")


def test_empirical_sequence_masks():
    dense = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        dense.weight.fill_(1)
    model = BaseInfluenceModel(dense, loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.tensor([[[1.], [2.]], [[3.], [4.]]])
    mask = torch.tensor([[1., 0.], [0., 2.]])
    fit = KfacIHVP(model, [(x, torch.zeros_like(x), mask)])
    np.testing.assert_allclose(fit.factors.A[0], [[8.5]])
    np.testing.assert_allclose(fit.factors.G[0], [[130.]])


def test_shared_conv_different_spatial_sizes():
    class SharedConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 2, 1, dtype=torch.float64)

        def forward(self, inputs):
            main = self.conv(inputs).mean(dim=(2, 3))
            second = self.conv(inputs[:, :, ::2, ::2]).sum(dim=(2, 3))
            return main + second

    model = BaseInfluenceModel(SharedConv(), loss_function=torch.nn.MSELoss(reduction="none"))
    x = torch.arange(24, dtype=torch.float64).reshape(2, 1, 3, 4) / 10
    y = torch.zeros((2, 2), dtype=x.dtype)
    fit = EkfacIHVP(model, [(x, y)])
    info, = fit.layer_map.layers_info
    direct = pack_layer_gradient(model.batch_jacobian_tensor((x, y)), info, model.backend)
    rotated = fit.factors.Q_G[0].T @ direct @ fit.factors.Q_A[0]
    torch.testing.assert_close(fit.factors.Lambda_corrected[0], rotated.square().mean(dim=0))
