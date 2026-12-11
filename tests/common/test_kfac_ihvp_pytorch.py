# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Independent PyTorch checks for K-FAC's watched layout and curvature."""
import pytest
import numpy as np
import torch

from deel.influenciae.common import BaseInfluenceModel, KfacIHVP
from deel.influenciae.common._kfac_layout import (
    LayerParameterMap, assemble_flat_gradients, pack_layer_gradient, pack_partition_gradients, unpack_layer_gradient,
)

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
