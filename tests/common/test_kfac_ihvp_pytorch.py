# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Independent PyTorch checks for K-FAC's watched layout and curvature."""
import pytest
import torch

from deel.influenciae.common import BaseInfluenceModel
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
