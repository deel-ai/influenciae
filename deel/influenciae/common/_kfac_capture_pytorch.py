# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Capture PyTorch affine inputs and preactivation derivatives for K-FAC."""
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import torch
from torch import nn
from torch.nn import functional as F

from ._kfac_layout import LayerInfo
from .model_wrappers import BaseInfluenceModel


def validate_layer(info: LayerInfo) -> None:
    """Reject configurations for which the recorded output isn't a supported affine map."""
    layer = info.layer
    if isinstance(layer, nn.Conv2d):
        if layer.groups != 1 or layer.padding_mode != "zeros":
            raise ValueError(f"Layer '{info.layer_name}' requires groups=1 and zero padding for K-FAC.")
        is_affine = type(layer).forward is nn.Conv2d.forward and type(layer)._conv_forward is nn.Conv2d._conv_forward
    else:
        is_affine = type(layer).forward is nn.Linear.forward
    if not is_affine:
        raise ValueError(f"Layer '{info.layer_name}' overrides its affine forward, unsupported by K-FAC.")


def _check_parameter_paths(
    loss: torch.Tensor,
    affine_inputs: Dict[Any, Any],
    watched: Dict[int, LayerInfo],
) -> None:
    """Skip each captured affine's parameter edges, but follow its input upstream."""
    pending = [loss.grad_fn]
    seen = set()
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if node in affine_inputs:
            pending.append(affine_inputs[node])
            continue
        info = watched.get(id(getattr(node, "variable", node)))
        if info is not None:
            raise RuntimeError(f"Watched layer '{info.layer_name}' contributes outside a captured affine invocation.")
        pending.extend(parent for parent, _ in getattr(node, "next_functions", ()))


def capture_batch(
    model: BaseInfluenceModel, inputs: Any, targets: Any, sample_weight: Any,
    layers: Sequence[LayerInfo], offload_activations_to_cpu: bool,
):
    """Return detached ``(activation, delta)`` pairs per layer invocation."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError("K-FAC cannot capture gradients inside torch.inference_mode(); use torch.no_grad().")
    core = model.model
    states = [(module, module.training) for module in core.modules()]
    recorded = []
    handles = []
    inputs_by_affine = {}
    watched = {}
    try:
        for info in layers:
            watched[id(info.layer.weight)] = info
            if info.has_bias:
                watched[id(info.layer.bias)] = info

            def record(_layer, args, kwargs, output, idx=info.layer_idx):
                activation = args[0] if args else kwargs["input"]
                detached = activation.detach()
                if offload_activations_to_cpu:
                    detached = detached.cpu()
                recorded.append((idx, detached, output))
                if output.grad_fn is not None:
                    inputs_by_affine[output.grad_fn] = activation if activation.grad_fn is None else activation.grad_fn
                    # Preserve the preactivation if a downstream activation operates in place.
                    return output.clone()
                return output

            handles.append(info.layer.register_forward_hook(record, with_kwargs=True))

        core.eval()
        with torch.enable_grad():
            loss = model.loss_function(core(inputs), targets)
            if sample_weight is not None:
                loss = loss * model.backend.broadcast_sample_weight(loss, sample_weight)
            total = model.backend.ensure_per_sample_loss(loss).sum()
            tracked = [out for _, _, out in recorded if out.requires_grad]
            gradients = {}
            if total.requires_grad:
                _check_parameter_paths(total, inputs_by_affine, watched)
                if tracked:
                    gradients = dict(zip(tracked, torch.autograd.grad(total, tracked, allow_unused=True)))

        captures: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
        for idx, activation, output in recorded:
            delta = gradients.get(output)
            delta = torch.zeros_like(output) if delta is None else delta.detach()
            captures[idx].append((activation, delta.cpu() if offload_activations_to_cpu else delta))
        return captures
    finally:
        for handle in handles:
            handle.remove()
        for module, training in states:
            module.training = training


def invocation_rows(
    info: LayerInfo,
    activation: torch.Tensor,
    delta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    """Flatten each call's position axes, preserving the batch and kernel order."""
    batch_size = activation.shape[0]
    if not isinstance(info.layer, nn.Conv2d):
        a = activation.reshape(batch_size, -1, info.n_in)
        return a, delta.reshape(batch_size, -1, info.n_out), tuple(delta.shape[1:-1])

    layer = info.layer
    padding = layer.padding
    if padding == "same":
        activation = F.pad(activation, layer._reversed_padding_repeated_twice)  # pylint: disable=protected-access
        padding = 0
    elif padding == "valid":
        padding = 0
    patches = F.unfold(
        activation, layer.kernel_size, dilation=layer.dilation, padding=padding, stride=layer.stride,
    )
    return patches.transpose(1, 2), delta.flatten(2).transpose(1, 2), tuple(delta.shape[2:])
