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
from .backend_pytorch import PyTorchBackend
from .model_wrappers import BaseInfluenceModel


def validate_layer(info: LayerInfo) -> None:
    """Reject configurations for which the recorded output isn't a supported affine map."""
    layer = info.layer
    if isinstance(layer, nn.Conv2d):
        if layer.groups != 1 or layer.padding_mode != "zeros":
            raise ValueError(f"Layer '{info.layer_name}' requires groups=1 and zero padding for K-FAC.")
        is_affine = (
            type(layer).forward is nn.Conv2d.forward
            and "forward" not in vars(layer)
            and type(layer)._conv_forward is nn.Conv2d._conv_forward  # pylint: disable=protected-access
            and "_conv_forward" not in vars(layer)
        )
    else:
        is_affine = type(layer).forward is nn.Linear.forward and "forward" not in vars(layer)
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


def true_fisher_config(loss: Any) -> Dict[str, Any]:
    """Return the v4 likelihood configuration for supported PyTorch losses."""
    # A custom loss subclass may no longer represent the same likelihood.
    # pylint: disable=unidiomatic-typecheck
    settings: Dict[str, Any] = {"axis": None, "ignore_index": None}
    if type(loss) is nn.MSELoss:
        return dict(settings, family="gaussian", from_logits=None)
    if type(loss) is nn.CrossEntropyLoss:
        if loss.weight is not None or loss.label_smoothing:
            raise ValueError("True Fisher CrossEntropyLoss requires no class weights or label smoothing.")
        return dict(settings, family="categorical", from_logits=True, axis=1, ignore_index=loss.ignore_index)
    if type(loss) in (nn.BCEWithLogitsLoss, nn.BCELoss):
        if loss.weight is not None or getattr(loss, "pos_weight", None) is not None:
            raise ValueError("True Fisher Bernoulli losses cannot specify weight or pos_weight.")
        return dict(settings, family="bernoulli", from_logits=type(loss) is nn.BCEWithLogitsLoss)
    raise ValueError(f"fisher_type='true' does not support {type(loss).__name__}.")


def label_mask(loss: Any, targets: Any) -> Optional[torch.Tensor]:
    """Return the categorical loss's integer-label mask, if any."""
    if isinstance(loss, nn.CrossEntropyLoss) and isinstance(targets, torch.Tensor) and not targets.is_floating_point():
        return targets != loss.ignore_index
    return None


def _sampled_nll(
    model: BaseInfluenceModel,
    predictions: torch.Tensor,
    targets: Any,
    sample_weight: Any,
    config: Dict[str, Any],
) -> torch.Tensor:
    detached = predictions.detach()
    family = config["family"]
    if family == "gaussian":
        sampled = detached + torch.randn_like(detached)
        nll = 0.5 * (predictions - sampled).square()
    elif family == "categorical":
        if predictions.ndim < 2:
            raise ValueError("True Fisher categorical predictions must have separate batch and class axes.")
        sampled = torch.distributions.Categorical(logits=detached.movedim(1, -1)).sample()
        nll = F.cross_entropy(predictions, sampled, reduction="none")
        mask = label_mask(model.loss_function, targets)
        if mask is not None and mask.shape == nll.shape:
            nll = nll * mask
    elif config["from_logits"]:
        nll = F.binary_cross_entropy_with_logits(
            predictions, torch.bernoulli(detached.sigmoid()), reduction="none",
        )
    else:
        probabilities = predictions.clamp(1e-7, 1 - 1e-7)
        nll = F.binary_cross_entropy(probabilities, torch.bernoulli(probabilities.detach()), reduction="none")
    if sample_weight is not None:
        backend = cast(PyTorchBackend, model.backend)
        weights = backend.broadcast_sample_weight(nll, sample_weight).detach()
        if predictions.ndim == 2 and nll.ndim == 2 and weights.shape[1] > 1:
            raise ValueError("True Fisher does not support per-output sample_weight on 2-D predictions.")
        if not bool(torch.all(torch.isfinite(weights) & (weights >= 0))):
            raise ValueError("True Fisher sample_weight must be finite and non-negative.")
        nll = nll * weights.sqrt()
    return nll.sum()


def capture_batch(
    model: BaseInfluenceModel,
    inputs: Any,
    targets: Any,
    sample_weight: Any,
    layers: Sequence[LayerInfo],
    offload_activations_to_cpu: bool,
    fisher_config: Optional[Dict[str, Any]] = None,
) -> Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """Return detached ``(activation, delta)`` pairs per layer invocation."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError("K-FAC cannot capture gradients inside torch.inference_mode(); use torch.no_grad().")
    core = cast(nn.Module, model.model)
    backend = cast(PyTorchBackend, model.backend)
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
            predictions = core(inputs)
            if fisher_config is None:
                loss = model.loss_function(predictions, targets)
                if sample_weight is not None:
                    loss = loss * backend.broadcast_sample_weight(loss, sample_weight)
                total = backend.ensure_per_sample_loss(loss).sum()
            else:
                total = _sampled_nll(model, predictions, targets, sample_weight, fisher_config)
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
