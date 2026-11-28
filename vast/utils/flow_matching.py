"""Local affine optimal-transport flow-matching primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class AffineOTSample:
    x_0: Tensor
    x_1: Tensor
    x_t: Tensor
    velocity_target: Tensor
    lambda_per_graph: Tensor
    lambda_per_agent: Tensor


def broadcast_graph_time(lambda_per_graph: Tensor, agent_batch: Tensor) -> Tensor:
    if lambda_per_graph.ndim != 1 or agent_batch.ndim != 1:
        raise ValueError("lambda_per_graph and agent_batch must be one-dimensional")
    if agent_batch.numel() and int(agent_batch.max()) >= len(lambda_per_graph):
        raise ValueError("agent_batch contains a graph index outside lambda_per_graph")
    return lambda_per_graph[agent_batch.long()]


def sample_affine_ot(
    x_1: Tensor,
    agent_batch: Tensor,
    num_graphs: int,
    *,
    x_0: Optional[Tensor] = None,
    lambda_per_graph: Optional[Tensor] = None,
) -> AffineOTSample:
    if x_0 is None:
        x_0 = torch.randn_like(x_1)
    if x_0.shape != x_1.shape:
        raise ValueError("x_0 and x_1 must have the same shape")
    if lambda_per_graph is None:
        lambda_per_graph = torch.rand(
            int(num_graphs), device=x_1.device, dtype=x_1.dtype
        )
    else:
        lambda_per_graph = lambda_per_graph.to(device=x_1.device, dtype=x_1.dtype)
    if lambda_per_graph.shape != (int(num_graphs),):
        raise ValueError("lambda_per_graph must be [num_graphs]")
    lambda_per_agent = broadcast_graph_time(lambda_per_graph, agent_batch)
    flow_time = lambda_per_agent
    while flow_time.ndim < x_1.ndim:
        flow_time = flow_time.unsqueeze(-1)
    x_t = (1.0 - flow_time) * x_0 + flow_time * x_1
    return AffineOTSample(
        x_0=x_0,
        x_1=x_1,
        x_t=x_t,
        velocity_target=x_1 - x_0,
        lambda_per_graph=lambda_per_graph,
        lambda_per_agent=lambda_per_agent,
    )


def masked_flow_matching_mse(
    prediction: Tensor,
    target: Tensor,
    valid_mask: Tensor,
    *,
    channel_weight: Optional[Tensor] = None,
    eps: float = 1e-8,
) -> Tensor:
    """Mean masked squared vector norm, with a differentiable all-invalid zero."""

    return masked_flow_matching_channel_mse(
        prediction,
        target,
        valid_mask,
        channel_weight=channel_weight,
        eps=eps,
    ).sum()


def masked_flow_matching_channel_mse(
    prediction: Tensor,
    target: Tensor,
    valid_mask: Tensor,
    *,
    channel_weight: Optional[Tensor] = None,
    eps: float = 1e-8,
) -> Tensor:
    """Per-channel contributions normalized by the number of valid steps.

    The sum is exactly :func:`masked_flow_matching_mse`. Channel weights are
    applied in normalized action space after validity masking. Returning a
    vector also makes unweighted and weighted contributions observable.
    """

    if prediction.shape != target.shape or prediction.shape[:-1] != valid_mask.shape:
        raise ValueError("prediction/target/mask shapes are inconsistent")
    squared = (prediction - target).square()
    if channel_weight is not None:
        weight = channel_weight.to(device=squared.device, dtype=squared.dtype)
        if weight.shape != squared.shape:
            weight = torch.broadcast_to(weight, squared.shape)
        squared = squared * weight
    mask = valid_mask.to(dtype=squared.dtype).unsqueeze(-1)
    denominator = mask.sum()
    if denominator.item() == 0:
        return prediction.sum() * 0.0 * prediction.new_ones(prediction.shape[-1])
    reduce_dims = tuple(range(squared.ndim - 1))
    return (squared * mask).sum(dim=reduce_dims) / (denominator + eps)


def predicted_clean_endpoint(x_t: Tensor, velocity: Tensor, flow_time: Tensor) -> Tensor:
    while flow_time.ndim < x_t.ndim:
        flow_time = flow_time.unsqueeze(-1)
    return x_t + (1.0 - flow_time) * velocity
