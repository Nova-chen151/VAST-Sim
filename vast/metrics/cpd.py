"""Cross-Pair Diversity (CPD) for joint closed-loop rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class CPDResult:
    value: Optional[Tensor]
    computable: bool
    num_pairs: int


def _scale_tensor(scales, reference: Tensor) -> Tensor:
    if isinstance(scales, Mapping):
        values = [
            scales.get("vehicle", scales.get(0)),
            scales.get("pedestrian", scales.get(1)),
            scales.get("cyclist", scales.get(2)),
        ]
        if any(value is None for value in values):
            raise ValueError("CPD scales must define vehicle, pedestrian and cyclist")
        scales = reference.new_tensor(values)
    else:
        scales = torch.as_tensor(scales, device=reference.device, dtype=reference.dtype)
    if scales.shape != (3,) or not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("CPD type scales must be finite positive [3]")
    return scales


def rollout_pair_distance(
    first: Tensor,
    second: Tensor,
    agent_type: Tensor,
    valid_mask: Tensor,
    type_scales,
) -> Tensor:
    """Type-normalized distance for two `[N,T,2]` joint trajectories."""

    if first.shape != second.shape or first.ndim != 3 or first.shape[-1] != 2:
        raise ValueError("pair trajectories must both be [N,T,2]")
    if valid_mask.shape != first.shape[:2]:
        raise ValueError("valid_mask must be [N,T]")
    scales = _scale_tensor(type_scales, first)
    squared_distance = (first - second).square().sum(dim=-1)
    normalized_sum = first.new_zeros(())
    used_type = False
    for type_index in range(3):
        mask = valid_mask.bool() & (agent_type.long() == type_index).unsqueeze(-1)
        count = mask.sum()
        if count.item() == 0:
            continue
        used_type = True
        normalized_sum = normalized_sum + torch.where(mask, squared_distance, 0.0).sum() / (
            count * scales[type_index].square()
        )
    if not used_type:
        return first.new_zeros(())
    return normalized_sum.clamp_min(0.0).sqrt()


def compute_cpd(
    trajectories: Tensor,
    agent_type: Tensor,
    valid_mask: Tensor,
    type_scales,
) -> CPDResult:
    """Average all unordered rollout pairs.

    Args:
        trajectories: `[N,K,T,2]`.
        valid_mask: `[N,T]` or rollout-specific `[N,K,T]`. Rollout-specific pair
            validity uses the intersection.
    """

    if trajectories.ndim != 4 or trajectories.shape[-1] != 2:
        raise ValueError("trajectories must be [N,K,T,2]")
    rollout_count = trajectories.shape[1]
    if rollout_count < 2:
        return CPDResult(value=None, computable=False, num_pairs=0)
    if valid_mask.ndim == 2 and valid_mask.shape != (
        trajectories.shape[0], trajectories.shape[2]
    ):
        raise ValueError("shared valid_mask must be [N,T]")
    if valid_mask.ndim == 3 and valid_mask.shape != trajectories.shape[:3]:
        raise ValueError("rollout-specific valid_mask must be [N,K,T]")
    if valid_mask.ndim not in {2, 3}:
        raise ValueError("valid_mask must be [N,T] or [N,K,T]")

    distances = []
    for first_index, second_index in combinations(range(rollout_count), 2):
        pair_valid = (
            valid_mask
            if valid_mask.ndim == 2
            else valid_mask[:, first_index] & valid_mask[:, second_index]
        )
        # A rollout pair with no common same-agent state has no defined CPD.
        # Skipping it avoids reporting a misleading perfect-diversity zero.
        if not pair_valid.any():
            continue
        distances.append(
            rollout_pair_distance(
                trajectories[:, first_index],
                trajectories[:, second_index],
                agent_type,
                pair_valid,
                type_scales,
            )
        )
    if not distances:
        return CPDResult(value=None, computable=False, num_pairs=0)
    return CPDResult(
        value=torch.stack(distances).mean(), computable=True, num_pairs=len(distances)
    )


def compute_batched_cpd(
    trajectories: Tensor,
    agent_type: Tensor,
    agent_batch: Tensor,
    valid_mask: Tensor,
    type_scales,
) -> CPDResult:
    """Average independently computed scene CPDs in a PyG batch."""

    values, pair_count = [], 0
    graph_count = int(agent_batch.max().item()) + 1 if agent_batch.numel() else 0
    for graph in range(graph_count):
        selected = agent_batch == graph
        graph_valid = valid_mask[selected]
        result = compute_cpd(
            trajectories[selected], agent_type[selected], graph_valid, type_scales
        )
        if result.computable:
            values.append(result.value)
            pair_count += result.num_pairs
    if not values:
        return CPDResult(None, False, 0)
    return CPDResult(torch.stack(values).mean(), True, pair_count)
