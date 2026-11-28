"""Agent-type-aware action targets and kinematic execution for VAST-Sim Mamba.

The shared action is ``(longitudinal displacement [m/step], lateral displacement
[m/step], heading increment [rad/step])`` at the simulator sampling interval.
It is not divided by ``dt`` before execution. Pedestrians execute all three channels. Vehicles and
cyclists execute a midpoint-heading no-slip transition and deliberately ignore
the lateral channel when updating pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Union

import torch
from torch import Tensor

from vast.utils.geometry import wrap_angle


VEHICLE = 0
PEDESTRIAN = 1
CYCLIST = 2

RatioLike = Union[float, Tensor, Mapping[Union[int, str], float]]


@dataclass
class SequentialActionTargets:
    """Transition-consistent targets and their re-execution diagnostics."""

    action: Tensor  # [N, H, 3]
    valid: Tensor  # [N, H], current and next pose are valid
    reconstructed_position: Tensor  # [N, H, 2]
    reconstructed_heading: Tensor  # [N, H]
    position_error: Tensor  # [N, H]
    heading_error: Tensor  # [N, H]


def _finite_pose(position: Tensor, heading: Tensor) -> Tensor:
    return torch.isfinite(position).all(dim=-1) & torch.isfinite(heading)


def _agent_length(shape: Tensor, eps: float) -> Tensor:
    if shape.ndim < 2 or shape.shape[-1] < 1:
        raise ValueError(f"agent_shape must end in at least one channel, got {shape.shape}")
    length = torch.nan_to_num(shape[..., 0], nan=eps, posinf=eps, neginf=eps).abs()
    return length.clamp_min(eps)


def _ratio_tensor(agent_type: Tensor, ratio: RatioLike, reference: Tensor) -> Tensor:
    """Broadcast configured type ratios to one value per agent."""

    if isinstance(ratio, Mapping):
        vehicle = ratio.get("vehicle", ratio.get("veh", ratio.get(0, 0.0)))
        pedestrian = ratio.get("pedestrian", ratio.get("ped", ratio.get(1, 0.0)))
        cyclist = ratio.get("cyclist", ratio.get("cyc", ratio.get(2, 0.0)))
        table = reference.new_tensor([vehicle, pedestrian, cyclist])
        return table[agent_type.long().clamp(0, 2)]
    if isinstance(ratio, Tensor):
        ratio = ratio.to(device=reference.device, dtype=reference.dtype)
        if ratio.ndim == 0:
            return ratio.expand_as(reference)
        if ratio.numel() == 3:
            return ratio.reshape(3)[agent_type.long().clamp(0, 2)]
        if ratio.shape == reference.shape:
            return ratio
        raise ValueError(
            "no_slip_ratio tensor must be scalar, length 3, or one value per agent"
        )
    return reference.new_full(reference.shape, float(ratio))


def _sinc(x: Tensor) -> Tensor:
    """Stable ``sin(x) / x`` using PyTorch's normalized sinc."""

    return torch.sinc(x / torch.pi)


def _basis(heading: Tensor) -> tuple[Tensor, Tensor]:
    parallel = torch.stack((heading.cos(), heading.sin()), dim=-1)
    lateral = torch.stack((-heading.sin(), heading.cos()), dim=-1)
    return parallel, lateral


def forward_transition(
    position: Tensor,
    heading: Tensor,
    action: Tensor,
    agent_type: Tensor,
    agent_shape: Tensor,
    no_slip_ratio: RatioLike,
    valid_mask: Optional[Tensor] = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Execute one displacement action without changing invalid states.

    Shapes are ``position=[N,2]``, ``heading=[N]``, ``action=[N,3]``. Inputs may
    contain non-finite values only on invalid rows; those rows remain unchanged.
    """

    if position.shape[-1] != 2 or action.shape[-1] != 3:
        raise ValueError("position/action must have final dimensions 2/3")
    if position.shape[:-1] != heading.shape or action.shape[:-1] != heading.shape:
        raise ValueError("position, heading and action leading shapes must match")

    finite = _finite_pose(position, heading) & torch.isfinite(action).all(dim=-1)
    valid = finite if valid_mask is None else valid_mask.bool() & finite

    safe_position = torch.nan_to_num(position)
    safe_heading = torch.nan_to_num(heading)
    safe_action = torch.nan_to_num(action)
    a_parallel, a_perp, a_psi = safe_action.unbind(dim=-1)

    # Holonomic displacement uses the current body frame.
    current_parallel, current_lateral = _basis(safe_heading)
    holonomic_delta = (
        a_parallel.unsqueeze(-1) * current_parallel
        + a_perp.unsqueeze(-1) * current_lateral
    )

    # Non-holonomic midpoint transition. a_perp is intentionally not used.
    half_turn = 0.5 * a_psi
    mid_heading = safe_heading + half_turn
    mid_parallel, mid_lateral = _basis(mid_heading)
    length = _agent_length(agent_shape, eps)
    ratio = _ratio_tensor(agent_type, no_slip_ratio, length)
    radius = torch.nan_to_num(ratio, nan=0.0) * length
    progress = a_parallel * _sinc(half_turn)
    swing = 2.0 * radius * torch.sin(half_turn)
    nonholonomic_delta = (
        progress.unsqueeze(-1) * mid_parallel + swing.unsqueeze(-1) * mid_lateral
    )

    is_pedestrian = agent_type.long() == PEDESTRIAN
    delta = torch.where(
        is_pedestrian.unsqueeze(-1), holonomic_delta, nonholonomic_delta
    )
    next_position = safe_position + delta
    next_heading = wrap_angle(safe_heading + a_psi)

    # Preserve the exact original state on invalid rows, including any sentinel.
    next_position = torch.where(valid.unsqueeze(-1), next_position, position)
    next_heading = torch.where(valid, next_heading, heading)
    return next_position, next_heading


def inverse_transition(
    position: Tensor,
    heading: Tensor,
    target_position: Tensor,
    target_heading: Tensor,
    agent_type: Tensor,
    agent_shape: Tensor,
    no_slip_ratio: RatioLike,
    valid_mask: Optional[Tensor] = None,
    nonholonomic_lateral_target: str = "local_projection",
    eps: float = 1e-6,
) -> Tensor:
    """Compute the deterministic inverse action from an executed state.

    ``local_projection`` records the target displacement's lateral projection in
    the current frame for non-holonomic agents. It is supervised but not executed.
    """

    if nonholonomic_lateral_target not in {"local_projection", "zero", "masked"}:
        raise ValueError(
            "nonholonomic_lateral_target must be local_projection, zero, or masked"
        )
    finite = (
        _finite_pose(position, heading)
        & _finite_pose(target_position, target_heading)
        & torch.isfinite(agent_shape).all(dim=-1)
    )
    valid = finite if valid_mask is None else valid_mask.bool() & finite

    safe_position = torch.nan_to_num(position)
    safe_heading = torch.nan_to_num(heading)
    safe_target_position = torch.nan_to_num(target_position)
    safe_target_heading = torch.nan_to_num(target_heading)
    delta_position = safe_target_position - safe_position
    a_psi = wrap_angle(safe_target_heading - safe_heading)

    current_parallel, current_lateral = _basis(safe_heading)
    local_parallel = (delta_position * current_parallel).sum(dim=-1)
    local_lateral = (delta_position * current_lateral).sum(dim=-1)

    half_turn = 0.5 * a_psi
    mid_heading = safe_heading + half_turn
    mid_parallel, mid_lateral = _basis(mid_heading)
    length = _agent_length(agent_shape, eps)
    ratio = _ratio_tensor(agent_type, no_slip_ratio, length)
    radius = torch.nan_to_num(ratio, nan=0.0) * length
    swing = 2.0 * radius * torch.sin(half_turn)
    progress_vector = delta_position - swing.unsqueeze(-1) * mid_lateral
    denom = _sinc(half_turn)
    denom = torch.where(denom.abs() < eps, denom.sign() * eps, denom)
    denom = torch.where(denom == 0, denom.new_full(denom.shape, eps), denom)
    nonholonomic_parallel = (progress_vector * mid_parallel).sum(dim=-1) / denom

    is_pedestrian = agent_type.long() == PEDESTRIAN
    a_parallel = torch.where(is_pedestrian, local_parallel, nonholonomic_parallel)
    if nonholonomic_lateral_target == "local_projection":
        nonholonomic_lateral = local_lateral
    else:
        nonholonomic_lateral = torch.zeros_like(local_lateral)
    a_perp = torch.where(is_pedestrian, local_lateral, nonholonomic_lateral)

    action = torch.stack((a_parallel, a_perp, a_psi), dim=-1)
    action = torch.nan_to_num(action)
    return action.masked_fill(~valid.unsqueeze(-1), 0.0)


def execute_action_sequence(
    initial_position: Tensor,
    initial_heading: Tensor,
    action: Tensor,
    agent_type: Tensor,
    agent_shape: Tensor,
    no_slip_ratio: RatioLike,
    action_valid: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Execute per-step displacement actions and return all H pose states.

    ``action[...,0:2]`` is measured in metres per simulator step and
    ``action[...,2]`` in radians per step. No time scaling is applied here.
    """

    if action.ndim != 3 or action.shape[-1] != 3:
        raise ValueError(f"action must be [N,H,3], got {action.shape}")
    if action_valid is None:
        action_valid = torch.ones(action.shape[:2], dtype=torch.bool, device=action.device)
    position, heading = initial_position, initial_heading
    positions, headings = [], []
    for step in range(action.shape[1]):
        position, heading = forward_transition(
            position,
            heading,
            action[:, step],
            agent_type,
            agent_shape,
            no_slip_ratio,
            action_valid[:, step],
        )
        positions.append(position)
        headings.append(heading)
    if not positions:
        return (
            initial_position.new_empty((initial_position.shape[0], 0, 2)),
            initial_heading.new_empty((initial_heading.shape[0], 0)),
        )
    return torch.stack(positions, dim=1), torch.stack(headings, dim=1)


def sequential_action_targets(
    initial_position: Tensor,
    initial_heading: Tensor,
    initial_valid: Tensor,
    future_position: Tensor,
    future_heading: Tensor,
    future_valid: Tensor,
    agent_type: Tensor,
    agent_shape: Tensor,
    no_slip_ratio: RatioLike,
    nonholonomic_lateral_target: str = "local_projection",
    position_threshold: Optional[float] = None,
    heading_threshold: Optional[float] = None,
) -> SequentialActionTargets:
    """Build a contiguous executable prefix from the initial observed state.

    An invalid or rejected transition ends that agent's supervised prefix.
    Later targets cannot depend on an action that was removed, or on a logged
    pose reached by resynchronizing across an unobserved gap.
    """

    if future_position.ndim != 3 or future_position.shape[-1] != 2:
        raise ValueError("future_position must be [N,H,2]")
    if future_heading.shape != future_position.shape[:2]:
        raise ValueError("future_heading must be [N,H]")
    if future_valid.shape != future_heading.shape:
        raise ValueError("future_valid must be [N,H]")

    position, heading = initial_position, initial_heading
    current_valid = (
        initial_valid.bool()
        & _finite_pose(position, heading)
        & torch.isfinite(agent_shape).all(dim=-1)
    )
    actions, valids, positions, headings, position_errors, heading_errors = (
        [], [], [], [], [], []
    )
    for step in range(future_position.shape[1]):
        target_position = future_position[:, step]
        target_heading = future_heading[:, step]
        target_finite = _finite_pose(target_position, target_heading)
        transition_valid = current_valid & future_valid[:, step].bool() & target_finite
        action = inverse_transition(
            position,
            heading,
            target_position,
            target_heading,
            agent_type,
            agent_shape,
            no_slip_ratio,
            transition_valid,
            nonholonomic_lateral_target,
        )
        executed_position, executed_heading = forward_transition(
            position,
            heading,
            action,
            agent_type,
            agent_shape,
            no_slip_ratio,
            transition_valid,
        )
        position_error = torch.linalg.vector_norm(
            executed_position - torch.nan_to_num(target_position), dim=-1
        )
        heading_error = wrap_angle(
            executed_heading - torch.nan_to_num(target_heading)
        ).abs()
        finite_error = torch.isfinite(position_error) & torch.isfinite(heading_error)
        filtered_valid = transition_valid & finite_error
        if position_threshold is not None:
            filtered_valid &= position_error <= float(position_threshold)
        if heading_threshold is not None:
            filtered_valid &= heading_error <= float(heading_threshold)

        # Diagnostics retain errors for all geometrically valid transitions while
        # invalid rows are zeroed to avoid contaminating reductions.
        position_error = position_error.masked_fill(~transition_valid, 0.0)
        heading_error = heading_error.masked_fill(~transition_valid, 0.0)
        action = action.masked_fill(~filtered_valid.unsqueeze(-1), 0.0)
        # Advance only by accepted actions. This makes the returned action and
        # valid tensors re-execute to exactly the states recorded below.
        position = torch.where(filtered_valid.unsqueeze(-1), executed_position, position)
        heading = torch.where(filtered_valid, executed_heading, heading)
        actions.append(action)
        valids.append(filtered_valid)
        positions.append(position)
        headings.append(heading)
        position_errors.append(position_error)
        heading_errors.append(heading_error)

        current_valid = filtered_valid

    return SequentialActionTargets(
        action=torch.stack(actions, dim=1),
        valid=torch.stack(valids, dim=1),
        reconstructed_position=torch.stack(positions, dim=1),
        reconstructed_heading=torch.stack(headings, dim=1),
        position_error=torch.stack(position_errors, dim=1),
        heading_error=torch.stack(heading_errors, dim=1),
    )


def action_channel_mask(
    agent_type: Tensor,
    horizon: int,
    nonholonomic_lateral_target: str,
) -> Tensor:
    """Return `[N,H,3]` supervision mask for the configured lateral convention."""

    mask = torch.ones(
        (agent_type.shape[0], horizon, 3), dtype=torch.bool, device=agent_type.device
    )
    if nonholonomic_lateral_target == "masked":
        nonholonomic = agent_type.long() != PEDESTRIAN
        mask[nonholonomic, :, 1] = False
    elif nonholonomic_lateral_target not in {"zero", "local_projection"}:
        raise ValueError(f"unknown lateral target: {nonholonomic_lateral_target}")
    return mask
