"""Mask-safe physical trajectory dynamics for closed-loop evaluation.

Positions are metres, headings are radians, and ``dt`` is seconds. Velocity,
acceleration and jerk are vector finite differences with units m/s, m/s^2 and
m/s^3 respectively. Values are aligned with the last state in each finite
difference window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from vast.utils.geometry import wrap_angle


DEFAULT_STEP_SECONDS = 0.1
TYPE_NAMES = ("vehicle", "pedestrian", "cyclist")


@dataclass(frozen=True)
class TrajectoryDynamics:
    velocity: Tensor
    speed: Tensor
    velocity_valid: Tensor
    acceleration: Tensor
    acceleration_magnitude: Tensor
    acceleration_valid: Tensor
    jerk: Tensor
    jerk_magnitude: Tensor
    jerk_valid: Tensor
    angular_velocity: Optional[Tensor] = None
    angular_velocity_valid: Optional[Tensor] = None


def _broadcast_valid(valid_mask: Tensor, target_shape: torch.Size) -> Tensor:
    valid = valid_mask.bool()
    if valid.shape == target_shape:
        return valid
    # Common rollout case: position=[N,R,T,2], validity=[N,T].
    if (
        valid.ndim + 1 == len(target_shape)
        and valid.shape[0] == target_shape[0]
        and valid.shape[-1] == target_shape[-1]
    ):
        valid = valid.unsqueeze(-2)
    try:
        return torch.broadcast_to(valid, target_shape)
    except RuntimeError as error:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} cannot broadcast to "
            f"trajectory shape {tuple(target_shape)}"
        ) from error


def compute_trajectory_dynamics(
    position: Tensor,
    valid_mask: Tensor,
    *,
    dt: float = DEFAULT_STEP_SECONDS,
    heading: Optional[Tensor] = None,
) -> TrajectoryDynamics:
    """Compute vector dynamics without crossing an invalid state.

    ``position`` is ``[..., T, 2]``. A velocity needs two consecutive valid
    states, acceleration needs three, and jerk needs four. Explicit validity is
    kept separate from finiteness so summary statistics can expose non-finite
    values instead of silently deleting them.
    """

    if position.ndim < 2 or position.shape[-1] != 2:
        raise ValueError("position must have shape [..., T, 2]")
    if not torch.isfinite(torch.as_tensor(dt)) or float(dt) <= 0:
        raise ValueError("dt must be finite and positive seconds")
    valid = _broadcast_valid(valid_mask, position.shape[:-1])
    if position.shape[-2] < 1:
        raise ValueError("trajectory must contain at least one state")

    velocity = (position[..., 1:, :] - position[..., :-1, :]) / float(dt)
    velocity_valid = valid[..., :-1] & valid[..., 1:]
    speed = torch.linalg.vector_norm(velocity, dim=-1)

    acceleration = (velocity[..., 1:, :] - velocity[..., :-1, :]) / float(dt)
    acceleration_valid = valid[..., :-2] & valid[..., 1:-1] & valid[..., 2:]
    acceleration_magnitude = torch.linalg.vector_norm(acceleration, dim=-1)

    jerk = (acceleration[..., 1:, :] - acceleration[..., :-1, :]) / float(dt)
    jerk_valid = (
        valid[..., :-3]
        & valid[..., 1:-2]
        & valid[..., 2:-1]
        & valid[..., 3:]
    )
    jerk_magnitude = torch.linalg.vector_norm(jerk, dim=-1)

    angular_velocity = angular_velocity_valid = None
    if heading is not None:
        if heading.shape != position.shape[:-1]:
            try:
                heading = torch.broadcast_to(heading, position.shape[:-1])
            except RuntimeError as error:
                raise ValueError("heading must match position[..., T]") from error
        angular_velocity = wrap_angle(heading[..., 1:] - heading[..., :-1]) / float(dt)
        angular_velocity_valid = velocity_valid

    return TrajectoryDynamics(
        velocity=velocity,
        speed=speed,
        velocity_valid=velocity_valid,
        acceleration=acceleration,
        acceleration_magnitude=acceleration_magnitude,
        acceleration_valid=acceleration_valid,
        jerk=jerk,
        jerk_magnitude=jerk_magnitude,
        jerk_valid=jerk_valid,
        angular_velocity=angular_velocity,
        angular_velocity_valid=angular_velocity_valid,
    )


def summarize_metric(values: Tensor, valid_mask: Tensor) -> dict[str, float | int | None]:
    """Summarize explicitly valid samples while reporting their finite ratio.

    ``positive_finite_ratio`` treats zero as physically valid (non-negative and
    finite); this makes a stationary trajectory report a healthy ratio of 1.
    """

    if values.shape != valid_mask.shape:
        raise ValueError("values and valid_mask must have identical shapes")
    selected = values[valid_mask.bool()].detach().float()
    count = int(selected.numel())
    if count == 0:
        return {
            "count": 0,
            "mean": None,
            "P50": None,
            "P90": None,
            "P95": None,
            "P99": None,
            "max": None,
            "positive_finite_ratio": None,
        }
    finite_nonnegative = torch.isfinite(selected) & (selected >= 0)
    finite = selected[torch.isfinite(selected)]
    output: dict[str, float | int | None] = {
        "count": count,
        "positive_finite_ratio": float(finite_nonnegative.float().mean()),
    }
    if finite.numel() == 0:
        output.update({name: None for name in ("mean", "P50", "P90", "P95", "P99", "max")})
        return output
    quantiles = torch.quantile(finite, finite.new_tensor([0.50, 0.90, 0.95, 0.99]))
    output.update(
        {
            "mean": float(finite.mean()),
            "P50": float(quantiles[0]),
            "P90": float(quantiles[1]),
            "P95": float(quantiles[2]),
            "P99": float(quantiles[3]),
            "max": float(finite.max()),
        }
    )
    return output


def summarize_dynamics_by_type(
    dynamics: TrajectoryDynamics, agent_type: Tensor
) -> dict[str, dict[str, dict[str, float | int | None]]]:
    """Return speed/acceleration/jerk summaries for all and three WOMD types."""

    def type_mask(reference: Tensor, type_index: Optional[int]) -> Tensor:
        if reference.shape[0] != agent_type.shape[0]:
            raise ValueError("first dynamics dimension must be the agent dimension")
        if type_index is None:
            return torch.ones_like(reference, dtype=torch.bool)
        shape = (agent_type.shape[0],) + (1,) * (reference.ndim - 1)
        return (agent_type.long() == type_index).reshape(shape).expand_as(reference)

    metrics = (
        ("speed", dynamics.speed, dynamics.velocity_valid),
        ("acceleration", dynamics.acceleration_magnitude, dynamics.acceleration_valid),
        ("jerk", dynamics.jerk_magnitude, dynamics.jerk_valid),
    )
    output = {}
    for label, index in (("all_agents", None), *((name, i) for i, name in enumerate(TYPE_NAMES))):
        output[label] = {
            name: summarize_metric(values, valid & type_mask(values, index))
            for name, values, valid in metrics
        }
    return output
