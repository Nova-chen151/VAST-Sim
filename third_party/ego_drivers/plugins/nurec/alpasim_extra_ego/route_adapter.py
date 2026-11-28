"""Shared navigation-command adaptation for camera and surround policies.

AlpaSim routes are geometric polylines.  The extra-model services consume the
three-class command used by the released planners.  A few NuRec map routes
contain only a short finite prefix (the remaining waypoints are NaN), which is
still a usable causal route but is too short for the stock command detector and
would otherwise become ``UNKNOWN``.  This adapter keeps the model contract
strict while carrying the last legal command through that representation gap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import InputError


LEFT = 0
STRAIGHT = 1
RIGHT = 2
UNKNOWN = 3
LEGAL_COMMANDS = (LEFT, STRAIGHT, RIGHT)


@dataclass(frozen=True)
class RouteAdaptation:
    """Auditable result of converting one route into a planner command."""

    command: int
    detector_command: int
    finite_waypoints: int
    forward_waypoints: int
    fallback_used: bool
    fallback_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "detector_command": self.detector_command,
            "finite_waypoints": self.finite_waypoints,
            "forward_waypoints": self.forward_waypoints,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
        }


def adapt_route_command(
    route,
    *,
    command_distance_threshold: float = 3.0,
    min_lookahead_distance: float = 20.0,
    previous_command: int | None = None,
    fallback_command: int = STRAIGHT,
) -> RouteAdaptation:
    """Return a legal command while preserving strict route validation.

    A route with no finite x/y waypoint is rejected.  If the finite prefix does
    not contain a forward waypoint, the previous legal command is retained;
    this is causal hysteresis, not a synthetic route.  The explicit straight
    fallback is used only for the first observation of a finite but degenerate
    route, and is recorded in the input evidence.
    """

    if fallback_command not in LEGAL_COMMANDS:
        raise InputError(f"Invalid navigation fallback command: {fallback_command}")

    finite = [
        point
        for point in route.waypoints
        if np.isfinite(float(point.x)) and np.isfinite(float(point.y))
    ]
    if not finite:
        raise InputError("Navigation route contains no finite x/y waypoints")

    forward = [point for point in finite if float(point.x) > 0.0]
    target = None
    for point in forward:
        if np.hypot(float(point.x), float(point.y)) >= min_lookahead_distance:
            target = point
            break

    if not forward:
        detector = UNKNOWN
    elif target is None:
        detector = STRAIGHT
    elif float(target.y) > command_distance_threshold:
        detector = LEFT
    elif float(target.y) < -command_distance_threshold:
        detector = RIGHT
    else:
        detector = STRAIGHT

    if detector in LEGAL_COMMANDS:
        return RouteAdaptation(
            command=detector,
            detector_command=detector,
            finite_waypoints=len(finite),
            forward_waypoints=len(forward),
            fallback_used=False,
        )

    if previous_command in LEGAL_COMMANDS:
        return RouteAdaptation(
            command=int(previous_command),
            detector_command=detector,
            finite_waypoints=len(finite),
            forward_waypoints=len(forward),
            fallback_used=True,
            fallback_reason="reuse_previous_legal_command",
        )

    return RouteAdaptation(
        command=int(fallback_command),
        detector_command=detector,
        finite_waypoints=len(finite),
        forward_waypoints=len(forward),
        fallback_used=True,
        fallback_reason="finite_route_without_forward_waypoint",
    )
