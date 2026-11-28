# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Align camera-driven policies to the camera exposure timestamp."""

from __future__ import annotations

import numpy as np
from alpasim_grpc.v0.common_pb2 import DynamicState, PoseAtTime, Vec3
from alpasim_grpc.v0.egodriver_pb2 import Route
from alpasim_utils.geometry import Pose, Trajectory, pose_from_grpc
from scipy.spatial.transform import Rotation


def pose_at(poses: list[PoseAtTime], timestamp_us: int) -> Pose:
    timestamps = np.array([p.timestamp_us for p in poses], dtype=np.uint64)
    if not len(timestamps) or not timestamps[0] <= timestamp_us <= timestamps[-1]:
        raise ValueError(f"Pose history does not cover camera timestamp {timestamp_us}")
    return Trajectory.from_poses(
        timestamps, [pose_from_grpc(p.pose) for p in poses]
    ).interpolate_pose(timestamp_us)


def dynamics_at(states: list[tuple[int, DynamicState]], timestamp_us: int) -> DynamicState:
    if not states or not states[0][0] <= timestamp_us <= states[-1][0]:
        raise ValueError(
            f"Dynamics history does not cover camera timestamp {timestamp_us}"
        )
    timestamps = [t for t, _ in states]
    result = DynamicState()
    for field in (
        "linear_velocity",
        "linear_acceleration",
        "angular_velocity",
        "angular_acceleration",
    ):
        for axis in ("x", "y", "z"):
            values = [getattr(getattr(s, field), axis) for _, s in states]
            setattr(
                getattr(result, field),
                axis,
                float(np.interp(timestamp_us, timestamps, values)),
            )
    return result


def route_at(route: Route | None, poses: list[PoseAtTime], timestamp_us: int) -> Route | None:
    if route is None:
        return None
    transform = pose_at(poses, timestamp_us).inverse() @ pose_at(
        poses, route.timestamp_us
    )
    result = Route(timestamp_us=timestamp_us)
    for point in route.waypoints:
        xyz = (
            Rotation.from_quat(transform.quat).apply([point.x, point.y, point.z])
            + transform.vec3
        )
        result.waypoints.append(Vec3(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])))
    return result
