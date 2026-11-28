"""Small Python geometry fallback for the isolated DiffusionDrive service.

The AlpaSim Rust ``utils_rs`` wheel targets the Python 3.11 runtime used by
the simulator container.  DiffusionDrive is intentionally kept in a Python
3.9 environment, so the service needs only this compatible subset of the
geometry API for session bookkeeping and trajectory conversion.  It performs
the same SE(3), interpolation, and protobuf-order conversions; it does not
create sensor data or model outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def version() -> str:
    return "python-compat-0.1"


def _unit_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        raise ValueError("zero quaternion")
    return (q / n).astype(np.float32)


class Pose:
    def __init__(self, position: np.ndarray, quaternion: np.ndarray):
        self._position = np.asarray(position, dtype=np.float32).reshape(3).copy()
        self._quaternion = _unit_quat(quaternion)

    @staticmethod
    def identity() -> "Pose":
        return Pose(np.zeros(3, dtype=np.float32), np.array([0, 0, 0, 1], np.float32))

    @staticmethod
    def from_denormalized_quat(position: np.ndarray, quaternion: np.ndarray) -> "Pose":
        return Pose(position, quaternion)

    @staticmethod
    def from_proto(position: np.ndarray, quat_wxyz: np.ndarray) -> "Pose":
        q = np.asarray(quat_wxyz, dtype=np.float32)
        return Pose(position, np.array([q[1], q[2], q[3], q[0]], dtype=np.float32))

    @staticmethod
    def from_se3(mat: np.ndarray) -> "Pose":
        mat = np.asarray(mat, dtype=np.float64).reshape(4, 4)
        return Pose(mat[:3, 3], Rotation.from_matrix(mat[:3, :3]).as_quat())

    @property
    def vec3(self) -> np.ndarray:
        return self._position.copy()

    @property
    def quat(self) -> np.ndarray:
        return self._quaternion.copy()

    def __matmul__(self, other: "Pose") -> "Pose":
        r1, r2 = Rotation.from_quat(self._quaternion), Rotation.from_quat(other._quaternion)
        return Pose(self._position + r1.apply(other._position), (r1 * r2).as_quat())

    def inverse(self) -> "Pose":
        r = Rotation.from_quat(self._quaternion).inv()
        return Pose(-r.apply(self._position), r.as_quat())

    def blend(self, other: "Pose", alpha: float) -> "Pose":
        a = float(np.clip(alpha, 0.0, 1.0))
        r = Slerp([0.0, 1.0], Rotation.from_quat(np.stack([self._quaternion, other._quaternion])))
        return Pose((1 - a) * self._position + a * other._position, r([a]).as_quat()[0])

    def yaw(self) -> float:
        return float(Rotation.from_quat(self._quaternion).as_euler("xyz")[2])

    def to_proto(self):
        q = self._quaternion
        return tuple(float(x) for x in self._position), (float(q[3]), float(q[0]), float(q[1]), float(q[2]))

    def as_se3(self) -> np.ndarray:
        out = np.eye(4, dtype=np.float32)
        out[:3, :3] = Rotation.from_quat(self._quaternion).as_matrix().astype(np.float32)
        out[:3, 3] = self._position
        return out

    def clone(self) -> "Pose":
        return Pose(self._position, self._quaternion)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Pose) and np.allclose(self._position, other._position) and np.allclose(self._quaternion, other._quaternion)

    def __repr__(self) -> str:
        return f"Pose(position={self._position!r}, quaternion={self._quaternion!r})"


class Trajectory:
    def __init__(self, timestamps=None, positions=None, quaternions=None):
        if timestamps is None:
            self._timestamps = np.empty(0, dtype=np.uint64)
            self._positions = np.empty((0, 3), dtype=np.float32)
            self._quaternions = np.empty((0, 4), dtype=np.float32)
        else:
            self._timestamps = np.asarray(timestamps, dtype=np.uint64).reshape(-1).copy()
            self._positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3).copy()
            self._quaternions = np.asarray(quaternions, dtype=np.float32).reshape(-1, 4).copy()
            if not (len(self._timestamps) == len(self._positions) == len(self._quaternions)):
                raise ValueError("trajectory arrays have different lengths")

    @staticmethod
    def create_empty() -> "Trajectory":
        return Trajectory()

    @staticmethod
    def from_poses(timestamps, poses: list[Pose]) -> "Trajectory":
        return Trajectory(timestamps, [p.vec3 for p in poses], [p.quat for p in poses])

    @property
    def poses(self) -> list[Pose]:
        return [self.get_pose(i) for i in range(len(self))]

    def __len__(self):
        return len(self._timestamps)

    def is_empty(self):
        return len(self) == 0

    @property
    def timestamps_us(self):
        return self._timestamps.copy()

    @property
    def time_range_us(self):
        return range(int(self._timestamps[0]), int(self._timestamps[-1])) if len(self) else range(0, 0)

    @property
    def positions(self):
        return self._positions.copy()

    @property
    def quaternions(self):
        return self._quaternions.copy()

    def rotation_matrices(self):
        return Rotation.from_quat(self._quaternions).as_matrix().astype(np.float32) if len(self) else np.empty((0, 3, 3), np.float32)

    @property
    def yaws(self):
        return Rotation.from_quat(self._quaternions).as_euler("xyz")[:, 2].astype(np.float32) if len(self) else np.empty(0, np.float32)

    @property
    def first_pose(self):
        return self.get_pose(0)

    @property
    def last_pose(self):
        return self.get_pose(-1)

    def get_pose(self, idx):
        return Pose(self._positions[idx], self._quaternions[idx])

    def set_pose(self, idx, pose):
        self._positions[idx], self._quaternions[idx] = pose.vec3, pose.quat

    def get_time_range_tuple(self):
        return (int(self._timestamps[0]), int(self._timestamps[-1])) if len(self) else (0, 0)

    def _interp_indices(self, at_us: int):
        if not len(self) or at_us < int(self._timestamps[0]) or at_us > int(self._timestamps[-1]):
            raise ValueError(f"timestamp {at_us} outside trajectory range")
        idx = int(np.searchsorted(self._timestamps, at_us, side="right")) - 1
        if idx >= len(self) - 1:
            return idx, idx, 0.0
        dt = float(self._timestamps[idx + 1] - self._timestamps[idx])
        return idx, idx + 1, 0.0 if dt <= 0 else (at_us - int(self._timestamps[idx])) / dt

    def interpolate_pose(self, at_us: int) -> Pose:
        i, j, a = self._interp_indices(int(at_us))
        if i == j:
            return self.get_pose(i)
        r = Slerp([0.0, 1.0], Rotation.from_quat(np.stack([self._quaternions[i], self._quaternions[j]])))
        return Pose((1 - a) * self._positions[i] + a * self._positions[j], r([a]).as_quat()[0])

    def interpolate_poses_list(self, target_timestamps):
        return [self.interpolate_pose(int(t)) for t in target_timestamps]

    def interpolate(self, target_timestamps):
        poses = self.interpolate_poses_list(target_timestamps)
        return Trajectory.from_poses(target_timestamps, poses)

    def interpolate_delta(self, start_us, end_us):
        return self.interpolate_pose(start_us).inverse() @ self.interpolate_pose(end_us)

    def transform(self, transform: Pose, is_relative=False):
        poses = [(self.get_pose(i) @ transform if is_relative else transform @ self.get_pose(i)) for i in range(len(self))]
        return Trajectory.from_poses(self._timestamps, poses)

    def clone(self):
        return Trajectory(self._timestamps, self._positions, self._quaternions)

    clone_storage = clone

    def slice(self, start, end):
        return Trajectory(self._timestamps[start:end], self._positions[start:end], self._quaternions[start:end])

    def filter(self, mask):
        mask = np.asarray(mask, dtype=bool)
        return Trajectory(self._timestamps[mask], self._positions[mask], self._quaternions[mask])

    def append(self, other):
        if len(self) and len(other) and self._timestamps[-1] >= other._timestamps[0]:
            if self._timestamps[-1] == other._timestamps[0]:
                return Trajectory(np.concatenate([self._timestamps, other._timestamps[1:]]), np.concatenate([self._positions, other._positions[1:]]), np.concatenate([self._quaternions, other._quaternions[1:]]))
            raise ValueError("trajectory timestamps overlap")
        return Trajectory(np.concatenate([self._timestamps, other._timestamps]), np.concatenate([self._positions, other._positions]), np.concatenate([self._quaternions, other._quaternions]))

    concat = append


class Polyline:
    def __init__(self, points):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] not in (2, 3):
            raise ValueError("polyline points must be (N,2) or (N,3)")
        self._points = points.copy()

    @staticmethod
    def create_empty(dimension=3):
        return Polyline(np.empty((0, dimension), dtype=np.float32))

    def __len__(self): return len(self._points)
    @property
    def is_empty(self): return len(self) == 0
    @property
    def dimension(self): return self._points.shape[1]
    @property
    def waypoints(self): return self._points.copy()
    @property
    def points(self): return self._points.copy()

    def project_point(self, point):
        p = np.asarray(point, dtype=np.float32)
        if len(self) < 2: return (self._points[0].copy(), 0, 0.0)
        best = (None, 0, float("inf"))
        for i, (a, b) in enumerate(zip(self._points[:-1], self._points[1:])):
            d = b - a; den = float(np.dot(d, d)); t = 0.0 if den == 0 else float(np.clip(np.dot(p - a, d) / den, 0, 1))
            q = a + t * d; dist = float(np.linalg.norm(p - q))
            if dist < best[2]: best = (q, i, t * float(np.linalg.norm(d)))
        return best


class DynamicTrajectory:
    def __init__(self, timestamps, positions, quaternions, dynamics):
        self._trajectory = Trajectory(timestamps, positions, quaternions)
        self._dynamics = np.asarray(dynamics, dtype=np.float64).reshape(len(self._trajectory), 12)

    @staticmethod
    def create_empty():
        return DynamicTrajectory(np.empty(0, np.uint64), np.empty((0, 3), np.float32), np.empty((0, 4), np.float32), np.empty((0, 12), np.float64))

    @staticmethod
    def from_trajectory_and_dynamics(trajectory, dynamics):
        return DynamicTrajectory(trajectory.timestamps_us, trajectory.positions, trajectory.quaternions, dynamics)

    def __len__(self): return len(self._trajectory)
    def is_empty(self): return self._trajectory.is_empty()
    @property
    def timestamps_us(self): return self._trajectory.timestamps_us
    @property
    def positions(self): return self._trajectory.positions
    @property
    def quaternions(self): return self._trajectory.quaternions
    @property
    def dynamics(self): return self._dynamics.copy()
    def get_pose(self, idx): return self._trajectory.get_pose(idx)
    @property
    def first_pose(self): return self._trajectory.first_pose
    @property
    def last_pose(self): return self._trajectory.last_pose
    def interpolate_pose(self, at_us): return self._trajectory.interpolate_pose(at_us)
    def interpolate(self, ts): return self._trajectory.interpolate(ts)
    def trajectory(self): return self._trajectory.clone()
