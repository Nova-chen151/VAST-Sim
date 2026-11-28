"""Causal, timestamped input and native-horizon output contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
try:
    from alpasim_driver.observation_snapshot import dynamics_at, pose_at
except ImportError:  # model worker does not load the Python-3.12 native driver
    def pose_at(*args, **kwargs):
        raise RuntimeError("pose interpolation is unavailable in legacy model worker")

    def dynamics_at(*args, **kwargs):
        raise RuntimeError("dynamic interpolation is unavailable in legacy model worker")
from scipy.spatial.transform import Rotation

from .errors import InputError


@dataclass
class Observation:
    session_id: str
    t0_us: int
    seed: int
    frames: dict[str, list[tuple[int, np.ndarray]]]
    poses: list[Any]
    dynamics: list[tuple[int, Any]]
    command: int  # AlpaSim LEFT=0, STRAIGHT=1, RIGHT=2, UNKNOWN=3
    calibration: dict[str, Any]
    output_dir: Any
    available_frames: dict[str, list[tuple[int, np.ndarray]]] = field(
        default_factory=dict
    )
    lidar_frames: dict[str, list[tuple[int, np.ndarray]]] = field(
        default_factory=dict
    )

    # Controller query interval from the actual drive RPC, not model sample dt.
    control_interval_us: int = 100_000

    def state(self, timestamp_us: int):
        if timestamp_us > self.t0_us:
            raise InputError("Future dynamic state requested")
        return dynamics_at(self.dynamics, timestamp_us)

    def history(self, count: int, step_us: int, *, max_gap_us: int = 150_000):
        """Positions and vector dynamics in the current rig frame; no extrapolation."""
        if max_gap_us <= 0:
            raise InputError("State observation interval must be positive")
        times = self.t0_us - np.arange(count - 1, -1, -1) * step_us
        pose_times = np.array([p.timestamp_us for p in self.poses], dtype=np.int64)
        state_times = np.array([t for t, _ in self.dynamics], dtype=np.int64)
        for available in (pose_times, state_times):
            if (
                not len(available)
                or available[0] > times[0]
                or available[-1] < times[-1]
            ):
                raise InputError(f"History does not cover [{times[0]}, {times[-1]}]")
            relevant = available[
                (available >= times[0] - step_us) & (available <= times[-1] + step_us)
            ]
            if np.any(np.diff(relevant) > max_gap_us):
                raise InputError(f"State history gap exceeds {max_gap_us} us")
        anchor = pose_at(self.poses, self.t0_us)
        # Older project logs filled force-GT dynamics with all zeros. Such a
        # message has the right protobuf shape but is not a usable measurement.
        past = [int(t) for t in pose_times if t <= self.t0_us]
        if len(past) >= 2:
            left = past[-2]
            dt = (self.t0_us - left) / 1e6
            if 0 < dt <= 0.2 and state_times[0] <= left:
                displacement = np.linalg.norm(
                    (anchor.inverse() @ pose_at(self.poses, left)).vec3[:2]
                )
                speeds = [
                    np.hypot(
                        self.state(t).linear_velocity.x, self.state(t).linear_velocity.y
                    )
                    for t in (left, self.t0_us)
                ]
                if displacement / dt > 2 and max(speeds) < 0.05:
                    raise InputError(
                        "Zero dynamics contradict executed motion; legacy force-GT state is invalid"
                    )
        xyh, velocity, acceleration = [], [], []
        for timestamp in times:
            relative = anchor.inverse() @ pose_at(self.poses, int(timestamp))
            rotation = Rotation.from_quat(relative.quat)
            xyh.append([*relative.vec3[:2], rotation.as_euler("xyz")[2]])
            state = self.state(int(timestamp))
            # AlpaSim DynamicState is already in the historical rig frame.
            # Rotate vectors into the CURRENT rig; never apply a translation.
            for key, output in (
                ("linear_velocity", velocity),
                ("linear_acceleration", acceleration),
            ):
                v = getattr(state, key)
                output.append(rotation.apply([v.x, v.y, v.z])[:2])
        return times, np.asarray(xyh), np.asarray(velocity), np.asarray(acceleration)


@dataclass
class Plan:
    xyh: np.ndarray  # K,T,3; absolute offsets in CURRENT rig; metres, radians
    step_us: int
    raw: dict[str, np.ndarray] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        self.xyh = np.asarray(self.xyh, dtype=np.float64)
        if (
            self.xyh.ndim != 3
            or self.xyh.shape[2] != 3
            or not self.xyh.shape[0]
            or not self.xyh.shape[1]
        ):
            raise ValueError(f"Invalid plan shape {self.xyh.shape}")
        if not np.isfinite(self.xyh).all() or self.step_us <= 0:
            raise ValueError("Nonfinite plan or invalid timing")
        # Wrap heading only. Do not clip coordinates, retime, or extend a plan.
        self.xyh[:, :, 2] = (self.xyh[:, :, 2] + np.pi) % (2 * np.pi) - np.pi
        return self


def sample_frames(entries, t0_us, offsets_us, tolerance_us=20_000):
    """Select actual exposures by timestamp, using neither padding nor future data."""
    entries = [(int(t), im) for t, im in entries if t <= t0_us]
    if not entries:
        raise InputError("No camera exposure at or before planning time")
    times = np.array([t for t, _ in entries], dtype=np.int64)
    if np.any(np.diff(times) <= 0):
        raise InputError("Camera timestamps must be strictly increasing")
    result = []
    for offset in offsets_us:
        target = int(t0_us + offset)
        if offset > 0:
            raise InputError("Future camera sample requested")
        idx = int(np.argmin(np.abs(times - target)))
        if abs(int(times[idx]) - target) > tolerance_us:
            raise InputError(f"Missing exposure near {target}; nearest={times[idx]}")
        result.append(entries[idx])
    if len({t for t, _ in result}) != len(result):
        raise InputError("History would repeat one exposure")
    return result


def denormalize_drivewam(actions, q01, q99):
    """Official PhysicalAI actions are differences of poses in a fixed rig frame."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.shape != (40, 3):
        raise ValueError(f"Expected 40 x 3 DriveWAM actions, got {actions.shape}")
    deltas = (actions + 1) * 0.5 * (np.asarray(q99) - q01 + 1e-6) + q01
    # These are NOT body-frame increments: do not rotate each successive dx/dy.
    return np.cumsum(deltas, axis=0)


def command_one_hot(command):
    if command not in (0, 1, 2):
        raise InputError("A legal navigation route is required; command is unknown")
    return np.eye(4, dtype=np.float32)[command]
