"""Independent box TTC and exposure on actually executed poses.

TTC uses constant world velocity and fixed heading for both oriented boxes.
Continuous separating-axis intervals avoid skipping contact between samples.
Durations use left-endpoint states on actual, non-overlapping time intervals;
the terminal sample contributes to min TTC but contributes no extra duration.
"""

import hashlib
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

TTC_HORIZON_S = 5.0
LOW_TTC_THRESHOLD_S = 2.0


def box_axes(pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([[c, s], [-s, c]], dtype=float)


def footprint(pose, extent):
    local = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * np.asarray(extent) / 2
    return Polygon(local @ box_axes(pose) + np.asarray(pose[:2]))






def box_ttc(pose_a, extent_a, velocity_a, pose_b, extent_b, velocity_b,
            horizon_s=TTC_HORIZON_S):
    """First contact in [0, horizon], or None (right-censored beyond horizon)."""
    axes_a, axes_b = box_axes(pose_a), box_axes(pose_b)
    axes = np.concatenate([axes_a, axes_b])
    radii = (np.abs(axes @ axes_a.T) @ (np.asarray(extent_a) / 2)
             + np.abs(axes @ axes_b.T) @ (np.asarray(extent_b) / 2))
    distance = axes @ (np.asarray(pose_b[:2]) - np.asarray(pose_a[:2]))
    velocity = axes @ (np.asarray(velocity_b) - np.asarray(velocity_a))
    enter, leave = 0.0, float(horizon_s)
    for d, v, radius in zip(distance, velocity, radii):
        if abs(v) < 1e-10:
            if abs(d) > radius + 1e-9:
                return None
            continue
        first, last = sorted(((-radius - d) / v, (radius - d) / v))
        enter, leave = max(enter, first), min(leave, last)
        if enter > leave + 1e-9:
            return None
    return float(max(enter, 0.0))


def compute_risk(frames, timestamps, extents, *, takeover_us,
                 ttc_horizon_s=TTC_HORIZON_S,
                 low_ttc_threshold_s=LOW_TTC_THRESHOLD_S,
                 allow_timestamp_gaps=False):
    """Use current ASL presence only; never carry absent actors into a frame.

    Velocity is the preceding adjacent pose difference. Newly appearing actors
    use their following adjacent pose only to estimate initial velocity. A lone
    observation with no velocity is unknown, not a stationary obstacle. Missing
    dimensions/velocities invalidate that frame's TTC unless contact is already
    established (TTC=0). Coverage and those omissions are reported explicitly.
    """
    if not 0 < low_ttc_threshold_s <= ttc_horizon_s:
        raise ValueError("Invalid TTC thresholds")
    times = np.array(timestamps, dtype=np.int64)
    if len(times) == 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected ordered timestamps")
    if not allow_timestamp_gaps and np.any(np.diff(times) > 100_001):
        raise ValueError("Risk input contains a gap in the 10 Hz executed trace")
    # A low-frequency model can hand over between two recorded ASL states.
    # Evaluate from the first real state at/after handover; never synthesize a
    # boundary state or reject the whole episode because equality is absent.
    begin = int(np.searchsorted(times, int(takeover_us), side="left"))
    if begin >= len(times):
        raise ValueError("rollout ended before takeover")
    minimum, minimum_actor, minimum_time = None, None, None
    valid_duration, low_duration = 0., 0.
    missing_velocity, missing_extent, birth_velocity = 0, 0, 0
    samples = []

    def velocity_at(index, actor):
        nonlocal birth_velocity
        current = frames[int(times[index])][actor]
        if index > 0 and actor in frames[int(times[index - 1])]:
            prior = frames[int(times[index - 1])][actor]
            return (np.asarray(current[:2]) - prior[:2]) / ((times[index] - times[index - 1]) / 1e6)
        if index + 1 < len(times) and actor in frames[int(times[index + 1])]:
            birth_velocity += 1
            following = frames[int(times[index + 1])][actor]
            return (np.asarray(following[:2]) - current[:2]) / ((times[index + 1] - times[index]) / 1e6)
        return None

    for index in range(begin, len(times)):
        timestamp = int(times[index])
        actors = frames[timestamp]
        ego = actors["EGO"]
        ego_extent = extents["EGO"]
        ego_box = footprint(ego, ego_extent)
        ego_velocity = velocity_at(index, "EGO")
        unknown = ego_velocity is None
        best, best_actor = None, None
        for actor, pose in actors.items():
            if actor == "EGO":
                continue
            if actor not in extents:
                missing_extent += 1
                unknown = True
                continue
            # Contact requires no velocity estimate, including stopped egos.
            if ego_box.intersects(footprint(pose, extents[actor])):
                candidate = 0.0
            else:
                velocity = velocity_at(index, actor)
                if velocity is None or ego_velocity is None:
                    missing_velocity += 1
                    unknown = True
                    continue
                candidate = box_ttc(ego, ego_extent, ego_velocity, pose,
                                    extents[actor], velocity, ttc_horizon_s)
            if candidate is not None and (best is None or candidate < best):
                best, best_actor = candidate, actor
        valid = not unknown or best == 0.0
        if valid and best is not None and (minimum is None or best < minimum):
            minimum, minimum_actor = best, best_actor
            minimum_time = (timestamp - takeover_us) / 1e6
        dt = float((times[index + 1] - timestamp) / 1e6) if index + 1 < len(times) else 0.
        if valid:
            valid_duration += dt
            if best is not None and best < low_ttc_threshold_s:
                low_duration += dt
        samples.append(dict(time_s=(timestamp - takeover_us) / 1e6, interval_s=dt,
                            min_ttc_s=best if valid else None, ttc_valid=valid,
                            ttc_censored=valid and best is None, nearest_collision_actor=best_actor))
    duration = float((times[-1] - takeover_us) / 1e6)
    ratio = lambda value, denominator: round(value / denominator, 12) if denominator > 0 else None
    return {
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "observed_duration_s": duration,
        "min_ttc_s": minimum,
        "min_ttc_censored": minimum is None and any(s["ttc_valid"] for s in samples),
        "min_ttc_actor": minimum_actor,
        "min_ttc_at_s": minimum_time,
        "ttc_horizon_s": ttc_horizon_s,
        "low_ttc_threshold_s": low_ttc_threshold_s,
        "low_ttc_duration_s": round(low_duration, 6),
        "low_ttc_time_ratio": ratio(low_duration, valid_duration),
        "ttc_valid_duration_s": round(valid_duration, 6),
        "ttc_time_coverage": ratio(valid_duration, duration),
        "missing_velocity_actor_samples": missing_velocity,
        "missing_extent_actor_samples": missing_extent,
        "birth_forward_velocity_samples": birth_velocity,
        "definition": {
            "ttc": "continuous 2D oriented-box contact under constant world velocities and fixed headings; all present actors, including stationary ego; no PDMS filtering or re-simulation",
            "censoring": "null min_ttc_s with min_ttc_censored=true means no predicted contact within horizon at valid samples; never substitute horizon in a mean",
            "duration": "left-endpoint labels weighted by actual consecutive timestamp intervals after takeover; no history or invented tail; terminal frame affects minimum only",
            "low_ttc": "strictly below threshold; denominator is valid observed TTC duration, with coverage reported",
            "timestamp_gaps": "actual timestamp intervals are accepted only when allow_timestamp_gaps=true; durations use each real interval and no samples are invented",
        },
        "samples": samples,
    }
