#!/usr/bin/env python3
"""Actual-episode EP, TTC_score and Comfort plus independent box TTC.

NC and DAC are exclusively supplied by AlpaSim official evaluation in
 evaluation_standard.py. This module neither classifies fault nor scores DAC.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

try:
    from alpasim_grpc.v0.logging_pb2 import LogEntry
except ImportError as exc:  # pragma: no cover - exercised in the Slurm image
    raise ImportError(
        "alpasim_grpc is required; run from the AlpaSim environment or set "
        "PYTHONPATH to src/grpc"
    ) from exc

from closed_loop_risk import compute_risk, footprint

SCHEMA = "actual_episode_components_v1_20261024"
WORLDENGINE_REPO = "https://github.com/OpenDriveLab/WorldEngine"
WORLDENGINE_COMMIT = "3eded7e8ac64e5bed817860765089b5914ab698f"
WORLDENGINE_BRANCH = "main"
WORLDENGINE_REFERENCE_PATHS = [
    "projects/SimEngine/worldengine/manager/metric_manager.py",
    "projects/SimEngine/worldengine/components/agents/policy/pdm_planner/scoring/pdm_scorer.py",
]
WORLDENGINE_REFERENCE_NOTE = "Only EP, one-second TTC_score and comfort are adapted locally; NC/DAC are official AlpaSim."


# WorldEngine's scorer uses one second of forward TTC projection.  The separate
# closed_loop_risk.py metric remains the five-second, seconds-valued minTTC.
TTC_FORWARD_HORIZON_S = 1.0
TTC_AHEAD_ANGLE_RAD = math.radians(30.0)
TTC_BEHIND_ANGLE_RAD = math.radians(150.0)
STOPPED_SPEED_MPS = 5e-3
PROGRESS_DISTANCE_THRESHOLD_M = 0.1

# Same bounds as vendored PDM comfort metrics / WorldEngine adaptation.
COMFORT_BOUNDS = {
    "lon_accel": (-4.05, 2.40),
    "lat_accel": (-4.89, 4.89),
    "jerk": (-8.37, 8.37),
    "lon_jerk": (-4.13, 4.13),
    "yaw_rate": (-0.95, 0.95),
    "yaw_accel": (-1.93, 1.93),
}


def _read_log(path: Path) -> tuple[dict[int, dict[str, tuple[float, float, float]]], dict[str, tuple[float, float]]]:
    """Read only committed actor poses and traffic-session dimensions."""
    frames: dict[int, dict[str, tuple[float, float, float]]] = {}
    extents: dict[str, tuple[float, float]] = {}
    with path.open("rb") as stream:
        while raw_size := stream.read(4):
            size = struct.unpack(">L", raw_size)[0]
            message = LogEntry.FromString(stream.read(size))
            kind = message.WhichOneof("log_entry")
            if kind == "traffic_session_request":
                for actor in message.traffic_session_request.logged_object_trajectories:
                    extents[str(actor.object_id)] = (
                        float(actor.aabb.size_x), float(actor.aabb.size_y)
                    )
            elif kind == "actor_poses":
                entry = message.actor_poses
                frame: dict[str, tuple[float, float, float]] = {}
                for actor in entry.actor_poses:
                    q = actor.actor_pose.quat
                    yaw = math.atan2(
                        2.0 * (q.w * q.z + q.x * q.y),
                        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
                    )
                    frame[str(actor.actor_id)] = (
                        float(actor.actor_pose.vec.x),
                        float(actor.actor_pose.vec.y),
                        yaw,
                    )
                frames[int(entry.timestamp_us)] = frame
    return frames, extents


def _executed_frames(frames, termination, task):
    """Bound real observations; an existing committed terminal snapshot is evidence."""
    termination = termination or {}
    limit = task.get("actual_execution_end_us", termination.get("timestamp_us"))
    before = len(frames)
    result = dict(frames) if limit is None else {
        int(t): actors for t, actors in frames.items() if int(t) <= int(limit)
    }
    evidence = {"actual_execution_end_us": int(limit) if limit is not None else None,
                "post_terminal_frames_removed": before - len(result),
                "terminal_snapshot_added": False}
    snapshot = termination.get("contact_or_final_state") or {}
    if limit is not None and int(limit) not in result and snapshot:
        if int(snapshot.get("timestamp_us", -1)) != int(limit):
            raise ValueError("Committed terminal snapshot timestamp does not match terminal")
        if termination.get("origin") != "online_committed_state":
            raise ValueError("Unrecognized terminal snapshot provenance")
        actors = snapshot.get("actors", {})
        if "EGO" not in actors:
            raise ValueError("Committed terminal snapshot has no EGO")
        frame = {}
        for actor_id, actor in actors.items():
            pose = (float(actor["x"]), float(actor["y"]), float(actor["heading"]))
            if not all(math.isfinite(x) for x in pose):
                raise ValueError("Invalid committed terminal snapshot pose")
            frame[str(actor_id)] = pose
        result[int(limit)] = frame
        evidence["terminal_snapshot_added"] = True
        evidence["terminal_snapshot_source"] = "termination.json contact_or_final_state; actual committed AABB center"
    return result, evidence


def _load_termination(attempt: Path) -> dict[str, Any] | None:
    paths = [attempt / "termination.json"] + list(attempt.glob("rollouts/*/*/termination.json"))
    for path in paths:
        if path.is_file():
            return json.loads(path.read_text())
    return None


def _task_extent(task: dict[str, Any], extents: dict[str, tuple[float, float]],
                 source_info: dict[str, Any] | None = None) -> str | None:
    """Fill dimensions from recorded bootstrap/USDZ evidence, never defaults.

    ``traffic_session_request`` is authoritative for actors present in the
    ASL.  The ego is not always in that request, so the same-scene bootstrap
    and rig bbox are accepted as explicit sources.  A missing or malformed
    extent is surfaced to the scorer instead of silently using a passenger-car
    constant.
    """
    if source_info is not None and "EGO" in extents:
        source_info.update(source="ASL traffic_session_request", actor_id="EGO")
    bootstrap = task.get("bootstrap_input") or task.get("bootstrap_path")
    if bootstrap and Path(bootstrap).is_file():
        try:
            data = json.loads(Path(bootstrap).read_text())
            for oid, lwh in zip(data.get("ids", []), data.get("lwh", [])):
                if len(lwh) >= 2 and float(lwh[0]) > 0 and float(lwh[1]) > 0:
                    if str(oid) == "EGO" and "EGO" not in extents and source_info is not None:
                        source_info.update(source=str(bootstrap), actor_id="EGO")
                    extents.setdefault(str(oid), (float(lwh[0]), float(lwh[1])))
        except (OSError, ValueError, TypeError, KeyError):
            pass
    if "EGO" in extents:
        return None
    usdz = task.get("usdz_path")
    if not usdz or not Path(usdz).is_file():
        return "EGO extent missing: no bootstrap or USDZ source"
    try:
        with zipfile.ZipFile(usdz) as archive:
            rig = json.loads(archive.read("rig_trajectories.json"))["rig_trajectories"][0]
        dims = rig.get("rig_bbox", {}).get("dim", [])
        if len(dims) >= 2 and float(dims[0]) > 0 and float(dims[1]) > 0:
            extents["EGO"] = (float(dims[0]), float(dims[1]))
            if source_info is not None:
                source_info.update(source=str(usdz)+"!rig_trajectories.json:rig_bbox.dim", actor_id="EGO")
            return None
    except (KeyError, OSError, ValueError, TypeError, zipfile.BadZipFile):
        pass
    return "EGO extent missing or invalid in USDZ rig bbox"


def _reference_route(task: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Return fixed full-horizon reference xy and timestamps from the USDZ rig."""
    usdz = task.get("usdz_path")
    if not usdz or not Path(usdz).is_file():
        return np.empty((0, 2)), np.empty((0,), dtype=np.int64), "USDZ missing"
    try:
        with zipfile.ZipFile(usdz) as archive:
            rig = json.loads(archive.read("rig_trajectories.json"))["rig_trajectories"][0]
        times = np.asarray(rig["T_rig_world_timestamps_us"], dtype=np.int64)
        worlds = np.asarray(rig["T_rig_worlds"], dtype=np.float64)
        start = int(task["observation_start_us"])
        end = int(task.get("requested_observation_end_us", task.get("observation_end_us", start)))
        source_short = end > int(times[-1])
        if len(times) < 2 or start < times[0] or end <= start or start >= int(times[-1]):
            return np.empty((0, 2)), np.empty((0,), dtype=np.int64), "reference rig does not cover requested 17s"
        warning = None
        if source_short:
            # No future ego trajectory is invented.  Use the complete available
            # source route and expose that the requested 17 s reference itself
            # was shorter than the formal protocol.
            end = int(times[-1])
            warning = "reference source ends before requested 17s; no tail synthesized"
        inside = times[(times >= start) & (times <= end)]
        target = np.unique(np.concatenate(([start], inside, [end])).astype(np.int64))
        x = np.interp(target, times, worlds[:, 0, 3])
        y = np.interp(target, times, worlds[:, 1, 3])
        return np.column_stack((x, y)), target, warning
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        return np.empty((0, 2)), np.empty((0,), dtype=np.int64), f"reference read failed: {type(exc).__name__}"


def _project_polyline(point: np.ndarray, route: np.ndarray) -> tuple[float, float]:
    best_distance, best_along, travelled = float("inf"), 0.0, 0.0
    for a, b in zip(route[:-1], route[1:]):
        seg = b - a
        length = float(np.linalg.norm(seg))
        if length < 1e-9:
            continue
        u = float(np.clip(np.dot(point - a, seg) / (length * length), 0.0, 1.0))
        candidate = a + u * seg
        distance = float(np.linalg.norm(point - candidate))
        if distance < best_distance:
            best_distance, best_along = distance, travelled + u * length
        travelled += length
    return best_along, best_distance


def _read_intersection_records(usdz: str | Path | None) -> tuple[list[tuple[str, Any]], str | None]:
    """Read original intersection polygons without loading NAVSIM planners."""
    if not usdz or not Path(usdz).is_file():
        return [], "USDZ missing for intersection polygons"
    try:
        import pyarrow.parquet as parquet
        with zipfile.ZipFile(usdz) as archive:
            table = parquet.read_table(io.BytesIO(archive.read("clipgt/intersection_area.parquet")))
        polygons = []
        for row in table.to_pylist():
            points = [(p["x"], p["y"]) for p in row["intersection_area"]["location"]]
            if len(points) >= 3:
                poly = Polygon(points)
                if poly.is_valid and not poly.is_empty:
                    polygons.append((f"intersection:{row['key']['map_id']}", poly))
        return polygons, None
    except Exception as exc:
        return [], f"intersection read failed: {type(exc).__name__}: {exc}"


def _read_intersection_polygons(usdz: str | Path | None) -> tuple[list[Any], str | None]:
    records, error = _read_intersection_records(usdz)
    return [poly for _token, poly in records], error


def _load_road_geometry(attempt: Path, task: dict[str, Any] | None = None):
    """Return full DAC surfaces plus separate original lane membership metadata."""
    task = task or {}
    from dac_road_surface import load_cache, build_map, parts
    from shapely.geometry import shape
    if not task.get("road_map_cache") and not task.get("usdz_path"):
        return [], None, "explicit road_map_cache or USDZ required", {}
    try:
        cache = load_cache(task["road_map_cache"]) if task.get("road_map_cache") else build_map(task)
        polygons = [shape(r["geometry"]) for r in cache["drivable"]]
        union = shape(cache['coverage_geometry']) if 'coverage_geometry' in cache else unary_union(polygons)
        polygons = parts(union)
        metadata = {**cache["metadata"], "source": task.get("road_map_cache", task.get("usdz_path")),
                    "sources": cache.get("sources", {}), "map_schema": cache.get("schema"),
                    "lane_records": cache["lanes"], "intersection_records": cache["intersections"],
                    "road_records": [{k:v for k,v in r.items() if k!="geometry"} for r in cache["drivable"]],
                    "contract": "four-corner coverage over topology-backed drivable surface, with islands removed; lane membership separate"}
        return polygons, union if polygons else None, cache.get("error") or (None if polygons else "no reliable road geometry"), metadata
    except Exception as exc:
        return [], None, f"road surface cache failed: {type(exc).__name__}: {exc}", {"quality_status":"unavailable", "source":task.get("road_map_cache")}


def _footprint_corners(pose: tuple[float, float, float], extent: tuple[float, float]) -> np.ndarray:
    local = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=float) * np.asarray(extent) / 2
    c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
    return local @ np.array([[c, s], [-s, c]], dtype=float) + np.asarray(pose[:2])


def _worldengine_footprint_on_road(pose: tuple[float, float, float], extent: tuple[float, float], polygons: list[Any]) -> bool:
    """Match WorldEngine PDMScorer: every corner is in some drivable polygon."""
    if not polygons:
        return False
    return all(any(poly.covers(Point(float(x), float(y))) for poly in polygons)
               for x, y in _footprint_corners(pose, extent))


def _derivatives(poses: np.ndarray, times_us: np.ndarray) -> dict[str, np.ndarray] | None:
    if len(poses) < 3 or np.any(np.diff(times_us) <= 0):
        return None
    times = times_us.astype(np.float64) / 1e6
    yaw = np.unwrap(poses[:, 2])

    def derivative(values: np.ndarray, order: int = 1) -> np.ndarray:
        """Local polynomial derivative on the real timestamp axis.

        WorldEngine uses Savitzky--Golay filtering on an equally spaced
        simulation history.  NuRec logs can be 4 Hz or irregular at a
        terminal boundary, so this is the equivalent local polynomial fit on
        the actual seconds; it never fills missing states or treats a gap as
        a fixed 0.1 s step.
        """
        n = len(times)
        out = np.full_like(np.asarray(values, dtype=np.float64), np.nan)
        half = min(7, max(1, (n - 1) // 2))
        for i in range(n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            x = times[lo:hi] - times[i]
            degree = min(2, len(x) - 1)
            if degree < order:
                continue
            design = np.stack([x ** p for p in range(degree + 1)], axis=1)
            try:
                coef = np.linalg.lstsq(design, np.asarray(values)[lo:hi], rcond=None)[0]
            except np.linalg.LinAlgError:
                continue
            if order == 1:
                out[i] = coef[1]
            elif order == 2:
                out[i] = 2.0 * coef[2]
        return out

    vel = derivative(poses[:, :2], 1)
    acc = derivative(vel, 1)
    yaw_rate = derivative(yaw, 1)
    yaw_acc = derivative(yaw, 2)
    jerk = derivative(acc, 1)
    c, s = np.cos(yaw), np.sin(yaw)
    lon_acc = acc[:, 0] * c + acc[:, 1] * s
    lat_acc = -acc[:, 0] * s + acc[:, 1] * c
    lon_jerk = jerk[:, 0] * c + jerk[:, 1] * s
    return {"velocity": vel, "acceleration": acc, "yaw_rate": yaw_rate, "yaw_accel": yaw_acc,
            "lon_accel": lon_acc, "lat_accel": lat_acc, "jerk": np.linalg.norm(jerk, axis=1),
            "lon_jerk": lon_jerk}


def _comfort(derivatives: dict[str, np.ndarray] | None) -> tuple[float | None, list[str], str | None]:
    if derivatives is None:
        return None, [], "at least three timestamped ego states required for derivatives"
    violations = []
    for name, (lower, upper) in COMFORT_BOUNDS.items():
        values = derivatives[name]
        if not np.all(np.isfinite(values)):
            return None, [], f"non-finite {name} derivative"
        # WorldEngine's _within_bound uses strict inequalities.
        if np.any((values <= lower) | (values >= upper)):
            violations.append(name)
    return (0.0 if violations else 1.0), violations, None


def _relative_angle(ego: tuple[float, float, float], actor: tuple[float, float, float]) -> float:
    rel = np.asarray(actor[:2], dtype=float) - np.asarray(ego[:2], dtype=float)
    return abs(math.atan2(math.sin(math.atan2(rel[1], rel[0]) - ego[2]),
                          math.cos(math.atan2(rel[1], rel[0]) - ego[2])))


def _ttc_score(frames: dict[int, dict[str, tuple[float, float, float]]], times: np.ndarray,
               extents: dict[str, tuple[float, float]], begin: int, road_union: Any | None,
               ego_derivatives: dict[str, np.ndarray] | None,
               road_polygons: list[Any] | None = None,
               intersection_polygons: list[Any] | None = None) -> tuple[float | None, dict[str, Any]]:
    """WorldEngine's one-second forward TTC over real future observations.

    WorldEngine projects the ego footprint at 0..1 s using its current speed
    and heading, then queries each corresponding future observation.  This
    adapter follows that contract without creating background or ego states:
    only recorded future timestamps are queried, and a gap or a short tail is
    reported as partial coverage.
    """
    if ego_derivatives is None:
        return None, {"reason": "ego derivatives unavailable", "valid_samples": 0,
                      "partial_samples": 0, "horizon_s": TTC_FORWARD_HORIZON_S}
    if road_polygons is None and road_union is not None:
        road_polygons = [road_union]
    invalid = valid = partial = 0
    first_infraction = None
    # Do not use an abnormal timestamp gap as a future observation.
    dt_all = np.diff(times.astype(np.float64)) / 1e6
    median_dt = float(np.median(dt_all)) if len(dt_all) else None
    gap_limit = max(0.25, 2.5 * median_dt) if median_dt else 0.25
    for i in range(begin, len(times)):
        ego = frames[int(times[i])].get("EGO")
        local_i = i - begin
        if ego is None or "EGO" not in extents or local_i >= len(ego_derivatives["velocity"]):
            invalid += 1
            continue
        # Stop the forward query at the first abnormal gap.
        horizon_end_us = int(times[i]) + round(TTC_FORWARD_HORIZON_S * 1_000_000)
        end = i
        coverage_end = i
        while end + 1 < len(times):
            step = (int(times[end + 1]) - int(times[end])) / 1e6
            if step > gap_limit:
                break
            coverage_end = end + 1
            if int(times[end + 1]) > horizon_end_us:
                break
            end += 1
        # Coverage need only bracket one second; 3.75 Hz does not have a
        # sample exactly at +1 s. Query only real samples <= the horizon:
        # no interpolation, extrapolation or collision check beyond 1 s.
        available_horizon = min(TTC_FORWARD_HORIZON_S,
                                (int(times[coverage_end]) - int(times[i])) / 1e6)
        if int(times[coverage_end]) < horizon_end_us:
            partial += 1
            continue
        valid += 1
        ego_velocity = np.asarray(ego_derivatives["velocity"][local_i], dtype=float)
        speed = float(np.linalg.norm(ego_velocity))
        if speed < STOPPED_SPEED_MPS:
            continue
        # WorldEngine uses speed along the current heading for the ego future.
        heading_velocity = speed * np.array([math.cos(ego[2]), math.sin(ego[2])])
        ego_area_bad = bool(road_polygons) and not _worldengine_footprint_on_road(ego, extents["EGO"], road_polygons)
        ego_in_intersection = bool(intersection_polygons) and any(
            poly.covers(Point(float(ego[0]), float(ego[1]))) for poly in intersection_polygons
        )
        for j in range(i, end + 1):
            delta = (int(times[j]) - int(times[i])) / 1e6
            ego_future = (float(ego[0] + heading_velocity[0] * delta),
                          float(ego[1] + heading_velocity[1] * delta), float(ego[2]))
            current = frames[int(times[j])]
            ego_box = footprint(ego_future, extents["EGO"])
            for actor, actor_pose in current.items():
                if actor == "EGO" or actor not in extents:
                    continue
                if not ego_box.intersects(footprint(actor_pose, extents[actor])):
                    continue
                angle = _relative_angle(ego, actor_pose)
                is_ahead = angle < TTC_AHEAD_ANGLE_RAD
                is_behind = angle > TTC_BEHIND_ANGLE_RAD
                at_fault = is_ahead or ((ego_area_bad or ego_in_intersection) and not is_behind)
                if at_fault:
                    first_infraction = {
                        "time_s": float((int(times[i]) - int(times[begin])) / 1e6),
                        "actor": actor, "future_time_s": float(delta),
                        "relative_angle_rad": float(angle),
                    }
                    return 0.0, {"valid_samples": valid, "invalid_samples": invalid,
                                  "partial_samples": partial, "horizon_s": TTC_FORWARD_HORIZON_S,
                                  "first_at_fault_ttc": first_infraction,
                                  "forward_observation_coverage_s": float(available_horizon)}
                # A non-fault collision is remembered for later queries just as
                # PDMScorer's temporary collided-track set is.

    if valid == 0:
        return None, {"valid_samples": 0, "invalid_samples": invalid,
                      "partial_samples": partial, "horizon_s": TTC_FORWARD_HORIZON_S,
                      "reason": "no complete one-second forward observation"}
    return 1.0, {"valid_samples": valid, "invalid_samples": invalid,
                  "partial_samples": partial, "horizon_s": TTC_FORWARD_HORIZON_S,
                  "forward_observation_coverage_s": TTC_FORWARD_HORIZON_S}


def score_attempt(attempt: Path, task: dict[str, Any]) -> dict[str, Any]:
    rollout_paths = list(attempt.glob("rollouts/*/*/rollout.asl"))
    if not rollout_paths:
        return {"schema_version": SCHEMA, "status": "log_missing", "attempt": str(attempt),
                "scene_uuid": task.get("scene_uuid"),
                "missing_reason": "rollout.asl missing"}
    rollout = rollout_paths[0]
    frames, actual_extents = _read_log(rollout)
    termination = _load_termination(attempt)
    frames, execution_boundary = _executed_frames(frames, termination, task)
    execution_end = execution_boundary["actual_execution_end_us"]
    ego_geometry = {"reference_point": "ASL already converted box center; no further offset",
                    "heading": "world XY yaw", "source": None}
    extent_error = _task_extent(task, actual_extents, ego_geometry)
    if "EGO" in actual_extents:
        ego_geometry.update(length_m=actual_extents["EGO"][0], width_m=actual_extents["EGO"][1])
    ordered = np.array(sorted(frames), dtype=np.int64)
    if not len(ordered) or "EGO" not in frames[int(ordered[0])]:
        return {"schema_version": SCHEMA, "status": "scoring_failed", "attempt": str(attempt),
                "scene_uuid": task.get("scene_uuid"),
                "missing_reason": "EGO actor poses missing"}
    takeover = int(task.get("observation_start_us", ordered[0]))
    begin_index = int(np.searchsorted(ordered, takeover, side="left"))
    post = ordered[begin_index:]
    if not len(post):
        return {"schema_version": SCHEMA, "status": "no_post_takeover", "attempt": str(attempt),
                "scene_uuid": task.get("scene_uuid"),
                "missing_reason": "rollout ended before takeover"}
    # A gap is a status, never an invitation to interpolate across it.
    deltas = np.diff(ordered) / 1e6
    median_dt = float(np.median(deltas)) if len(deltas) else None
    gap_indices = np.flatnonzero(deltas > max(0.25, 2.5 * median_dt)) if median_dt else np.array([], dtype=int)
    close = post
    if len(gap_indices):
        first_gap = int(ordered[gap_indices[0] + 1])
        close = post[post < first_gap]
    if not len(close):
        return {"schema_version":SCHEMA,"status":"no_contiguous_post_takeover","attempt":str(attempt),"scene_uuid":task.get("scene_uuid"),"missing_reason":"timestamp gap before usable takeover segment"}
    poses = np.array([frames[int(t)]["EGO"] for t in close], dtype=np.float64)
    extents = {k: v for k, v in actual_extents.items() if v[0] > 0 and v[1] > 0}
    road_polygons, road_union, map_error, road_metadata = _load_road_geometry(attempt, task)
    # Intersection polygons are kept separately for the WorldEngine TTC
    # responsibility rule while remaining part of the shared road union.
    intersection_polygons, intersection_error = _read_intersection_polygons(task.get("usdz_path"))
    route, route_times, route_error = _reference_route(task)
    derivatives = _derivatives(poses, close)

    ep = None
    ep_reason = route_error
    actual_progress = reference_progress = None
    route_usable = len(route) >= 2 and (
        route_error is None or str(route_error).startswith("reference source ends before requested")
    )
    if route_usable:
        route_length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
        actual_progress = max((_project_polyline(p[:2], route)[0] for p in poses), default=0.0)
        reference_progress = route_length
        ep = float(np.clip(actual_progress / route_length, 0.0, 1.0)) if route_length > PROGRESS_DISTANCE_THRESHOLD_M else 1.0
        ep_reason = (
            "fixed full requested-horizon rig route; denominator is never shortened"
            if route_error is None else str(route_error)
        )

    ttc_score, ttc_details = _ttc_score(
        frames, ordered, extents, begin_index,
        road_union, derivatives if len(close) == len(post) else None, road_polygons,
        intersection_polygons
    )
    comfort, comfort_violations, comfort_reason = _comfort(derivatives)
    final_ts = int(close[-1])
    closed_span = (final_ts - takeover) / 1e6
    termination_status = termination.get("status") if termination else None
    collision_terminated = termination_status in {
        "ego_collision", "collision", "collision_terminal", "first_ego_collision", "terminated_on_collision",
    }
    requested_policy = float(task.get("requested_policy_us", 17_000_000)) / 1e6
    if collision_terminated:
        run_status = "collision_terminated"
    elif closed_span + 1e-6 < requested_policy:
        run_status = "source_duration_short" if str(task.get("duration_status", "")).startswith("insufficient_source") else "unfinished_short_without_collision"
    else:
        run_status = "complete_requested_policy"
    return {
        "schema_version": SCHEMA,
        "status": run_status,
        "attempt": str(attempt),
        "scene_uuid": task.get("scene_uuid"),
        "model": task.get("model"),
        "model_display": task.get("model_display"),
        "ego_geometry": ego_geometry,
        "motion_diagnostics": {
            "actual_distance_m": float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()),
            "observed_duration_s": float((close[-1]-close[0])/1e6),
            "definition": "sum of consecutive actual box-center XY displacements after takeover; no predicted or GT tail",
        },
        "components": {"EP": ep, "TTC_score": ttc_score, "Comfort": comfort},
        "component_reasons": {"EP": ep_reason, "TTC_score": ttc_details, "Comfort": comfort_reason, "Comfort_violations": comfort_violations},
        "reference": {"source": "same-scene USDZ rig trajectory", "route_length_m": reference_progress, "actual_progress_m": actual_progress, "reference_error": route_error, "requested_horizon_s": requested_policy},
        "time_axis": {
            "raw_first_timestamp_us": int(ordered[0]), "raw_last_timestamp_us": int(ordered[-1]),
            **execution_boundary,
            "execution_end_policy": "keep recorded states at or before the real terminal; never invent a terminal pose",
            "takeover_timestamp_us": takeover, "effective_takeover_timestamp_us": int(post[0]),
            "takeover_alignment": "exact" if int(post[0]) == takeover else "first_real_state_after_takeover",
            "actual_closed_loop_last_timestamp_us": final_ts,
            "actual_closed_loop_duration_s": round(closed_span, 6), "raw_episode_duration_s": round(float((ordered[-1] - ordered[0]) / 1e6), 6),
            "state_sample_count": int(len(ordered)), "closed_loop_sample_count": int(len(close)),
            "observed_state_frequency_hz": round(1.0 / median_dt, 6) if median_dt and median_dt > 0 else None,
            "median_state_interval_s": median_dt, "min_state_interval_s": float(np.min(deltas)) if len(deltas) else None,
            "max_state_interval_s": float(np.max(deltas)) if len(deltas) else None, "gap_count": int(len(gap_indices)),
            "gap_policy": "do not interpolate across gaps; score only the contiguous post-takeover segment",
            "simulation_step_s": float(task.get("control_timestep_us", 100000)) / 1e6 if task.get("control_timestep_us") else None,
            "inference_frequency_hz": task.get("inference_frequency_hz", task.get("control_frequency_hz")),
            "inference_frequency_source": "task configuration when present; otherwise unavailable from ASL",
        },
        "termination": {"status": termination_status, "collision_terminated": collision_terminated, "terminal_timestamp_us": final_ts, "valid_terminal": termination.get("valid_terminal") if termination else None},
        "risk_5s": compute_risk(frames, ordered, extents, takeover_us=takeover, allow_timestamp_gaps=True),
        "map": {"available": road_union is not None, "error": map_error, "intersection_error": intersection_error, **road_metadata},
        "provenance": {"implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "worldengine_repo": WORLDENGINE_REPO, "worldengine_commit": WORLDENGINE_COMMIT, "worldengine_branch": WORLDENGINE_BRANCH, "worldengine_reference_paths": WORLDENGINE_REFERENCE_PATHS, "reference_note": WORLDENGINE_REFERENCE_NOTE, "no_pdm_resimulation": True, "background": "actual committed ASL actors"},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = score_attempt(args.attempt_dir, json.loads(args.task.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result.get("status"), "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
