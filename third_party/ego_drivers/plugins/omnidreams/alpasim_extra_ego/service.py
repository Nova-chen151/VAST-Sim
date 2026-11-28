"""Persistent, isolated model service on the existing AlpaSim EgodriverService RPCs.

Uses the project's Session, pose interpolation and trajectory conversion. A model
error aborts the RPC and poisons that episode. No alternate policy or stop plan is
returned. GPU inference is serialized; observations are locked per session.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from alpasim_driver.main import Session, _rig_est_waypoints_to_local_trajectory
from alpasim_driver.schema import RectificationTargetConfig
from alpasim_driver.observation_snapshot import pose_at, route_at
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import egodriver_pb2 as ego
from alpasim_grpc.v0.egodriver_pb2_grpc import (
    EgodriverServiceServicer,
    add_EgodriverServiceServicer_to_server,
)
from alpasim_utils.geometry import pose_from_grpc, pose_to_grpc_at_time
from google.protobuf.json_format import MessageToDict
from PIL import Image
from scipy.spatial.transform import Rotation

import grpc

from .contracts import InputError, Observation, sample_frames
from .route_adapter import adapt_route_command
from .surround_contracts import save_camera_mosaic


def checked(method):
    @wraps(method)
    def call(self, request, context):
        try:
            return method(self, request, context)
        except (InputError, ValueError, KeyError) as exc:
            self.event(
                request.session_uuid,
                "missing_or_invalid_input",
                error=str(exc),
                rpc=method.__name__,
            )
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))

    return call


@dataclass
class Episode:
    native: Session
    calibration: dict
    directory: Path
    lock: threading.RLock = field(default_factory=threading.RLock)
    failed: bool = False
    last_response: object = None
    last_t0: int = -1
    last_legal_command: int | None = None


class Service(EgodriverServiceServicer):
    def __init__(self, cfg, backend):
        self.cfg = cfg
        self.backend = backend
        self.sessions = {}
        self.sessions_lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.poisoned = False
        self.warming = False
        self.output = Path(cfg["output_dir"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.events_lock = threading.Lock()

    def event(self, session_id, kind, **details):
        entry = dict(
            wall_time=time.time(),
            session=session_id,
            event=kind,
            warmup=self.warming,
            **details,
        )
        with self.events_lock, (self.output / "events.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)

    @checked
    def start_session(self, request, context):
        with self.sessions_lock:
            if request.session_uuid in self.sessions:
                raise InputError("Duplicate session UUID")
            specs = {
                c.logical_id: c for c in request.rollout_spec.vehicle.available_cameras
            }
            cameras = self.cfg["cameras"]
            for name, requirements in cameras.items():
                if name not in specs:
                    raise InputError(f"Missing required camera {name}")
                spec = specs[name]
                if not spec.HasField("intrinsics") or not spec.HasField(
                    "rig_to_camera"
                ):
                    raise InputError(f"Missing calibration {name}")
                intr = spec.intrinsics
                if intr.resolution_h <= 0 or intr.resolution_w <= 0:
                    raise InputError(f"Invalid native resolution {name}")
                # Actual NRE start_session RPCs carry an optical camera frame
                # (+z forward), unlike raw clipgt nominalSensor2Rig_FLU (+x).
                # Verified with a real rollout, evidence/real_snapshot/index.json.
                optical_axis = Rotation.from_quat(
                    pose_from_grpc(spec.rig_to_camera).quat
                ).apply([0, 0, 1])
                yaw = float(np.degrees(np.arctan2(optical_axis[1], optical_axis[0])))
                intervals = requirements.get("yaw_intervals")
                if intervals is None:
                    intervals = [requirements["yaw_degrees"]]
                if not any(low <= yaw <= high for low, high in intervals):
                    raise InputError(
                        f"{name}: calibrated optical yaw {yaw:.1f} outside {intervals}"
                    )
                if requirements["distortion_model"] != "native":
                    raise InputError(
                        "Only native PhysicalAI camera geometry is configured"
                    )
            # Cache 6 s of real 10 Hz exposures; choose history by timestamp later.
            rectification = None
            if self.cfg.get("rectification"):
                target = self.cfg["rectification"]
                rectification = {
                    name: RectificationTargetConfig(
                        focal_length=tuple(target["focal_length"]),
                        principal_point=tuple(target["principal_point"]),
                        resolution_hw=tuple(target["resolution_hw"]),
                    )
                    for name in cameras
                }
            cfg = SimpleNamespace(
                inference=SimpleNamespace(
                    use_cameras=list(cameras),
                    use_lidars=list(self.cfg.get("lidars", {})),
                ),
                rectification=rectification,
            )
            # DriveWAM feeds back a complete 4 s action chunk.  At the
            # OmniDreams 30 Hz exposure rate, 64 images retain only 2.13 s.
            # 192 keeps 6.4 s of real exposures; other backends retain 64.
            cache_length = 192 if self.cfg["model_id"] == "drivewam" else 64
            native = Session.create(
                request, cfg, context_length=cache_length, subsample_factor=1
            )
            directory = (
                self.output
                / hashlib.sha256(request.session_uuid.encode()).hexdigest()[:20]
            )
            directory.mkdir(exist_ok=False)
            calibration = {
                k: MessageToDict(specs[k], preserving_proto_field_name=True)
                for k in cameras
            }
            (directory / "calibration.json").write_text(
                json.dumps(calibration, indent=2)
            )
            (directory / "start_session.pb").write_bytes(request.SerializeToString())
            self.backend.reset(request.session_uuid)
            self.sessions[request.session_uuid] = Episode(
                native, calibration, directory
            )
            self.event(request.session_uuid, "session_start", seed=request.random_seed)
        return common.SessionRequestStatus()

    @checked
    def close_session(self, request, context):
        with self.sessions_lock:
            episode = self.sessions.pop(request.session_uuid)
        with episode.lock:
            self.backend.reset(request.session_uuid)
        self.event(
            request.session_uuid,
            "session_close",
            inferences=episode.native.inference_count,
        )
        return common.Empty()

    def get_version(self, request, context):
        if self.poisoned:
            context.abort(
                grpc.StatusCode.UNAVAILABLE, "Inference worker timed out or failed"
            )
        return common.VersionId(
            version_id=self.cfg["model_id"] + "-extra-ego-0.2.0",
            git_hash=self.cfg["source_commit"],
            grpc_api_version=API_VERSION_MESSAGE,
        )

    def controller_response(self, episode, request):
        """Deliver a current-time anchor while preserving all future predictions.

        Runtime expresses the world plan in the CURRENT rig; the shared
        controller associates that frame with the FIRST trajectory timestamp.
        Returning an old leading timestamp causes a second, erroneous transform.
        Drop elapsed samples, prepend the measured current pose, and never move
        or extrapolate a predicted future waypoint or its absolute timestamp.
        """
        now = request.time_now_us
        original = episode.last_response
        result = ego.DriveResponse()
        result.CopyFrom(original)
        anchor = pose_to_grpc_at_time(pose_at(episode.native.poses, now), now)
        for trajectory in [result.trajectory, *result.debug_info.sampled_trajectories]:
            future = [p for p in trajectory.poses if p.timestamp_us > now]
            if not future or future[-1].timestamp_us < request.time_query_us:
                raise InputError(
                    "Native predicted horizon does not cover controller query"
                )
            del trajectory.poses[:]
            trajectory.poses.extend([anchor, *future])
        directory = episode.directory / "controller_responses"
        directory.mkdir(exist_ok=True)
        (directory / f"{now}.pb").write_bytes(result.SerializeToString())
        return result

    @checked
    def submit_image_observation(self, request, context):
        e = self.sessions[request.session_uuid]
        im = request.camera_image
        with e.lock:
            if im.logical_id not in self.cfg["cameras"]:
                raise InputError(f"Unexpected policy camera {im.logical_id}")
            if im.frame_start_us > im.frame_end_us:
                raise InputError("Invalid camera exposure interval")
            image = Image.open(io.BytesIO(im.image_bytes)).convert("RGB")
            frame = np.array(e.native.rectify_image(im.logical_id, image))
            if frame.shape[0] < self.cfg["cameras"][im.logical_id]["min_height"]:
                raise InputError(f"Render resolution too low: {frame.shape}")
            e.native.add_image(im.logical_id, frame, im.frame_end_us)
        return common.Empty()

    @checked
    def submit_egomotion_observation(self, request, context):
        e = self.sessions[request.session_uuid]
        with e.lock:
            if len(request.trajectory.poses) != len(request.dynamic_states):
                raise InputError("Every pose must have a measured dynamic state")
            # Deduplicate overlapping history messages, rejecting contradictory data.
            poses = {p.timestamp_us: p for p in e.native.poses}
            states = dict(e.native.dynamic_states)
            for p, s in zip(request.trajectory.poses, request.dynamic_states):
                if p.timestamp_us in poses and (
                    poses[p.timestamp_us] != p or states[p.timestamp_us] != s
                ):
                    raise InputError("Conflicting executed history at one timestamp")
                poses[p.timestamp_us], states[p.timestamp_us] = p, s
            e.native.poses = [poses[t] for t in sorted(poses)]
            e.native.dynamic_states = sorted(states.items())
        return common.Empty()

    @checked
    def submit_lidar_observation(self, request, context):
        """Store a real packed LiDAR scan for LiDAR-capable backends."""
        del context
        e = self.sessions[request.session_uuid]
        cloud = request.lidar
        configured = self.cfg.get("lidars", {})
        if cloud.logical_id not in configured:
            raise InputError(
                f"Unexpected LiDAR {cloud.logical_id}; configured={list(configured)}"
            )
        if cloud.point_stride != 3 or cloud.coordinate_frame != "rig_flu":
            raise InputError("LiDAR must be packed xyz float32 in rig_flu")
        values = np.frombuffer(cloud.points_xyz_f32, dtype="<f4")
        if len(values) != cloud.num_points * 3:
            raise InputError("LiDAR payload length does not match point count")
        points = np.ascontiguousarray(values.reshape(cloud.num_points, 3))
        with e.lock:
            e.native.add_lidar(cloud.logical_id, points, int(cloud.frame_end_us))
        return common.Empty()

    @checked
    def submit_route(self, request, context):
        e = self.sessions[request.session_uuid]
        with e.lock:
            if self.cfg["route_source"] != "MAP":
                raise InputError(
                    "This configuration requires map navigation, not recorded future motion"
                )
            e.native.route = request.route
        return common.Empty()

    def submit_recording_ground_truth(self, request, context):
        # Deliberately discard the payload, as the existing native driver does.
        self.event(request.session_uuid, "ground_truth_ignored")
        return common.Empty()

    @checked
    def drive(self, request, context):
        request_start = time.perf_counter()
        e = self.sessions[request.session_uuid]
        with e.lock:
            if self.poisoned or e.failed:
                context.abort(
                    grpc.StatusCode.UNAVAILABLE, "Episode or worker has failed"
                )
            s = e.native
            newest = [
                max(
                    (
                        x.timestamp_us
                        for x in c.entries
                        if x.timestamp_us <= request.time_now_us
                    ),
                    default=-1,
                )
                for c in s.frame_caches.values()
            ]
            if min(newest) < 0 or len(set(newest)) != 1:
                raise InputError("Missing or unsynchronized camera exposures")
            t0 = newest[0]
            for lidar_id in self.cfg.get("lidars", {}):
                scans = e.native.lidar_caches.get(lidar_id, [])
                if not scans or scans[-1].timestamp_us > t0:
                    raise InputError(f"Missing causal LiDAR exposure for {lidar_id}")
            if request.time_now_us - t0 > self.cfg["max_image_age_us"]:
                raise InputError("Stale camera exposure")
            if t0 < e.last_t0:
                raise InputError("Episode time moved backwards without a reset")
            # Integer 30 Hz timestamps yield 15 * 266664 = 3999960 us.
            # Replan at that observed boundary rather than reusing an expired
            # 4 s chunk; no predicted waypoint or timestamp is extended.
            clock_tolerance = (
                self.cfg.get("chunk_clock_tolerance_us", 0)
                if self.cfg["model_id"] == "drivewam" else 0
            )
            if (
                e.last_response is not None
                and t0 < e.last_t0 + self.cfg["replan_period_us"] - clock_tolerance
            ):
                if (
                    e.last_response.trajectory.poses[-1].timestamp_us
                    < request.time_query_us
                ):
                    raise InputError("Cached plan does not cover controller query")
                return self.controller_response(e, request)
            frames = {
                name: sample_frames(
                    [(v.timestamp_us, v.image) for v in cache.entries],
                    t0,
                    self.cfg["camera_offsets_us"],
                )
                for name, cache in s.frame_caches.items()
            }
            if s.route is None or s.route.timestamp_us > t0:
                raise InputError("Missing causal navigation route")
            route = route_at(s.route, s.poses, t0)
            navigation = dict(self.cfg.get("navigation", {}))
            fallback_command = int(navigation.pop("fallback_command", 1))
            adaptation = adapt_route_command(
                route,
                **navigation,
                previous_command=e.last_legal_command,
                fallback_command=fallback_command,
            )
            command = adaptation.command
            e.last_legal_command = command
            self.event(
                s.uuid,
                "route_adaptation",
                t0_us=t0,
                **adaptation.as_dict(),
            )
            obs = Observation(
                s.uuid,
                t0,
                s.seed + s.inference_count,
                frames,
                [p for p in s.poses if p.timestamp_us <= request.time_now_us],
                [(t, d) for t, d in s.dynamic_states if t <= request.time_now_us],
                int(command),
                e.calibration,
                e.directory,
                {
                    name: [
                        (v.timestamp_us, v.image)
                        for v in cache.entries
                        if v.timestamp_us <= t0
                    ]
                    for name, cache in s.frame_caches.items()
                },
                control_interval_us=int(request.time_query_us - request.time_now_us),
                lidar_frames={
                    name: [
                        (scan.timestamp_us, scan.points_xyz)
                        for scan in e.native.lidar_caches[name]
                        if scan.timestamp_us <= t0
                    ]
                    for name in self.cfg.get("lidars", {})
                },
            )
            obs.history(self.cfg["state_history_count"], self.cfg["state_step_us"])
            prefix = e.directory / f"{s.inference_count:06d}_{t0}"
            # Real input evidence is saved before inference, including failed calls.
            np.savez_compressed(
                str(prefix) + "_input.npz",
                **{
                    f"{name}_{t}": im
                    for name, samples in (
                        obs.available_frames
                        if self.cfg["model_id"] == "drivewam"
                        else frames
                    ).items()
                    for t, im in samples
                },
            )
            # Keep the actual point cloud used by the planner alongside the
            # camera evidence.  Each scan is stored under a stable name and is
            # never padded, copied, or replaced when it is empty.
            lidar_arrays = {
                f"{name}_{timestamp_us}_xyz": points
                for name, scans in obs.lidar_frames.items()
                for timestamp_us, points in scans
            }
            if lidar_arrays:
                np.savez_compressed(str(prefix) + "_lidar.npz", **lidar_arrays)
            (Path(str(prefix) + "_input.json")).write_text(
                json.dumps(
                    dict(
                        t0_us=t0,
                        control_interval_us=obs.control_interval_us,
                        seed=obs.seed,
                        command=int(command),
                        route_adaptation=adaptation.as_dict(),
                        image_timestamps={
                            k: [t for t, _ in v] for k, v in frames.items()
                        },
                        lidar_timestamps={
                            k: [t for t, _ in v]
                            for k, v in obs.lidar_frames.items()
                        },
                        lidar_point_counts={
                            k: [int(points.shape[0]) for _, points in v]
                            for k, v in obs.lidar_frames.items()
                        },
                        poses=[
                            MessageToDict(p, preserving_proto_field_name=True)
                            for p in obs.poses
                        ],
                        dynamics=[
                            (t, MessageToDict(d, preserving_proto_field_name=True))
                            for t, d in obs.dynamics
                        ],
                        route=MessageToDict(route, preserving_proto_field_name=True),
                    )
                )
            )
            save_camera_mosaic(
                Path(str(prefix) + "_camera_mosaic.jpg"),
                frames,
                order=tuple(self.cfg["cameras"]),
                frame_label="current planning input",
            )
            start = time.perf_counter()
            future = self.pool.submit(self.backend.predict, obs)
            try:
                timeout = self.cfg["timeout_s"]
                if context.time_remaining() is not None:
                    timeout = min(timeout, context.time_remaining())
                plan = future.result(timeout=timeout).validate()
                if not context.is_active():
                    raise TimeoutError("RPC deadline expired during inference")
            except Exception as exc:
                e.failed = True
                self.poisoned = True
                kind = (
                    "timeout"
                    if isinstance(exc, TimeoutError)
                    else (
                        "oom"
                        if isinstance(exc, torch.cuda.OutOfMemoryError)
                        else "inference_failure"
                    )
                )
                self.event(s.uuid, kind, error=repr(exc), t0_us=t0)
                context.abort(
                    (
                        grpc.StatusCode.DEADLINE_EXCEEDED
                        if kind == "timeout"
                        else grpc.StatusCode.INTERNAL
                    ),
                    repr(exc),
                )
            elapsed = time.perf_counter() - start
            times = (
                t0 + np.arange(1, plan.xyh.shape[1] + 1, dtype=np.uint64) * plan.step_us
            )
            anchor = pose_at(s.poses, t0)
            trajectories = []
            for candidate in plan.xyh:
                positions = np.column_stack(
                    [candidate[:, :2], np.zeros(len(candidate))]
                )
                rotations = Rotation.from_euler("z", candidate[:, 2:3]).as_matrix()
                trajectories.append(
                    _rig_est_waypoints_to_local_trajectory(
                        positions, rotations, anchor, t0, times
                    )
                )
            response = ego.DriveResponse(trajectory=trajectories[0])
            response.debug_info.sampled_trajectories.extend(trajectories)
            debug = dict(
                model_id=self.cfg["model_id"],
                t0_us=t0,
                latency_s=elapsed,
                num_candidates=len(trajectories),
                selected_index=0,
                adapter_protocol="current_time_anchor_v2",
                **plan.details,
            )
            response.debug_info.unstructured_debug_info = pickle.dumps(debug)
            np.savez_compressed(
                str(prefix) + "_output.npz",
                xyh=plan.xyh,
                timestamps_us=times,
                **plan.raw,
            )
            Path(str(prefix) + "_response.pb").write_bytes(response.SerializeToString())
            Path(str(prefix) + "_output.json").write_text(json.dumps(debug, indent=2))
            self.event(
                s.uuid,
                "inference",
                **debug,
                rpc_latency_s=time.perf_counter() - request_start,
                peak_allocated_bytes=(
                    torch.cuda.max_memory_allocated()
                    if torch.cuda.is_available()
                    else None
                ),
            )
            s.inference_count += 1
            e.last_response, e.last_t0 = response, t0
            return self.controller_response(e, request)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup-snapshot", type=Path)
    args = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Model service requires an allocated Slurm GPU")
    cfg = yaml.safe_load(os.path.expandvars(args.config.read_text()))
    cfg["output_dir"] = str(args.output)
    # The base service may delegate legacy MMDetection3D inference to an
    # isolated Python worker.  Pass the exact expanded config path through the
    # inherited environment; the worker loads the same official config and
    # weights and stays alive for the whole service lifetime.
    os.environ["EXTRA_EGO_LEGACY_CONFIG"] = str(args.config)
    from .backends import load_backend

    backend = load_backend(cfg)
    service = Service(cfg, backend)
    if args.warmup_snapshot:
        from .replay import warmup

        warmup(service, args.warmup_snapshot)
    server = grpc.server(
        ThreadPoolExecutor(max_workers=8),
        options=[("grpc.max_receive_message_length", 128 * 1024 * 1024)],
    )
    add_EgodriverServiceServicer_to_server(service, server)
    if not server.add_insecure_port(f"127.0.0.1:{args.port}"):
        raise RuntimeError("Driver port unavailable")
    server.start()
    service.event("", "weights_loaded", model_id=cfg["model_id"])
    try:
        server.wait_for_termination()
    finally:
        server.stop(0)
        service.pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
