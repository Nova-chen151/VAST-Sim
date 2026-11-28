# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""NuRec traffic service with committed-state feedback."""

from runtime_check_policy import extra_checks_disabled, policy_record, request_scope, can_relax, relax, mode
import argparse
import copy
import json
import random
import threading
import time
import urllib.request
from concurrent import futures
from pathlib import Path

import numpy as np
import torch
from alpasim_grpc.v0 import common_pb2, traffic_pb2, traffic_pb2_grpc
from alpasim_runtime.scene_loader import ArtifactSceneProvider, SceneLoader
from alpasim_trafficsim.traffic.env_data_adapter import (
    AGENT_TYPE_CYCLIST,
    AGENT_TYPE_VEHICLE,
    agent_type_from_class_ids,
)
from alpasim_trafficsim.traffic.scene_adapter import NuRecSceneAdapter
from alpasim_trafficsim.grpc import API_VERSION_MESSAGE, VersionId
from alpasim_trafficsim.grpc.config import (
    resolve_traffic_server_config,
)
from alpasim_trafficsim.grpc.pipeline.env_builder import (
    populate_ego_future_from_trajectory,
)
from alpasim_trafficsim.grpc.pipeline.laneline_elevation import (
    agent_center_z_from_nearest_lanelines,
    continuous_agent_height,
    current_road_height_support,
    prepare_road_height_surface,
    HeightAssociationUnavailable,
)
from alpasim_trafficsim.grpc.map_preprocessing import preprocess_session_map
from alpasim_trafficsim.grpc.session import factory
from alpasim_trafficsim.grpc.session.history import (
    build_resampled_env_data,
    merge_env_step_trajectories,
)
from alpasim_utils.geometry import Trajectory, trajectory_from_grpc, trajectory_to_grpc
from omegaconf import OmegaConf

import grpc
from external_obstacles import capture_obstacle_states
from traffic_lifecycle import BirthState, DynamicVehicleAdmission, Lifecycle, load_birth_inputs
from scene_vector_map import SceneVectorMap


class DriftATrafficService(traffic_pb2_grpc.TrafficServiceServicer):
    def __init__(self, cfg, task, output, worker_url):
        self.cfg, self.task = cfg, task
        self.replay_mode = False
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.worker_url = worker_url
        # The worker is on this compute node. Inherited download proxies must
        # never intercept this private service connection.
        self.worker_http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.worker_http.open(worker_url + "/health", timeout=30) as reply:
            health = json.load(reply)
        if health.get("status") != "ready" or health.get("backend") != "drift_a_traffic":
            raise RuntimeError("Drift-A worker failed its HTTP readiness check")
        self.motion_backend = "drift_a_traffic"
        self.history_steps = 11
        self.emit("worker_connection", endpoint=worker_url, health=health, proxy_used=False)
        self.traffic_cfg = cfg.traffic
        if mode(task.get('extra_runtime_checks', 'normal_first')) != mode():
            raise ValueError('Task/service runtime check policy mismatch')
        if mode(self.traffic_cfg.extra_runtime_checks) != mode():
            raise ValueError('Traffic schema/worker runtime check policy mismatch')
        self.loader = SceneLoader(
            ArtifactSceneProvider.from_path(
                self.traffic_cfg.loader.usdz_folder, smooth_trajectories=False
            )
        )
        self.adapter = NuRecSceneAdapter(num_history_steps=16, motion_stepsize=0.1)
        self.lock = threading.Lock()
        self.session = None
        self.model_map_source = None
        self.recorded, self.forecast = {}, {}
        self.forecast_anchor = None
        self.forecast_contract = None
        self.traffic_failed = False
        self.motion_endpoint_cache = {}
        self.dynamic_admission = None
        self.generation_map = None
        self.road_height_surface = None

    def emit(self, event, **values):
        with (self.output / "traffic_audit.jsonl").open("a") as stream:
            stream.write(
                json.dumps(dict(event=event, mode="drift_a_traffic", **values)) + "\n"
            )

    def get_metadata(self, request, context):
        return traffic_pb2.TrafficModuleMetadata(
            version_id=VersionId(
                version_id="drift-a-traffic-v1",
                git_hash="",
                grpc_api_version=API_VERSION_MESSAGE,
            ),
            minimum_history_length_us=1600000,
        )

    def get_available_scenes(self, request, context):
        return common_pb2.AvailableScenesReturn(scene_ids=self.loader.scene_ids)

    def start_session(self, request, context):
        with self.lock:
            if self.session is not None:
                context.abort(
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                    "One isolated session per service",
                )
            if (
                request.scene_id != self.task["scene_id"]
                or request.random_seed != self.task["seed"]
            ):
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "Scene or seed differs from frozen task",
                )
            source = self.loader.get_data_source(request.scene_id)
            self.traffic_failed = False
            self.forecast, self.forecast_anchor = {}, None
            self.motion_endpoint_cache = {}
            random.seed(request.random_seed)
            np.random.seed(request.random_seed)
            torch.manual_seed(request.random_seed)
            excluded_ids = set(self.task.get("excluded_traffic_object_ids", [])) if self.task.get("source_overlap_cleanup", False) else set()
            requested_ids = {obj.object_id for obj in request.logged_object_trajectories}
            if requested_ids & excluded_ids:
                raise ValueError("Excluded source IDs reached traffic session: " + str(sorted(requested_ids & excluded_ids)))
            base = self.adapter.load(source, excluded_ids=excluded_ids)
            # Bodies this scene plans as vehicles although the recording labels
            # them unclassified. The list is explicit because the model cannot
            # tokenize a body without a vehicle, pedestrian or cyclist class.
            override_ids = {str(v) for v in self.task.get("traffic_vehicle_override_ids", [])}
            if not override_ids.issubset(set(base["env"]["agent_object_ids"])):
                raise ValueError("Vehicle override names an absent object: "
                                 + str(sorted(override_ids - set(base["env"]["agent_object_ids"]))))
            if override_ids:
                base["env"]["vehicle_override_ids"] = sorted(override_ids)
            self.model_map_source = base["map"] if self.task.get("traffic_refresh_runtime_map", False) else None
            self.height_map = base["map"] if self.traffic_cfg.height_continuity else None
            self.session = factory.build_session_state(
                request, base_env_data=base, dt_us=100000, minimum_history_length=16
            )
            preprocess_session_map(
                self.session.env_data,
                loader_cfg=self.traffic_cfg.loader,
                minimum_history_length=16,
                source_map=self.model_map_source,
            )
            self.recorded = {
                obj.object_id: trajectory_from_grpc(obj.trajectory)
                for obj in request.logged_object_trajectories
            }
            if not set(self.task["controlled_ids"]).issubset(self.recorded):
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "Controlled rendering object missing",
                )
            self.static = {
                obj.object_id
                for obj in request.logged_object_trajectories
                if obj.is_static
            }
            if not self.replay_mode:
                object_ids = list(base["env"]["agent_object_ids"])
                motion_types = agent_type_from_class_ids(
                    base, base["agents"]["class_ids"].cpu(), "cpu", object_ids,
                )
                supported = {oid for oid, kind in zip(object_ids, motion_types.tolist())
                             if kind == AGENT_TYPE_VEHICLE}
                roster = {str(row['uuid']): row for row in self.task.get('actor_roster', [])}
                # NuRec TrafficObjects maps the original CONTROLLABLE flag to
                # not-is_static. Require both the source and actual session
                # request to permit control; a vehicle label alone is not enough.
                editable = {
                    obj.object_id for obj in request.logged_object_trajectories
                    if obj.object_id != 'EGO' and not obj.is_static
                    and obj.object_id in source.traffic_objects
                    and not source.traffic_objects[obj.object_id].is_static
                    and roster.get(obj.object_id, {}).get('editable', True)
                    and roster.get(obj.object_id, {}).get('controllable', True)
                }
                editable &= supported
                if self.motion_backend == "drift_a_traffic":
                    self.generation_map = SceneVectorMap.from_assets(
                        Path(self.task['bootstrap_input']).parent, usdz_path=self.task['usdz_path'])
                    if self.traffic_cfg.height_continuity:
                        self.road_height_surface = prepare_road_height_surface(
                            self.generation_map.portable)
                self.dynamic_admission = DynamicVehicleAdmission(
                    [oid for oid in object_ids if oid in self.recorded and oid != 'EGO'],
                    editable_ids=editable, supported_ids=supported,
                    source_intervals={oid: (int(trajectory.timestamps_us[0]),
                                            int(trajectory.timestamps_us[-1]))
                                      for oid, trajectory in self.recorded.items()
                                      if oid != 'EGO' and not trajectory.is_empty()},
                    initial_order=self.task['controlled_ids'],
                    transactional=True,
                    history_steps=self.history_steps,
                    execution_dt_us=int(self.task.get("control_timestep_us", 100000)),
                    background_clearance_policy=self.task.get('background_clearance_policy', 'diagnostic_only'),
                    map_support=None,
                    speed_bounds=None,
                    original_extents=None,
                    initial_road_support=None,
                )
                self.emit('dynamic_admission_enabled', history_steps=self.history_steps, dt_us=100000,
                          editable_ids=sorted(editable), supported_vehicle_ids=sorted(supported),
                          editable_source='NuRec tracks_flags.CONTROLLABLE via source/request is_static',
                          history_source='committed_runtime_AABB_states',
                          initial_controlled_ids=list(self.task['controlled_ids']))
            if self.task.get("traffic_lifecycle", False) and self.dynamic_admission is None:
                # SceneDataSource exposes unsmoothed birth poses, but this
                # artifact format has no measured birth-velocity field.
                births = {key: BirthState(int(source.traffic_objects[key].trajectory.timestamps_us[0]),
                                            source.traffic_objects[key].trajectory.get_pose(0))
                            for key in self.recorded if key != "EGO"}
                histories = {}
                if self.task.get("traffic_birth_inputs"):
                    supplied, histories = load_birth_inputs(
                        self.task["traffic_birth_inputs"], self.task["scene_uuid"], source.traffic_objects)
                    births.update(supplied)
                # The model tokenizes only vehicle, pedestrian and cyclist bodies.
                # Anything else keeps its source motion instead of a failed handoff.
                motion_types = agent_type_from_class_ids(
                    base, base["agents"]["class_ids"].cpu(), "cpu",
                    base["env"]["agent_object_ids"],
                )
                unsupported_class_ids = {
                    oid
                    for oid, motion_type in zip(
                        base["env"]["agent_object_ids"], motion_types.tolist()
                    )
                    if not AGENT_TYPE_VEHICLE <= motion_type <= AGENT_TYPE_CYCLIST
                }
                self.lifecycle = Lifecycle(
                    births=births,
                    end_us={key: int(source.traffic_objects[key].trajectory.timestamps_us[-1])
                            for key in self.recorded if key != "EGO"},
                    static_ids=self.static,
                    observation_start_us=self.task["observation_start_us"],
                    birth_histories=histories,
                    replay_warmup=self.task.get("traffic_birth_replay_warmup", False),
                    replay_pose=lambda oid, ts: source.traffic_objects[oid].trajectory.interpolate_pose(ts),
                    warmup_limit_us=self.task.get("traffic_birth_warmup_limit_us", 300000),
                    unsupported_class_ids=unsupported_class_ids,
                )
            self.emit(
                "start_session",
                background_clearance_policy=self.task.get('background_clearance_policy', 'diagnostic_only'),
                session=request.session_uuid,
                scene=request.scene_id,
                seed=request.random_seed,
                ids=list(self.recorded),
                controlled_ids=self.task["controlled_ids"],
                vehicle_override_ids=sorted(override_ids),
                observation_start_us=self.task["observation_start_us"],
                original_handover_time_us=request.handover_time_us,
            )
            return common_pb2.SessionRequestStatus()

    def close_session(self, request, context):
        with self.lock:
            self.emit("close_session", session=request.session_uuid)
            self.session = None
        return common_pb2.Empty()

    def _retire_expired_controlled_sources(self, query_us):
        """Drop controlled actors whose recorded source cannot answer *query_us*.

        Recorded traffic objects can legitimately leave the artifact before
        the episode ends. The response loop already omits such objects; keeping them in
        ``controlled_ids`` then makes the next feedback check report a false
        missing-current-state error.  Retire only objects whose loaded source
        explicitly does not cover this query.  An object still covered by its
        source but absent/stale in the current feedback remains a hard error.
        """
        active = []
        retired = []
        for key in self.task["controlled_ids"]:
            source = self.recorded.get(key)
            if source is not None and int(query_us) not in source.time_range_us:
                retired.append(key)
            else:
                active.append(key)
        if retired:
            self.task["controlled_ids"] = active
            self.emit(
                "controlled_actor_retired",
                timestamp_us=int(query_us),
                retired_ids=retired,
                active_ids=active,
                reason="recorded_source_expired",
                source_interval_check="query_not_in_recorded_time_range",
            )
        return retired

    def _refresh_prediction_roster(self, actual, now, query, *, closed):
        """Update UUID membership and invalidate only departed actor caches."""
        if self.dynamic_admission is None:
            return False
        predicted, changed = self.dynamic_admission.update(
            actual, now, query, allow_prediction=closed)
        for event in self.dynamic_admission.events:
            self.emit('traffic_admission', admission_event=event)
        self.dynamic_admission.events.clear()
        if closed:
            self.task['controlled_ids'] = list(self.dynamic_admission.predict_ids)
            # UUID-keyed forecasts stay valid until the immediate synchronous
            # replan. Rows of a departing actor must never serve a new entrant.
            keep = set(self.task['controlled_ids'])
            self.forecast = {oid: trajectory for oid, trajectory in self.forecast.items()
                             if oid in keep}
            self.motion_endpoint_cache = {oid: state for oid, state in self.motion_endpoint_cache.items()
                                          if oid in keep}
        return changed

    def simulate(self, request, context):
        with self.lock:
            try:
                return self._simulate(request)
            except Exception as exc:
                import traceback

                if (
                    self.session is not None
                    and request.session_uuid == self.session.session_uuid
                ):
                    self.traffic_failed = True
                    self.forecast, self.forecast_anchor = {}, None
                    self.emit(
                        "traffic_generation_abnormality",
                        session=request.session_uuid,
                        query_us=request.time_query_us,
                        reason=repr(exc),
                        cached_forecast_discarded=True,
                        driving_failure=False,
                        safety_pass=False,
                    )
                self.emit(
                    "service_error",
                    query_us=request.time_query_us,
                    error=repr(exc),
                    traceback=traceback.format_exc(),
                )
                context.abort(grpc.StatusCode.INTERNAL, str(exc))

    def _simulate(self, request):
        if self.session is None or request.session_uuid != self.session.session_uuid:
            raise ValueError("Unknown session")
        if self.traffic_failed:
            raise RuntimeError(
                "Current traffic session ended with traffic_generation_abnormality"
            )
        query = int(request.time_query_us)
        updates = {
            u.object_id: trajectory_from_grpc(u.trajectory)
            for u in request.object_trajectory_updates
        }
        excluded_ids = set(self.task.get("excluded_traffic_object_ids", [])) if self.task.get("source_overlap_cleanup", False) else set()
        if excluded_ids & updates.keys():
            raise ValueError("Excluded source ID reappeared in actual feedback")
        if "EGO" not in updates:
            raise ValueError("Missing actual ego feedback")
        execution_dt = int(self.task.get("control_timestep_us", 100000))
        if execution_dt != 100000:
            from traffic_lifecycle import committed_feedback
            now, actual, evidence = committed_feedback(updates, query, execution_dt)
            self.emit("committed_feedback_sampling", timestamp_us=now, query_us=query,
                      execution_dt_us=execution_dt, model_dt_us=100000,
                      actor_count=len(evidence), future_used=False)
        else:
            now = query - execution_dt
            actual = {key: value.clip(max(0, now - 2000000), now + 1)
                      for key, value in updates.items()}
        closed = now >= self.task["observation_start_us"]
        startup = {}
        roster_changed = self._refresh_prediction_roster(actual, now, query, closed=closed)
        if closed and self.task.get("traffic_lifecycle", False) and self.dynamic_admission is None:
            actual = self.lifecycle.augment_actual(actual, now)
            try:
                active, startup = self.lifecycle.inspect(actual, now, query)
            finally:
                for event in self.lifecycle.events:
                    self.emit("lifecycle", lifecycle_event=event)
                self.lifecycle.events.clear()
            self.task["controlled_ids"] = active
        if (closed and self.task.get("traffic_all_dynamic", False)
                and not self.task.get("traffic_lifecycle", False) and self.dynamic_admission is None):
            # Every currently observed dynamic object has exactly one native
            # This coverage check requires a controller for every dynamic actor.
            active = [
                key for key, trajectory in actual.items()
                if key != "EGO" and key not in self.static
                and not trajectory.is_empty()
                and int(trajectory.timestamps_us[-1]) == now
            ]
            missing = [
                key for key, trajectory in self.recorded.items()
                if key != "EGO" and key not in self.static
                and now in trajectory.time_range_us and key not in active
            ]
            if missing:
                raise ValueError("Dynamic objects lack current actual feedback: " + str(missing))
            self.task["controlled_ids"] = active
            if (
                self.forecast_anchor is not None
                and now - self.forecast_anchor < 500000
                and set(active) != set(self.forecast)
            ):
                raise ValueError("Dynamic roster changed between replans; new history required")
        if closed and (
            actual["EGO"].is_empty() or int(actual["EGO"].timestamps_us[-1]) != now
        ):
            raise ValueError("Traffic request is missing current committed ego state")
        if closed:
            # The response for this query is built from the same recorded
            # source below.  Remove only actors whose source is already
            # exhausted; active actors with missing feedback must still fail
            # loudly instead of being silently deleted.
            self._retire_expired_controlled_sources(query)
            for key in self.task["controlled_ids"]:
                if (
                    key not in actual
                    or actual[key].is_empty()
                    or int(actual[key].timestamps_us[-1]) != now
                ):
                    raise ValueError("Missing actual controlled actor feedback: " + key)
            lifecycle_replan = self.task.get("traffic_lifecycle", False) and self.dynamic_admission is None and (
                (now - self.task["observation_start_us"]) % 500000 == 0
                or any(key not in self.forecast for key in self.task["controlled_ids"])
            )
            if (getattr(self,'forecast_contract',None) and query > self.forecast_contract['valid_until_us']):
                roster_changed = True
            if self.forecast_anchor is None or roster_changed or lifecycle_replan or (
                (self.dynamic_admission is not None or not self.task.get("traffic_lifecycle", False))
                and now - self.forecast_anchor >= 500000
            ):
                self._predict(actual, updates["EGO"], now, query)
        response = []
        for key in self.recorded:
            if key == "EGO":
                continue
            if key in startup:
                pose = startup[key]
                self.emit("startup", id=key, timestamp_us=query,
                          controller=self.lifecycle.controller_sources[key])
            elif closed and key in self.forecast:
                if getattr(self,'forecast_contract',None) is not None:
                    from execution_contract import require_query
                    require_query(self.forecast_contract, query)
                pose = self.forecast[key].interpolate_pose(query)
            else:
                trajectory = self.recorded[key]
                if query not in trajectory.time_range_us:
                    continue
                pose = trajectory.interpolate_pose(query)
            response_times, response_poses = [query], [pose]
            if key in startup and now < self.lifecycle.births[key].timestamp_us < query:
                response_times.insert(0, self.lifecycle.births[key].timestamp_us)
                response_poses.insert(0, self.lifecycle.births[key].pose)
            if closed and self.dynamic_admission is not None and key not in self.static:
                generated = key in self.forecast
                role = "drift_a_natural_prior" if generated else "recorded_background"
                self.emit('drift_a_control_output' if generated else 'recorded_background',
                          id=key, timestamp_us=query, controller=self.motion_backend if generated else role,
                          control_source=role,
                          current_actual_us=now, in_predict_ids=key in self.dynamic_admission.predict_ids,
                          xyz=pose.vec3.tolist(), yaw=float(pose.yaw()))
            elif closed and self.task.get("traffic_lifecycle", False) and key not in self.static:
                self.emit("control_output", id=key, timestamp_us=query,
                          controller=(self.lifecycle.controller_sources[key] if key in startup else "traffic_backend"),
                          current_actual_us=now, xyz=pose.vec3.tolist(), yaw=float(pose.yaw()))
            response.append(
                traffic_pb2.ObjectTrajectoryUpdate(
                    object_id=key,
                    trajectory=trajectory_to_grpc(
                        Trajectory.from_poses(
                            timestamps=np.asarray(response_times, np.uint64), poses=response_poses
                        )
                    ),
                )
            )
        self.emit(
            "actual_feedback",
            timestamp_us=now,
            closed=closed,
            ids=list(actual),
            latest_timestamps_us={
                k: int(v.timestamps_us[-1])
                for k, v in actual.items()
                if not v.is_empty()
            },
            forecast_anchor_us=self.forecast_anchor,
            actual_centroids={
                k: v.get_pose(len(v) - 1).vec3.tolist()
                for k, v in actual.items()
                if not v.is_empty()
            },
        )
        return traffic_pb2.TrafficReturn(object_trajectory_updates=response)

    def _predict(self, actual, ego_with_endpoint, now, query):
        start = time.perf_counter()
        self.session.closed_loop_trajectories = actual
        env = build_resampled_env_data(
            self.session, end_ts_us=now, history_steps=16, dt_us=100000
        )
        if self.model_map_source is not None:
            preprocess_session_map(
                env, loader_cfg=self.traffic_cfg.loader,
                minimum_history_length=16, source_map=self.model_map_source,
            )
            self.emit("model_map_refreshed", timestamp_us=now,
                      source="static_scene_geometry_current_and_past_states",
                      polyline_counts={key: int(value["polylines"].shape[0])
                                       for key, value in env["map"].items()
                                       if isinstance(value, dict) and value.get("polylines") is not None})
        self.session.env_data = env
        env["env"]["history_end_us"] = now
        if self.traffic_cfg.height_continuity:
            # Full static geometry is for output elevation only, not model input.
            env["height_map"] = self.height_map
        if self.task.get("traffic_lifecycle", False) and self.dynamic_admission is None:
            env["env"]["birth_velocity_inputs"] = copy.deepcopy(self.lifecycle.velocity_inputs)
            env["env"]["warmup_observer_ids"] = [
                oid for oid in self.lifecycle.initializing
                if oid in actual and not actual[oid].is_empty()
                and int(actual[oid].timestamps_us[-1]) == now
            ]
        ids = ["EGO"] + env["env"]["agent_object_ids"]
        xyz = torch.cat(
            [env["ego"]["xyz"][None, :16], env["agents"]["xyz"][:, :16]]
        )
        yaw = torch.cat(
            [env["ego"]["heading"][None, :16], env["agents"]["heading"][:, :16]]
        )
        valid = torch.cat(
            [
                torch.ones(1, 16, dtype=torch.bool),
                env["agents"]["valid_mask"][:, :16],
            ]
        )
        sizes = torch.cat([env["ego"]["lwh"][None], env["agents"]["lwh"]])
        vehicle = [True] + (env["agents"]["class_ids"] <= 1).tolist()
        # A predicted actor has to bring thirteen valid history frames. A car that
        # only appears mid-episode is replayed from the log until it does, then
        # joins the predicted rows at a later anchor.
        requested = (self.dynamic_admission.request_ids if self.dynamic_admission is not None
                     else self.task['controlled_ids'])
        eligible = [
            oid
            for oid in requested
            if oid in ids and bool(valid[ids.index(oid), -self.history_steps:].all())
        ]
        if self.dynamic_admission is not None:
            if eligible != requested:
                raise ValueError('Committed admission and resampled model history disagree: '
                                 + str(set(requested) - set(eligible)))
            if len(ids) != len(set(ids)) or len(ids) != len(sizes):
                raise ValueError('Dynamic roster UUID/tensor/size row mismatch')
            self.emit('prediction_roster', timestamp_us=now, predict_ids=['EGO'] + eligible,
                      model_row_by_id={oid: i for i, oid in enumerate(['EGO'] + eligible)},
                      source_row_by_id={oid: ids.index(oid) for oid in ['EGO'] + eligible},
                      lwh_by_id={oid: sizes[ids.index(oid)].tolist() for oid in ['EGO'] + eligible},
                      admission={oid: self.dynamic_admission.status[oid] for oid in eligible})
        held_out = [oid for oid in self.task["controlled_ids"] if oid not in eligible]
        if held_out:
            self.emit(
                "birth_replay",
                timestamp_us=now,
                replayed_ids=held_out,
                absent_ids=[oid for oid in held_out if oid not in ids],
                short_history_ids=[
                    oid
                    for oid in held_out
                    if oid in ids and not bool(valid[ids.index(oid), -self.history_steps:].all())
                ],
            )
        height_policy = dict(
            enabled=bool(self.traffic_cfg.height_continuity),
            strict=not extra_checks_disabled(),
            runtime_check_policy=policy_record(),
            time_step=float(self.traffic_cfg.loader.time_step),
            bridge_max_s=float(self.traffic_cfg.height_bridge_max_s),
        )
        payload = dict(
            extra_runtime_checks=__import__("runtime_check_policy").mode(),
            runtime_check_policy=policy_record(),
            height_policy=height_policy,
            map_admission=({oid: self.dynamic_admission.status[oid].get('map_support')
                            for oid in eligible} if self.dynamic_admission is not None else {}),
            map_ordinary_only_ids=(list(self.dynamic_admission.ordinary_only_ids)
                                   if self.dynamic_admission is not None else []),
            model_speed_admission=({oid: self.dynamic_admission.status[oid].get('speed_admission')
                                    for oid in eligible} if self.dynamic_admission is not None else {}),
            native_background_plans={},
            background_overlap_exemptions=self.task.get('background_overlap_exemptions', []),
            background_clearance_policy=self.task.get('background_clearance_policy', 'diagnostic_only'),


            ids=ids,
            predict_ids=["EGO"] + eligible,
            poses=torch.cat([xyz, yaw[..., None]], dim=-1).tolist(),
            valid=valid.tolist(),
            lwh=sizes.tolist(),
            vehicle=vehicle,
            agent_types=[0] + agent_type_from_class_ids(env, env["agents"]["class_ids"].cpu(), "cpu", ids[1:]).tolist(),
            timestamps_us=(now - np.arange(15, -1, -1) * 100000).tolist(),
            history_end_us=now,
            observation_end_us=self.task['observation_end_us'],
            scene_id=self.task["scene_id"],
            seed=self.task["seed"],
            obstacle_actual_states=capture_obstacle_states(
                actual, ids, ["EGO"] + eligible, now
            ),
            actor_metadata={
                oid: dict(
                    next(
                        (
                            row
                            for row in self.task["actor_roster"]
                            if row["uuid"] == oid
                        ),
                        {},
                    ),
                    static=oid in self.static,
                    control_source=(
                        self.motion_backend
                        if oid in eligible
                        else (
                            "R1"
                            if oid == "EGO"
                            else (
                                "native_static_hold"
                                if oid in self.static
                                else "external_logged_actor"
                            )
                        )
                    ),
                )
                for oid in ids
            },
        )
        def worker_call(path, body):
            req = urllib.request.Request(self.worker_url + path, data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
            with self.worker_http.open(req, timeout=1200) as reply:
                return json.load(reply)
        attempt = 0
        request_rebuild_started=time.perf_counter()
        while True:
            if self.dynamic_admission is not None and self.dynamic_admission.transactional:
                eligible = list(self.dynamic_admission.request_ids)
                if not eligible:
                    # No committed actor is released here: defer only applies to new actors.
                    if self.dynamic_admission.predict_ids:
                        raise RuntimeError('Admission retry lost an already controlled actor')
                    self.forecast, self.forecast_anchor, self.forecast_contract = {}, now, None
                    self.emit('admission_no_generated_actors', timestamp_us=now,
                              all_new_actors_retain_original_control=True)
                    return
                from execution_contract import make_contract
                end_us = min([int(self.task['observation_end_us'])] + [
                    int(self.recorded[oid].timestamps_us[-1]) for oid in eligible])
                payload.update(predict_ids=['EGO'] + eligible, admission_attempt=attempt,
                    committed_control_ids=list(self.dynamic_admission.predict_ids),
                    pending_admission_ids=list(self.dynamic_admission.pending_ids),
                    execution_contract=make_contract(now, end_us, int(self.task.get("control_timestep_us", 100000))),
                    obstacle_actual_states=capture_obstacle_states(actual, ids, ['EGO']+eligible, now))
                for oid, metadata in payload['actor_metadata'].items():
                    if oid != 'EGO' and oid not in self.static:
                        metadata['control_source'] = self.motion_backend if oid in eligible else 'external_logged_actor'
            result = worker_call('/infer', dict(payload=payload, mode="drift_a_traffic",
                session_id=self.session.session_uuid,
                scene_assets=str(Path(self.task['bootstrap_input']).parent)))
            if result.get('status') != 'admission_deferred':
                break
            if self.dynamic_admission is None or not self.dynamic_admission.transactional:
                raise ValueError('Admission rejection without transactional roster')
            # At most three attempted joint rosters, followed by the committed-only request.
            defer = result['deferred_ids'] if attempt < 2 else list(self.dynamic_admission.pending_ids)
            self.dynamic_admission.defer(defer, now, result['reason'])
            for event in self.dynamic_admission.events:
                self.emit('traffic_admission', admission_event=event)
            self.dynamic_admission.events.clear()
            attempt += 1
            self.emit('joint_request_rebuilt', timestamp_us=now, attempt=attempt,
                      deferred_ids=defer, request_ids=self.dynamic_admission.request_ids,
                      committed_ids=self.dynamic_admission.predict_ids,
                      original_control_retained=True, external_obstacles_rebuilt=True,
                      request_rebuild_elapsed_s=time.perf_counter()-request_rebuild_started)
            request_rebuild_started=time.perf_counter()
        horizon = 32
        if payload.get('execution_contract') is not None:
            from execution_contract import validate_contract
            validate_contract(result['execution_contract'], now)
            if result['execution_contract'] != payload['execution_contract'] or result.get('status') != 'prepared':
                raise ValueError('Worker execution certificate/transaction mismatch')
            horizon = result['execution_contract']['certified_steps']
        try:
            with request_scope(result["runtime_check_policy"]):
                if result["ids"] != eligible or result["history_end_us"] != now:
                    raise ValueError("Drift-A response UUID/time mismatch")
                # Drift-A predicts planar motion (xy/yaw).  Reconstructing z by
                # independently selecting the nearest laneline lets an elevated
                # road win at crossings, which makes cars jump between road
                # layers.  When height continuity is enabled, anchor every
                # forecast to its observed body height and keep the selected local
                # road layer across the horizon, across adjacent road layers.
                result_rows = torch.tensor(
                    [ids.index(key) for key in result["ids"]], dtype=torch.long
                )
                future_xy = torch.as_tensor(result["positions"], dtype=torch.float32).reshape(
                    len(result['ids']), horizon, 2)
                if self.traffic_cfg.height_continuity:
                    current_xyz = xyz[result_rows, -1]
                    current_heading = yaw[result_rows, -1]
                    future_valid = torch.ones(
                        future_xy.shape[:2], dtype=torch.bool
                    )
                    static_mask = torch.tensor(
                        [key in self.static for key in result["ids"]],
                        dtype=torch.bool,
                    )
                    history_dt = float(self.traffic_cfg.loader.time_step)
                    if xyz.shape[1] >= 2:
                        recent_delta = xyz[result_rows, -1, :2] - xyz[result_rows, -2, :2]
                        current_speed_mps = recent_delta.norm(dim=-1) / history_dt
                    else:
                        current_speed_mps = torch.full(
                            (len(result["ids"]),), float("nan"), dtype=xyz.dtype
                        )
                    height_request = dict(
                        timestamp_us=now,
                        agent_ids=list(result["ids"]),
                        current_speed_mps=current_speed_mps.detach().cpu().tolist(),
                        current_xyz=current_xyz.detach().cpu().tolist(),
                        current_heading=current_heading.detach().cpu().tolist(),
                        height_continuity=True,
                        missing_reference_policy=('hold_last' if extra_checks_disabled() else
                            'error' if height_policy['strict'] else self.traffic_cfg.height_missing_reference_policy),
                        runtime_check_policy=policy_record(),
                    )
                    background_height_fallback = torch.full(
                        (len(result["ids"]),),
                        extra_checks_disabled() or not height_policy["strict"],
                        dtype=torch.bool,
                    )
                    height_request["background_height_fallback_ids"] = [
                        key for key, allowed in zip(result['ids'], background_height_fallback.tolist())
                        if allowed
                    ]
                    self.emit("height_association_request", **height_request)
                    try:
                        def check_candidate_height(candidate_xy):
                            return continuous_agent_height(
                                env.get("height_map", self.height_map),
                                current_xyz=current_xyz,
                                current_heading=current_heading,
                                future_xy=candidate_xy,
                                agent_lwh=sizes[result_rows],
                                valid_mask=future_valid,
                                static_mask=static_mask,
                                time_step=history_dt,
                                max_bridge_s=self.traffic_cfg.height_bridge_max_s,
                                missing_reference_policy=height_request['missing_reference_policy'],
                                agent_ids=result["ids"],
                                current_speed_mps=current_speed_mps,
                                estimated_fallback_mask=background_height_fallback,
                                road_lanes=self.road_height_surface,
                            )
                        if self.motion_backend == "drift_a_traffic":
                            from native_publication import select_height_candidate
                            forecast_z, height_diagnostics = select_height_candidate(result, check_candidate_height)
                            future_xy = torch.as_tensor(result["positions"], dtype=torch.float32)
                        else:
                            forecast_z, height_diagnostics = check_candidate_height(future_xy)
                    except HeightAssociationUnavailable as exc:
                        self.emit(
                            "height_association_failed",
                            **height_request,
                            error=repr(exc),
                            error_diagnostics=getattr(exc, "diagnostics", {}),
                        )
                        if not can_relax():
                            raise
                        relax('strict_service_height_association_failed', stage='service_height',
                              failure_type=type(exc).__name__)
                        forecast_z, height_diagnostics = continuous_agent_height(
                            env.get("height_map", self.height_map), current_xyz=current_xyz,
                            current_heading=current_heading, future_xy=future_xy,
                            agent_lwh=sizes[result_rows], valid_mask=future_valid,
                            static_mask=static_mask, time_step=history_dt,
                            max_bridge_s=self.traffic_cfg.height_bridge_max_s,
                            missing_reference_policy='hold_last', agent_ids=result['ids'],
                            current_speed_mps=current_speed_mps,
                            estimated_fallback_mask=torch.ones(len(result['ids']), dtype=torch.bool),
                            road_lanes=self.road_height_surface)
                        self.emit('publication_height_relaxed', timestamp_us=now,
                                  runtime_check_policy=policy_record(), diagnostics=height_diagnostics)
                    env["env"]["height_diagnostics"] = height_diagnostics
                prepared_forecast = {}
                for i, key in enumerate(result["ids"]):
                    row = ids.index(key)
                    xy = torch.tensor(result["positions"][i], dtype=torch.float32)
                    if self.traffic_cfg.height_continuity:
                        z = forecast_z[i]
                    else:
                        z = agent_center_z_from_nearest_lanelines(
                            env["map"], xy, agent_lwh=sizes[row], fallback_z=xyz[row, -1, 2]
                        )
                    positions = torch.cat([xy, z[:, None]], dim=-1).numpy()
                    h = np.asarray(result["yaws"][i])
                    quaternion = np.zeros((horizon, 4), np.float32)
                    quaternion[:, 2], quaternion[:, 3] = np.sin(h / 2), np.cos(h / 2)
                    prepared_forecast[key] = Trajectory(
                        (now + np.arange(1, horizon+1) * 100000).astype(np.uint64),
                        positions,
                        quaternion,
                    )
                result["runtime_check_policy"] = policy_record()
        except Exception:
            if result.get('preparation_token'):
                worker_call('/abort',dict(session_id=self.session.session_uuid,
                                         preparation_token=result['preparation_token']))
            raise
        if payload.get('execution_contract') is not None:
            accepted = worker_call('/commit', dict(session_id=self.session.session_uuid,
                                                   preparation_token=result['preparation_token'],
                                                   runtime_check_policy=result['runtime_check_policy'],
                                                   **({'candidate_id': result['candidate_id']} if self.motion_backend == "drift_a_traffic" else {})))
            if accepted.get('status') != 'committed':
                raise RuntimeError('Worker did not commit accepted traffic publication')
            self.dynamic_admission.commit(eligible, now, result['valid_until_us'])
            self.task['controlled_ids'] = list(self.dynamic_admission.predict_ids)
            self.forecast_contract = result['execution_contract']
            for event in self.dynamic_admission.events:
                self.emit('traffic_admission', admission_event=event)
            self.dynamic_admission.events.clear()
            self.emit('execution_certificate_published', timestamp_us=now,
                      execution_contract=self.forecast_contract, actor_ids=eligible,
                      admission_attempt=attempt, prediction_steps=self.forecast_contract['prediction_steps'], execution_steps=horizon,
                      backend=self.motion_backend, candidate_id=result.get('candidate_id'),
                      runtime_check_policy=result['runtime_check_policy'])
        self.forecast = prepared_forecast
        self.forecast_anchor = now
        self.emit(
            "replan",
            timestamp_us=now,
            elapsed_s=time.perf_counter() - start,
            controlled_ids=self.task["controlled_ids"],
            predicted_ids=sorted(self.forecast),
            replayed_ids=[
                key for key in self.task["controlled_ids"] if key not in self.forecast
            ],
            history_source="committed_runtime_AABB_states",
            backend=self.motion_backend,
            ego_future_source="estimated_centerline_current_motion",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-url", default="")
    args = parser.parse_args()
    loaded = OmegaConf.load(args.config)
    loaded.pop("hydra", None)
    cfg = resolve_traffic_server_config(loaded)
    servicer = DriftATrafficService(
        cfg,
        json.loads(args.task.read_text()),
        args.output,
        args.worker_url,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    traffic_pb2_grpc.add_TrafficServiceServicer_to_server(servicer, server)
    server.add_insecure_port("127.0.0.1:" + str(cfg.server.port))
    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    main()
