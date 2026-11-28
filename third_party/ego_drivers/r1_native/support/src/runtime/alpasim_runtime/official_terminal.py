"""Per-frame terminal decisions using the installed official AlpaSim scorer.

No aggregation modifiers or at-fault classification participate in stopping.
The raw rectangular contact diagnostic lives separately in terminal_geometry.
"""

from dataclasses import dataclass

import numpy as np
from alpasim_grpc.v0.logging_pb2 import RolloutMetadata
from alpasim_utils import geometry
from eval.data import ScenarioEvalInput, SimulationResult
from eval.schema import EvalConfig
from eval.scorers.collision import CollisionScorer

TERMINAL_CONDITION_VERSION = "official_alpasim_collision_any_v1_20261026"


def terminal_condition_metadata(eval_config: EvalConfig) -> dict:
    """Require the effective evaluator geometry; never substitute defaults."""
    try:
        vehicle = eval_config.vehicle
        shrink = float(vehicle.vehicle_shrink_factor)
        roundness = float(vehicle.vehicle_corner_roundness)
    except Exception as exc:
        raise ValueError(
            "Official collision termination requires resolved EvalConfig.vehicle "
            "vehicle_shrink_factor and vehicle_corner_roundness"
        ) from exc
    if not np.isfinite([shrink, roundness]).all() or not (
        0.0 <= shrink <= 1.0 and 0.0 <= roundness <= 1.0
    ):
        raise ValueError("Official collision termination geometry values must be in [0, 1]")
    return {
        "version": TERMINAL_CONDITION_VERSION,
        "metric": "collision_any",
        "scope": "official_per_frame_before_aggregation",
        "scorer": "eval.scorers.collision.CollisionScorer",
        "geometry": "eval.data.SimulationResult.from_scenario_input",
        "vehicle_shrink_factor": shrink,
        "vehicle_corner_roundness": roundness,
        "predicate": "intersects",
    }


def official_frame_result(frame: dict, eval_config: EvalConfig) -> SimulationResult:
    """Feed the committed AABB-center poses through the official input factory."""
    terminal_condition_metadata(eval_config)
    timestamps = np.array([frame["timestamp_us"]], dtype=np.uint64)
    trajectories = {}
    for actor_id, actor in frame["actors"].items():
        trajectory = geometry.Trajectory(
            timestamps,
            np.array([[actor["x"], actor["y"], actor["z"]]], dtype=np.float32),
            np.array([actor["quaternion_xyzw"]], dtype=np.float32),
        )
        trajectories[actor_id] = (
            trajectory, (*actor["extent"], actor["height"])
        )
    ego_trajectory, ego_dims = trajectories["EGO"]
    identity = geometry.Pose(
        np.zeros(3, dtype=np.float32),
        np.array([0., 0., 0., 1.], dtype=np.float32),
    )
    scenario_input = ScenarioEvalInput(
        session_metadata=RolloutMetadata.SessionMetadata(),
        run_uuid="online_terminal",
        run_name="online_terminal",
        ego_coords_rig_to_aabb_center=identity,
        ego_aabb_x_m=ego_dims[0],
        ego_aabb_y_m=ego_dims[1],
        ego_aabb_z_m=ego_dims[2],
        actor_trajectories=trajectories,
        ego_recorded_ground_truth_trajectory=ego_trajectory,
    )
    return SimulationResult.from_scenario_input(scenario_input, eval_config)


@dataclass(frozen=True)
class OfficialFrameCollision:
    collision_any: bool
    contacts: list[dict]
    metrics: dict[str, bool]


def official_frame_collision(frame: dict, eval_config: EvalConfig) -> OfficialFrameCollision:
    """Use CollisionScorer's actual collision_any; polygons only add evidence."""
    result = official_frame_result(frame, eval_config)
    scored = CollisionScorer(eval_config).calculate(result)
    metrics = {}
    for metric in scored:
        if len(metric.values) != 1 or len(metric.valid) != 1 or not metric.valid[0]:
            raise RuntimeError("Official collision scorer returned an invalid frame metric")
        metrics[metric.name] = bool(metric.values[0])
    if "collision_any" not in metrics:
        raise RuntimeError("Official collision scorer did not return collision_any")

    polygons = result.actor_polygons.get_polygons_at_time(frame["timestamp_us"])
    ego = polygons.get_polygon_for_agent("EGO")
    front = polygons.get_front_bumper_line_for_agent("EGO")
    rear = polygons.get_rear_bumper_line_for_agent("EGO")
    hits = []
    for idx in polygons.str_tree.query(ego, predicate="intersects"):
        actor_id = polygons.get_agent_for_idx(idx)
        if actor_id == "EGO":
            continue
        other = polygons.bbox_polygons[idx]
        overlap = ego.intersection(other)
        hits.append({
            "object_id": actor_id,
            "ego_contact_side": (
                "FRONT" if other.intersects(front) else
                "REAR" if other.intersects(rear) else "SIDE"
            ),
            "intersection_area_m2": float(overlap.area),
            "contact_position_world": list(overlap.centroid.coords)[0],
            "geometry": TERMINAL_CONDITION_VERSION,
        })
    hits.sort(key=lambda contact: contact["object_id"])
    if bool(hits) != metrics["collision_any"]:
        raise RuntimeError("Official collision_any and official polygon contacts disagree")
    return OfficialFrameCollision(metrics["collision_any"], hits, metrics)
