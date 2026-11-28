"""Write the frozen comparison protocol into wizard-resolved run files."""

import argparse
import copy
import json
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--task", type=Path, required=True)
args = parser.parse_args()
task = json.loads(args.task.read_text())

from gt_resolved_config import apply_gt_resolved
apply_gt_resolved(args.run, task)
runtime_path = args.run / "generated-user-config-0.yaml"
runtime = yaml.safe_load(runtime_path.read_text())
expected_scene_id = task.get("scene_id")
if not isinstance(expected_scene_id, str) or not expected_scene_id.strip():
    raise ValueError("The task must define one nonempty scene_id")
selected_scenes = runtime.get("scenes")
if (not isinstance(selected_scenes, list) or len(selected_scenes) != 1
        or not isinstance(selected_scenes[0], dict)
        or selected_scenes[0].get("scene_id") != expected_scene_id):
    raise ValueError(
        f"Expected exactly the task scene {expected_scene_id!r}; "
        f"wizard selected {selected_scenes!r}. Refusing to launch other scenes."
    )
runtime["simulation_config"].update(
    n_sim_steps=task["n_sim_steps"],
    traffic_actual_state_feedback=True,
    min_traffic_duration_us=0,
    control_timestep_us=task["control_timestep_us"],
    force_gt_duration_us=task["warmup_us"],
    render_start_timestamp_us=task["render_start_us"],
    first_ego_collision_termination=True,
)
runtime["scenes"][0]["random_seed"] = task["seed"]
if task.get("source_overlap_cleanup", False):
    import hashlib
    manifest = Path(task["source_cleanup_manifest"])
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != task["source_cleanup_sha256"]:
        raise ValueError("Source cleanup manifest changed after freezing")
    cleanup = json.loads(manifest.read_text())
    if cleanup["scene_uuid"] != task["scene_uuid"] or cleanup["excluded_ids"] != task["excluded_traffic_object_ids"]:
        raise ValueError("Cleanup IDs differ between traffic and runtime")
    if cleanup["excluded_without_separate_render_track"]:
        raise ValueError("Scene cleanup cannot remove fused static imagery: " + str(cleanup["excluded_without_separate_render_track"]))
    runtime["simulation_config"]["excluded_traffic_object_ids"] = cleanup["excluded_ids"]
    # Warm-up images from the original scene must not be reused after cleanup.
    runtime["simulation_config"]["force_gt_frame_cache"]["enabled"] = False
if task.get("six_camera_rendering", False) and not task.get('gt_resolved_config'):
    native = runtime["simulation_config"]["cameras"]
    driver = yaml.safe_load((args.run / "driver-config.yaml").read_text())
    model = task.get('ego_model', 'alpamayo_r1')
    expected_inputs = {
        'alpamayo_r1': ['camera_cross_left_120fov', 'camera_front_wide_120fov',
                        'camera_cross_right_120fov', 'camera_front_tele_30fov'],
        'transfuser': ['camera_cross_left_120fov', 'camera_front_wide_120fov',
                      'camera_cross_right_120fov', 'camera_rear_left_70fov'],
        'vavam': ['camera_front_wide_120fov'],
    }[model]
    assert driver['inference']['use_cameras'] == expected_inputs
    assert set(c['logical_id'] for c in native) == set(expected_inputs)
    # Match the existing experiment's 0.1 s observation/control grid, while
    # retaining each model's native camera identities, resolution and history.
    runtime['simulation_config']['control_timestep_us'] = 100000
    for camera in native:
        camera['frame_interval_us'] = 100000
    for name in ['camera_front_wide_120fov', 'camera_front_tele_30fov',
                 'camera_cross_left_120fov', 'camera_cross_right_120fov',
                 'camera_rear_left_70fov', 'camera_rear_right_70fov']:
        if name not in expected_inputs:
            observer = copy.deepcopy(native[0])
            observer.update(logical_id=name, observer_only=True)
            native.append(observer)
runtime_path.write_text(yaml.safe_dump(runtime, sort_keys=False))
traffic_path = args.run / "trafficsim-config.yaml"
traffic = yaml.safe_load(traffic_path.read_text())
network = yaml.safe_load((args.run / "generated-network-config.yaml").read_text())
traffic["server"]["port"] = int(
    network["trafficsim"]["endpoints"][0]["address"].rsplit(":", 1)[1]
)
traffic_block = traffic["traffic"]
from runtime_check_policy import mode as runtime_check_mode, DEFAULT_FORMAL_POLICY
traffic_block['extra_runtime_checks'] = runtime_check_mode(task.get('extra_runtime_checks', DEFAULT_FORMAL_POLICY))
traffic_block["loader"]["usdz_folder"] = "/mnt/nre-data"
# Drift-A forecasts are planar (x, y, yaw).  Reconstructing z by
# independently choosing the nearest lane line at every future point can jump
# to another road layer on ramps and crossings.  Keep continuity enabled by
# default for new runs; a task may explicitly opt out for a documented legacy
# compatibility experiment.
traffic_block["height_continuity"] = task.get("traffic_height_continuity", True)
traffic_block["height_bridge_max_s"] = task.get("traffic_height_bridge_max_s", 0.0)
traffic_block["height_missing_reference_policy"] = task.get("traffic_height_missing_reference_policy", "error")
traffic_path.write_text(yaml.safe_dump(traffic, sort_keys=False))
(args.run / "task.json").write_text(
    json.dumps(task, indent=2)
)
