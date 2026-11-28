#!/usr/bin/env python3
"""Generate joint background trajectories from a time-aligned observation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task, = json.loads(args.manifest.read_text())["tasks"]
    payload = json.loads(args.observation.read_text())
    if payload["scene_id"] != task["scene_id"]:
        parser.error("Observation belongs to a different scene")
    requested = payload["predict_ids"]
    if not requested or requested[0] != "EGO" or len(set(requested)) != len(requested):
        parser.error("Expected EGO followed by unique background IDs")
    runtime = Path(task["prior"]["source_root"])
    sys.path[:0] = [str(ROOT / "../../third_party/alpasim/experiments/drift_a_traffic"), str(runtime)]
    from execution_contract import DT_US
    from interactive_flow_prior import generate_joint_trajectories, load_interactive_flow_prior, scene_seed
    from native_inputs import native_map, observed_scene

    anchor = int(payload["history_end_us"])
    elapsed, remainder = divmod(anchor - task["observation_start_us"], DT_US)
    if elapsed < 0 or remainder:
        parser.error("Observation anchor is outside the scene's sampling grid")
    cache, _ = native_map(Path(task["bootstrap_input"]).parent, task["usdz_path"])
    scene, ids, _ = observed_scene(payload, cache)
    model, prior = load_interactive_flow_prior(task["prior"])
    seed = scene_seed(task["scene_id"], elapsed)
    positions, headings = generate_joint_trajectories(model, scene, seed)
    rows = [ids.index(actor) for actor in requested[1:]]
    output = {
        "scene_id": task["scene_id"], "seed": seed, "agent_ids": requested[1:],
        "timestamps_us": [anchor + i * DT_US for i in range(1, positions.shape[1] + 1)],
        "world_xy_m": positions[rows].tolist(), "world_yaw_rad": headings[rows].tolist(),
        "model": prior,
    }
    with args.output.open("x") as stream:
        json.dump(output, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
