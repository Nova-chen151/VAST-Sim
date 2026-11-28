# SPDX-License-Identifier: Apache-2.0
"""Launch one frozen VAST-Sim closed-loop rollout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from runtime_check_policy import mode


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=["drift_a_traffic"], required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.resolve().parent
    config = root / "config" / manifest["protocol"] / "windows_and_actors.json"
    if digest(config) != config.with_suffix(".sha256").read_text().strip():
        raise ValueError("Frozen task configuration failed its SHA256 check")
    task, = json.loads(config.read_text())
    if manifest["tasks"] != [task]:
        raise ValueError("Frozen task differs from the manifest")
    case = Path(task["case_dir"])
    if case.resolve().parent != root / "runs":
        raise ValueError("Case directory must be inside the campaign runs directory")
    settings = task["prior"]
    if (manifest["protocol"] != "drift_a_traffic"
            or task["traffic_backend"] != "drift_a_traffic"
            or (task["warmup_us"], task["control_timestep_us"]) !=
               {"nurec":(3000000,100000), "omnidreams":(3099969,266664)}.get(task.get("renderer_backend","nurec"))
            or task["first_ego_collision_termination"] is not True
            or settings["anchor_us"] != task["observation_start_us"]
            or settings["scene_id"] != task["scene_id"]):
        raise ValueError("Unexpected Drift-A Traffic rollout configuration")
    bootstrap = Path(task["bootstrap_input"])
    for path in (Path(task["usdz_path"]), bootstrap, *(bootstrap.parent / filename for filename in
                 ("map_portable.json.gz", "preflight.json", "crosswalk_source.json"))):
        if not path.is_file():
            raise FileNotFoundError(path)
    if digest(bootstrap) != task["bootstrap_sha256"]:
        raise ValueError("Bootstrap failed its SHA256 check")
    for item in task["gt_resolved_config"]["files"].values():
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen ego configuration failed its SHA256 check: " + item["path"])
    if extra := task.get("gt_extra_service_config"):
        if digest(Path(extra["path"])) != extra["sha256"]:
            raise ValueError("Frozen external ego configuration failed its SHA256 check")
    for key in ("checkpoint", "map_tokens"):
        if digest(Path(settings[key])) != settings[f"{key}_sha256"]:
            raise ValueError(f"Drift-A {key} failed its SHA256 check")
    if not os.access(settings["python"], os.X_OK):
        raise ValueError("Drift-A interpreter is not executable")
    if args.check_only:
        print(json.dumps(dict(checked=True, scene_uuid=task["scene_uuid"], traffic_backend=task["traffic_backend"])))
        return 0

    scripts = Path(__file__).resolve().parent
    source_root = scripts.parents[1] / "src"
    job = os.environ["SLURM_JOB_ID"]
    case.mkdir(parents=True, exist_ok=True)
    run = case / f"attempt_{job}"
    task_path = case / f"task_{job}.json"
    task_path.write_text(json.dumps(task, indent=2) + "\n")
    env = dict(os.environ, ALPASIM_ENABLE_VALIDATION="1", ALPASIM_MONITOR_GPU="1",
               BENCH_CAMPAIGN_ROOT=str(root), NUREC_TASK=str(task_path),
               NUREC_SEED=str(task["seed"]), SCENE_UUID=task["scene_uuid"],
               SCENE_DIR=str(Path(task["usdz_path"]).parent), SCENE_USDZ=task["usdz_path"],
               ALPASIM_SCENE_DURATION_US=str(task["duration_us"]), N_SIM_STEPS=str(task["n_sim_steps"]),
               NUREC_RUNTIME_SOURCE=str(source_root / "runtime/alpasim_runtime"),
               NUREC_EVAL_SOURCE=str(source_root / "eval/src/eval"),
               NUREC_TRAFFICSIM_SOURCE=str(source_root / "trafficsim/alpasim_trafficsim"),
               NUREC_SIX_CAMERAS="1" if task["six_camera_rendering"] else "0",
               VAST_RENDERER=task.get("renderer_backend","nurec"),
               NUREC_GT_RESOLVED_CONFIG="1", NUREC_NATIVE_VIDEO="0", NUREC_EXTRA_RUNTIME_CHECKS=mode(task["extra_runtime_checks"]),
               DRIFT_A_RUNTIME_CONFIG=json.dumps(dict(settings, usdz_path=task["usdz_path"], execution_dt_us=task["control_timestep_us"])),
               DRIFT_A_ROOT=settings["source_root"], DRIFT_A_PYTHON=settings["python"])
    for key in list(env):
        if key.startswith("SLURM_ARRAY_"):
            del env[key]
    started = time.monotonic()
    result = subprocess.run(["bash", str(scripts / "run_one.sh"), task["ego_model"], "full", str(run)], env=env)
    status = dict(returncode=result.returncode, elapsed_s=time.monotonic() - started,
                  run=str(run), task=task, slurm_job_id=job, mode=args.mode,
                  manifest_sha256=digest(args.manifest))
    (case / f"attempt_{job}_status.json").write_text(json.dumps(status, indent=2) + "\n")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
