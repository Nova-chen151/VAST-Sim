#!/usr/bin/env python3
"""Run one frozen scene using the assigned bundle GPU roles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PACKAGE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    if manifest["result_root"] != str(root):
        raise ValueError("Manifest result_root must equal its parent directory")
    driver_path = Path(manifest["driver_sources"])
    if hashlib.sha256(driver_path.read_bytes()).hexdigest() != manifest["driver_sources_sha256"]:
        raise ValueError("Driver source manifest failed its SHA256 check")
    task, = manifest["tasks"]
    records = json.loads(driver_path.read_text())["records"]
    record, = [r for r in records if r["scene_uuid"] == task["scene_uuid"] and r["model"] == task["ego_model"]]
    for key in ("GT_EGO_DRIVER_SOURCE", "GT_EGO_SUPPORT_ROOT"):
        if not Path(record["environment"][key]).is_dir():
            raise FileNotFoundError(record["environment"][key])
    env = dict(os.environ, DRIFT_A_TRAFFIC_ROOT=str(PACKAGE), BENCH_CAMPAIGN_ROOT=str(root),
               GT_EGO_SOURCES_MANIFEST=str(driver_path), NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    command = [sys.executable, str(PACKAGE / "../../third_party/alpasim/experiments/drift_a_traffic/launch.py"),
               "--manifest", str(manifest_path), "--mode", "drift_a_traffic"]
    if args.check_only:
        return subprocess.run([*command, "--check-only"], env=env).returncode
    job = env["SLURM_JOB_ID"]
    gpu = env.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu:
        raise ValueError("No assigned GPU")
    version = subprocess.check_output(["nvidia-smi", "--id=" + gpu.split(",")[0], "--query-gpu=driver_version",
                                       "--format=csv,noheader"], text=True).strip()
    if version == "550.54.14":
        env["ALPASIM_NRE_BUNDLED_COMPAT"] = "1"
    env.setdefault("DRIVER_CUDA_VISIBLE_DEVICES", gpu)
    env.update({k: v for k, v in record["environment"].items()
                if k in {"GT_EGO_DRIVER_SOURCE", "GT_EGO_SUPPORT_ROOT", "GT_NATIVE_PYTHON_OVERRIDE"}})
    stage = root / "state" / f"0-{job}.json"
    state = dict(job_id=job, scene_uuid=task["scene_uuid"], started=time.time(), state="running")
    stage.write_text(json.dumps(state, indent=2) + "\n")
    with stage.with_suffix(".log").open("x") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    state.update(state="finished", returncode=result.returncode, finished=time.time())
    stage.write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state))
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
