#!/usr/bin/env python3
"""CPU-only BEV export for one task in an existing VAST simulation run.

The package intentionally consumes an existing ASL rollout. It never starts a
simulator or model. Paths are supplied through the rendered manifest and the
environment variables documented in README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
TOOLS = PACKAGE / "vendor/bev"
EVAL_SOURCE = PACKAGE / "vendor/evaluation_source"
MEDIA_SOURCE = PACKAGE / "vendor/media_source"
sys.path[:0] = [str(TOOLS), str(EVAL_SOURCE), str(MEDIA_SOURCE)]

import export_media  # noqa: E402


ROLE_COLORS = {
    "ego": "#6979AC",
    "generated_background": "#715F9D",
    "replay_background": "#A7A9AE",
}


def read(path: Path):
    return json.loads(Path(path).read_text())


def digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selected_status(case: Path):
    candidates = []
    for path in case.glob("attempt_*_status.json"):
        try:
            record = read(path)
            job = int(path.stem.removeprefix("attempt_").removesuffix("_status"))
        except (ValueError, OSError, json.JSONDecodeError):
            continue
        run = Path(record.get("run", ""))
        if record.get("returncode") == 0 and run.is_dir():
            candidates.append((job, path, record))
    if not candidates:
        raise FileNotFoundError(f"No successful attempt status in {case}")
    return max(candidates, key=lambda item: item[0])


def classify_roles(data: dict) -> None:
    for actor in data.get("actors", []):
        actor_id = str(actor.get("id"))
        if actor_id == "EGO":
            role = "ego"
        elif actor.get("prior_execution_intervals_us"):
            role = "generated_background"
        else:
            role = "replay_background"
        actor["role"] = role
        actor["role_color"] = ROLE_COLORS[role]
    data["meta"].update(
        traffic_model_label="VAST-Sim",
        background_policy="Interactive flow prior for admitted vehicles and source replay for other actors",
        role_coloring="Ego blue; model-controlled background purple; source replay grey",
        role_mapping=ROLE_COLORS,
        visualization_source="shared BEV renderer and frozen paper theme",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--map-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.manifest)
    task = manifest["tasks"][args.index]
    _, status_path, status = selected_status(Path(task["case_dir"]))
    run = Path(status["run"])
    asls = sorted(run.glob("rollouts/*/*/rollout.asl"))
    if len(asls) != 1:
        raise ValueError(f"Expected one successful ASL in {run}, found {len(asls)}")
    asl = asls[0]
    out = args.output_root / task["scene_uuid"]
    out.mkdir(parents=True, exist_ok=True)
    prepared_root = Path(task["bootstrap_input"]).parents[1]
    data = export_media.build_bev_data(task, run, asl, out, args.map_root, prepared_root)
    classify_roles(data)
    (out / "actual_bev_data.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    bev = export_media.render_bev(data, out, MEDIA_SOURCE / "bev_paper_theme.json")
    entry = {
        "schema": "drift_a_consistent_bev_media_v1",
        "status": "complete",
        "scene_uuid": task["scene_uuid"],
        "run_dir": str(run),
        "selected_attempt_status": str(status_path),
        "asl": str(asl),
        "asl_sha256": digest(asl),
        "no_new_simulation_or_rendering": True,
        "ego_model": task.get("ego_model"),
        "ego_model_display": task.get("model_display","Alpamayo-R1"),
        "renderer": task.get("renderer_backend","nurec"),
        "motion_backend": task["traffic_backend"],
        "background_policy": data["meta"]["background_policy"],
        "role_mapping": ROLE_COLORS,
        "bev": bev,
        "actual_start_us": int(data["meta"]["start_us"]),
        "actual_end_us": int(data["meta"]["end_us"]),
    }
    if os.environ.get("FORMAL_VIDEO_ROOT"):
        entry["cameras_reused_from"] = str(Path(os.environ["FORMAL_VIDEO_ROOT"]) / task["scene_uuid"])
    (out / "media_index.json").write_text(
        json.dumps(entry, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"scene_uuid": task["scene_uuid"], "status": "complete", "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
