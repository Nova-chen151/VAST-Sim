#!/usr/bin/env python3
"""CPU-only BEV export from actual VAST-Sim ASL logs.

No model, simulator or rendering service is invoked. All vehicle ribbons use
subsequent *executed* ASL states, never proposals or recorded human trajectories.
The shared paper Renderer supplies drawing only; this entry owns provenance.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import traceback

SUITE = Path(__file__).resolve().parents[3]
CAMERA = "camera_front_wide_120fov"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def choose_run(task, runs_root, explicit):
    if task["scene_uuid"] in explicit:
        return explicit[task["scene_uuid"]]
    if task.get("run_dir"):
        return Path(task["run_dir"])
    matches = []
    for path in runs_root.rglob("task.json") if runs_root.exists() else []:
        record = json.loads(path.read_text())
        if record.get("scene_uuid") == task["scene_uuid"]:
            matches.append(path.parent)
    if len(matches) != 1:
        raise ValueError(f"Expected one exact task run, found {len(matches)}: {matches}; use --run UUID=PATH")
    return matches[0]


def actor_metadata(asl):
    from alpasim_grpc.v0.logging_pb2 import LogEntry
    with asl.open("rb") as stream:
        while header := stream.read(4):
            if len(header) != 4:
                raise ValueError("Truncated ASL record header")
            size = struct.unpack(">L", header)[0]
            payload = stream.read(size)
            if len(payload) != size:
                raise ValueError("Truncated ASL record")
            message = LogEntry.FromString(payload)
            if message.WhichOneof("log_entry") == "rollout_metadata":
                return {str(a.actor_id): {"dimensions_lw": [float(a.aabb.size_x), float(a.aabb.size_y)],
                                        "category": a.actor_label}
                        for a in message.rollout_metadata.actor_definitions.actor_aabb}
    return {}


def interpolation_gap_us(task):
    """Bracket rendered states on the configured clock, without bridging missed ticks."""
    step = int(task["control_timestep_us"])
    if step <= 0:
        raise ValueError("Expected a positive execution timestep")
    return (3 * step) // 2 + 1


def control_intervals(control_times, observed_times, task):
    """Group audited control outputs only when their states were committed."""
    step = int(task["control_timestep_us"])
    if step <= 0:
        raise ValueError("Expected a positive execution timestep")
    observed = set(observed_times)
    times = sorted(set(control_times) & observed)
    intervals = []
    for timestamp in times:
        # Match the execution clock, not the 10 Hz video clock. One missing
        # control tick must still split the interval; allow only 1 us rounding.
        if intervals and timestamp - intervals[-1][1] <= step + 1:
            intervals[-1][1] = timestamp
        else:
            intervals.append([timestamp, timestamp])
    return intervals


def build_bev_data(task, run, asl, out, map_root, prepared_root):
    import numpy as np
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
    from worldengine_pdms_star import _read_log, _task_extent, _load_termination, _executed_frames
    from scene_walkways import pedestrian_regions
    from dac_road_surface import load_cache

    frames, session_extents = _read_log(asl)
    termination = _load_termination(run)
    frames, execution_evidence = _executed_frames(frames, termination, task)
    metadata = actor_metadata(asl)
    extents = {key: tuple(item["dimensions_lw"]) for key, item in metadata.items()}
    extent_sources = {key: "ASL rollout_metadata.actor_definitions.actor_aabb" for key in extents}
    for key, value in session_extents.items():
        if key not in extents:
            extents[key] = value
            extent_sources[key] = "ASL traffic_session_request"
    previous = set(extents)
    error = _task_extent(task, extents)
    if error:
        raise ValueError(error)
    for key in set(extents) - previous:
        extent_sources[key] = "same-scene task bootstrap/USDZ dimensions"
    timestamps = sorted(t for t, frame in frames.items() if "EGO" in frame)
    if not timestamps:
        raise ValueError("No committed EGO states in ASL")
    start = max(int(task["render_start_us"]), timestamps[0])
    end = min(int(task["observation_end_us"]), timestamps[-1])
    if end < start:
        raise ValueError("ASL ends before requested render start")
    actors = []
    for key in sorted({key for t, frame in frames.items() if t <= end for key in frame}):
        if key not in extents or not np.isfinite(extents[key]).all() or min(extents[key]) <= 0:
            raise ValueError(f"Missing/invalid true actor dimensions: {key}")
        times = sorted(t for t, frame in frames.items() if key in frame and t <= end)
        states = np.asarray([frames[t][key] for t in times], dtype=float)
        if not np.isfinite(states).all():
            raise ValueError(f"Nonfinite actual state: {key}")
        actors.append(dict(id=key, role="ego" if key == "EGO" else "background",
                           category=metadata.get(key, {}).get("category"),
                           dimensions_lw=list(extents[key]), dimensions_source=extent_sources[key],
                           timestamps_us=times, states=states.tolist(),
                           max_interpolation_gap_us=interpolation_gap_us(task)))
    cache_path = map_root / f"{task['scene_uuid']}.json.gz"
    cache = load_cache(cache_path)
    if cache["scene_uuid"] != task["scene_uuid"]:
        raise ValueError("Map cache UUID mismatch")
    road = (shape(cache["coverage_geometry"]) if "coverage_geometry" in cache
            else unary_union([shape(item["geometry"]) for item in cache["drivable"]]))
    portable_path = prepared_root / task["scene_uuid"] / "map_portable.json.gz"
    with gzip.open(portable_path, "rt") as stream:
        portable = json.load(stream)
    if portable.get("units") != "world_metres" or task["scene_uuid"] not in portable.get("map_id", ""):
        raise ValueError("Portable map scene/units mismatch")
    supported = {str(row["id"]) for row in cache["lanes"]}
    centerlines = [dict(id=str(lane["id"]), xy=[p[:2] for p in lane["center"]])
                  for lane in portable["lanes"] if str(lane["id"]) in supported]
    walkways, walkway_status = pedestrian_regions(task["usdz_path"])
    backend = task['traffic_backend']
    label = 'VAST-Sim'
    data = dict(schema="actual_drift_a_traffic_bev_v1",
                meta=dict(scene_uuid=task["scene_uuid"], model_display=task.get("model_display", task.get("model", task.get("ego_model", "unknown"))),
                          start_us=start, end_us=end, takeover_us=int(task["observation_start_us"]),
                          requested_render_start_us=int(task["render_start_us"]),
                          missing_initial_state_duration_s=(start-int(task["render_start_us"]))/1e6,
                          coordinates="actual ASL world AABB centre XY metres and yaw radians; no extra rig offset",
                          background_policy=f"{label} actual execution; other actors follow the replay policy",
                          traffic_model_label=label,
                          future_policy="2-second subsequent actual ASL states for every visible actor; no prediction or extrapolation",
                          role_coloring=f"ego blue; actually {label}-controlled purple; GT replay grey",
                          run_dir=str(run), asl_path=str(asl), asl_sha256=digest(asl),
                          termination=termination, execution_evidence=execution_evidence),
                actors=actors, plans=[], maps=dict(road_surface=mapping(road), centerlines=centerlines,
                    walkways=walkways, metadata=dict(cache_path=str(cache_path), cache_sha256=digest(cache_path),
                    cache_schema=cache.get("schema"), portable_path=str(portable_path),
                    portable_sha256=digest(portable_path), pedestrian_regions=walkway_status,
                    geometry_changed=False, holes_hidden_only_in_presentation=True)))
    audits=list(run.parent.glob('traffic_*/traffic_audit.jsonl'))+list(run.glob('**/traffic_audit.jsonl'))
    # launch saves traffic audit alongside rollout under the attempt service dir.
    if not audits:
        audits=list(run.parent.glob('*traffic*/traffic_audit.jsonl'))
    audits=list(dict.fromkeys(p.resolve() for p in audits))
    # Never infer control from the initial roster or a prepared prediction.
    controls={}
    for path in audits:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row.get('event') in {'drift_a_control_output'} and row.get('controller')==backend and start<=row['timestamp_us']<=end:
                controls.setdefault(str(row['id']),set()).add(int(row['timestamp_us']))
    data['meta']['prior_output_audit_present'] = bool(controls)
    # A GT-only/technical prefix remains viewable but is explicitly not model-controlled traffic.
    for actor in actors:
        actor['prior_execution_intervals_us'] = control_intervals(
            controls.get(actor['id'], set()), actor['timestamps_us'], task)
    data['meta']['control_audit_paths']=[str(p) for p in audits]
    save(out / "actual_bev_data.json", data)
    return data


def render_bev(data, out, theme_path):
    import numpy as np
    from PIL import Image
    import matplotlib.pyplot as plt
    import imageio_ffmpeg
    from traffic_bev_video import Renderer, camera_path, ffmpeg_executable

    theme = json.loads(theme_path.read_text())
    theme.update(future_seconds=2.0, show_road_holes=False)
    renderer = Renderer(data, theme)
    duration = renderer.end_us - renderer.start_us
    fps = float(theme["fps"])
    count = max(1, int(math.ceil(duration / (1e6 / fps))))
    if duration > 0:
        count = max(2, count)
    times = [renderer.start_us + round(i*1e6/fps) for i in range(count)]
    times[-1] = renderer.end_us  # Always retain the actual terminal state.
    states = [renderer.ego.at(t) for t in times]
    if any(state is None for state in states):
        raise ValueError("EGO observation gap: do not invent missing motion")
    centers = camera_path(renderer.transform(np.asarray(states)[:, :2]), 1/fps,
                          theme["camera_smoothing_seconds"])
    centers[:, 1] += theme["lookahead_m"]
    output = out / "BEV.mp4"
    temporary = out / "BEV.partial.mp4"
    process = None
    records = []
    try:
        if len(times) > 1:
            command = [ffmpeg_executable(), "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{theme['width_px']}x{theme['height_px']}", "-r", str(fps), "-i", "-", "-an",
                       "-c:v", "libx264", "-preset", "medium", "-crf", str(theme["video_crf"]),
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2", str(temporary)]
            with (out / "bev_encoding.log").open("w") as errorlog:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errorlog)
                for i, (timestamp, center) in enumerate(zip(times, centers)):
                    pixels, record = renderer.draw(timestamp, center)
                    record["future_source"] = "future_actual_ASL_execution"
                    for item in record["background_futures"]:
                        item["source"] = "future_actual_ASL_execution"
                    record["frame_index"] = i
                    records.append(record)
                    process.stdin.write(pixels.tobytes())
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("BEV ffmpeg failed; see bev_encoding.log")
            temporary.replace(output)
            reader = imageio_ffmpeg.read_frames(str(output), pix_fmt="rgb24")
            metadata = next(reader)
            decoded = sum(1 for _ in reader)
            if decoded != len(times):
                raise ValueError(f"BEV decode count mismatch: {decoded} != {len(times)}")
        else:
            pixels, record = renderer.draw(times[0], centers[0])
            record["future_source"] = "future_actual_ASL_execution"
            for item in record["background_futures"]:
                item["source"] = "future_actual_ASL_execution"
            records.append(record)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        plt.close(renderer.fig)
    info = dict(status="ok" if len(times) > 1 else "single_frame_only", frame_count=len(times),
                source_start_us=times[0], source_end_us=times[-1], source_duration_s=duration/1e6,
                encoded_duration_s=len(times)/fps if len(times) > 1 else None, fps=fps,
                terminal_frame_included=True, video=str(output) if len(times) > 1 else None,
                video_sha256=digest(output) if len(times) > 1 else None,
                annotations=[], effective_theme=theme,
                drawing_module_sha256=digest(Path(sys.modules["traffic_bev_video"].__file__)),
                interpolation="bracketed adjacent actual states only; per-track limit is 1.5 configured control ticks",
                ego_max_interpolation_gap_us=renderer.ego.max_gap,
                endpoint_display_quantization_s=(len(times)/fps-duration/1e6) if len(times) > 1 else None,
                frame_records=records)
    save(out / "bev_index.json", info)
    return {k: v for k, v in info.items() if k not in {"frame_records", "effective_theme"}}
