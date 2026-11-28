# SPDX-License-Identifier: Apache-2.0
"""Render one existing GT rollout as a light, orthographic publication BEV.

This independent visualization consumes bev_paper_data.py's world/bbox-centre
export. It never calls a planner, simulator, renderer service, or scoring code.
All time interpolation is bracketed by recorded valid states. Only the camera
is smoothed. Source trajectories and all existing BEV tools remain unchanged.
"""
import argparse
from bisect import bisect_right
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
from shapely.geometry import shape
from shapely.geometry.polygon import orient


def load_json(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Track:
    def __init__(self, item):
        self.item = item
        self.times = np.asarray(item["timestamps_us"], dtype=np.int64)
        self.states = np.asarray(item["states"], dtype=float)
        if len(self.times) == 0 or self.states.shape != (len(self.times), 3):
            raise ValueError("Expected nonempty timestamps and [x,y,yaw] states")
        if not np.all(np.diff(self.times) > 0) or not np.all(np.isfinite(self.states)):
            raise ValueError("Nonmonotonic or invalid recorded states")
        self.states[:, 2] = np.unwrap(self.states[:, 2])
        steps = np.diff(self.times)
        self.max_gap = int(item.get("max_interpolation_gap_us", 1.51 * np.median(steps) if len(steps) else 0))

    def at(self, timestamp):
        index = int(np.searchsorted(self.times, timestamp, side="right")) - 1
        if index < 0 or timestamp > self.times[-1]:
            return None
        if timestamp == self.times[index]:
            return self.states[index].copy()
        if index + 1 >= len(self.times) or self.times[index + 1] - self.times[index] > self.max_gap:
            return None
        fraction = (timestamp - self.times[index]) / (self.times[index + 1] - self.times[index])
        return self.states[index] * (1.0 - fraction) + self.states[index + 1] * fraction

    def speed(self, timestamp):
        if len(self.times) < 2:
            return None
        index = min(max(int(np.searchsorted(self.times, timestamp, side="right")) - 1, 0), len(self.times) - 2)
        interval = int(self.times[index + 1] - self.times[index])
        if interval > self.max_gap:
            return None
        return float(np.linalg.norm(self.states[index + 1, :2] - self.states[index, :2]) * 1e6 / interval)


def box_corners(state, dimensions):
    x, y, yaw = state
    length, width = dimensions
    corners = np.array([[length, width], [length, -width], [-length, -width], [-length, width]]) * 0.5
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return corners @ rotation.T + [x, y]


def heading_mark(state, length):
    """A longitudinal mark stays inside the body and follows its actual yaw."""
    forward = np.array([math.cos(state[2]), math.sin(state[2])])
    return np.asarray(state[:2]) + np.array([[-0.18], [0.34]]) * length * forward


def camera_path(positions, dt, tau):
    """Smooth the viewport only, retaining fixed yaw and fixed metric scale."""
    result = np.asarray(positions, dtype=float).copy()
    factor = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
    for index in range(1, len(result)):
        result[index] = result[index - 1] + factor * (result[index] - result[index - 1])
    return result


def future_points(track, timestamp, end_us, horizon_s):
    stop = min(int(timestamp + horizon_s * 1e6), int(track.times[-1]), int(end_us))
    start = max(int(timestamp), int(track.times[0]))
    if start >= stop:
        return np.empty((0, 2)), np.empty(0)
    samples = np.unique(np.r_[start, track.times[(track.times > start) & (track.times < stop)], stop])
    points, kept_times = [], []
    for time in samples:
        state = track.at(int(time))
        if state is None:
            break  # Do not draw through an unobserved interval.
        if kept_times and time - kept_times[-1] > track.max_gap:
            break
        points.append(state[:2])
        kept_times.append(int(time))
    return np.asarray(points).reshape(-1, 2), np.asarray(kept_times, dtype=np.int64)


def ribbon_rectangles(points, timestamps, width, timestamp, horizon_s, segment_m):
    """Metric rectangles rotate along local tangents; width is never a pixel size."""
    rectangles, delays = [], []
    for start, end, t0, t1 in zip(points[:-1], points[1:], timestamps[:-1], timestamps[1:]):
        length = float(np.linalg.norm(end - start))
        if length <= 1e-6:
            continue
        pieces = max(1, int(math.ceil(length / segment_m)))
        tangent = (end - start) / length
        normal = np.array([-tangent[1], tangent[0]]) * width / 2
        for part in range(pieces):
            a = start + (end - start) * part / pieces
            b = start + (end - start) * (part + 1) / pieces
            # A subpixel longitudinal overlap removes raster cracks without
            # widening or moving the path. Geometry remains rectangular.
            overlap = min(0.01, length / pieces * 0.05)
            a = a - tangent * overlap
            b = b + tangent * overlap
            rectangles.append(np.array([a + normal, b + normal, b - normal, a - normal]))
            mid_time = t0 + (t1 - t0) * (part + 0.5) / pieces
            delays.append(float(np.clip((mid_time - timestamp) / (horizon_s * 1e6), 0, 1)))
    return rectangles, delays


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from polygons(child)


def geometry_path(polygon, transform, *, include_interiors=True):
    vertices, codes = [], []
    oriented = orient(polygon, sign=1.0)
    rings = [oriented.exterior]
    if include_interiors:
        rings.extend(oriented.interiors)
    for ring in rings:
        points = transform(np.asarray(ring.coords)[:, :2])
        vertices.extend(points)
        codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 2) + [MplPath.CLOSEPOLY])
    return MplPath(vertices, codes)


def dashed_segments(points, dash_m, gap_m):
    """Dash lengths are world metres, independent of polyline sampling density."""
    result, along = [], 0.0
    period = dash_m + gap_m
    for a, b in zip(points[:-1], points[1:]):
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            continue
        cursor = 0.0
        while cursor < length - 1e-9:
            phase = (along + cursor) % period
            drawing = phase < dash_m
            step = min(length - cursor, (dash_m if drawing else period) - phase)
            if step < 1e-8:
                step = min(length - cursor, 1e-8)
            if drawing:
                result.append([a + (b - a) * cursor / length, a + (b - a) * (cursor + step) / length])
            cursor += step
        along += length
    return result


class Renderer:
    def __init__(self, data, theme):
        self.data, self.theme = data, theme
        self.meta = data["meta"]
        self.tracks = [Track(actor) for actor in data["actors"]]
        self.ego = next(track for track in self.tracks if track.item["role"] == "ego")
        allowed_roles = {"ego", "background", "generated_background", "replay_background"}
        if any(track.item["role"] not in allowed_roles for track in self.tracks):
            raise ValueError("Unknown BEV actor role")
        self.plan_items = sorted(data.get("plans", []), key=lambda item: item["available_us"])
        self.plan_times = [item["available_us"] for item in self.plan_items]
        self.plans = [Track(item) for item in self.plan_items]
        self.start_us, self.end_us = int(self.meta["start_us"]), int(self.meta["end_us"])
        self.takeover_us = int(self.meta["takeover_us"])
        self.start_state = self.ego.at(self.start_us)
        self.origin = self.start_state[:2].copy()
        # Scene initial heading points up; rotation never changes over the video.
        theta = math.pi / 2 - self.start_state[2]
        self.rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        self.font_path = None  # Three concise controller labels; no diagnostic overlays.
        dpi = theme.get("dpi", 100)
        self.fig = plt.figure(figsize=(theme["width_px"] / dpi, theme["height_px"] / dpi), dpi=dpi, facecolor=theme["background"])
        self.ax = self.fig.add_axes([0, 0, 1, 1], facecolor=theme["background"])
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_axis_off()
        self._add_map()
        # Composite rectangle alpha coverage once to avoid transverse stripes
        # from repeatedly blending overlapping, adjacent rectangle segments.
        self.background_future = self.ax.imshow(np.zeros((1, 1, 4), dtype=np.uint8),
                                     extent=(0, 1, 0, 1), origin="upper", zorder=4,
                                     interpolation="none")
        self.replay_future = self.ax.imshow(np.zeros((1, 1, 4), dtype=np.uint8),
                                     extent=(0, 1, 0, 1), origin="upper", zorder=3.9,
                                     interpolation="none")
        self.future = self.ax.imshow(np.zeros((1, 1, 4), dtype=np.uint8),
                                     extent=(0, 1, 0, 1), origin="upper", zorder=5,
                                     interpolation="none")
        self.background = PolyCollection([], facecolors=theme["background_vehicle"], edgecolors=theme["vehicle_edge"], linewidths=theme["vehicle_linewidth_pt"], zorder=8)
        self.ax.add_collection(self.background)
        self.replay = PolyCollection([], facecolors="#A7A9AE", edgecolors=theme["vehicle_edge"], linewidths=theme["vehicle_linewidth_pt"], zorder=7)
        self.ax.add_collection(self.replay)
        self.ego_patch = PolyCollection([], facecolors=theme["ego"], edgecolors=theme["vehicle_edge"], linewidths=theme["vehicle_linewidth_pt"], zorder=10)
        self.ax.add_collection(self.ego_patch)
        from matplotlib.patches import Patch
        self.ax.legend(handles=[Patch(facecolor=theme['ego'],label='Ego / ' + self.meta.get('model_display', 'unknown')),
                                Patch(facecolor=theme['background_vehicle'],label=self.meta.get('traffic_model_label', 'VAST-Sim') + ' traffic'),
                                Patch(facecolor='#A7A9AE',label='Logged replay')],
                       loc='upper center',ncol=3,framealpha=.9,fontsize=8,
                       handlelength=1.3,handletextpad=.4,columnspacing=.8,borderpad=.4)
        self.fronts = LineCollection([], colors=theme["vehicle_edge"], linewidths=1.1, zorder=11)
        self.ax.add_collection(self.fronts)

    def transform(self, xy):
        return (np.asarray(xy) - self.origin) @ self.rotation.T

    def _add_map(self):
        theme, maps = self.theme, self.data["maps"]
        for walkway in maps.get("walkways", []):
            geometry = walkway.get("geometry", walkway)
            for polygon in polygons(shape(geometry)):
                self.ax.add_patch(PathPatch(geometry_path(polygon, self.transform), facecolor=theme["walkway"], edgecolor="none", zorder=1.5))
        geometry = shape(maps["road_surface"])
        for polygon in polygons(geometry):
            path = geometry_path(polygon, self.transform, include_interiors=theme["show_road_holes"])
            self.ax.add_patch(PathPatch(path, facecolor=theme["road"], edgecolor=theme["lane_line"], linewidth=theme["outer_linewidth_pt"], zorder=1, joinstyle="round"))
        lines = []
        for line in maps.get("centerlines", []):
            points = np.asarray(line["xy"], dtype=float)[:, :2]
            lines.extend(dashed_segments(self.transform(points), *theme["center_dash_m"]))
        self.ax.add_collection(LineCollection(lines, colors=theme["lane_line"], linewidths=theme["center_linewidth_pt"], zorder=2))

    def draw(self, timestamp, center):
        theme = self.theme
        ego_state = self.ego.at(timestamp)
        if ego_state is None:
            raise ValueError(f"No valid bracketing ego states at {timestamp}")
        background, replay, ego_boxes, fronts = [], [], [], []
        background_rectangles, background_delays, background_records = [], [], []
        gt_rectangles,gt_delays=[],[]
        visible_count = 0
        for track in self.tracks:
            state = track.at(timestamp)
            if state is None:
                continue
            length, width = track.item["dimensions_lw"]
            box = self.transform(box_corners(state, (length, width)))
            if np.max(np.abs(self.transform(state[:2]) - center)) > theme["view_width_m"] / 2 + length:
                continue
            role = track.item.get("role", "background")
            generated = any(a <= timestamp <= b for a,b in track.item.get('prior_execution_intervals_us',[]))
            if track is self.ego or role == "ego":
                ego_boxes.append(box)
            elif not generated:
                replay.append(box)
            else:
                background.append(box)
            if track is not self.ego:
                visible_count += 1
                points, times = future_points(track, timestamp, self.end_us, theme["future_seconds"])
                rectangles, delays = ribbon_rectangles(points, times, width, timestamp,
                                                       theme["future_seconds"], theme["future_segment_length_m"])
                if not generated:
                    gt_rectangles.extend(rectangles); gt_delays.extend(delays)
                else:
                    background_rectangles.extend(rectangles); background_delays.extend(delays)
                background_records.append({"actor_id": track.item["id"],
                    "role": "generated_background" if generated else "replay_background", "source": "future_actual_ASL_execution", "rectangle_count": len(rectangles),
                    "future_end_us": int(times[-1]) if len(times) else int(timestamp),
                    "status": "available" if rectangles else ("stationary" if len(times) > 1 else "no_future_samples")})
            fronts.append(self.transform(heading_mark(state, length)))
        self.background.set_verts(background)
        self.replay.set_verts(replay)
        self.ego_patch.set_verts(ego_boxes)
        self.fronts.set_segments(fronts)
        # The latest available plan is preferred; never fetch a future return.
        index = bisect_right(self.plan_times, timestamp) - 1
        use_plan = (index >= 0 and self.plans[index].times[-1] > timestamp
                    and self.plans[index].times[0] < min(self.end_us, timestamp + theme["future_seconds"] * 1e6))
        track = self.plans[index] if use_plan else self.ego
        source = "saved_driver_plan" if use_plan else "future_executed_replay"
        points, times = future_points(track, timestamp, self.end_us, theme["future_seconds"])
        rectangles, delays = ribbon_rectangles(points, times, self.ego.item["dimensions_lw"][1], timestamp, theme["future_seconds"], theme["future_segment_length_m"])
        self._draw_ribbons(self.background_future, background_rectangles, background_delays, center, theme["background_vehicle"])
        self._draw_ribbons(self.replay_future, gt_rectangles, gt_delays, center, "#A7A9AE")
        self._draw_ribbons(self.future, rectangles, delays, center, theme["ego"])
        span = theme["view_width_m"] / 2
        self.ax.set_xlim(center[0] - span, center[0] + span)
        self.ax.set_ylim(center[1] - span, center[1] + span)
        phase = "Warm-up" if timestamp < self.takeover_us else "Closed-loop"
        self.fig.canvas.draw()
        pixels = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        return pixels, {"timestamp_us": int(timestamp), "phase": phase, "future_source": source, "plan_available_us": self.plan_times[index] if use_plan else None, "future_end_us": int(times[-1]) if len(times) else int(timestamp), "visible_background_count": visible_count, "camera_center_rotated_m": center.tolist(), "background_futures": background_records}

    def _draw_ribbons(self, artist, rectangles, delays, center, color):
        """One alpha layer per role avoids dark stripes at rectangle joins."""
        theme = self.theme
        alphas = [theme["future_alpha_near"] * (1-d) + theme["future_alpha_far"] * d for d in delays]
        span = theme["view_width_m"] / 2
        from PIL import Image, ImageDraw
        scale = 2
        width_px, height_px = theme["width_px"], theme["height_px"]
        mask = Image.new("L", (width_px * scale, height_px * scale), 0)
        painter = ImageDraw.Draw(mask)
        for rectangle, alpha in sorted(zip(rectangles, alphas), key=lambda pair: pair[1]):
            vertices = self.transform(rectangle) - center
            vertices[:, 0] = (vertices[:, 0] + span) / (2 * span) * width_px * scale
            vertices[:, 1] = (span - vertices[:, 1]) / (2 * span) * height_px * scale
            painter.polygon([tuple(point) for point in vertices], fill=round(alpha * 255))
        rgba = np.zeros((height_px, width_px, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.array(colors.to_rgb(color)) * 255
        rgba[:, :, 3] = np.asarray(mask.resize((width_px, height_px), Image.Resampling.LANCZOS))
        artist.set_data(rgba)
        artist.set_extent((center[0]-span, center[0]+span, center[1]-span, center[1]+span))


def ffmpeg_executable():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()
