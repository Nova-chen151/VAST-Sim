# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from omegaconf import MISSING, OmegaConf


def _default_map_element_names() -> list[str]:
    return [
        "lane_lines",
        "lane_centers",
        "road_boundaries",
        "road_islands",
        "crosswalks",
        "wait_lines",
    ]


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 6200
    max_workers: int = 8
    log_file: str | None = None


@dataclass
class TrafficLoaderConfig:
    usdz_folder: str = MISSING
    num_history_steps: int = 16
    prediction_steps: int = 5
    time_step: float = 0.1

    map_element_names: list[str] | None = field(
        default_factory=_default_map_element_names
    )
    map_polyline_length_k: int = 4
    map_resample_interval_m: float | None = 1.0
    map_polyline_filter_mode: str = "v_to_ego_and_obs"
    map_max_pts_to_ego_distance: float = 25.0
    map_polyline_number_control_mode: str = "adv"
    map_adv_max_lane_polylines_num: int = 1000
    map_adv_max_road_boundary_num: int = 750
    map_adv_max_other_polylines_num: int = 250

    map_distance_x: float = 0.0
    map_distance_y: float = 0.0


@dataclass
class TrafficConfig:
    extra_runtime_checks: str = 'normal_first'
    device: str = "cuda"
    filter_distance_th: float = 100.0
    predict_static: bool = False
    min_valid_history_steps: int = 5
    anchor_to_actual: bool = False
    strict_dynamic_support: bool = False
    direct_speed_policy: str = "enforce"
    direct_road_exit_policy: str = "enforce"
    direct_alignment_policy: str = "enforce"
    direct_validation_policy: str = "enforce"
    direct_trajectory_checks: bool = False
    direct_road_map_path: str | None = None
    motion_continuity: bool = False
    height_continuity: bool = False
    height_bridge_max_s: float = 0.0
    height_missing_reference_policy: str = "error"
    continuity_selection: str = "minimum_cost"
    continuity_reconstruction: str = "midpoint_inverse"
    continuity_fallback_tiers: list[int] = field(default_factory=lambda: [5, 10, 20])
    continuity_max_xy_error: float = 0.40
    continuity_fit_iterations: int = 80
    continuity_forward_speed_limit_mps: float | None = None
    loader: TrafficLoaderConfig = field(default_factory=TrafficLoaderConfig)


@dataclass
class TrafficServerConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)

def resolve_traffic_server_config(cfg: Any) -> TrafficServerConfig:
    return cast(TrafficServerConfig, OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(TrafficServerConfig), cfg)
    ))
