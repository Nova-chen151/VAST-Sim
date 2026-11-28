# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

import copy
from contextlib import nullcontext

import torch
from alpasim_trafficsim.traffic.scene_adapter import preprocess_runtime_map
from alpasim_trafficsim.grpc.config import TrafficLoaderConfig
from alpasim_trafficsim.grpc.service_structures import SimEnvData


def preprocess_session_map(
    env_data: SimEnvData,
    *,
    loader_cfg: TrafficLoaderConfig,
    minimum_history_length: int,
    source_map: dict | None = None,
) -> None:
    """Select static geometry using only the supplied current/past states.

    A source map rebuilds the crop without accumulating prior spatial cuts.
    The source remains unchanged; filter distances and count limits still apply.
    """
    if source_map is not None:
        env_data["map"] = copy.deepcopy(source_map)
    curr_t = int(env_data["env"].get("curr_t", minimum_history_length - 1))
    curr_t = max(curr_t, 0)
    devices = sorted({value["polylines"].device.index for value in env_data["map"].values()
                      if isinstance(value, dict) and torch.is_tensor(value.get("polylines"))
                      and value["polylines"].is_cuda})
    # Count-limited map selection must not consume the traffic sampling stream.
    context = torch.random.fork_rng(devices=devices) if source_map is not None else nullcontext()
    with context:
        preprocess_runtime_map(
            env_data["map"],
            ego_xyz=env_data["ego"]["xyz"][: curr_t + 1],
            agents_xyz=env_data["agents"]["xyz"][:, : curr_t + 1],
            agents_valid_mask=env_data["agents"]["valid_mask"][:, : curr_t + 1],
            map_element_names=loader_cfg.map_element_names,
            map_polyline_filter_mode=loader_cfg.map_polyline_filter_mode,
            map_max_pts_to_ego_distance=loader_cfg.map_max_pts_to_ego_distance,
            map_polyline_number_control_mode=loader_cfg.map_polyline_number_control_mode,
            map_adv_max_lane_polylines_num=loader_cfg.map_adv_max_lane_polylines_num,
            map_adv_max_road_boundary_num=loader_cfg.map_adv_max_road_boundary_num,
            map_adv_max_other_polylines_num=loader_cfg.map_adv_max_other_polylines_num,
        )
