"""Map-only selection of complete joint samples, without future labels."""
from __future__ import annotations

import torch
from torch import Tensor


def select_joint_rollouts(road_cost: Tensor, collision_count: Tensor, *, keep: int) -> Tensor:
    """Improve the first K samples using monotone, collision-guarded swaps.

    Road cost columns: offroad vehicle count, offroad vehicle/time count,
    summed positive boundary penetration. Compare them lexicographically.
    Every swap decreases road cost without increasing collision count, or
    decreases collisions at identical road cost. Never duplicate a sample.
    """
    if road_cost.ndim != 2 or road_cost.shape[1] != 3 or collision_count.shape != road_cost.shape[:1]:
        raise ValueError('expected road_cost=[candidate,3], collision_count=[candidate]')
    if not 1 <= keep <= len(road_cost):
        raise ValueError('keep must be within candidate count')
    if not torch.isfinite(road_cost).all() or not torch.isfinite(collision_count).all():
        raise ValueError('candidate costs must be finite')
    roads = [tuple(row) for row in road_cost.detach().cpu().tolist()]
    collisions = collision_count.detach().cpu().tolist()
    selected = list(range(keep))
    incoming = sorted(range(keep, len(roads)), key=lambda i: (roads[i], collisions[i], i))
    for candidate in incoming:
        replaceable = [slot for slot, old in enumerate(selected)
            if collisions[candidate] <= collisions[old] and
               (roads[candidate] < roads[old] or
                (roads[candidate] == roads[old] and collisions[candidate] < collisions[old]))]
        if replaceable:
            slot = max(replaceable, key=lambda s: (roads[selected[s]], collisions[selected[s]], -s))
            selected[slot] = candidate
    return torch.tensor(selected, device=road_cost.device, dtype=torch.long)


@torch.no_grad()
def apply_road_selection(predictions: dict, history: dict, road_edges: list[Tensor], *, keep: int):
    """Rank joint candidates using static map and initially active objects.

    No GT future, logged future validity, evaluated-agent IDs, or realism
    scores enter this function. Pedestrians are not road constrained.
    """
    from third_party.wosac_fast_eval_tool.fast_sim_agents_metrics import map_metric_features as road_api
    from third_party.wosac_fast_eval_tool.fast_sim_agents_metrics import interaction_features as interaction

    position = predictions['pred_traj']  # [agent,candidate,time,2]
    heading = predictions['pred_head']
    height = predictions['pred_z']
    n, candidates, steps, _ = position.shape
    device = position.device
    active = history['history_valid'][:, -1].bool()
    vehicles = active & (history['type'] == 0)
    if not road_edges:
        raise ValueError('road-aware selection requires static road edges')
    geometry = road_api._tensorize_polylines([line.to(device) for line in road_edges], seg_length=50)

    def road_distance(boxes):
        shape = boxes.shape[:-1]
        corners = road_api.get_upright_3d_box_corners(boxes.reshape(-1, 7))[:, :4]
        query = corners.reshape(-1, 3)
        distances = []
        # Bound query memory independently of scene size and sample count.
        for first in range(0, len(query), 4096):
            distances.append(road_api._compute_signed_distance_to_polylines(
                query[first:first + 4096], *geometry, z_stretch=road_api._Z_STRETCH_FACTOR))
        if not distances:
            return boxes.new_empty(shape)
        return torch.cat(distances).reshape(*shape, 4).max(-1).values

    current_boxes = torch.cat([history['history_position'][:, -1, :2], height[:, 0, 0, None],
                               history['shape'], history['history_heading'][:, -1, None]], -1)
    eligible = vehicles.clone()
    if vehicles.any():
        eligible[vehicles] &= road_distance(current_boxes[vehicles]) <= 0
    eligible_count = int(eligible.sum())
    active_count = int(active.sum())
    roads = position.new_zeros(candidates, 3)
    collisions = position.new_zeros(candidates)
    active_indices = torch.where(active)[0]
    for first in range(0, candidates, 4):
        end = min(first + 4, candidates)
        xy = position[:, first:end].permute(1, 0, 2, 3)
        z = height[:, first:end].permute(1, 0, 2)[..., None]
        h = heading[:, first:end].permute(1, 0, 2)[..., None]
        dimensions = history['shape'][None, :, None].expand(end - first, n, steps, 3)
        boxes = torch.cat([xy, z, dimensions, h], -1)
        if eligible_count:
            distance = road_distance(boxes[:, eligible])
            outside = distance > 0
            roads[first:end, 0] = outside.any(-1).sum(-1)
            roads[first:end, 1] = outside.sum((-1, -2))
            roads[first:end, 2] = distance.clamp_min(0).sum((-1, -2))
        valid = active[:, None].expand(n, steps)
        for start_agent in range(0, active_count, 16):
            evaluated = torch.zeros_like(active)
            evaluated[active_indices[start_agent:start_agent + 16]] = True
            distance = interaction.compute_distance_to_nearest_object(boxes, valid, evaluated)
            collisions[first:end] += (distance < interaction.COLLISION_DISTANCE_THRESHOLD).any(-1).sum(-1)
    selected = select_joint_rollouts(roads, collisions, keep=keep)
    filtered = {key: value.index_select(1, selected) for key, value in predictions.items()}
    def average(index, column, denominator):
        return float(roads[index, column].mean()) / denominator if denominator else None
    before = torch.arange(keep, device=device)
    metadata = {'candidate_count': candidates, 'selected_count': keep,
        'selected_indices': selected.cpu().tolist(), 'replaced_count': int((selected >= keep).sum()),
        'eligible_vehicle_count': eligible_count, 'active_agent_count': active_count,
        'before_offroad_vehicle_rate': average(before, 0, eligible_count),
        'after_offroad_vehicle_rate': average(selected, 0, eligible_count),
        'before_offroad_time_rate': average(before, 1, eligible_count * steps),
        'after_offroad_time_rate': average(selected, 1, eligible_count * steps),
        'before_penetration_mean_m': average(before, 2, eligible_count * steps),
        'after_penetration_mean_m': average(selected, 2, eligible_count * steps),
        'before_collision_agent_rate': float(collisions[before].mean()) / active_count if active_count else None,
        'after_collision_agent_rate': float(collisions[selected].mean()) / active_count if active_count else None}
    return filtered, metadata
