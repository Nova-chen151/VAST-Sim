# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

from typing import Any, Sequence

import torch

LANELINE_MAP_KEYS = ("lanelines", "lane_lines")


class HeightAssociationUnavailable(ValueError):
    """No locally consistent road surface can support the executed plan."""

    def __init__(self, message: str, *, diagnostics: dict | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def continuous_agent_height(
    map_data, *, current_xyz, current_heading, future_xy, agent_lwh,
    valid_mask, static_mask, time_step=0.1, max_bridge_s=0.0,
    missing_reference_policy="error", agent_ids: Sequence[str] | None = None,
    current_speed_mps: torch.Tensor | None = None,
    stationary_speed_threshold_mps: float = 0.5,
    estimated_fallback_mask: torch.Tensor | None = None,
    road_lanes=None,
):
    """Anchor road elevation changes to the actual current body center.

    Uses un-cropped static map geometry, never future logged vehicle heights.
    The body-to-road residual at the current position is retained. It accounts
    for the existing center reference and road-boundary measurement offset.
    Missing road support fails by default. Observation runs may explicitly
    retain the last finite body height, labelled as an estimate, without changing layers.
    A low-speed vehicle may have a stale or arbitrary recorded heading (for
    example while stopped at a junction). In that case, initial association
    may use a nearby, same-height road segment without the heading-parallel
    test. The fallback is limited to the initial anchor; continuation still
    follows the selected road tangent and all distance/layer checks.
    Only height is returned; no planar trajectory or sampling state is changed.
    """
    if not 0 <= max_bridge_s <= 0.5 or time_step <= 0:
        raise ValueError("Height bridge requires positive timestep and a budget in [0, 0.5]s")
    if missing_reference_policy not in {"error", "hold_last"}:
        raise ValueError("Unknown missing height reference policy")
    if not 0 <= stationary_speed_threshold_mps <= 5:
        raise ValueError("stationary_speed_threshold_mps must be in [0, 5]")
    if agent_ids is not None and len(agent_ids) != current_xyz.shape[0]:
        raise ValueError("agent_ids must align with current_xyz rows")
    if current_speed_mps is not None:
        current_speed_mps = current_speed_mps.to(
            device=current_xyz.device, dtype=current_xyz.dtype
        )
        if current_speed_mps.shape != (current_xyz.shape[0],):
            raise ValueError("current_speed_mps must have one value per agent")
    if estimated_fallback_mask is None:
        estimated_fallback_mask = torch.zeros(
            (current_xyz.shape[0],), dtype=torch.bool, device=current_xyz.device
        )
    else:
        estimated_fallback_mask = estimated_fallback_mask.to(
            device=current_xyz.device, dtype=torch.bool
        )
        if estimated_fallback_mask.shape != (current_xyz.shape[0],):
            raise ValueError("estimated_fallback_mask must have one value per agent")
    # A valid scene request may contain no dynamic agents after the server has
    # filtered static/warm-up actors.  In that case there is no height to
    # associate, but the prediction tensor still needs its normal [N, T]
    # height shape.  Calling Tensor.expand with a one-dimensional empty
    # future tensor raises before the request can be returned to the caller.
    # Preserve the empty input contract and leave the normal validation path
    # unchanged for non-empty requests.
    if current_xyz.shape[0] == 0 or future_xy.shape[0] == 0:
        horizon = future_xy.shape[1] if future_xy.ndim >= 2 else 0
        return current_xyz.new_empty((0, horizon)), []
    import os
    # The traffic service may relax only this request after normal rejection.
    # Standalone AlpaSim without the optional traffic policy keeps strict behavior.
    policy_mode = os.environ.get("NUREC_EXTRA_RUNTIME_CHECKS", "enforce")
    if policy_mode == "normal_first":
        from runtime_check_policy import extra_checks_disabled
        experimental_fallback = extra_checks_disabled()
    else:
        experimental_fallback = policy_mode == "disabled"
    if experimental_fallback:
        missing_reference_policy = "hold_last"
        estimated_fallback_mask = torch.ones_like(estimated_fallback_mask)
    observe = missing_reference_policy == "hold_last"
    active = valid_mask.any(-1) & ~static_mask
    if not bool(torch.isfinite(current_xyz[active]).all()):
        raise ValueError("Missing finite actual body height/position")
    if road_lanes is not None:
        return _continuous_surface_height(
            prepare_road_height_surface(road_lanes), current_xyz=current_xyz,
            current_heading=current_heading, future_xy=future_xy,
            agent_lwh=agent_lwh, valid_mask=valid_mask, static_mask=static_mask,
            agent_ids=agent_ids, current_speed_mps=current_speed_mps,
            estimated_fallback_mask=estimated_fallback_mask, observe=observe,
            max_bridge_s=max_bridge_s,
        )
    segments = _laneline_segments_from_map(
        map_data, device=current_xyz.device, dtype=current_xyz.dtype
    )
    out = current_xyz[:, 2:3].expand(future_xy.shape[:2]).clone()
    diagnostics = []
    if segments is None:
        if bool((valid_mask & ~static_mask[:, None]).any()):
            if not (observe or bool(estimated_fallback_mask.any())):
                raise HeightAssociationUnavailable(
                    "No road geometry for dynamic height",
                    diagnostics={"phase": "initial_anchor", "scope": "current_anchor"},
                )
            diagnostics = [dict(row=row, mode="estimated_hold_last_height",
                reason="no_road_geometry",
                estimate_policy=("configured_hold_last" if observe else "background_fallback"),
                estimated_steps=valid_mask[row].nonzero().flatten().tolist(), height_m=float(current_xyz[row,2]))
                for row in active.nonzero().flatten().tolist()
                if observe or bool(estimated_fallback_mask[row])]
            if bool((active & ~estimated_fallback_mask).any()) and not observe:
                raise HeightAssociationUnavailable(
                    "No road geometry for target height",
                    diagnostics={"phase": "initial_anchor", "scope": "current_anchor"},
                )
        return out, diagnostics
    a = segments[:, 0]
    delta = segments[:, 1] - a
    length_sq = delta[:, :2].square().sum(-1).clamp_min(1e-12)

    def project(xy):
        u = (((xy - a[:, :2]) * delta[:, :2]).sum(-1) / length_sq).clamp(0, 1)
        points = a + u[:, None] * delta
        distance = (points[:, :2] - xy).square().sum(-1).sqrt()
        return points, distance

    for row in range(len(current_xyz)):
        actor_id = str(agent_ids[row]) if agent_ids is not None else None
        if bool(static_mask[row]) or not bool(valid_mask[row].any()):
            diagnostics.append(dict(row=row, agent_id=actor_id,
                                    mode="preserve_static_or_invalid"))
            continue
        ground = current_xyz[row, 2] - agent_lwh[row, 2] / 2
        heading = current_heading[row]
        direction = torch.stack((heading.cos(), heading.sin()))
        parallel = ((delta[:, :2] * direction).sum(-1).abs()
                    / length_sq.sqrt()) >= 0.70710678
        points, distance = project(current_xyz[row, :2])
        near_and_same_layer = (distance <= 8.0) & ((points[:, 2] - ground).abs() <= 1.0)
        speed = current_speed_mps[row] if current_speed_mps is not None else None
        stationary = bool(
            speed is not None
            and bool(torch.isfinite(speed))
            and float(speed) <= stationary_speed_threshold_mps
        )
        # Do not silently choose a different elevation layer. A stopped
        # vehicle's heading can be stale, while a moving vehicle can briefly
        # have a lane-reference tangent mismatch at a junction. In both cases
        # use a fallback only when the nearby map evidence has one local
        # height layer and is close enough to the observed body.
        nearest_index = int(distance.argmin())
        nearby = distance <= distance[nearest_index] + 0.25
        conflicting_layers = bool(
            (nearby & ((points[:, 2] - points[nearest_index, 2]).abs() > 0.5)).any()
        )
        nearby_unique_layer = (
            bool(near_and_same_layer.any())
            and float(distance[nearest_index]) <= 4.0
            and not conflicting_layers
        )
        stationary_heading_fallback = stationary and nearby_unique_layer
        nearby_layer_fallback = nearby_unique_layer and not stationary
        eligible = near_and_same_layer & (
            parallel | stationary_heading_fallback | nearby_layer_fallback
        )
        if not bool(eligible.any()):
            if observe or bool(estimated_fallback_mask[row]):
                diagnostics.append(dict(row=row, agent_id=actor_id,
                    mode="estimated_hold_last_height", reason="no_compatible_initial_road",
                    estimate_policy=("configured_hold_last" if observe else "background_fallback"),
                    nearest_xy_m=float(distance.min()), estimated_steps=valid_mask[row].nonzero().flatten().tolist(),
                    height_m=float(current_xyz[row,2]),
                    current_speed_mps=None if speed is None else float(speed)))
                continue
            raise HeightAssociationUnavailable(
                f"No nearby height-compatible road at row {row}"
                f"{'' if actor_id is None else f' (agent {actor_id})'}; "
                f"nearest_xy_m={float(distance.min()):.3f}",
                diagnostics={
                    "phase": "initial_anchor",
                    "scope": "current_anchor",
                    "row": row,
                    "agent_id": actor_id,
                    "nearest_xy_m": float(distance.min()),
                    "current_speed_mps": None if speed is None else float(speed),
                },
            )
        index = int(distance.masked_fill(~eligible, float("inf")).argmin())
        # Comparable XY evidence for distinct elevations needs an association,
        # not an arbitrary nearest-index tie-break.
        ambiguous = eligible & (distance <= distance[index] + 0.25)
        ambiguous &= (points[:, 2] - points[index, 2]).abs() > 0.5
        if bool(ambiguous.any()):
            if observe or bool(estimated_fallback_mask[row]):
                diagnostics.append(dict(row=row, agent_id=actor_id,
                    mode="estimated_hold_last_height", reason="ambiguous_initial_layer",
                    estimate_policy=("configured_hold_last" if observe else "background_fallback"),
                    estimated_steps=valid_mask[row].nonzero().flatten().tolist(), height_m=float(current_xyz[row,2])))
                continue
            raise HeightAssociationUnavailable(
                f"Ambiguous local road layer at row {row}"
                f"{'' if actor_id is None else f' (agent {actor_id})'}",
                diagnostics={
                    "phase": "initial_anchor",
                    "scope": "current_anchor",
                    "row": row,
                    "agent_id": actor_id,
                    "reason": "ambiguous_initial_layer",
                },
            )
        residual = ground - points[index, 2]
        previous_xy = current_xyz[row, :2]
        previous_ground = points[index, 2]
        entry = dict(row=row, agent_id=actor_id, mode="actual_anchor_full_map",
                     association_version="legacy_laneline_v1",
                     current_speed_mps=None if speed is None else float(speed),
                     stationary_heading_fallback=stationary_heading_fallback,
                     nearby_layer_fallback=nearby_layer_fallback,
                     initial_association=(
                         "heading_parallel" if bool(parallel[index]) else
                         ("stationary_unique_layer" if stationary_heading_fallback
                          else "nearby_unique_layer")
                     ),
                     heading_parallel=bool(parallel[index]),
                     anchor_segment=index,
                     anchor_distance_m=float(distance[index]),
                     body_ground_residual_m=float(residual), segments=[],
                     bridge_steps=[], max_bridge_s=max_bridge_s)
        last_supported_step = -1
        bridge_used_s = 0.0
        for step in range(future_xy.shape[1]):
            if not bool(valid_mask[row, step]):
                continue
            xy = future_xy[row, step]
            # The selected local road tangent predicts the next road height,
            # keeping a ramp's slope while screening other vertical layers.
            progress = ((xy - previous_xy) * delta[index, :2]).sum() / length_sq[index]
            expected = previous_ground + progress * delta[index, 2]
            points, distance = project(xy)
            eligible = (distance <= 8.0) & ((points[:, 2] - expected).abs() <= 0.5)
            # Prefer the same road orientation; this is undirected lane geometry.
            tangent = delta[index, :2] / length_sq[index].sqrt()
            eligible &= ((delta[:, :2] * tangent).sum(-1).abs() / length_sq.sqrt()) >= 0.70710678
            if not bool(eligible.any()):
                # A short gap in nearby lane geometry can use the last supported
                # road tangent. Do not use this to bypass conflicting local
                # layers, invent an initial anchor, or extend a whole rollout.
                gap_s = (step - last_supported_step) * time_step
                bridge_used_s += time_step
                nearest = int(distance.argmin())
                witness_parallel = (
                    (delta[nearest, :2] * tangent).sum().abs()
                    / length_sq[nearest].sqrt()
                ) >= 0.70710678
                peers = distance <= distance[nearest] + 0.25
                conflicting_layers = bool(
                    (peers & ((points[:, 2] - expected).abs() > 0.5)).any()
                )
                bridge_ok = (
                    max_bridge_s > 0
                    and gap_s <= max_bridge_s + 1e-9
                    and bridge_used_s <= max_bridge_s + 1e-9
                    and not bool((distance <= 8.0).any())
                    and bool(witness_parallel)
                    and not conflicting_layers
                    and bool(torch.isfinite(expected))
                )
                if not bridge_ok:
                    if observe or bool(estimated_fallback_mask[row]):
                        held_height = previous_ground + residual + agent_lwh[row,2]/2
                        if not bool(torch.isfinite(held_height)):
                            raise ValueError("Cannot continue without finite last body height")
                        out[row,step:] = held_height
                        entry.update(mode="supported_then_estimated_hold_last_height",
                            reason="road_continuation_missing",
                            estimate_policy=("configured_hold_last" if observe else "background_fallback"),
                            estimated_steps=[k for k in range(step,future_xy.shape[1]) if bool(valid_mask[row,k])],
                            estimate_scope="future_prediction",
                            estimate_start_step=step,
                            estimate_end_step=future_xy.shape[1] - 1,
                            height_m=float(held_height))
                        break
                    raise HeightAssociationUnavailable(
                        f"Road height continuation unavailable at row {row}, step {step}; "
                        f"nearest_xy_m={float(distance[nearest]):.3f}, "
                        f"bridge_gap_s={gap_s:.3f}, bridge_used_s={bridge_used_s:.3f}",
                        diagnostics={
                            "phase": "future_prediction",
                            "scope": "recent_execution_and_future_prediction",
                            "row": row,
                            "agent_id": actor_id,
                            "failed_step": step,
                            "last_supported_step": last_supported_step,
                            "nearest_xy_m": float(distance[nearest]),
                            "bridge_gap_s": gap_s,
                            "bridge_used_s": bridge_used_s,
                        },
                    )
                previous_ground = expected
                entry["bridge_steps"].append(dict(
                    step=step, source="last_supported_road_tangent",
                    gap_s=gap_s, nearest_xy_m=float(distance[nearest]),
                    supporting_segment=index, witness_segment=nearest,
                    witness_height_error_m=float(points[nearest, 2] - expected),
                ))
            else:
                index = int(distance.masked_fill(~eligible, float("inf")).argmin())
                previous_ground = points[index, 2]
                last_supported_step = step
            out[row, step] = previous_ground + residual + agent_lwh[row, 2] / 2
            previous_xy = xy
            entry["segments"].append(index)
        diagnostics.append(entry)
    return out, diagnostics


def prepare_road_height_surface(road_lanes):
    """Cache the original lane ribbons and graph, without guessing lane width.

    Each ribbon is triangulated from the supplied 3-D left/right edges. Edge
    breakpoints are retained, even when the two sides have different sampling.
    This is height evidence only: ordinary road/collision certificates still
    decide whether the vehicle footprint and motion are legal.
    """
    if isinstance(road_lanes, dict) and road_lanes.get("height_surface_version") in (1, 2):
        return road_lanes
    portable = road_lanes if isinstance(road_lanes, dict) else None
    road_lanes = list(portable['lanes']) if portable is not None else list(road_lanes)
    original_lane_count = len(road_lanes)
    if portable is not None:
        from road_semantics import source_lane_connectors
        road_lanes += source_lane_connectors(road_lanes)
        road_lanes += _source_adjacent_height_seams(road_lanes[:original_lane_count])
        road_lanes += portable.get('physical_road',{}).get('supported_boundary_strips',[])
    triangles, centers, owners, lane_ids, neighbours = [], [], [], [], {}
    source_kinds = {}
    reversed_edge_ids = []

    def edge_data(values):
        p = torch.as_tensor(values, dtype=torch.float64)[:, :3]
        if p.ndim != 2 or len(p) < 2 or not bool(torch.isfinite(p).all()):
            raise ValueError("Road height edges must contain finite XYZ vertices")
        lengths = (p[1:, :2] - p[:-1, :2]).norm(dim=-1)
        keep = torch.cat((torch.ones(1, dtype=torch.bool), lengths > 1e-9))
        p = p[keep]
        if len(p) < 2:
            return None
        s = torch.cat((torch.zeros(1), (p[1:, :2] - p[:-1, :2]).norm(dim=-1).cumsum(0)))
        return p, s / s[-1]

    def interpolate(edge, fractions):
        p, s = edge
        index = torch.searchsorted(s, fractions, right=True).sub(1).clamp(0, len(s)-2)
        u = (fractions-s[index])/(s[index+1]-s[index])
        return p[index] + u[:, None]*(p[index+1]-p[index])

    for lane in road_lanes:
        lane_id = str(lane["id"])
        source_kinds[lane_id] = lane.get('surface_kind', 'lane')
        neighbours[lane_id] = {lane_id}
        for key in ("next_lanes", "prev_lanes", "adj_lanes_left", "adj_lanes_right"):
            neighbours[lane_id].update(str(x) for x in lane.get(key, ()))
        left, right = lane.get("left_edge"), lane.get("right_edge")
        if left is None or right is None:
            continue
        le, re = edge_data(left), edge_data(right)
        if le is None or re is None:
            continue
        # Edge storage order is not a geometric boundary: some map sources
        # store a right rail in the opposite direction. Align the endpoint
        # pairing before forming a ribbon, without moving any source vertex.
        same_order = (le[0][[0, -1], :2]-re[0][[0, -1], :2]).square().sum()
        reverse_order = (le[0][[0, -1], :2]-re[0][[-1, 0], :2]).square().sum()
        if float(reverse_order) < float(same_order):
            re = edge_data(re[0].flip(0))
            reversed_edge_ids.append(lane_id)
        fractions = torch.unique(torch.cat((le[1], re[1])), sorted=True)
        l, r = interpolate(le, fractions), interpolate(re, fractions)
        middle = (l + r) * .5
        index = len(lane_ids)
        lane_ids.append(lane_id)
        for k in range(len(fractions)-1):
            center = torch.stack((middle[k], middle[k+1]))
            if float((center[1, :2]-center[0, :2]).norm()) <= 1e-9:
                continue
            for triangle in (torch.stack((l[k], r[k], l[k+1])),
                             torch.stack((r[k], r[k+1], l[k+1]))):
                d = triangle[1:, :2]-triangle[:1, :2]
                if abs(float(d[0, 0]*d[1, 1]-d[0, 1]*d[1, 0])) <= 1e-9:
                    continue
                triangles.append(triangle)
                centers.append(center)
                owners.append(index)
    # An explicitly surveyed intersection is a road surface, even where its
    # turn-lane ribbons leave a gap. Interpolate only the source XYZ vertices
    # inside that exact polygon (with islands/barriers removed), never the
    # missing future vehicle trajectory or an assumed horizontal plane.
    surface_diagnostics = []
    blocked_surfaces = []
    if portable is not None:
        _append_source_intersections(portable, road_lanes[:original_lane_count],
            triangles, centers, owners, lane_ids, neighbours, source_kinds,
            surface_diagnostics)
        blocked_surfaces = _source_blocked_surfaces(portable)
    # Some maps only encode one side of a predecessor/adjacency relation.
    # Height connectivity is undirected (head-on traffic is a supported use),
    # but it must come from the source graph, never merely nearby XY geometry.
    for key, values in list(neighbours.items()):
        for other in tuple(values):
            if other in neighbours:
                neighbours[other].add(key)
    components = {}
    for lane_id in neighbours:
        if lane_id in components:
            continue
        pending = [lane_id]
        while pending:
            key = pending.pop()
            if key in components:
                continue
            components[key] = lane_id
            pending.extend(x for x in neighbours[key] if x in neighbours and x not in components)
    return dict(height_surface_version=2, lane_ids=lane_ids, neighbours=neighbours,
                components=components,
                source_semantics_available=bool(portable is not None and portable.get('physical_road',{}).get('available')),
                source_kinds=source_kinds, surface_diagnostics=surface_diagnostics,
                blocked_surfaces=blocked_surfaces,
                reversed_edge_ids=reversed_edge_ids,
                triangles=torch.stack(triangles) if triangles else torch.empty((0, 3, 3)),
                centers=torch.stack(centers) if centers else torch.empty((0, 2, 3)),
                owners=torch.tensor(owners, dtype=torch.long))


def _source_blocked_surfaces(portable):
    """Original islands/physical edges also constrain height-only witnesses.

    In particular an external trajectory inside an island must not acquire
    height evidence that would exempt its planar collision. The vertical
    .5m source-layer gate is the same as continuation association.
    """
    import numpy as np
    from shapely.geometry import Polygon, LineString
    result=[]
    for kind in ('road_island','road_boundary'):
        for item in portable.get('physical_road',{}).get(kind,[]):
            if kind=='road_boundary' and item.get('category') not in ('tall_curb','obstacle_bars','guardrail','wall','fence'):
                continue
            loc=item.get('location',[])
            if len(loc)<(3 if kind=='road_island' else 2):continue
            if any('x' not in p or 'y' not in p for p in loc):continue
            xy=np.array([[p['x'],p['y']] for p in loc],dtype=float)
            geom=Polygon(xy) if kind=='road_island' else LineString(xy).buffer(.02)
            if not geom.is_valid or geom.is_empty:continue
            xyz=None
            if all('z' in p for p in loc):
                xyz=np.array([[p['x'],p['y'],p['z']] for p in loc],dtype=float)
                if not np.isfinite(xyz).all():xyz=None
                elif kind=='road_island':xyz=np.r_[xyz,xyz[:1]]
            result.append(dict(id=item['id'],kind=kind,geometry=geom,bounds=geom.bounds,xyz=xyz))
    return result


def _source_adjacent_height_seams(lanes):
    """The same <=35cm, explicitly adjacent rail seam as the 2-D road map.

    This is interpolation between two real measured rails, not extrapolation
    outside the road. Height-compatible rails are required along the span.
    """
    import numpy as np
    from shapely.geometry import LineString, Polygon
    by_id = {str(lane['id']): lane for lane in lanes}
    result, seen = [], set()
    for lane in lanes:
        for side, opposite in [('left', 'right'), ('right', 'left')]:
            left = lane.get(side+'_edge')
            if not left or len(left)<2:
                continue
            for other_id in lane.get('adj_lanes_'+side, []):
                other=by_id.get(str(other_id))
                right=other.get(opposite+'_edge') if other else None
                key=tuple(sorted((str(lane['id']), str(other_id))))
                if key in seen or not right or len(right)<2:
                    continue
                a,b=np.asarray(left,dtype=float),np.asarray(right,dtype=float)
                if (a.ndim!=2 or b.ndim!=2 or a.shape[1]<3 or b.shape[1]<3
                        or not np.isfinite(a[:,:3]).all() or not np.isfinite(b[:,:3]).all()):
                    continue
                la,lb=LineString(a[:,:2]),LineString(b[:,:2])
                if la.hausdorff_distance(lb)>.35:
                    continue
                if np.square(a[[0,-1],:2]-b[[-1,0],:2]).sum()<np.square(a[[0,-1],:2]-b[[0,-1],:2]).sum():
                    b=b[::-1]
                # Original source layer limit, sampled at every source knot.
                sa=np.r_[0.,np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1).cumsum()]
                sb=np.r_[0.,np.linalg.norm(np.diff(b[:,:2],axis=0),axis=1).cumsum()]
                if sa[-1]<=1e-9 or sb[-1]<=1e-9:
                    continue
                grid=np.unique(np.r_[sa/sa[-1],sb/sb[-1]])
                dz=np.interp(grid,sa/sa[-1],a[:,2])-np.interp(grid,sb/sb[-1],b[:,2])
                poly=Polygon(list(a[:,:2])+list(b[::-1,:2]))
                if np.max(np.abs(dz))>.5 or not poly.is_valid or poly.area<=0:
                    continue
                seen.add(key)
                result.append(dict(id='source_adjacent_seam:'+':'.join(key),
                    surface_kind='source_adjacent_seam',left_edge=a[:,:3].tolist(),
                    right_edge=b[:,:3].tolist(),prev_lanes=list(key),next_lanes=list(key),
                    source_lane_ids=list(key)))
    # Consecutive adjacent pairs retain their original two-rail topology. A
    # native 100ms step may cross the lane split without landing on its exact
    # endcap; demanding sampled XY overlap would invent a disconnected seam.
    for first in result:
        for second in result:
            if first is second:continue
            src=first['source_lane_ids'];dst=second['source_lane_ids']
            if (all(any(d in {str(v) for v in by_id[s].get('next_lanes',[])} for d in dst) for s in src)
                    and all(any(d in {str(v) for v in by_id[s].get('next_lanes',[])} for s in src) for d in dst)):
                first['next_lanes'].append(second['id'])
                second['prev_lanes'].append(first['id'])
    return result


def _append_source_intersections(portable, lanes, triangles, centers, owners,
                                 lane_ids, neighbours, source_kinds, diagnostics):
    """Append constrained XYZ area triangles, connected only by true overlap."""
    import numpy as np
    from shapely.geometry import Polygon, LineString, Point
    from shapely.ops import triangulate, unary_union
    semantics=portable.get('physical_road',{})
    if not semantics.get('available'):
        return
    original_tri=np.stack([t.numpy() for t in triangles]) if triangles else np.empty((0,3,3))
    original_owners=np.asarray(owners,dtype=int)
    def z_at(tris, xy):
        if len(tris)==0:return []
        edge=tris[:,1:,:2]-tris[:,:1,:2];p=np.asarray(xy)-tris[:,0,:2]
        det=edge[:,0,0]*edge[:,1,1]-edge[:,0,1]*edge[:,1,0]
        u=(p[:,0]*edge[:,1,1]-p[:,1]*edge[:,1,0])/det
        v=(edge[:,0,0]*p[:,1]-edge[:,0,1]*p[:,0])/det
        keep=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
        return (tris[:,0,2]+u*(tris[:,1,2]-tris[:,0,2])+v*(tris[:,2,2]-tris[:,0,2]))[keep]
    for item in semantics.get('intersection_area',[]):
        name='source_intersection:'+str(item['id'])
        loc=item.get('location',[])
        if len(loc)<3 or any(any(k not in p for k in ('x','y','z')) for p in loc):
            diagnostics.append(dict(source_id=item['id'],reason='intersection_missing_xyz'));continue
        xyz=np.array([[p['x'],p['y'],p['z']] for p in loc],dtype=float)
        if not np.isfinite(xyz).all():
            diagnostics.append(dict(source_id=item['id'],reason='intersection_nonfinite_xyz'));continue
        poly=Polygon(xyz[:,:2])
        if not poly.is_valid or poly.area<=1e-9:
            diagnostics.append(dict(source_id=item['id'],reason='intersection_invalid_polygon'));continue
        # Delaunay triangles must be fully contained; reject incomplete
        # triangulations rather than filling a concavity or a source hole.
        xyz_by_xy={tuple(p[:2]):p for p in xyz}
        pieces=[t for t in triangulate(poly) if poly.covers(t)]
        if abs(sum(t.area for t in pieces)-poly.area)>max(1e-7,poly.area*1e-8):
            diagnostics.append(dict(source_id=item['id'],reason='intersection_triangulation_incomplete'));continue
        area_tri=np.array([[xyz_by_xy[tuple(v)] for v in list(t.exterior.coords)[:3]] for t in pieces])
        links=[]
        for lane in lanes:
            lid=str(lane['id'])
            if lid not in lane_ids or not lane.get('left_edge') or not lane.get('right_edge'):
                continue
            a,b=np.array(lane['left_edge']),np.array(lane['right_edge'])
            if np.square(a[[0,-1],:2]-b[[-1,0],:2]).sum()<np.square(a[[0,-1],:2]-b[[0,-1],:2]).sum():b=b[::-1]
            lp=Polygon(list(a[:,:2])+list(b[::-1,:2]))
            if not lp.is_valid or not lp.intersects(poly):continue
            overlap=lp.intersection(poly)
            if overlap.is_empty:continue
            witness=overlap.representative_point();q=(witness.x,witness.y)
            az=z_at(area_tri,q);lz=z_at(original_tri[original_owners==lane_ids.index(lid)],q)
            if len(az) and len(lz) and np.min(np.abs(az[:,None]-lz[None,:]))<=.5:
                links.append(lid)
        if not links:
            diagnostics.append(dict(source_id=item['id'],reason='intersection_no_same_layer_lane_overlap'));continue
        blocked=[]
        for kind in ('road_island','road_boundary'):
            for obstacle in semantics.get(kind,[]):
                if kind=='road_boundary' and obstacle.get('category') not in ('tall_curb','obstacle_bars','guardrail','wall','fence'):continue
                points=obstacle.get('location',[])
                if len(points)<(3 if kind=='road_island' else 2) or any('z' not in p for p in points):continue
                o=np.array([[p['x'],p['y'],p['z']] for p in points])
                if np.min(np.abs(o[:,2,None]-xyz[None,:,2]))>.5:continue
                shape=Polygon(o[:,:2]) if kind=='road_island' else LineString(o[:,:2]).buffer(.02)
                if shape.is_valid and shape.intersects(poly):blocked.append(shape)
        barrier=unary_union(blocked) if blocked else None
        index=len(lane_ids);lane_ids.append(name);neighbours[name]={name,*links};source_kinds[name]='intersection_area'
        added=0
        for source_triangle,triangle_poly in zip(area_tri,pieces):
            clipped=triangle_poly if barrier is None else triangle_poly.difference(barrier)
            parts=list(clipped.geoms) if hasattr(clipped,'geoms') else [clipped]
            for part in parts:
                if part.geom_type!='Polygon':continue
                for t in triangulate(part):
                    if not part.covers(t) or t.area<=1e-12:continue
                    q=np.array(t.exterior.coords)[:3,:2]
                    # Any vertices introduced by subtracting barriers inherit
                    # the exact original source triangle plane at that point.
                    zz=[z_at(source_triangle[None],x) for x in q]
                    if any(len(z)!=1 for z in zz):continue
                    full=torch.tensor(np.c_[q,[z[0] for z in zz]],dtype=torch.float64)
                    triangles.append(full);owners.append(index)
                    # Explicit intersection surfaces do not have a unique lane
                    # tangent; the basis is only used for distance/ranking.
                    centers.append(full[:2]);added+=1
        diagnostics.append(dict(source_id=item['id'],kind='intersection_area',
            source_complete=item.get('is_complete'),triangles=added,connected_lane_ids=links,
            source='original_xyz_polygon; exact_bounds; source_island_and_barrier_subtraction'))


def current_road_height_support(road_lanes, *, current_xyz, current_heading,
                                agent_lwh, agent_ids=None):
    """Certify only observed initial anchors, without constructing a forecast.

    This shares the strict publication association and its thresholds. It is
    for first admission only; it cannot certify any future motion or replace
    the complete 32-step candidate/publication checks.
    """
    if (current_xyz.ndim != 2 or current_xyz.shape[1] != 3 or
            current_heading.shape != current_xyz.shape[:1] or
            agent_lwh.shape != current_xyz.shape or
            not bool(torch.isfinite(current_xyz).all()) or
            not bool(torch.isfinite(current_heading).all()) or
            not bool(torch.isfinite(agent_lwh).all()) or
            not bool((agent_lwh > 0).all())):
        raise ValueError("Initial height support requires finite actual XYZ, heading and dimensions")
    count = len(current_xyz)
    if agent_ids is not None and len(agent_ids) != count:
        raise ValueError("agent_ids must align with current_xyz rows")
    _, diagnostics = _continuous_surface_height(
        prepare_road_height_surface(road_lanes), current_xyz=current_xyz,
        current_heading=current_heading, future_xy=current_xyz.new_empty((count, 0, 2)),
        agent_lwh=agent_lwh,
        valid_mask=torch.empty((count, 0), dtype=torch.bool, device=current_xyz.device),
        static_mask=torch.zeros(count, dtype=torch.bool, device=current_xyz.device),
        agent_ids=agent_ids, current_speed_mps=None,
        estimated_fallback_mask=torch.zeros(count, dtype=torch.bool, device=current_xyz.device),
        observe=False, max_bridge_s=0., anchor_only=True)
    return diagnostics


def _continuous_source_segment(surface, start, end, ground, expected, previous_lane, direction):
    """Prove a continuous XYZ cover across intermediate source triangles.

    Clipping is analytic in segment parameter, not sparse point sampling. Every
    interval belongs to the original source component/layer and the full segment
    must be covered. Islands/physical barriers remain holes; no inferred bridge.
    Called only when the ordinary direct/overlap association has no candidate.
    """
    import numpy as np
    from shapely.geometry import LineString
    tri = surface['triangles'].detach().cpu().numpy()
    center = surface['centers'].detach().cpu().numpy()
    owner = surface['owners'].tolist()
    names, components = surface['lane_ids'], surface['components']
    a, b = start.detach().cpu().numpy(), end.detach().cpu().numpy()
    move = b-a
    segment = LineString([a, b])
    if segment.length <= 1e-9:
        return set()
    for block in surface.get('blocked_surfaces', []):
        if not segment.intersects(block['geometry']):
            continue
        xyz = block['xyz']
        # Without source height a crossed barrier cannot be certified separate.
        if xyz is None or (np.min(xyz[:,2]) <= max(float(ground), float(expected))+.5
                           and np.max(xyz[:,2]) >= min(float(ground), float(expected))-.5):
            return set()
    intervals=[]
    for i, triangle in enumerate(tri):
        name=names[owner[i]]
        if components[name] != components[previous_lane]:
            continue
        tangent=center[i,1,:2]-center[i,0,:2]
        if (surface.get('source_kinds',{}).get(name)!='intersection_area'
            and abs(float(tangent @ direction.detach().cpu().numpy()))/np.linalg.norm(tangent)<.70710678):
            continue
        matrix=(triangle[1:,:2]-triangle[0,:2]).T
        uv0=np.linalg.solve(matrix,a-triangle[0,:2]); uv1=np.linalg.solve(matrix,b-triangle[0,:2])
        start_b=np.r_[uv0,1-uv0.sum()]; end_b=np.r_[uv1,1-uv1.sum()]
        lo,hi=0.,1.
        for x,y in zip(start_b,end_b):
            slope=y-x
            if abs(slope)<1e-12:
                if x < -1e-5:hi=-1.;break
            elif slope>0:lo=max(lo,(-1e-5-x)/slope)
            else:hi=min(hi,(-1e-5-x)/slope)
        if hi<lo:continue
        dz=triangle[1:,2]-triangle[0,2]
        z0=float(triangle[0,2]+uv0@dz);z1=float(triangle[0,2]+uv1@dz)
        # The same continuation layer bound at both clipped interval ends.
        if any(abs((z0+(z1-z0)*t)-(float(ground)+(float(expected)-float(ground))*t))>.5 for t in (lo,hi)):
            continue
        intervals.append((lo,hi,name,z0,z1))
    # Grow only through actually touching same-layer intervals. A source graph
    # component alone cannot connect missing pavement or a separate deck.
    reached=[item for item in intervals if item[0]<=1e-8 and item[2]==previous_lane]
    if not reached:return set()
    pending=[item for item in intervals if item not in reached]
    changed=True
    while changed:
        changed=False
        for item in list(pending):
            for before in reached:
                lo=max(item[0],before[0]);hi=min(item[1],before[1])
                if hi<lo-1e-8:continue
                t=max(0.,min(1.,lo))
                if abs(item[3]+(item[4]-item[3])*t-before[3]-(before[4]-before[3])*t)>.5:continue
                reached.append(item);pending.remove(item);changed=True;break
    return {item[2] for item in reached if item[1]>=1.-1e-8}


def _continuous_surface_height(surface, *, current_xyz, current_heading, future_xy,
                               agent_lwh, valid_mask, static_mask, agent_ids,
                               current_speed_mps, estimated_fallback_mask, observe,
                               max_bridge_s, anchor_only=False):
    """Follow supported lane surfaces using motion tangent and source topology.

    The existing 1 m initial / 0.5 m continuation layer tests and 45-degree
    tangent test are retained. A missing far prediction remains a rejection;
    this function never returns a shortened or fabricated complete forecast.
    """
    ids, neighbours = surface['lane_ids'], surface['neighbours']
    source_kinds = surface.get('source_kinds', {})
    components = surface['components']
    blocked_surfaces = surface.get('blocked_surfaces', [])
    out = current_xyz[:, 2:3].expand(future_xy.shape[:2]).clone()
    diagnostics = []
    key=(str(current_xyz.device),str(current_xyz.dtype))
    cache=surface.setdefault('_tensor_index',{})
    if key not in cache:
        tri=surface['triangles'].to(current_xyz)
        centers=surface['centers'].to(current_xyz)
        owners=surface['owners'].to(device=current_xyz.device)
        intersection=torch.tensor([source_kinds.get(name)=='intersection_area' for name in ids],
            dtype=torch.bool,device=owners.device)[owners]
        edge=tri[:,1:,:2]-tri[:,:1,:2]
        determinant=edge[:,0,0]*edge[:,1,1]-edge[:,0,1]*edge[:,1,0]
        dz=tri[:,1:,2]-tri[:,:1,2]
        gradient=torch.stack(((dz[:,0]*edge[:,1,1]-dz[:,1]*edge[:,0,1])/determinant,
            (edge[:,0,0]*dz[:,1]-edge[:,1,0]*dz[:,0])/determinant),-1)
        delta=centers[:,1,:2]-centers[:,0,:2]
        lengths_sq=delta.square().sum(-1)
        tangent=delta/lengths_sq.sqrt()[:,None]
        cache[key]=(tri,centers,owners,intersection,edge,determinant,gradient,delta,lengths_sq,tangent)
    tri,centers,owners,intersection,edge,determinant,gradient,delta,lengths_sq,tangent=cache[key]
    all_arrays=cache[key]
    bounds_cache=surface.setdefault('_triangle_bounds',{})
    if key not in bounds_cache:
        # Broad-phase only. Padding encloses the EXISTING barycentric numeric
        # allowance; the unchanged exact query below remains the hard gate.
        padding=2e-5*edge.abs().sum((1,2))+8*torch.finfo(tri.dtype).eps*tri[:,:,:2].abs().amax((1,2))
        bounds_cache[key]=(tri[:,:,:2].amin(1)-padding[:,None],tri[:,:,:2].amax(1)+padding[:,None])
    bounds_min,bounds_max=bounds_cache[key]

    def query(xy):
        relative = xy-tri[:, 0, :2]
        u = (relative[:, 0]*edge[:, 1, 1]-relative[:, 1]*edge[:, 1, 0])/determinant
        v = (edge[:, 0, 0]*relative[:, 1]-edge[:, 0, 1]*relative[:, 0])/determinant
        inside = (u >= -1e-5) & (v >= -1e-5) & (u+v <= 1+1e-5)
        z = tri[:, 0, 2]+(gradient*relative).sum(-1)
        along = ((xy-centers[:, 0, :2])*delta).sum(-1)/lengths_sq
        projected = centers[:, 0, :2]+along.clamp(0, 1)[:, None]*delta
        distance = (projected-xy).norm(dim=-1)
        if blocked_surfaces:
            import numpy as np
            from shapely.geometry import Point
            q=xy.detach().cpu().numpy()
            for obstacle in blocked_surfaces:
                lo_x,lo_y,hi_x,hi_y=obstacle['bounds']
                if not (lo_x<=q[0]<=hi_x and lo_y<=q[1]<=hi_y):continue
                if not obstacle['geometry'].covers(Point(q)):continue
                xyz=obstacle['xyz']
                if xyz is None:
                    inside[:]=False
                    continue
                a,b=xyz[:-1],xyz[1:];v=b[:,:2]-a[:,:2]
                u=np.clip(((q-a[:,:2])*v).sum(-1)/np.maximum((v*v).sum(-1),1e-12),0,1)
                projected_xyz=a+u[:,None]*(b-a)
                closest=np.argmin(np.linalg.norm(projected_xyz[:,:2]-q,axis=-1))
                inside &= (z-float(projected_xyz[closest,2])).abs()>.5
        return inside, z, distance

    for row in range(len(current_xyz)):
        points=future_xy[row][valid_mask[row]]
        points=points[torch.isfinite(points).all(-1)]
        points=torch.cat((current_xyz[row:row+1,:2],points),0)
        lo,hi=points.amin(0),points.amax(0)
        local=(bounds_max>=lo).all(-1)&(bounds_min<=hi).all(-1)
        if surface.get('_disable_spatial_index',False):local[:]=True
        global_indices=torch.nonzero(local,as_tuple=False).reshape(-1)
        tri,centers,owners,intersection,edge,determinant,gradient,delta,lengths_sq,tangent=(a[global_indices] for a in all_arrays)
        actor_id = str(agent_ids[row]) if agent_ids is not None else None
        entry = dict(row=row, agent_id=actor_id, mode="actual_anchor_full_map",
                     association_version="source_surface_topology_v2", lane_ids=[],
                     connection_evidence=[],
                     surface_triangles=[], road_height_m=[], bridge_steps=[],
                     max_bridge_s=max_bridge_s)
        if bool(static_mask[row]) or (not anchor_only and not bool(valid_mask[row].any())):
            entry["mode"] = "preserve_static_or_invalid"
            diagnostics.append(entry)
            continue
        estimate = observe or bool(estimated_fallback_mask[row])

        def reject(reason, step, **evidence):
            detail = dict(phase="initial_anchor" if step < 0 else "future_prediction",
                          scope="current_anchor" if step < 0 else "future_prediction",
                          row=row, agent_id=actor_id, reason=reason,
                          association_version="source_surface_topology_v2",
                          failed_step=step, last_supported_step=max(-1, step-1), **evidence)
            raise HeightAssociationUnavailable(
                f"Road surface height unavailable at row {row}, step {step}: {reason}",
                diagnostics=detail)

        try:
            if not len(all_arrays[0]):
                reject("no_lane_surface_geometry", -1)
            ground = current_xyz[row, 2]-agent_lwh[row, 2]/2
            direction = torch.stack((current_heading[row].cos(), current_heading[row].sin()))
            inside, z, distance = query(current_xyz[row, :2])
            layer = inside & ((z-ground).abs() <= 1.0)
            parallel = (tangent*direction).sum(-1).abs() >= .70710678
            eligible = layer & (parallel | intersection)
            fallback = False
            if not bool(eligible.any()) and bool(layer.any()):
                nearest = int(distance.masked_fill(~layer, float("inf")).argmin())
                peers = inside & (distance <= distance[nearest]+.25)
                if float(distance[nearest]) <= 4.0 and not bool((peers & ((z-z[nearest]).abs() > .5)).any()):
                    eligible, fallback = layer, True
            if not bool(eligible.any()):
                reject("no_compatible_initial_lane_surface", -1)
            preferred = eligible & ~intersection
            choice = preferred if bool(preferred.any()) else eligible
            index = int(distance.masked_fill(~choice, float("inf")).argmin())
            peers = eligible & (distance <= distance[index]+.25)
            if bool((peers & ((z-z[index]).abs() > .5)).any()):
                reject("ambiguous_initial_layer", -1)
            residual = ground-z[index]
            previous_xy, previous_ground = current_xyz[row, :2], z[index]
            previous_lane = ids[int(owners[index])]
            entry.update(anchor_lane_id=previous_lane, anchor_triangle=int(global_indices[index]),
                         anchor_distance_m=float(distance[index]),
                         body_ground_residual_m=float(residual),
                         initial_association="unique_layer_fallback" if fallback else "heading_parallel")
            for step in range(future_xy.shape[1]):
                if not bool(valid_mask[row, step]):
                    continue
                xy = future_xy[row, step]
                if not bool(torch.isfinite(xy).all()):
                    raise ValueError("Missing finite future XY for road height")
                motion = xy-previous_xy
                motion_length = motion.norm()
                direction = motion/motion_length if float(motion_length) > 1e-3 else tangent[index]
                expected = previous_ground+(gradient[index]*motion).sum()
                inside, z, distance = query(xy)
                connected_lanes = neighbours[previous_lane]
                # Junction connectors may share a predecessor and overlap on
                # the actual road without naming one another as successors.
                # Allow a surface change only with BOTH source-graph component
                # connectivity and a shared same-layer surface at an endpoint
                # of this predicted motion step. XY proximity alone is never
                # sufficient, and a disconnected crossing deck is excluded.
                previous_inside, previous_z, _ = query(previous_xy)
                overlap_before = previous_inside & ((previous_z-previous_ground).abs() <= .5)
                overlap_ids = {ids[int(i)] for i in owners[overlap_before].tolist()}
                previous_owner = ids.index(previous_lane)
                overlap_now = bool((inside & (owners == previous_owner)
                                    & ((z-expected).abs() <= .5)).any())
                connected_lanes = set(connected_lanes)
                connected_lanes.update(lane for lane in ids
                                       if components[lane] == components[previous_lane]
                                       and (overlap_now or lane in overlap_ids))
                connected = torch.tensor([lane in connected_lanes for lane in ids],
                                         dtype=torch.bool, device=owners.device)[owners]
                eligible = inside & connected & ((z-expected).abs() <= .5)
                eligible &= ((tangent*direction).sum(-1).abs() >= .70710678) | intersection
                segment_links = set()
                if not bool(eligible.any()) and bool(inside.any()):
                    segment_links = _continuous_source_segment(surface, previous_xy, xy,
                        previous_ground, expected, previous_lane, direction)
                    segment_connected = torch.tensor([lane in segment_links for lane in ids],
                        dtype=torch.bool, device=owners.device)[owners]
                    eligible = inside & segment_connected & ((z-expected).abs() <= .5)
                    eligible &= ((tangent*direction).sum(-1).abs() >= .70710678) | intersection
                if not bool(eligible.any()):
                    reject("no_connected_motion_compatible_surface", step,
                           previous_lane_id=previous_lane,
                           supported_lane_ids=sorted({ids[int(i)] for i in owners[inside].tolist()}),
                           source_surface_kinds={ids[int(i)]:source_kinds.get(ids[int(i)],'lane')
                                                 for i in owners[inside].tolist()},
                           failed_xy=xy.tolist(), previous_xy=previous_xy.tolist(),
                           expected_road_height_m=float(expected),
                           valid_prefix_steps=step)
                preferred = eligible & ~intersection
                choice = preferred if bool(preferred.any()) else eligible
                index = int(distance.masked_fill(~choice, float("inf")).argmin())
                # All local surfaces count for layer ambiguity, including a
                # disconnected crossing deck that must not be silently selected.
                peers = inside & (distance <= distance[index]+.25)
                peers &= (z-expected).abs() <= .5
                if bool((peers & ((z-z[index]).abs() > .5)).any()):
                    reject("ambiguous_continuation_layer", step)
                new_lane = ids[int(owners[index])]
                entry["connection_evidence"].append(
                    "continuous_intermediate_source_surfaces" if new_lane in segment_links else
                    "same_lane" if new_lane == previous_lane else
                    ("explicit_source_intersection_overlap" if intersection[index] or source_kinds.get(previous_lane)=='intersection_area' else
                     "source_graph_neighbour" if new_lane in neighbours[previous_lane]
                     else "same_component_overlapping_3d_surfaces"))
                previous_lane = new_lane
                previous_ground, previous_xy = z[index], xy
                out[row, step] = previous_ground+residual+agent_lwh[row, 2]/2
                entry["lane_ids"].append(previous_lane)
                entry["surface_triangles"].append(int(global_indices[index]))
                entry["road_height_m"].append(float(previous_ground))
        except HeightAssociationUnavailable as exc:
            if not estimate:
                raise
            start = max(0, int(exc.diagnostics["failed_step"]))
            height = current_xyz[row, 2] if start == 0 else out[row, start-1]
            out[row, start:] = height
            entry.update(mode="estimated_hold_last_height" if start == 0 else "supported_then_estimated_hold_last_height",
                         reason=exc.diagnostics["reason"], estimate_start_step=start,
                         estimated_steps=[k for k in range(start, future_xy.shape[1]) if bool(valid_mask[row, k])],
                         estimate_policy="configured_hold_last" if observe else "background_fallback")
        diagnostics.append(entry)
    return out, diagnostics


def agent_center_z_from_nearest_lanelines(
    map_data: dict[str, Any] | None,
    agent_xy: torch.Tensor,
    *,
    agent_lwh: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    fallback_z: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Return agent center z from nearest laneline z plus half the agent height."""
    if agent_xy.shape[-1] < 2:
        raise ValueError(f"agent_xy must have trailing xy dims, got {agent_xy.shape}")

    target_shape = agent_xy.shape[:-1]
    if fallback_z is None:
        out_z = agent_xy.new_zeros(target_shape)
    elif torch.is_tensor(fallback_z):
        out_z = fallback_z.to(device=agent_xy.device, dtype=agent_xy.dtype).clone()
        if out_z.shape != target_shape:
            out_z = out_z.expand(target_shape).clone()
    else:
        out_z = agent_xy.new_full(target_shape, float(fallback_z))

    segments = _laneline_segments_from_map(
        map_data,
        device=agent_xy.device,
        dtype=agent_xy.dtype,
    )
    if segments is None:
        return out_z

    flat_xy = agent_xy[..., :2].reshape(-1, 2)
    flat_out_z = out_z.reshape(-1)
    query_mask = torch.isfinite(flat_xy).all(dim=-1)
    if valid_mask is not None:
        query_mask = query_mask & valid_mask.to(
            device=agent_xy.device,
            dtype=torch.bool,
        ).reshape(-1)
    if not bool(query_mask.any().item()):
        return out_z

    flat_out_z[query_mask] = (
        _nearest_segment_z(
            flat_xy[query_mask],
            segments,
        )
        + _agent_half_height(
            agent_lwh,
            target_shape=target_shape,
            device=agent_xy.device,
            dtype=agent_xy.dtype,
        ).reshape(-1)[query_mask]
    )
    return out_z


def _agent_half_height(
    agent_lwh: torch.Tensor | None,
    *,
    target_shape: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if agent_lwh is None:
        return torch.zeros(target_shape, device=device, dtype=dtype)
    half_height = agent_lwh.to(device=device, dtype=dtype)[..., 2] * 0.5
    while half_height.ndim < len(target_shape):
        half_height = half_height.unsqueeze(-1)
    return half_height.expand(target_shape)


def _laneline_segments_from_map(
    map_data: dict[str, Any] | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if not map_data:
        return None

    segment_chunks: list[torch.Tensor] = []
    for map_key in LANELINE_MAP_KEYS:
        map_layer = map_data.get(map_key)
        if not isinstance(map_layer, dict):
            continue
        polylines = map_layer.get("polylines")
        if polylines is None:
            continue
        segment_chunks.extend(
            _segments_from_polylines(polylines, device=device, dtype=dtype)
        )

    if not segment_chunks:
        return None
    return torch.cat(segment_chunks, dim=0)


def _segments_from_polylines(
    polylines: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    if isinstance(polylines, (list, tuple)):
        chunks: list[torch.Tensor] = []
        for polyline in polylines:
            chunks.extend(
                _segments_from_polylines(polyline, device=device, dtype=dtype)
            )
        return chunks

    polyline_tensor = torch.as_tensor(polylines, device=device, dtype=dtype)
    if polyline_tensor.ndim == 2:
        polyline_tensor = polyline_tensor.unsqueeze(0)
    if polyline_tensor.ndim != 3 or polyline_tensor.shape[-1] < 3:
        return []
    if polyline_tensor.shape[1] < 2:
        return []

    start = polyline_tensor[:, :-1, :3].reshape(-1, 3)
    end = polyline_tensor[:, 1:, :3].reshape(-1, 3)
    segment_xy = end[:, :2] - start[:, :2]
    valid = (
        torch.isfinite(start).all(dim=-1)
        & torch.isfinite(end).all(dim=-1)
        & (segment_xy.square().sum(dim=-1) > 1e-12)
    )
    if not bool(valid.any().item()):
        return []
    return [torch.stack((start[valid], end[valid]), dim=1)]


def _nearest_segment_z(
    query_xy: torch.Tensor,
    segments: torch.Tensor,
    *,
    chunk_size: int = 2048,
) -> torch.Tensor:
    segment_start_xy = segments[:, 0, :2]
    segment_delta_xy = segments[:, 1, :2] - segment_start_xy
    segment_start_z = segments[:, 0, 2]
    segment_delta_z = segments[:, 1, 2] - segment_start_z
    segment_len_sq = segment_delta_xy.square().sum(dim=-1).clamp_min(1e-12)

    nearest_z = query_xy.new_empty((query_xy.shape[0],))
    for chunk_start in range(0, int(query_xy.shape[0]), int(chunk_size)):
        chunk_stop = min(chunk_start + int(chunk_size), int(query_xy.shape[0]))
        chunk_xy = query_xy[chunk_start:chunk_stop]
        rel_xy = chunk_xy[:, None, :] - segment_start_xy[None, :, :]
        t = (
            (rel_xy * segment_delta_xy[None, :, :]).sum(dim=-1)
            / segment_len_sq[None, :]
        ).clamp(0.0, 1.0)
        closest_xy = segment_start_xy[None, :, :] + (
            t[..., None] * segment_delta_xy[None, :, :]
        )
        closest_dist_sq = (chunk_xy[:, None, :] - closest_xy).square().sum(dim=-1)
        nearest_segment_idx = closest_dist_sq.argmin(dim=-1)
        nearest_t = t[
            torch.arange(chunk_xy.shape[0], device=query_xy.device),
            nearest_segment_idx,
        ]
        nearest_z[chunk_start:chunk_stop] = segment_start_z[nearest_segment_idx] + (
            nearest_t * segment_delta_z[nearest_segment_idx]
        )
    return nearest_z
