"""Validate cached observations and remove every non-input field."""
from __future__ import annotations

from collections.abc import Mapping
import pickle
from pathlib import Path

from .contracts import scenario_id


def _tensor(value, *, dtype=None):
    import torch
    return torch.as_tensor(value, dtype=dtype).detach().cpu().clone()


def history_scene(raw, *, fallback_id=None):
    """Return a fresh 11-frame, version-2 history cache, with no future labels."""
    import torch
    if not isinstance(raw, Mapping) and hasattr(raw, "to_dict"):
        raw = raw.to_dict()
    if not isinstance(raw, Mapping):
        raise ValueError("scene cache must contain a mapping or HeteroData")
    version = torch.as_tensor(raw.get("afm_cache_version", -1))
    if version.numel() != 1 or int(version.item()) != 2:
        raise ValueError("inference requires causal VAST cache version 2; rebuild older caches")
    sid = scenario_id(raw.get("scenario_id", fallback_id))
    agent = raw["agent"]
    ids = _tensor(agent["id"], dtype=torch.long)
    n = ids.numel()
    if ids.ndim != 1 or not n or ids.unique().numel() != n:
        raise ValueError("agent IDs must be a nonempty vector with unique entries")
    shapes = _tensor(agent["shape"], dtype=torch.float32)
    types = _tensor(agent["type"], dtype=torch.long)
    if shapes.shape != (n, 3) or not torch.isfinite(shapes).all() or not (shapes > 0).all():
        raise ValueError("agent shape must be finite positive [N,3] length,width,height")
    if types.shape != (n,) or not ((types >= 0) & (types <= 2)).all():
        raise ValueError("agent type must be [N] with vehicle=0, pedestrian=1, cyclist=2")
    valid = _tensor(agent["valid_mask"], dtype=torch.bool)
    if valid.ndim != 2 or valid.shape[0] != n or valid.shape[1] < 11:
        raise ValueError("agent validity must contain at least 11 observed frames")
    valid = valid[:, :11].clone()
    if not valid[:, -1].all():
        raise ValueError("cache agents must all be valid at current frame 10")
    result_agent = {"num_nodes": n, "id": ids, "type": types, "shape": shapes,
                    "valid_mask": valid}
    for key, trailing in (("position", (3,)), ("heading", ()), ("velocity", (2,))):
        tensor = _tensor(agent[key], dtype=torch.float32)
        if tensor.ndim != 2 + len(trailing) or tensor.shape[0] != n or tensor.shape[1] < 11 or tensor.shape[2:] != trailing:
            raise ValueError(f"agent {key} must be [N,T{',' if trailing else ''}{','.join(map(str, trailing))}] with T>=11")
        tensor = tensor[:, :11].clone()
        mask = valid.reshape(valid.shape + (1,) * len(trailing)).expand_as(tensor)
        if not torch.isfinite(tensor[mask]).all():
            raise ValueError(f"valid observed agent {key} values must be finite")
        result_agent[key] = tensor.masked_fill(~mask, 0.0)
    role = _tensor(agent.get("role", torch.zeros(n, 3)), dtype=torch.bool)
    if role.shape != (n, 3):
        raise ValueError("agent role must be [N,3]")
    role[:, 1:] = False
    result_agent["role"] = role
    map_save = {key: _tensor(raw["map_save"][key], dtype=torch.float32)
                for key in ("traj_pos", "traj_theta")}
    p = map_save["traj_pos"].shape[0]
    if p < 1 or map_save["traj_pos"].shape != (p, 3, 2) or map_save["traj_theta"].shape != (p,):
        raise ValueError("map_save must contain traj_pos [P,3,2] and traj_theta [P], P>0")
    if not all(torch.isfinite(v).all() for v in map_save.values()):
        raise ValueError("map geometry must be finite")
    tokens = {"num_nodes": p}
    for key, upper in (("type", 10), ("pl_type", 4), ("light_type", 5)):
        value = _tensor(raw["pt_token"][key], dtype=torch.long)
        if value.shape != (p,) or not ((value >= 0) & (value < upper)).all():
            raise ValueError(f"pt_token.{key} must be [P] with values in [0,{upper})")
        tokens[key] = value
    result = {"scenario_id": sid, "afm_cache_version": 2,
              "agent": result_agent, "map_save": map_save, "pt_token": tokens}
    if "road_edges" in raw:
        result["road_edges"] = validate_road_edges(raw["road_edges"])
    return result


def validate_road_edges(values):
    import torch
    result = []
    for line in values:
        line = _tensor(line, dtype=torch.float32)
        if line.ndim != 2 or line.shape[0] < 2 or line.shape[1] != 3 or not torch.isfinite(line).all():
            raise ValueError("road_edges must be finite polylines [point>=2,3] in global metres")
        result.append(line)
    return result


def padded_model_scene(scene):
    """Pad unused future slots because the frozen processor requires T>=31.

    No padding state is valid or observed. The model still slices only frames
    0..10 through its original history_only implementation.
    """
    import torch
    agent = dict(scene["agent"])
    for key in ("position", "heading", "velocity", "valid_mask"):
        value = agent[key]
        padding = torch.zeros((value.shape[0], 80, *value.shape[2:]), dtype=value.dtype)
        agent[key] = torch.cat((value, padding), dim=1)
    return {"scenario_id": scene["scenario_id"], "afm_cache_version": 2,
            "agent": agent, "map_save": scene["map_save"], "pt_token": scene["pt_token"]}


def load_scene(path, *, road_edges_dir=None):
    path = Path(path)
    with path.open("rb") as handle:
        raw = pickle.load(handle)
    scene = history_scene(raw, fallback_id=path.stem)
    if road_edges_dir is not None:
        with (Path(road_edges_dir) / f"{scene['scenario_id']}.pkl").open("rb") as handle:
            roads = pickle.load(handle)
        if not isinstance(roads, Mapping) or "road_edges" not in roads:
            raise ValueError("road-edge cache must contain a road_edges field")
        if "scenario_id" in roads and str(roads["scenario_id"]) != scene["scenario_id"]:
            raise ValueError("road-edge cache scenario_id disagrees with input cache")
        scene["road_edges"] = validate_road_edges(roads["road_edges"])
    return scene
