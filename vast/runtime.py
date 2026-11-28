"""Strict loading, CUDA generation and explicit CPU reference validation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

from .contracts import (ARCHITECTURE, EXPECTED_PARAMETERS, profile_settings,
                        scene_seed, validate_delivery)
from .scene import padded_model_scene


def execution_device_name(value):
    if value == "cpu":
        return value
    if not re.fullmatch(r"cuda(?::[0-9]+)?", value):
        raise ValueError("device must be cuda:N or explicit cpu (reference validation only)")
    return "cuda:0" if value == "cuda" else value


def _synchronize(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint, stats, map_token, *, device="cuda:0"):
    """Load already materialized EMA once. Never apply EMA a second time."""
    device = execution_device_name(device)
    import torch
    from omegaconf import OmegaConf
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install the supplied GPU environment and run on an NVIDIA GPU")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    checkpoint, stats, map_token = (Path(p).expanduser().resolve() for p in (checkpoint, stats, map_token))
    for path in (checkpoint, stats, map_token):
        if not path.is_file():
            raise FileNotFoundError(path)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    source_config = validate_delivery(payload)
    config = OmegaConf.create(source_config)
    config.action.stats_file = str(stats)
    config.map_processor.map_token_file = str(map_token)
    backend = "cuda" if device.type == "cuda" else "torch_reference"
    config.encoder.mamba.execution_backend = backend
    config.flow.execution_backend = backend
    config.initialization.mode = "scratch"
    config.initialization.shared_checkpoint = None
    config.wosac_submission.is_active = False
    config.ema.enabled = False
    config.n_vis_batch = 0
    # Keep TensorFlow off the
    # inference GPU even when a GPU-enabled TensorFlow happens to be installed.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    from vast.model.vast_model import VASTSim
    model = VASTSim(config)
    if model.architecture_version != ARCHITECTURE:
        raise RuntimeError("constructed model architecture does not match the delivery")
    count = sum(p.numel() for p in model.parameters())
    if count != EXPECTED_PARAMETERS:
        raise RuntimeError(f"expected {EXPECTED_PARAMETERS} parameters, got {count}")
    if (model.num_historical_steps, model.prediction_horizon, model.num_future_steps) != (11, 20, 80):
        raise RuntimeError("checkpoint must use 11 history / 20 prediction / 80 future steps")
    model._validate_checkpoint_statistics(payload)
    state = payload["state_dict"]
    target = model.state_dict()
    missing, extra = sorted(set(target) - set(state)), sorted(set(state) - set(target))
    wrong = [name for name in set(target) & set(state)
             if not isinstance(state[name], torch.Tensor) or state[name].shape != target[name].shape]
    if missing or extra or wrong:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:8]}, unexpected={extra[:8]}, shape={wrong[:8]}")
    for name, tensor in state.items():
        if tensor.dtype != target[name].dtype:
            raise RuntimeError(f"checkpoint dtype mismatch for {name}: {tensor.dtype} versus {target[name].dtype}")
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all():
            raise RuntimeError(f"checkpoint contains nonfinite weights: {name}")
    model.load_state_dict(state, strict=True)
    model = model.to(device=device, dtype=torch.float32).eval()
    rollout = model.closed_loop_rollout
    rollout.noise_scale, rollout.num_ode_steps, rollout.commit_steps = 0.85, 8, 5
    if rollout.solver != "heun":
        raise RuntimeError("delivery requires the Heun flow solver")
    metadata = {"model": "VAST-Sim", "architecture_version": ARCHITECTURE,
                "parameter_count": count, "weights": "ema_materialized",
                "checkpoint_sha256": sha256(checkpoint), "stats_sha256": sha256(stats),
                "map_token_sha256": sha256(map_token), "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda, "device": str(device),
                "execution_backend": backend,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    return model, device, metadata


def infer_scene(model, scene, *, device, profile="fast32", seed=None,
                candidate_batch_size=16, max_batch_agents=1024):
    import numpy as np
    import torch
    from torch_geometric.data import Batch, HeteroData
    if min(candidate_batch_size, max_batch_agents) < 1:
        raise ValueError("candidate batch size and agent budget must be positive")
    settings = profile_settings(profile, has_road_edges=bool(scene.get("road_edges")))
    seed = scene_seed(scene["scenario_id"], override=seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    batch = Batch.from_data_list([HeteroData(padded_model_scene(scene))]).to(device)
    _synchronize(torch, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with torch.inference_mode():
        token_map, history = model.prepare_closed_loop_batch(batch)
        predictions = model.closed_loop_rollout.rollout_candidates(
            token_map, history, candidate_count=settings["candidate_count"],
            candidate_batch_size=candidate_batch_size, max_batch_agents=max_batch_agents,
            seed_base=seed)
        _synchronize(torch, device)
        generated = time.perf_counter()
        if settings["road_selection"]:
            from scripts.diagnostics.road_selection import apply_road_selection
            predictions, selection = apply_road_selection(
                predictions, history, scene["road_edges"], keep=32)
            selected_indices = selection["selected_indices"]
        else:
            selection = {"candidate_count": 32, "selected_count": 32, "replaced_count": 0}
            selected_indices = list(range(32))
        _synchronize(torch, device)
        selected = time.perf_counter()
        n = scene["agent"]["id"].numel()
        for key, shape in {"pred_traj": (n, 32, 80, 2), "pred_head": (n, 32, 80),
                           "pred_z": (n, 32, 80)}.items():
            value = predictions[key]
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise RuntimeError(f"invalid model output {key}: expected finite {shape}, got {tuple(value.shape)}")
        arrays = {"agent_ids": scene["agent"]["id"].numpy(),
                  "global_xy": predictions["pred_traj"].detach().cpu().numpy(),
                  "heading": predictions["pred_head"].detach().cpu().numpy(),
                  "z": predictions["pred_z"].detach().cpu().numpy(),
                  "selected_indices": np.asarray(selected_indices, dtype=np.int64)}
        _synchronize(torch, device)
        copied = time.perf_counter()
    metadata = {"scenario_id": scene["scenario_id"], "seed": seed, "profile": profile,
                **settings, "solver": "heun", "history_steps": 11, "future_steps": 80,
                "step_seconds": 0.1, "coordinate_frame": "WOMD global XY metres",
                "heading_units": "radians", "z_policy": "repeat observed frame-10 z",
                "agent_count": n, "candidate_batch_size_limit": candidate_batch_size,
                "max_batch_agents": max_batch_agents,
                "generation_seconds": generated - started,
                "road_selection_seconds": selected - generated,
                "output_transfer_and_validation_seconds": copied - selected,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "timer_scope": "generation includes map/history preparation; excludes model/cache load, initial device transfer, and file writes",
                "input_policy": "11 observed frames; future zero padding invalid; target roles removed",
                "selection": selection}
    return arrays, metadata


def save_result(folder, arrays, metadata, *, overwrite=False):
    import numpy as np
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identifier = metadata["scenario_id"]
    target = folder / f"{identifier}.npz"
    sidecar = target.with_suffix(".json")
    if not overwrite and (target.exists() or sidecar.exists()):
        raise FileExistsError(f"output already exists: {target}; use --overwrite to replace it")
    serialized = json.dumps(metadata, indent=2, allow_nan=False)
    temporary = target.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays, scenario_id=np.asarray(identifier),
                            metadata_json=np.asarray(serialized))
    temporary.replace(target)
    temporary_json = sidecar.with_suffix(".json.tmp")
    temporary_json.write_text(serialized + "\n", encoding="utf-8")
    temporary_json.replace(sidecar)
    return target
