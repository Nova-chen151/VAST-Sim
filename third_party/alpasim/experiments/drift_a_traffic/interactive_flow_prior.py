"""Restore the interactive flow prior and sample joint kinematic rollouts."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import torch

HISTORY_STEPS = 11
MODEL_STEPS = 20
WINDOW_STEPS = 5
ROLLOUT_STEPS = 80
DT_S = 0.1
SEED_ROOT = 2026111601


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_interactive_flow_prior(settings, device="cuda:0"):
    """Verify the pinned natural prior and use the shared VAST strict EMA loader."""
    from vast.runtime import load_model
    checkpoint = Path(settings["checkpoint"]).resolve()
    tokens = Path(settings["map_tokens"]).resolve()
    if (file_sha256(checkpoint) != settings["checkpoint_sha256"]
            or file_sha256(tokens) != settings["map_tokens_sha256"]):
        raise ValueError("Prior checkpoint or token digest differs from its manifest")
    import vast
    root = Path(vast.__file__).resolve().parent.parent
    model, _, meta = load_model(checkpoint, root / "assets/womd_stats.yaml", tokens, device=device)
    model.requires_grad_(False)
    info = {
        "checkpoint_sha256": meta["checkpoint_sha256"], "map_token_sha256": meta["map_token_sha256"],
        "weight_source": "ema", "architecture": model.architecture_version,
        "history_steps": HISTORY_STEPS, "action_window_steps": MODEL_STEPS,
        "rollout_steps": ROLLOUT_STEPS, "window_steps": WINDOW_STEPS,
        "step_seconds": DT_S, "solver": "heun", "ode_steps": 8,
        "noise_scale": 0.85, "seed_root": SEED_ROOT,
    }
    return model, info


def scene_seed(scene_id, elapsed_steps):
    scene_bits = int.from_bytes(hashlib.sha256(scene_id.encode()).digest()[:4], "big")
    return (SEED_ROOT + scene_bits) % (2**31 - 1) + 104729 * (elapsed_steps // WINDOW_STEPS)


@torch.inference_mode()
def generate_joint_trajectories(model, scene, seed, *, device="cuda:0"):
    """Sample a joint rollout from encoded agent history and road context."""
    from vast.scene import padded_model_scene
    from vast.utils.closed_loop import ClosedLoopRollout
    from torch_geometric.data import Batch, HeteroData

    batch = Batch.from_data_list([HeteroData(padded_model_scene(scene))]).to(device)
    tokens, history = model.prepare_closed_loop_batch(batch)
    keys = (*ClosedLoopRollout.HISTORY_KEYS, "id", "id_is_stable")
    history = {key: value for key, value in history.items() if key in keys}
    rollout = model.closed_loop_rollout.rollout_candidates(
        tokens, history, candidate_count=1, candidate_batch_size=1, seed_base=seed,
    )
    positions = rollout["pred_traj"][:, 0].cpu().numpy()
    headings = rollout["pred_head"][:, 0].cpu().numpy()
    if positions.shape != (len(history["batch"]), ROLLOUT_STEPS, 2) or headings.shape != positions.shape[:2]:
        raise ValueError("Unexpected joint rollout shape")
    if not np.isfinite(positions).all() or not np.isfinite(headings).all():
        raise ValueError("Joint rollout contains nonfinite states")
    return positions, headings
