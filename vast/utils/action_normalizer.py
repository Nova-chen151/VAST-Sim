"""Per-agent-type normalization for VAST actions and CPD scales."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional
import warnings

import torch
from torch import Tensor, nn
import yaml

from vast.data.scene_cache import validate_causal_stats

TYPE_NAMES = ("vehicle", "pedestrian", "cyclist")


def _table(stats: Mapping[str, Any], key: str) -> Tensor:
    values = []
    for name in TYPE_NAMES:
        section = stats.get("action", {}).get(name, stats.get(name, {}))
        if key not in section:
            raise ValueError(f"VAST stats missing action.{name}.{key}")
        value = section[key]
        if len(value) != 3:
            raise ValueError(f"action.{name}.{key} must contain 3 values")
        values.append(value)
    return torch.tensor(values, dtype=torch.float32)


class ActionNormalizer(nn.Module):
    """Normalize actions with a `[vehicle,pedestrian,cyclist] x 3` table."""

    def __init__(self, mean: Tensor, std: Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        if mean.shape != (3, 3) or std.shape != (3, 3):
            raise ValueError("mean and std must both be [3,3]")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("action normalization statistics must be finite")
        if (std <= 0).any():
            raise ValueError("action normalization std must be strictly positive")
        self.register_buffer("mean", mean.float().clone())
        self.register_buffer("std", std.float().clone())
        self.eps = float(eps)

    @classmethod
    def from_stats_file(
        cls,
        path: str,
        *,
        allow_synthetic_stats: bool = False,
        require_causal_stats: bool = False,
        synthetic_stats: Optional[Mapping[str, Any]] = None,
        eps: float = 1e-6,
    ) -> "ActionNormalizer":
        stats_path = Path(path)
        if stats_path.is_file():
            with stats_path.open("r", encoding="utf-8") as handle:
                stats = yaml.safe_load(handle) or {}
            generated = bool(stats.get("generated_from_training_split", False))
            if not generated and not allow_synthetic_stats:
                raise RuntimeError(
                    f"VAST statistics at {stats_path} are not marked as generated from "
                    "the training split. Run: conda run -n catk python "
                    "-m vast.data.estimate_stats --help"
                )
            if generated:
                validate_causal_stats(
                    stats, required=require_causal_stats, source=f"VAST statistics at {stats_path}"
                )
        elif allow_synthetic_stats:
            stats = synthetic_stats or synthetic_action_stats()
            warnings.warn(
                "Using explicit synthetic VAST action statistics; this is only valid "
                "for explicit development runs.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            raise FileNotFoundError(
                f"Missing VAST training statistics: {stats_path}. Use the matching "
                "assets/womd_stats.yaml distributed with this model."
            )
        return cls(_table(stats, "mean"), _table(stats, "std"), eps=eps)

    def _stats_for(self, agent_type: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        index = agent_type.long()
        if index.numel() and ((index < 0).any() or (index > 2).any()):
            raise ValueError("agent_type must use vehicle=0, pedestrian=1, cyclist=2")
        mean = self.mean.to(device=action.device, dtype=action.dtype)[index]
        std = self.std.to(device=action.device, dtype=action.dtype)[index]
        while mean.ndim < action.ndim:
            mean = mean.unsqueeze(1)
            std = std.unsqueeze(1)
        return mean, std

    def normalize(self, action: Tensor, agent_type: Tensor) -> Tensor:
        mean, std = self._stats_for(agent_type, action)
        return (action - mean) / (std + self.eps)

    def denormalize(self, normalized_action: Tensor, agent_type: Tensor) -> Tensor:
        mean, std = self._stats_for(agent_type, normalized_action)
        return normalized_action * (std + self.eps) + mean

    def forward(self, action: Tensor, agent_type: Tensor) -> Tensor:
        return self.normalize(action, agent_type)


def synthetic_action_stats() -> dict[str, Any]:
    """Explicit unit statistics for component tests, never a formal fallback."""

    return {
        "generated_from_training_split": False,
        "action": {
            name: {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
            for name in TYPE_NAMES
        },
    }
