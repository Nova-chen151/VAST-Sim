"""Continuous logged-window preparation for VAST training and validation."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
from torch import Tensor, nn

from vast.data.scene_cache import validate_causal_cache
from vast.utils.kinematic_action import RatioLike, sequential_action_targets


class AgentProcessor(nn.Module):
    """Sample legal 10 Hz windows and build sequential kinematic action targets."""

    def __init__(
        self,
        num_historical_steps: int = 11,
        prediction_horizon: int = 20,
        window_mode: str = "random",
        window_stride: int = 1,
        validation_origin: int = 10,
        no_slip_ratio: RatioLike = 0.0,
        nonholonomic_lateral_target: str = "local_projection",
        reconstruction_filter: Optional[Mapping[str, Any]] = None,
        require_causal_cache: bool = False,
    ) -> None:
        super().__init__()
        if num_historical_steps < 2 or prediction_horizon < 1:
            raise ValueError("history and prediction horizons must be positive")
        if window_mode not in {"random", "fixed", "enumerate"}:
            raise ValueError("window_mode must be random, fixed, or enumerate")
        if window_stride <= 0:
            raise ValueError("window_stride must be positive")
        self.num_historical_steps = int(num_historical_steps)
        self.prediction_horizon = int(prediction_horizon)
        self.window_mode = window_mode
        self.window_stride = int(window_stride)
        self.validation_origin = int(validation_origin)
        self.no_slip_ratio = no_slip_ratio
        self.nonholonomic_lateral_target = nonholonomic_lateral_target
        self.require_causal_cache = bool(require_causal_cache)
        self._warned_legacy_cache = False
        reconstruction_filter = dict(reconstruction_filter or {})
        self.reconstruction_filter_enabled = bool(reconstruction_filter.get("enabled", False))
        self.position_threshold = reconstruction_filter.get("position_threshold")
        self.heading_threshold = reconstruction_filter.get("heading_threshold")
        if self.reconstruction_filter_enabled and (
            self.position_threshold is None or self.heading_threshold is None
        ):
            raise ValueError(
                "enabled reconstruction_filter requires position_threshold and heading_threshold"
            )
        self.register_buffer("enumeration_counter", torch.zeros((), dtype=torch.long), persistent=False)

    def legal_origins(self, total_steps: int) -> list[int]:
        first = self.num_historical_steps - 1
        last = total_steps - self.prediction_horizon - 1
        if last < first:
            raise ValueError(
                f"trajectory with {total_steps} steps cannot fit L={self.num_historical_steps}, "
                f"H={self.prediction_horizon}"
            )
        origins = list(range(first, last + 1, self.window_stride))
        if origins[-1] != last:
            origins.append(last)
        return origins

    def _origins(self, agent_batch: Tensor, num_graphs: int, total_steps: int) -> Tensor:
        candidates = self.legal_origins(total_steps)
        if self.training and self.window_mode == "random":
            indices = torch.randint(
                len(candidates), (num_graphs,), device=agent_batch.device
            )
            return torch.tensor(candidates, device=agent_batch.device)[indices]
        if self.training and self.window_mode == "enumerate":
            start = int(self.enumeration_counter.item())
            self.enumeration_counter.add_(num_graphs)
            return torch.tensor(
                [candidates[(start + graph) % len(candidates)] for graph in range(num_graphs)],
                device=agent_batch.device,
            )
        origin = self.validation_origin
        if origin not in candidates:
            raise ValueError(
                f"fixed validation_origin={origin} is not legal; candidates span "
                f"[{candidates[0]}, {candidates[-1]}]"
            )
        return torch.full((num_graphs,), origin, device=agent_batch.device, dtype=torch.long)

    @staticmethod
    def _slice_by_graph(source: Tensor, batch: Tensor, origins: Tensor, before: int, after: int) -> Tensor:
        """Slice `[N,T,...]` around a per-graph origin without cross-graph reads."""

        steps = origins[batch].unsqueeze(1) + torch.arange(
            -before, after, device=source.device
        )
        index_shape = steps.shape + (1,) * (source.ndim - 2)
        indices = steps.reshape(index_shape).expand(-1, -1, *source.shape[2:])
        return source.gather(1, indices)

    def history_only(self, data) -> dict[str, Tensor]:
        """Prepare encoder history without indexing any future pose or target."""

        causal_cache = validate_causal_cache(
            data, required=self.require_causal_cache, warn=not self._warned_legacy_cache
        )
        if not causal_cache:
            self._warned_legacy_cache = True
        agent = data["agent"]
        position_all = agent["position"]
        heading_all = agent["heading"]
        velocity_all = agent["velocity"]
        valid_all = agent["valid_mask"].bool()
        batch = agent["batch"].long()
        reported_num_graphs = getattr(data, "num_graphs", None)
        num_graphs = (
            int(reported_num_graphs)
            if reported_num_graphs is not None
            else (int(batch.max().item()) + 1 if batch.numel() else 0)
        )
        n_agent, total_steps = valid_all.shape
        origins = self._origins(batch, num_graphs, total_steps)
        history_count = self.num_historical_steps
        # Slice start is origin-L+1 and stop is origin+1 for the encoder history.
        history_position_xyz = self._slice_by_graph(
            position_all, batch, origins, history_count - 1, 1
        )
        history_position = history_position_xyz[..., :2].contiguous()
        history_heading = self._slice_by_graph(
            heading_all, batch, origins, history_count - 1, 1
        )
        history_velocity = self._slice_by_graph(
            velocity_all, batch, origins, history_count - 1, 1
        )
        history_valid = self._slice_by_graph(
            valid_all, batch, origins, history_count - 1, 1
        ).bool()
        train_mask = agent.get(
            "train_mask", torch.ones(n_agent, dtype=torch.bool, device=batch.device)
        ).bool()
        range_agent = torch.arange(n_agent, device=batch.device)
        origin_per_agent = origins[batch]
        if position_all.shape[-1] >= 3:
            gt_z_raw = position_all[range_agent, origin_per_agent, 2]
        else:
            gt_z_raw = position_all.new_zeros(n_agent)
        source_id = agent.get("id")
        id_is_stable = source_id is not None
        agent_id = (
            source_id.long()
            if id_is_stable
            else torch.arange(n_agent, dtype=torch.long, device=batch.device)
        )
        output = {
            "num_graphs": torch.tensor(num_graphs, device=batch.device),
            "batch": batch,
            "id": agent_id,
            "id_is_stable": torch.tensor(id_is_stable, device=batch.device),
            "type": agent["type"].long(),
            "shape": agent["shape"],
            "role": agent["role"],
            "ego_mask": agent["role"][:, 0].bool(),
            "train_mask": train_mask,
            "window_origin": origins,
            "history_position": history_position,
            "history_heading": history_heading,
            "history_velocity": history_velocity,
            "history_valid": history_valid,
            "gt_z_raw": gt_z_raw,
        }
        return output

    def forward(self, data) -> dict[str, Tensor]:
        output = self.history_only(data)
        agent = data["agent"]
        position_all = agent["position"]
        heading_all = agent["heading"]
        valid_all = agent["valid_mask"].bool()
        batch = output["batch"]
        origins = output["window_origin"]
        horizon = self.prediction_horizon
        # Future starts at origin+1 and contains exactly H target poses.
        future_position = self._slice_by_graph(
            position_all, batch, origins + 1, 0, horizon
        )[..., :2].contiguous()
        future_heading = self._slice_by_graph(
            heading_all, batch, origins + 1, 0, horizon
        )
        future_valid = self._slice_by_graph(
            valid_all, batch, origins + 1, 0, horizon
        ).bool()

        targets = sequential_action_targets(
            initial_position=output["history_position"][:, -1],
            initial_heading=output["history_heading"][:, -1],
            initial_valid=output["history_valid"][:, -1],
            future_position=future_position,
            future_heading=future_heading,
            future_valid=future_valid,
            agent_type=agent["type"],
            agent_shape=agent["shape"],
            no_slip_ratio=self.no_slip_ratio,
            nonholonomic_lateral_target=self.nonholonomic_lateral_target,
            position_threshold=(
                float(self.position_threshold) if self.reconstruction_filter_enabled else None
            ),
            heading_threshold=(
                float(self.heading_threshold) if self.reconstruction_filter_enabled else None
            ),
        )
        train_mask = output["train_mask"]
        action_valid = targets.valid & train_mask.unsqueeze(-1)
        # The reachable logged prefix before reconstruction filtering. Missing
        # observations already terminate it, so the acceptance ratio measures
        # reconstruction filtering rather than counting post-gap targets.
        initial_valid = (
            output["history_valid"][:, -1]
            & torch.isfinite(output["history_position"][:, -1]).all(-1)
            & torch.isfinite(output["history_heading"][:, -1])
            & torch.isfinite(agent["shape"]).all(-1)
        )
        logged_valid = (
            future_valid
            & torch.isfinite(future_position).all(-1)
            & torch.isfinite(future_heading)
        )
        transition_valid = initial_valid.unsqueeze(-1) & logged_valid.long().cumprod(-1).bool()
        output.update({
            "future_position": future_position,
            "future_heading": future_heading,
            "future_valid": future_valid,
            "action_target": targets.action,
            "action_valid": action_valid,
            "action_transition_valid": transition_valid & train_mask.unsqueeze(-1),
            "position_reconstruction_error": targets.position_error,
            "heading_reconstruction_error": targets.heading_error,
        })
        return output
