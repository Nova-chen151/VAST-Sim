"""Flow-ERD-style receding-horizon closed-loop inference for VAST."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

import torch
from torch import Tensor

from vast.utils.action_normalizer import ActionNormalizer
from vast.utils.flow_solver import solve_flow_ode
from vast.utils.kinematic_action import RatioLike, execute_action_sequence
from vast.metrics.trajectory_dynamics import DEFAULT_STEP_SECONDS
from vast.utils.geometry import wrap_angle


@dataclass
class VASTRolloutTrace:
    reencode_count: int
    generation_count: int
    total_nfe: int
    generated_horizons: tuple[int, ...]
    committed_steps: tuple[int, ...]
    history_lengths: tuple[int, ...]
    # Actions are local displacement increments [m, m, rad] per simulator step,
    # not velocities. Shapes are [N_agent, N_round, H, 3] and [N_agent,T,3].
    generated_normalized_action: Optional[Tensor] = None
    generated_action: Optional[Tensor] = None
    generated_action_valid: Optional[Tensor] = None
    committed_action: Optional[Tensor] = None
    committed_valid: Optional[Tensor] = None
    rollout_round: Optional[Tensor] = None
    within_commit_step: Optional[Tensor] = None
    is_chunk_boundary: Optional[Tensor] = None
    overlap_trajectory_discrepancy: Optional[Tensor] = None
    overlap_action_discrepancy: Optional[Tensor] = None
    overlap_heading_discrepancy: Optional[Tensor] = None
    rollout_seed: Optional[int] = None


class ClosedLoopRollout:
    """Generate H actions, execute H, commit B, rewrite history, repeat."""

    # This whitelist is also a leakage barrier: future/target fields are never
    # forwarded into scene encoding.
    HISTORY_KEYS = (
        "num_graphs",
        "batch",
        "type",
        "shape",
        "history_position",
        "history_heading",
        "history_velocity",
        "history_valid",
    )

    def __init__(
        self,
        decoder,
        action_normalizer: ActionNormalizer,
        no_slip_ratio: RatioLike,
        *,
        num_historical_steps: int = 11,
        num_future_steps: int = 80,
        prediction_horizon: int = 20,
        commit_steps: int = 5,
        solver: str = "heun",
        num_ode_steps: int = 8,
        noise_scale: float = 1.0,
        step_seconds: float = DEFAULT_STEP_SECONDS,
    ) -> None:
        if prediction_horizon % commit_steps != 0:
            raise ValueError("prediction_horizon must be divisible by commit_steps")
        if not (0 < commit_steps < prediction_horizon):
            raise ValueError("commit_steps must satisfy 0 < B < H")
        if num_future_steps <= 0:
            raise ValueError("num_future_steps must be positive")
        if step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        self.decoder = decoder
        self.action_normalizer = action_normalizer
        self.no_slip_ratio = no_slip_ratio
        self.num_historical_steps = int(num_historical_steps)
        self.num_future_steps = int(num_future_steps)
        self.prediction_horizon = int(prediction_horizon)
        self.commit_steps = int(commit_steps)
        self.solver = solver
        self.num_ode_steps = int(num_ode_steps)
        self.noise_scale = float(noise_scale)
        self.step_seconds = float(step_seconds)

    @staticmethod
    def _generator(device: torch.device, seed: Optional[int]) -> Optional[torch.Generator]:
        if seed is None:
            return None
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        return generator

    def rollout_candidates(
        self,
        tokenized_map: Dict[str, Tensor],
        history: Mapping[str, Tensor],
        *,
        candidate_count: int,
        candidate_batch_size: int,
        seed_base: int,
        max_batch_agents: int = 1024,
    ) -> Dict[str, Tensor]:
        """Batch independent joint candidates as disconnected scene graphs.

        Map encoding is shared, while agent histories and random streams remain
        independent. Dense scenes use fewer candidates per batch. This is an
        inference API; the training/validation rollout path stays unchanged.
        """
        if min(candidate_count, candidate_batch_size, max_batch_agents) < 1:
            raise ValueError("candidate counts, batch size and agent budget must be positive")
        n_agent = history["batch"].numel()
        if n_agent == 0:
            raise ValueError("candidate generation requires at least one agent")
        batch_size = min(candidate_count, candidate_batch_size,
                         max(1, max_batch_agents // n_agent))
        num_graphs = int(history["num_graphs"])
        map_feature = self.decoder.encode_map(tokenized_map)
        outputs = {"pred_traj": [], "pred_head": [], "pred_z": []}
        names = ("pred_traj_10hz", "pred_head_10hz", "pred_z_10hz")
        for start in range(0, candidate_count, batch_size):
            count = min(batch_size, candidate_count - start)
            offsets = torch.arange(count, device=history["batch"].device) * num_graphs
            repeated = {"num_graphs": num_graphs * count}
            for key in self.HISTORY_KEYS[1:] + ("id", "gt_z_raw"):
                if key in history:
                    value = history[key]
                    repeated[key] = value.repeat((count,) + (1,) * (value.ndim - 1))
            repeated["batch"] += offsets.repeat_interleave(n_agent)
            if "id_is_stable" in history:
                repeated["id_is_stable"] = history["id_is_stable"]
            maps = {key: value.repeat((count,) + (1,) * (value.ndim - 1))
                    for key, value in map_feature.items()}
            maps["batch"] += offsets.repeat_interleave(map_feature["batch"].numel())
            prediction = self.rollout(tokenized_map, repeated,
                seeds=range(seed_base + start, seed_base + start + count), map_feature=maps)
            for key, name in zip(outputs, names):
                value = prediction[name]
                outputs[key].append(value.reshape(count, n_agent, *value.shape[1:]).transpose(0, 1))
        return {key: torch.cat(values, dim=1) for key, values in outputs.items()}

    def rollout(
        self,
        tokenized_map: Dict[str, Tensor],
        history: Mapping[str, Tensor],
        *,
        seed: Optional[int] = None,
        seeds: Optional[Sequence[int]] = None,
        noise_scale: Optional[float] = None,
        return_trace: bool = False,
        map_feature: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Tensor | VASTRolloutTrace]:
        missing = [key for key in self.HISTORY_KEYS if key not in history]
        if missing:
            raise KeyError(f"VAST rollout history is missing keys: {missing}")
        state = {key: history[key] for key in self.HISTORY_KEYS}
        if "id" in history:
            state["id"] = history["id"]
        if "id_is_stable" in history:
            state["id_is_stable"] = history["id_is_stable"]
        if state["history_position"].shape[1] != self.num_historical_steps:
            raise ValueError("initial history length does not match num_historical_steps")

        position_history = state["history_position"].clone()
        heading_history = state["history_heading"].clone()
        velocity_history = state["history_velocity"].clone()
        valid_history = state["history_valid"].bool().clone()
        n_agent = position_history.shape[0]
        device, dtype = position_history.device, position_history.dtype
        if seeds is not None:
            if seed is not None or not len(seeds) or n_agent % len(seeds):
                raise ValueError("candidate seeds require equally sized agent groups and no scalar seed")
            generators = [self._generator(device, value) for value in seeds]
        else:
            generators = [self._generator(device, seed)]
        scale = self.noise_scale if noise_scale is None else float(noise_scale)
        encode_map = getattr(self.decoder, "encode_map", None)
        if map_feature is None and callable(encode_map):
            map_feature = encode_map(tokenized_map)
        scene_kwargs = {} if map_feature is None else {"map_feature": map_feature}

        generated_positions, generated_headings = [], []
        generated_valids, generated_actions = [], []
        horizon_actions, horizon_normalized_actions, horizon_action_valids = [], [], []
        round_indices, within_commit_indices, boundary_flags = [], [], []
        generated_horizons, committed_steps, history_lengths = [], [], []
        overlap_trajectory, overlap_action, overlap_heading = [], [], []
        previous_horizon_position = previous_horizon_heading = None
        previous_horizon_action = previous_horizon_valid = None
        total_nfe = 0
        generation_count = 0
        produced = 0
        while produced < self.num_future_steps:
            scene_agent = {
                "num_graphs": state["num_graphs"],
                "batch": state["batch"],
                "type": state["type"],
                "shape": state["shape"],
                "history_position": position_history,
                "history_heading": heading_history,
                "history_velocity": velocity_history,
                "history_valid": valid_history,
            }
            if "id" in state:
                scene_agent["id"] = state["id"]
            if "id_is_stable" in state:
                scene_agent["id_is_stable"] = state["id_is_stable"]
            # Agent history changes every round; only immutable map features are reused.
            scene = self.decoder.encode_scene(tokenized_map, scene_agent, **scene_kwargs)
            active = valid_history[:, -1] & scene["agent_context_valid"]
            action_valid = active.unsqueeze(-1).expand(-1, self.prediction_horizon)
            prepare = getattr(self.decoder, "prepare_velocity_context", None)
            prepared = None if prepare is None else prepare(scene, state["type"], action_valid)
            velocity_kwargs = {} if prepared is None else {"prepared_flow_context": prepared}
            # Preserve each candidate's original per-round RNG draws, regardless
            # of batch size. Only the expensive scene/ODE work is vectorized.
            x0 = torch.cat([torch.randn(
                (n_agent // len(generators), self.prediction_horizon, 3),
                device=device,
                dtype=dtype,
                generator=generator,
            ) for generator in generators], dim=0) * scale
            x0 = x0.masked_fill(~action_valid.unsqueeze(-1), 0.0)
            def velocity_fn(action: Tensor, flow_time_scalar: Tensor) -> Tensor:
                flow_time = flow_time_scalar.expand(n_agent)
                return self.decoder.velocity(
                    action,
                    flow_time,
                    scene,
                    state["type"],
                    action_valid,
                    **velocity_kwargs,
                )

            solution = solve_flow_ode(
                velocity_fn,
                x0,
                self.num_ode_steps,
                self.solver,
                action_valid,
            )
            if return_trace:
                total_nfe += solution.nfe
            normalized_action = solution.sample
            action = self.action_normalizer.denormalize(
                normalized_action, state["type"]
            ).masked_fill(~action_valid.unsqueeze(-1), 0.0)
            # action[...,0:2] is a local displacement in metres per 10 Hz step;
            # action[...,2] is a heading increment in radians per step.
            horizon_position, horizon_heading = execute_action_sequence(
                position_history[:, -1],
                heading_history[:, -1],
                action,
                state["type"],
                state["shape"],
                self.no_slip_ratio,
                action_valid,
            )
            if return_trace and previous_horizon_position is not None:
                # Adjacent-round diagnostics are computed for every model,
                # including A1 without conditioning.  They never enter the ODE.
                shared = self.prediction_horizon - self.commit_steps
                overlap_valid = (
                    previous_horizon_valid[:, self.commit_steps :]
                    & action_valid[:, :shared]
                )
                count = overlap_valid.sum().clamp_min(1)
                trajectory_error = torch.linalg.vector_norm(
                    horizon_position[:, :shared]
                    - previous_horizon_position[:, self.commit_steps :],
                    dim=-1,
                )
                action_error = torch.linalg.vector_norm(
                    action[:, :shared]
                    - previous_horizon_action[:, self.commit_steps :], dim=-1
                )
                heading_error = wrap_angle(
                    horizon_heading[:, :shared]
                    - previous_horizon_heading[:, self.commit_steps :]
                ).abs()
                overlap_trajectory.append(
                    (trajectory_error * overlap_valid).sum() / count
                )
                overlap_action.append((action_error * overlap_valid).sum() / count)
                overlap_heading.append((heading_error * overlap_valid).sum() / count)
            if return_trace:
                previous_horizon_position = horizon_position.detach()
                previous_horizon_heading = horizon_heading.detach()
                previous_horizon_action = action.detach()
                previous_horizon_valid = action_valid.detach()
                generated_horizons.append(horizon_position.shape[1])

            commit = min(self.commit_steps, self.num_future_steps - produced)
            commit_position = horizon_position[:, :commit]
            commit_heading = horizon_heading[:, :commit]
            commit_valid = active[:, None].expand(-1, commit)
            previous_position = torch.cat(
                (position_history[:, -1:], commit_position[:, :-1]), dim=1
            )
            commit_velocity = (commit_position - previous_position) / self.step_seconds
            commit_velocity = commit_velocity.masked_fill(~commit_valid.unsqueeze(-1), 0.0)

            generated_positions.append(commit_position)
            generated_headings.append(commit_heading)
            if return_trace:
                generated_valids.append(commit_valid)
                generated_actions.append(action[:, :commit])
                horizon_actions.append(action)
                horizon_normalized_actions.append(normalized_action)
                horizon_action_valids.append(action_valid)
                round_indices.append(
                    torch.full(
                        (commit,), generation_count + 1, dtype=torch.long, device=device
                    )
                )
                within_commit_indices.append(
                    torch.arange(1, commit + 1, dtype=torch.long, device=device)
                )
                boundary = torch.zeros(commit, dtype=torch.bool, device=device)
                if generation_count > 0:
                    boundary[0] = True
                boundary_flags.append(boundary)
                committed_steps.append(commit)
            position_history = torch.cat((position_history, commit_position), dim=1)[
                :, -self.num_historical_steps :
            ]
            heading_history = torch.cat((heading_history, commit_heading), dim=1)[
                :, -self.num_historical_steps :
            ]
            velocity_history = torch.cat((velocity_history, commit_velocity), dim=1)[
                :, -self.num_historical_steps :
            ]
            valid_history = torch.cat((valid_history, commit_valid), dim=1)[
                :, -self.num_historical_steps :
            ]
            if return_trace:
                history_lengths.append(position_history.shape[1])
            produced += commit
            generation_count += 1

        pred_traj = torch.cat(generated_positions, dim=1)
        pred_head = torch.cat(generated_headings, dim=1)
        if pred_traj.shape != (n_agent, self.num_future_steps, 2):
            raise RuntimeError("closed-loop rollout did not produce the exact requested shape")
        z = history.get("gt_z_raw", position_history.new_zeros(n_agent))
        pred_z = z.unsqueeze(-1).expand(-1, self.num_future_steps)
        output: Dict[str, Tensor | VASTRolloutTrace] = {
            "pred_traj_10hz": pred_traj,
            "pred_head_10hz": pred_head,
            "pred_z_10hz": pred_z,
        }
        if return_trace:
            output["trace"] = VASTRolloutTrace(
                reencode_count=generation_count,
                generation_count=generation_count,
                total_nfe=total_nfe,
                generated_horizons=tuple(generated_horizons),
                committed_steps=tuple(committed_steps),
                history_lengths=tuple(history_lengths),
                generated_normalized_action=torch.stack(
                    horizon_normalized_actions, dim=1
                ),
                generated_action=torch.stack(horizon_actions, dim=1),
                generated_action_valid=torch.stack(horizon_action_valids, dim=1),
                committed_action=torch.cat(generated_actions, dim=1),
                committed_valid=torch.cat(generated_valids, dim=1),
                rollout_round=torch.cat(round_indices),
                within_commit_step=torch.cat(within_commit_indices),
                is_chunk_boundary=torch.cat(boundary_flags),
                overlap_trajectory_discrepancy=(
                    torch.stack(overlap_trajectory)
                    if overlap_trajectory
                    else position_history.new_empty(0)
                ),
                overlap_action_discrepancy=(
                    torch.stack(overlap_action)
                    if overlap_action
                    else position_history.new_empty(0)
                ),
                overlap_heading_discrepancy=(
                    torch.stack(overlap_heading)
                    if overlap_heading
                    else position_history.new_empty(0)
                ),
                rollout_seed=seed,
            )
        return output
