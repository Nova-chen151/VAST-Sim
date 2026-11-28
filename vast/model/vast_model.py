"""VAST-Sim Mamba model for agent-type-aware action flow matching."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict
import warnings

import hydra
import torch
import yaml
from lightning import LightningModule
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR

from vast.datamodules.agent_processor import AgentProcessor
from vast.metrics import WOSACMetrics, WOSACSubmission, minADE
from vast.metrics.cpd import compute_batched_cpd
from vast.modules.scene_decoder import SceneDecoder
from vast.modules.map_encoder import MapEncoder
from vast.tokens.map_token_processor import MapTokenProcessor
from vast.utils.action_normalizer import ActionNormalizer
from vast.utils.closed_loop import ClosedLoopRollout
from vast.utils.flow_matching import (
    masked_flow_matching_mse,
    masked_flow_matching_channel_mse,
    predicted_clean_endpoint,
    sample_affine_ot,
)
from vast.utils.kinematic_action import (
    PEDESTRIAN,
    _ratio_tensor,
    action_channel_mask,
    execute_action_sequence,
)
from vast.utils.ema import ExponentialMovingAverage, materialize_ema_state_dict
from vast.support.wosac_utils import get_scenario_id_int_tensor, get_scenario_rollouts, stable_scenario_seed


def resolved_config_section(config, path: str) -> Dict[str, Any]:
    """Return an optional OmegaConf mapping as a plain, resolved dictionary."""

    value = OmegaConf.select(config, path, default=None)
    if value is None:
        return {}
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, dict):
        raise TypeError(f"configuration section {path} must be a mapping")
    return dict(value)


def cosine_lr_multiplier(
    current_step: int, warmup_steps: int, total_steps: int, min_ratio: float
) -> float:
    """Optimizer-step cosine schedule used by VAST training."""

    step = int(current_step) + 1
    if warmup_steps > 0 and step < warmup_steps:
        return min_ratio + (1 - min_ratio) * step / warmup_steps
    denominator = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / denominator)
    return min_ratio + 0.5 * (1 - min_ratio) * (
        1.0 + math.cos(math.pi * progress)
    )


class VASTSim(LightningModule):
    """VAST-Sim Mamba simulator for natural traffic generation."""

    def __init__(self, model_config) -> None:
        super().__init__()
        cfg = OmegaConf.to_container(model_config, resolve=True)
        # Checkpoints must retain selected values without their caller's Hydra context.
        model_config = OmegaConf.create(cfg)
        self.save_hyperparameters({"model_config": model_config})
        self.model_config = model_config
        self.architecture_version = str(
            OmegaConf.select(model_config, "architecture_version", default="unversioned")
        )
        self.lr = float(model_config.lr)
        self.lr_warmup_steps = int(model_config.lr_warmup_steps)
        self.lr_total_steps = int(model_config.lr_total_steps)
        self.lr_min_ratio = float(model_config.lr_min_ratio)
        self._legacy_lr_scheduler_restored = False
        self.diagnostics_interval_steps = int(
            OmegaConf.select(model_config, "diagnostics_interval_steps", default=500)
        )
        configured_flow_seed = OmegaConf.select(
            model_config, "flow_training_seed", default=None
        )
        self.flow_training_seed = (
            None if configured_flow_seed is None else int(configured_flow_seed)
        )
        self.flow_training_noise_scale = float(
            OmegaConf.select(model_config, "flow_training_noise_scale", default=1.0)
        )
        if (
            not math.isfinite(self.flow_training_noise_scale)
            or self.flow_training_noise_scale <= 0
        ):
            raise ValueError("flow_training_noise_scale must be finite and positive")
        self.num_historical_steps = int(model_config.encoder.num_historical_steps)
        self.prediction_horizon = int(model_config.action.prediction_horizon)
        self.num_future_steps = int(model_config.decoder.num_future_steps)
        self.nonholonomic_lateral_target = str(
            model_config.action.nonholonomic_lateral_target
        )
        self.nonholonomic_lateral_loss_weight = float(
            model_config.action.nonholonomic_lateral_loss_weight
        )
        channel_names = ("a_parallel", "a_perp", "a_psi")
        self.flow_loss_channel_names = channel_names
        self.register_buffer(
            "flow_loss_channel_weights",
            torch.tensor(
                [
                    float(
                        OmegaConf.select(
                            model_config,
                            f"flow_loss_channel_weights.{name}",
                            default=1.0,
                        )
                    )
                    for name in channel_names
                ],
                dtype=torch.float32,
            ),
            persistent=False,
        )
        if (self.flow_loss_channel_weights < 0).any():
            raise ValueError("flow loss channel weights must be non-negative")

        self.action_refiner_config = resolved_config_section(
            model_config, "action_refiner"
        )
        self.future_interaction_config = resolved_config_section(
            model_config, "future_interaction"
        )
        self.type_velocity_residual_config = resolved_config_section(
            model_config, "type_velocity_residual"
        )

        self.map_processor = MapTokenProcessor(**model_config.map_processor)
        stats_path = str(model_config.action.stats_file)
        allow_synthetic = bool(model_config.action.allow_synthetic_stats)
        require_causal_cache = bool(
            OmegaConf.select(model_config, "action.require_causal_cache", default=False)
        )
        self.action_normalizer = ActionNormalizer.from_stats_file(
            stats_path, allow_synthetic_stats=allow_synthetic,
            require_causal_stats=require_causal_cache,
        )
        stats = self._load_stats(stats_path)
        for type_name, section in stats.get("action", {}).items():
            if isinstance(section, dict) and section.get("observed") is False:
                warnings.warn(
                    f"VAST stats for {type_name} were not observed in the training data; "
                    f"using {section.get('source', 'fallback')} normalization.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        generated_stats = bool(stats.get("generated_from_training_split", False))
        if generated_stats:
            no_slip_ratio = stats.get("no_slip_ratio", {})
        elif allow_synthetic:
            no_slip_ratio = OmegaConf.to_container(
                model_config.action.synthetic_no_slip_ratio, resolve=True
            )
            warnings.warn(
                "VASTSim is using explicit synthetic no-slip ratios for development.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:  # ActionNormalizer already raises; retained as a defensive invariant.
            raise RuntimeError("formal VAST requires training-split statistics")

        reconstruction_filter = OmegaConf.to_container(
            model_config.action.reconstruction_filter, resolve=True
        )
        if reconstruction_filter.get("enabled") and generated_stats:
            estimated_filter = stats.get("reconstruction_filter", {})
            reconstruction_filter["position_threshold"] = estimated_filter.get(
                "position_threshold"
            )
            reconstruction_filter["heading_threshold"] = estimated_filter.get(
                "heading_threshold"
            )

        self.agent_processor = AgentProcessor(
            num_historical_steps=self.num_historical_steps,
            prediction_horizon=self.prediction_horizon,
            window_mode=str(model_config.action.window_mode),
            window_stride=int(model_config.action.window_stride),
            validation_origin=int(model_config.action.validation_origin),
            no_slip_ratio=no_slip_ratio,
            nonholonomic_lateral_target=self.nonholonomic_lateral_target,
            reconstruction_filter=reconstruction_filter,
            require_causal_cache=require_causal_cache,
        )
        self.no_slip_ratio = no_slip_ratio
        cpd_stats = stats.get("cpd_position_scale", {})
        if generated_stats and require_causal_cache:
            if any(
                name not in cpd_stats
                or not math.isfinite(float(cpd_stats[name]))
                or float(cpd_stats[name]) <= 0
                for name in ("vehicle", "pedestrian", "cyclist")
            ):
                raise ValueError("formal VAST statistics require positive training-set CPD scales for all types")
        self.register_buffer(
            "cpd_type_scales",
            torch.tensor(
                [
                    float(cpd_stats.get("vehicle", 1.0)),
                    float(cpd_stats.get("pedestrian", 1.0)),
                    float(cpd_stats.get("cyclist", 1.0)),
                ],
                dtype=torch.float32,
            ),
            persistent=True,
        )
        # Keep the resolved statistics semantics available before shared
        # initialization, which also restores normalization/CPD buffers.
        self._afm_statistics_source = {
            "afm_cache_version": stats.get("afm_cache_version"),
            "generated_from_training_split": generated_stats,
            "source_split": stats.get("source_split"),
        }
        self._afm_statistics_legacy_unverified = False

        encoder = model_config.encoder
        map_encoder = MapEncoder(
            hidden_dim=int(encoder.hidden_dim),
            pl2pl_radius=float(encoder.pl2pl_radius),
            num_freq_bands=int(encoder.num_freq_bands),
            num_layers=int(encoder.num_map_layers),
            num_heads=int(encoder.num_heads),
            head_dim=int(encoder.head_dim),
            dropout=float(encoder.dropout),
        )
        encoder_backend = str(
            OmegaConf.select(model_config, "encoder.backend", default="prf_mamba")
        )
        encoder_common = dict(
            hidden_dim=int(encoder.hidden_dim),
            num_historical_steps=self.num_historical_steps,
            time_span=int(encoder.time_span),
            pl2a_radius=float(encoder.pl2a_radius),
            a2a_radius=float(encoder.a2a_radius),
            num_freq_bands=int(encoder.num_freq_bands),
            num_heads=int(encoder.num_heads),
            head_dim=int(encoder.head_dim),
            dropout=float(encoder.dropout),
            hist_drop_prob=float(encoder.hist_drop_prob),
        )
        if encoder_backend != 'prf_mamba':
            raise ValueError('VAST-Sim only supports the Mamba history encoder')
        from vast.modules.temporal_encoder import HistoryMambaEncoder
        agent_encoder = HistoryMambaEncoder(
                num_layers=int(encoder.num_agent_layers),
                temporal_mamba=resolved_config_section(model_config, "encoder.mamba"),
                **encoder_common,
            )
        flow = model_config.flow
        flow_backend = str(OmegaConf.select(model_config, "flow.backend", default="conditional_mamba"))
        if flow_backend != 'conditional_mamba':
            raise ValueError('VAST-Sim only supports the Mamba flow decoder')
        from vast.modules.action_mamba_flow_decoder import ActionMambaFlowDecoder
        if any(section.get("enabled", False) for section in (
                self.action_refiner_config, self.future_interaction_config,
                self.type_velocity_residual_config,
            )):
                raise ValueError("conditional_mamba replaces the flow backbone; auxiliary branches must be disabled")
        flow_decoder = ActionMambaFlowDecoder(
                action_dim=int(model_config.action.dim),
                prediction_horizon=self.prediction_horizon,
                commit_steps=int(model_config.action.commit_steps),
                hidden_dim=int(flow.hidden_dim),
                context_dim=int(encoder.hidden_dim),
                num_layers=int(flow.num_layers),
                d_state=int(flow.d_state), d_conv=int(flow.d_conv), expand=int(flow.expand),
                execution_backend=str(flow.execution_backend),
                head_backend=str(OmegaConf.select(model_config, "flow.head_backend", default="shared")),
                future_social=resolved_config_section(model_config, "flow.future_social"),
            )
        self.decoder = SceneDecoder(map_encoder, agent_encoder, flow_decoder)
        self.shared_initialization_report: Dict[str, Any] | None = None
        initialization_mode = str(
            OmegaConf.select(model_config, "initialization.mode", default="scratch")
        )
        if initialization_mode != 'scratch':
            raise ValueError('Use a VAST-Sim checkpoint to resume; alternate-backbone initialization is not included')
        self.val_open_loop = bool(model_config.val_open_loop)
        self.val_closed_loop = bool(model_config.val_closed_loop)
        self.n_batch_closed_val = int(
            OmegaConf.select(model_config, "n_batch_closed_val", default=-1)
        )
        if self.n_batch_closed_val == 0 or self.n_batch_closed_val < -1:
            raise ValueError("n_batch_closed_val must be -1 or a positive integer")
        self.n_rollout_closed_val = int(model_config.n_rollout_closed_val)
        self.n_batch_wosac_metric = int(model_config.n_batch_wosac_metric)
        self.n_vis_batch = int(model_config.n_vis_batch)
        self.n_vis_scenario = int(model_config.n_vis_scenario)
        self.n_vis_rollout = int(model_config.n_vis_rollout)
        self.minADE = minADE()
        self.wosac_metrics = WOSACMetrics(
            "val_closed", wosac_metric=OmegaConf.select(
                model_config, "wosac_metric", default={"protocol": "fast_2024"}
            )
        )
        self.wosac_submission = WOSACSubmission(**model_config.wosac_submission)
        sampling = model_config.sampling
        self.closed_loop_rollout = ClosedLoopRollout(
            self.decoder,
            self.action_normalizer,
            self.no_slip_ratio,
            num_historical_steps=self.num_historical_steps,
            num_future_steps=self.num_future_steps,
            prediction_horizon=self.prediction_horizon,
            commit_steps=int(model_config.action.commit_steps),
            solver=str(sampling.solver),
            num_ode_steps=int(sampling.num_steps),
            noise_scale=float(sampling.noise_scale),
        )
        self.noise_scale_sweep_values = tuple(
            float(value) for value in model_config.sampling.noise_scale_sweep
        )
        if HydraConfig.initialized():
            output_dir = Path(HydraConfig.get().runtime.output_dir)
        else:
            output_dir = Path("results")
        self.video_dir = output_dir / "videos"
        self.ema_enabled = bool(OmegaConf.select(model_config, "ema.enabled", default=False))
        self.ema_validate = bool(
            OmegaConf.select(model_config, "ema.validate_with_ema", default=False)
        )
        self.ema: ExponentialMovingAverage | None = None
        self._ema_reinitialize_on_fit_start = False
        if self.ema_enabled:
            self.ema = ExponentialMovingAverage(
                float(OmegaConf.select(model_config, "ema.decay", default=0.999))
            )
            self.ema.initialize(self)

    @staticmethod
    def _load_stats(path: str) -> Dict[str, Any]:
        stats_path = Path(path)
        if not stats_path.is_file():
            return {}
        with stats_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    def _checkpoint_statistics_contract(self) -> Dict[str, Any]:
        """Record effective execution/target semantics, independently of paths."""

        type_names = ("vehicle", "pedestrian", "cyclist")
        ratios = _ratio_tensor(
            torch.arange(3), self.no_slip_ratio, torch.ones(3, dtype=torch.float64)
        )
        processor = self.agent_processor
        filter_enabled = processor.reconstruction_filter_enabled
        return {
            **self._afm_statistics_source,
            "type_order": list(type_names),
            "no_slip_ratio": {name: float(ratios[index]) for index, name in enumerate(type_names)},
            "reconstruction_filter": {
                "enabled": filter_enabled,
                "position_threshold": float(processor.position_threshold) if filter_enabled else None,
                "heading_threshold": float(processor.heading_threshold) if filter_enabled else None,
            },
            "normalization_eps": self.action_normalizer.eps,
            "action_representation": "local_displacement_m_heading_increment_rad_10hz_v1",
            "transition_model": "midpoint_no_slip_v1",
            "action_target_policy": "contiguous_executable_prefix_v2",
            "nonholonomic_lateral_target": self.nonholonomic_lateral_target,
            "num_historical_steps": self.num_historical_steps,
            "prediction_horizon": self.prediction_horizon,
        }

    def _validate_checkpoint_statistics(self, checkpoint: Dict[str, Any]) -> None:
        """Reject incompatible statistics before any checkpoint state is applied."""

        state = checkpoint.get("state_dict", checkpoint)
        expected = {
            "action_normalizer.mean": self.action_normalizer.mean,
            "action_normalizer.std": self.action_normalizer.std,
            "cpd_type_scales": self.cpd_type_scales,
        }
        mismatched = [
            name for name, current in expected.items()
            if not isinstance(state.get(name), Tensor)
            or state[name].shape != current.shape
            or not torch.equal(state[name].detach().cpu(), current.detach().cpu())
        ]
        if mismatched:
            raise RuntimeError(
                "VAST checkpoint statistics do not match the configured training statistics: "
                + ", ".join(mismatched)
                + ". Use the statistics file that belongs to this checkpoint."
            )
        metadata = checkpoint.get("afm_statistics")
        strict = bool(OmegaConf.select(self.model_config, "action.require_causal_cache", default=False))
        if metadata is None:
            legacy_unverified = True
        else:
            if not isinstance(metadata, dict) or metadata.get("version") != 1:
                raise RuntimeError("Unsupported VAST checkpoint statistics contract metadata")
            recorded = metadata.get("contract")
            current = self._checkpoint_statistics_contract()
            if not isinstance(recorded, dict):
                raise RuntimeError("VAST checkpoint statistics semantic contract is missing")
            different = sorted(
                name for name in recorded.keys() | current.keys()
                if name not in recorded or name not in current or recorded[name] != current[name]
            )
            if different:
                raise RuntimeError(
                    "VAST checkpoint statistics semantic contract differs from the configured statistics: "
                    + ", ".join(different)
                    + ". Use the matching training statistics and action configuration."
                )
            legacy_unverified = metadata.get("legacy_provenance_unverified") is not False
        if legacy_unverified:
            message = (
                "VAST legacy checkpoint statistics provenance is unverified: semantic statistics metadata "
                "was absent from the original checkpoint. Matching mean/std/CPD buffers cannot verify "
                "the original no-slip ratios, reconstruction filter or cache provenance. "
                "Use the statistics file and action configuration from its training run."
            )
            if strict:
                raise RuntimeError(message + " Strict causal VAST refuses this checkpoint.")
            warnings.warn(message + " Legacy compatibility is enabled.", RuntimeWarning, stacklevel=2)
        self._afm_statistics_legacy_unverified = legacy_unverified

    

    def prepare_batch(self, data) -> tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        return self.map_processor(data), self.agent_processor(data)

    def _current_optimizer_step(self) -> int:
        trainer = getattr(self, "_trainer", None)
        return 0 if trainer is None else int(trainer.global_step)

    def prepare_closed_loop_batch(
        self, data
    ) -> tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """Map plus history-only agent inputs; no future target is constructed."""

        return self.map_processor(data), self.agent_processor.history_only(data)

    def flow_training_forward(
        self,
        tokenized_map: Dict[str, Tensor],
        agent: Dict[str, Tensor],
        *,
        training_batch_idx: int | None = None,
    ) -> Dict[str, Tensor]:
        normalized_target_base = self.action_normalizer.normalize(
            agent["action_target"], agent["type"]
        )
        normalized_target = normalized_target_base
        if self.flow_training_seed is None:
            path = sample_affine_ot(
                normalized_target,
                agent["batch"],
                int(agent["num_graphs"]),
            )
        else:
            generator = torch.Generator(device=normalized_target.device)
            optimizer_step = self._current_optimizer_step()
            seed = self.flow_training_seed + optimizer_step * 1_000_003
            if training_batch_idx is not None:
                # Stateless replay survives checkpoint restoration. Distinguish
                # DDP ranks and accumulated microbatches at the same update.
                seed_key = (
                    f"afm-training-v1:{self.flow_training_seed}:{optimizer_step}:"
                    f"{self.global_rank}:{int(training_batch_idx)}"
                )
                seed = int.from_bytes(
                    hashlib.blake2b(seed_key.encode("ascii"), digest_size=8).digest(),
                    "little",
                ) & ((1 << 63) - 1)
            # Calls without a training batch retain the validation seed rule.
            generator.manual_seed(seed)
            path = sample_affine_ot(
                normalized_target,
                agent["batch"],
                int(agent["num_graphs"]),
                x_0=torch.randn(
                    normalized_target.shape,
                    device=normalized_target.device,
                    dtype=normalized_target.dtype,
                    generator=generator,
                ),
                lambda_per_graph=torch.rand(
                    int(agent["num_graphs"]),
                    device=normalized_target.device,
                    dtype=normalized_target.dtype,
                    generator=generator,
                ),
            )
        training_noise_scale = getattr(self, "flow_training_noise_scale", 1.0)
        if training_batch_idx is not None and training_noise_scale != 1.0:
            # Rebuild the complete FM path so the interpolation and velocity
            # target use the same source distribution. Validation deliberately
            # keeps standard Gaussian noise for comparable open-loop losses.
            path = sample_affine_ot(
                normalized_target,
                agent["batch"],
                int(agent["num_graphs"]),
                x_0=path.x_0 * training_noise_scale,
                lambda_per_graph=path.lambda_per_graph,
            )
        effective_valid_base = agent["action_valid"] & agent["history_valid"].any(-1, keepdim=True)
        effective_valid = effective_valid_base
        output = self.decoder(
            tokenized_map,
            agent,
            path.x_t,
            path.lambda_per_agent,
            effective_valid,
        )
        channel_weight = action_channel_mask(
            agent["type"], self.prediction_horizon, self.nonholonomic_lateral_target
        ).to(dtype=path.x_t.dtype)
        nonholonomic = agent["type"].long() != PEDESTRIAN
        channel_weight[nonholonomic, :, 1] *= self.nonholonomic_lateral_loss_weight
        base_channel_weight = channel_weight.clone()
        configured_weight = self.flow_loss_channel_weights.to(
            device=channel_weight.device, dtype=channel_weight.dtype
        )
        channel_weight = channel_weight * configured_weight.view(
            *((1,) * (channel_weight.ndim - 1)), -1
        )
        refined_loss = masked_flow_matching_mse(
            output["velocity_field"],
            path.velocity_target,
            effective_valid,
            channel_weight=channel_weight,
        )
        unweighted_channel_loss = masked_flow_matching_channel_mse(
            output["velocity_field"],
            path.velocity_target,
            effective_valid,
            channel_weight=base_channel_weight,
        )
        weighted_channel_loss = masked_flow_matching_channel_mse(
            output["velocity_field"],
            path.velocity_target,
            effective_valid,
            channel_weight=channel_weight,
        )
        output.update(
            {
                "loss": refined_loss,
                "refined_flow_loss": refined_loss,
                "path": path,
                "effective_valid": effective_valid,
                "normalized_target": normalized_target,
                "unweighted_channel_loss": unweighted_channel_loss,
                "weighted_channel_loss": weighted_channel_loss,
            }
        )
        return output

    @torch.no_grad()
    def _diagnostics(self, output: Dict[str, Tensor], agent: Dict[str, Tensor]) -> Dict[str, Tensor]:
        path = output["path"]
        clean = predicted_clean_endpoint(
            path.x_t, output["velocity_field"], path.lambda_per_agent
        )
        if clean.ndim == 4:
            n_agent, samples, horizon, channels = clean.shape
            clean_for_execution = clean.reshape(n_agent * samples, horizon, channels)
            type_for_execution = agent["type"].repeat_interleave(samples)
            valid = output["effective_valid"].reshape(n_agent * samples, horizon)
            normalized_target = output["normalized_target"].reshape(
                n_agent * samples, horizon, channels
            )
            future_position = agent["future_position"].repeat_interleave(samples, dim=0)
            future_heading = agent["future_heading"].repeat_interleave(samples, dim=0)
            initial_position = agent["history_position"][:, -1].repeat_interleave(samples, dim=0)
            initial_heading = agent["history_heading"][:, -1].repeat_interleave(samples, dim=0)
            shape = agent["shape"].repeat_interleave(samples, dim=0)
            velocity_field = output["velocity_field"].reshape(
                n_agent * samples, horizon, channels
            )
            velocity_target = path.velocity_target.reshape(
                n_agent * samples, horizon, channels
            )
        else:
            clean_for_execution = clean
            type_for_execution = agent["type"]
            valid = output["effective_valid"]
            normalized_target = output["normalized_target"]
            future_position = agent["future_position"]
            future_heading = agent["future_heading"]
            initial_position = agent["history_position"][:, -1]
            initial_heading = agent["history_heading"][:, -1]
            shape = agent["shape"]
            velocity_field = output["velocity_field"]
            velocity_target = path.velocity_target
        clean_action = self.action_normalizer.denormalize(
            clean_for_execution, type_for_execution
        )
        predicted_position, predicted_heading = execute_action_sequence(
            initial_position,
            initial_heading,
            clean_action,
            type_for_execution,
            shape,
            self.no_slip_ratio,
            valid,
        )
        denominator = valid.sum().clamp_min(1)
        pose_error = torch.linalg.vector_norm(
            predicted_position - future_position, dim=-1
        )
        heading_error = torch.remainder(
            predicted_heading - future_heading + torch.pi, 2 * torch.pi
        ) - torch.pi
        diagnostics = {
            "action_recon_mse": (
                (clean_for_execution - normalized_target).square().sum(-1) * valid
            ).sum()
            / denominator,
            "pose_reexec_ade": (pose_error * valid).sum() / denominator,
            "heading_reexec_error": (heading_error.abs() * valid).sum() / denominator,
        }
        per_step_flow = (velocity_field - velocity_target).square().sum(-1)
        for type_index, name in enumerate(("vehicle", "pedestrian", "cyclist")):
            mask = valid & (type_for_execution == type_index).unsqueeze(-1)
            diagnostics[f"supervised_action_count_{name}"] = mask.sum().float()
            diagnostics[f"flow_mse_{name}"] = (
                (per_step_flow * mask).sum() / mask.sum().clamp_min(1)
            )
        return diagnostics

    def training_step(self, data, batch_idx):
        tokenized_map, agent = self.prepare_batch(data)
        output = self.flow_training_forward(
            tokenized_map, agent, training_batch_idx=batch_idx
        )
        batch_size = int(agent["num_graphs"])
        self.log("train/loss", output["loss"], on_step=True, batch_size=batch_size)
        self.log("train/flow_loss_step", output["loss"], on_step=True, batch_size=batch_size)
        self.log(
            "train/refined_flow_loss",
            output["refined_flow_loss"],
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "train/flow_loss_epoch",
            output["loss"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        diagnostics = self._diagnostics(output, agent)
        for name, value in diagnostics.items():
            self.log(f"train/{name}", value, on_step=True, batch_size=batch_size)
        for index, name in enumerate(self.flow_loss_channel_names):
            self.log(
                f"train/flow_loss_{name}_unweighted",
                output["unweighted_channel_loss"][index],
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
            self.log(
                f"train/flow_loss_{name}_weighted",
                output["weighted_channel_loss"][index],
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
        self.log(
            "train/action_recon_mse_epoch",
            diagnostics["action_recon_mse"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "train/pose_reexec_ade_epoch",
            diagnostics["pose_reexec_ade"],
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "train/valid_action_ratio",
            agent["action_valid"].float().mean(),
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        transition_count = agent["action_transition_valid"].sum().clamp_min(1)
        self.log(
            "train/reconstruction_filter_ratio",
            agent["action_valid"].sum() / transition_count,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        return output["loss"]

    def on_before_optimizer_step(self, optimizer):
        interval = max(1, self.diagnostics_interval_steps)
        if int(self.global_step) % interval != 0:
            return
        gate_values = []
        for module in self.modules():
            if hasattr(module, "gate") and hasattr(module.gate, "forward"):
                gate = module.gate
                if hasattr(gate, "value"):
                    value = gate._bound(gate.value).detach().float().reshape(-1)
                    gate_values.append(value)
        if gate_values:
            value = torch.cat(gate_values)
            self.log("diagnostics/gate_mean", value.mean(), on_step=True)
            self.log("diagnostics/gate_std", value.std(unbiased=False), on_step=True)
            self.log("diagnostics/gate_p05", torch.quantile(value, 0.05), on_step=True)
            self.log("diagnostics/gate_p50", torch.quantile(value, 0.50), on_step=True)
            self.log("diagnostics/gate_p95", torch.quantile(value, 0.95), on_step=True)
        encoder = getattr(getattr(self, "decoder", None), "agent_encoder", None)
        branch_stats = getattr(encoder, "last_branch_diagnostics", {})
        for name, value in branch_stats.items():
            self.log(f"diagnostics/{name}", float(value), on_step=True)
        groups = {"mamba": [], "attention": [], "flow": [], "future_social": []}
        for name, parameter in self.named_parameters():
            if parameter.grad is None:
                continue
            key = (
                "future_social"
                if "flow_decoder.future_social." in name
                else "mamba"
                if "temporal_mamba" in name or "temporal_norm" in name
                or "flow_decoder.mamba_blocks" in name
                else "flow"
                if "flow_decoder" in name
                else "attention"
            )
            groups[key].append(parameter.grad.detach().float().square().sum())
        for name, values in groups.items():
            if values:
                self.log(
                    f"diagnostics/{name}_gradient_norm",
                    torch.sqrt(torch.stack(values).sum()),
                    on_step=True,
                )

    def validation_step(self, data, batch_idx):
        if self.ema is not None and self.ema_validate:
            # Per-batch context guarantees raw restoration even when validation
            # raises. Metrics logged in this branch explicitly use EMA weights.
            with self.ema.average_parameters(self):
                return self._validation_step_impl(data, batch_idx)
        return self._validation_step_impl(data, batch_idx)

    def _validation_step_impl(self, data, batch_idx):
        tokenized_map = agent = None
        if self.val_open_loop:
            tokenized_map, agent = self.prepare_batch(data)
            output = self.flow_training_forward(tokenized_map, agent)
            self.log(
                "val_open/loss",
                output["loss"],
                on_epoch=True,
                sync_dist=True,
                batch_size=int(agent["num_graphs"]),
            )
            self.log(
                "val/flow_loss_epoch",
                output["loss"],
                on_epoch=True,
                sync_dist=True,
                batch_size=int(agent["num_graphs"]),
            )
            diagnostics = self._diagnostics(output, agent)
            for index, name in enumerate(self.flow_loss_channel_names):
                self.log(
                    f"val/flow_loss_{name}_unweighted",
                    output["unweighted_channel_loss"][index],
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=int(agent["num_graphs"]),
                )
                self.log(
                    f"val/flow_loss_{name}_weighted",
                    output["weighted_channel_loss"][index],
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=int(agent["num_graphs"]),
                )
            self.log(
                "val/action_recon_mse_epoch",
                diagnostics["action_recon_mse"],
                on_epoch=True,
                sync_dist=True,
                batch_size=int(agent["num_graphs"]),
            )
            self.log(
                "val/pose_reexec_ade_epoch",
                diagnostics["pose_reexec_ade"],
                on_epoch=True,
                sync_dist=True,
                batch_size=int(agent["num_graphs"]),
            )
        run_closed_loop = self.val_closed_loop and (
            self.n_batch_closed_val < 0 or batch_idx < self.n_batch_closed_val
        )
        if run_closed_loop:
            # Always rebuild a history-only view, even if open-loop validation ran
            # above. The prediction path cannot receive future/target fields.
            tokenized_map, closed_history = self.prepare_closed_loop_batch(data)
            predictions = self._closed_loop_predictions(
                tokenized_map, closed_history, batch_idx=batch_idx,
                scenario_ids=data["scenario_id"],
            )
            pred_traj = predictions["pred_traj"]
            pred_head = predictions["pred_head"]
            pred_z = predictions["pred_z"]
            rollout_valid = closed_history["history_valid"][:, -1:].expand(
                -1, self.num_future_steps
            )
            cpd = compute_batched_cpd(
                pred_traj,
                closed_history["type"],
                closed_history["batch"],
                rollout_valid,
                self.cpd_type_scales,
            )
            if cpd.computable:
                self.log(
                    "val_closed/CPD",
                    cpd.value,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=int(closed_history["num_graphs"]),
                )
            scenario_rollouts = None
            if self.wosac_submission.is_active:
                self.wosac_submission.update(
                    scenario_id=data["scenario_id"],
                    agent_id=data["agent"]["id"],
                    agent_batch=data["agent"]["batch"],
                    pred_traj=pred_traj,
                    pred_z=pred_z,
                    pred_head=pred_head,
                    global_rank=self.global_rank,
                )
                synchronized = self.wosac_submission.compute()
                if self.global_rank == 0:
                    for key in synchronized:
                        if isinstance(synchronized[key], list):
                            synchronized[key] = synchronized[key][0]
                    scenario_rollouts = get_scenario_rollouts(**synchronized)
                    self.wosac_submission.aggregate_rollouts(scenario_rollouts)
                self.wosac_submission.reset()
            else:
                self.minADE.update(
                    pred=pred_traj,
                    target=data["agent"]["position"][:, self.num_historical_steps :, :2],
                    target_valid=data["agent"]["valid_mask"][:, self.num_historical_steps :],
                )
                use_wosac = (
                    self.n_batch_wosac_metric < 0
                    or batch_idx < self.n_batch_wosac_metric
                )
                if use_wosac:
                    simulated_states = torch.cat(
                        [
                            pred_traj,
                            pred_z.unsqueeze(-1),
                            pred_head.unsqueeze(-1),
                        ],
                        dim=-1,
                    ).permute(1, 0, 2, 3)
                    self.wosac_metrics.update_predictions(
                        scenario_ids=data["scenario_id"],
                        scenario_files=data["tfrecord_path"] if "tfrecord_path" in data else None,
                        gt_scenarios=(
                            data["gt_scenario"]
                            if "gt_scenario" in data
                            else None
                        ),
                        agent_id=data["agent"]["id"],
                        agent_batch=data["agent"]["batch"],
                        simulated_states=simulated_states,
                    )

            
            

    def _closed_loop_predictions(
        self,
        tokenized_map: Dict[str, Tensor],
        agent: Dict[str, Tensor],
        *,
        batch_idx: int,
        scenario_ids=None,
        seed_base: int | None = None,
    ) -> Dict[str, Tensor]:
        trajectory, heading, z = [], [], []
        if seed_base is not None:
            seed_base = int(seed_base)
        elif scenario_ids is not None and len(scenario_ids):
            seed_base = stable_scenario_seed(str(scenario_ids[0]))
        else:
            seed_base = int(batch_idx) * 100_000 + int(self.current_epoch) * 10_000_000
        encode_map = getattr(self.decoder, "encode_map", None)
        map_feature = encode_map(tokenized_map) if callable(encode_map) else None
        rollout_kwargs = {} if map_feature is None else {"map_feature": map_feature}
        for rollout_index in range(self.n_rollout_closed_val):
            prediction = self.closed_loop_rollout.rollout(
                tokenized_map,
                agent,
                seed=seed_base + rollout_index,
                **rollout_kwargs,
            )
            trajectory.append(prediction["pred_traj_10hz"])
            heading.append(prediction["pred_head_10hz"])
            z.append(prediction["pred_z_10hz"])
        return {
            "pred_traj": torch.stack(trajectory, dim=1),
            "pred_head": torch.stack(heading, dim=1),
            "pred_z": torch.stack(z, dim=1),
        }


    def on_validation_epoch_end(self):
        if not self.val_closed_loop:
            return
        if self.wosac_submission.is_active:
            if self.global_rank == 0:
                self.wosac_submission.save_sub_file()
            return
        metrics = {"val_closed/ADE": self.minADE.compute()}
        if float(self.wosac_metrics.scenario_counter.detach().cpu()) > 0:
            metrics.update(self.wosac_metrics.compute())
            self.log(
                "val_closed/rmm",
                metrics[
                    f"val_closed/{self.wosac_metrics.metric_namespace}/realism_meta_metric"
                ],
                on_epoch=True,
                sync_dist=True,
            )
        if self.global_rank == 0 and self.logger is not None:
            self.logger.log_metrics(metrics, step=self.current_epoch)
        self.minADE.reset()
        self.wosac_metrics.reset()

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        """Update EMA after the optimizer, including the last update of an epoch.

        ``on_before_zero_grad`` runs inside the closure before the parameter
        update in Lightning automatic optimization. It leaves EMA one update
        behind and must not be used for this purpose.
        """

        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        scale_before = scaler.get_scale() if scaler is not None else None
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        # A reduced AMP scale means the optimizer update was skipped.
        stepped = scaler is None or scaler.get_scale() >= scale_before
        if stepped and self.ema is not None:
            self.ema.update(self)

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if getattr(self, "shared_initialization_report", None) is not None:
            checkpoint["afm_shared_initialization"] = self.shared_initialization_report
        checkpoint["afm_statistics"] = {
            "version": 1,
            "contract": self._checkpoint_statistics_contract(),
            "legacy_provenance_unverified": self._afm_statistics_legacy_unverified,
        }
        checkpoint["afm_lr_schedule"] = {
            "version": 1,
            "interval": "step",
            "total_steps": self.lr_total_steps,
            "warmup_steps": self.lr_warmup_steps,
        }
        if self.ema is not None:
            checkpoint["afm_ema"] = self.ema.state_dict()
            checkpoint["afm_ema_validation"] = bool(self.ema_validate)

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        self._validate_checkpoint_statistics(checkpoint)
        if "afm_shared_initialization" in checkpoint:
            self.shared_initialization_report = checkpoint["afm_shared_initialization"]
        self._legacy_lr_scheduler_restored = bool(checkpoint.get("lr_schedulers")) and (
            checkpoint.get("afm_lr_schedule", {}).get("interval") != "step"
        )
        if self.ema is None:
            return
        state = checkpoint.get("afm_ema")
        if state is None:
            warnings.warn(
                "EMA-enabled VAST is loading a checkpoint without EMA state; "
                "EMA will initialize from restored raw weights before fit/validate/test.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._ema_reinitialize_on_fit_start = True
            return
        self.ema.load_state_dict(state, self)
        self._ema_reinitialize_on_fit_start = False

    def _initialize_pending_ema(self) -> None:
        if self.ema is not None and self._ema_reinitialize_on_fit_start:
            self.ema.initialize(self)
            self._ema_reinitialize_on_fit_start = False

    def on_fit_start(self) -> None:
        if self._legacy_lr_scheduler_restored:
            raise RuntimeError(
                "This VAST checkpoint used the old epoch-based LR scheduler. "
                "Use load_pretrained_weights with matching architecture/statistics to "
                "load weights and restart optimizer/scheduler state; validation "
                "and test remain available."
            )
        self._initialize_pending_ema()

    def on_validation_start(self) -> None:
        self._initialize_pending_ema()

    def on_test_start(self) -> None:
        self._initialize_pending_ema()

    def load_pretrained_weights(self, checkpoint_path: str) -> None:
        """Warm-start matching raw weights, with a fresh optimizer and EMA.

        The architecture and statistics must match this VAST-Sim model.
        """

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self._validate_checkpoint_statistics(checkpoint)
        self.load_state_dict(checkpoint["state_dict"], strict=True)
        if self.ema is not None:
            self.ema.initialize(self)
        self._ema_reinitialize_on_fit_start = False
        self._legacy_lr_scheduler_restored = False

    def test_step(self, data, batch_idx):
        if self.ema is not None and self.ema_validate:
            with self.ema.average_parameters(self):
                return self._test_step_impl(data, batch_idx)
        return self._test_step_impl(data, batch_idx)

    def _test_step_impl(self, data, batch_idx):
        tokenized_map, agent = self.prepare_closed_loop_batch(data)
        predictions = self._closed_loop_predictions(
            tokenized_map, agent, batch_idx=batch_idx,
            scenario_ids=data["scenario_id"],
        )
        self.wosac_submission.update(
            scenario_id=data["scenario_id"],
            agent_id=data["agent"]["id"],
            agent_batch=data["agent"]["batch"],
            pred_traj=predictions["pred_traj"],
            pred_z=predictions["pred_z"],
            pred_head=predictions["pred_head"],
            global_rank=self.global_rank,
        )
        synchronized = self.wosac_submission.compute()
        if self.global_rank == 0:
            for key in synchronized:
                if isinstance(synchronized[key], list):
                    synchronized[key] = synchronized[key][0]
            self.wosac_submission.aggregate_rollouts(get_scenario_rollouts(**synchronized))
        self.wosac_submission.reset()

    def on_test_epoch_end(self):
        if self.global_rank == 0:
            self.wosac_submission.save_sub_file()

    def configure_optimizers(self):
        if self.lr_total_steps == -1:
            estimate = self.trainer.estimated_stepping_batches
            if not math.isfinite(estimate) or estimate < 1:
                raise ValueError("VAST needs a finite positive number of optimizer steps")
            self.lr_total_steps = int(estimate)
        if self.lr_total_steps <= 0:
            raise ValueError("lr_total_steps must be -1 (automatic) or a positive integer")
        if not 0 <= self.lr_warmup_steps < self.lr_total_steps:
            raise ValueError("lr_warmup_steps must be in [0, lr_total_steps)")
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)

        def lr_lambda(current_step):
            return cosine_lr_multiplier(
                current_step,
                self.lr_warmup_steps,
                self.lr_total_steps,
                self.lr_min_ratio,
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": LambdaLR(optimizer, lr_lambda=lr_lambda),
                "interval": "step",
                "frequency": 1,
            },
        }
