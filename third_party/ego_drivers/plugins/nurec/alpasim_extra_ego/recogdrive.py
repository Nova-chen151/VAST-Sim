"""Online adapter for the released ReCogDrive 2B-RL planner.

The released NAVSIM feature builder's online path consumes the current front
camera, four causal ego states, the route command, velocity and acceleration.
This adapter constructs those official dataclasses from the existing AlpaSim
observation and calls ``ReCogDriveAgent.compute_trajectory``.  It deliberately
does not manufacture the eight-camera inputs described in the VLM system
prompt: the official online feature path reads ``cam_f0`` only, so the service
requires and records only the real NuRec front camera.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

from .contracts import Plan, command_one_hot


class ReCogDriveRL:
    """Persistent official ReCogDrive 2B-RL inference backend."""

    def __init__(self, cfg):
        self.cfg = cfg
        source = Path(cfg["source_dir"]).resolve()
        if not source.is_dir():
            raise FileNotFoundError(source)
        # Keep the official NAVSIM package ahead of any unrelated navsim copy.
        source_text = str(source)
        if source_text in sys.path:
            sys.path.remove(source_text)
        sys.path.insert(0, source_text)

        self._install_training_only_stubs()
        # InternVL's released remote-code model targets the Transformers 4.x
        # loading API.  Transformers 5.14 calls ``all_tied_weights_keys``
        # during device-map warmup, while the model still exposes the older
        # ``_tied_weights_keys`` attribute.  Supply the read-only compatibility
        # property before loading the trusted local checkpoint; this does not
        # alter weights or inference behavior.
        import transformers
        if not hasattr(transformers.PreTrainedModel, "all_tied_weights_keys"):
            def _all_tied_weights_keys(model):
                current = getattr(model, "_alpasim_all_tied_weights_keys", None)
                if current is not None:
                    return current
                keys = getattr(model, "_tied_weights_keys", None)
                if isinstance(keys, dict):
                    return keys
                return {key: key for key in (keys or ())}
            def _set_all_tied_weights_keys(model, value):
                model._alpasim_all_tied_weights_keys = value
            transformers.PreTrainedModel.all_tied_weights_keys = property(
                _all_tied_weights_keys,
                _set_all_tied_weights_keys,
            )
        from navsim.agents.recogdrive.recogdrive_backbone import RecogDriveBackbone
        # The upstream planner subclasses transformers.PretrainedConfig while
        # decorating the subclass as a dataclass.  Python 3.12 rejects the
        # inherited default fields during decoration (the released stack was
        # authored for Python 3.9).  Its planner config only needs a plain
        # attribute container at inference, so temporarily provide that base
        # while importing the official planner and restore Transformers for
        # the VLM loader.
        pretrained_config = transformers.PretrainedConfig
        class _PlannerConfigBase:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)
        transformers.PretrainedConfig = _PlannerConfigBase
        from navsim.agents.recogdrive.recogdrive_diffusion_planner import (
            ReCogDriveDiffusionPlanner,
            ReCogDriveDiffusionPlannerConfig,
        )
        transformers.PretrainedConfig = pretrained_config
        from transformers.feature_extraction_utils import BatchFeature

        planner = Path(cfg["planner_checkpoint"])
        vlm = Path(cfg["vlm_dir"])
        if not planner.is_file():
            raise FileNotFoundError(f"Missing ReCogDrive planner checkpoint: {planner}")
        if not (vlm / "config.json").is_file():
            raise FileNotFoundError(f"Missing ReCogDrive VLM directory: {vlm}")

        self._BatchFeature = BatchFeature
        self.backbone = RecogDriveBackbone(
            model_type="internvl", checkpoint_path=str(vlm), device="cuda"
        ).eval()
        planner_cfg = ReCogDriveDiffusionPlannerConfig(
            diffusion_model_cfg={
                "num_heads": 8,
                "head_dim": 48,
                "num_layers": 16,
                "output_dim": 512,
                "dropout": 0.0,
                "attention_bias": True,
                "norm_eps": 1e-5,
                "interleave_attention": True,
            },
            action_dim=3,
            action_horizon=8,
            input_embedding_dim=384,
            sampling_method="ddim",
            num_inference_steps=5,
            model_dtype="float16",
        )
        planner_cfg.vlm_size = "small"
        self.action_head = ReCogDriveDiffusionPlanner(planner_cfg).cuda().eval()
        # This trusted Lightning checkpoint contains an OmegaConf object in
        # addition to the state_dict; PyTorch 2.6+ defaults to weights_only and
        # rejects that metadata before the official state dict can be read.
        checkpoint = __import__("torch").load(
            planner, map_location="cpu", weights_only=False
        )
        state = checkpoint.get("state_dict", checkpoint)
        model_state = self.action_head.state_dict()
        filtered = {}
        for key, value in state.items():
            key = key[len("agent.action_head.") :] if key.startswith("agent.action_head.") else key
            if key in model_state and tuple(value.shape) == tuple(model_state[key].shape):
                filtered[key] = value
        if not filtered:
            raise ValueError("ReCogDrive planner checkpoint has no matching action-head tensors")
        self.action_head.load_state_dict(filtered, strict=False)
        del checkpoint
        self.backbone.requires_grad_(False)
        self.action_head.requires_grad_(False)
        self._front_name = cfg["front_camera"]
        self._source_commit = cfg["source_commit"]

    def reset(self, session_id):
        # The official agent is feed-forward in online mode.  Re-creating no
        # state here is intentional; the VLM and planner remain persistent,
        # while all episode history is supplied by the current Observation.
        return None

    @staticmethod
    def _install_training_only_stubs():
        """Avoid importing NAVSIM's training-only nuPlan stack at runtime."""
        def module(name):
            item = sys.modules.get(name)
            if item is None:
                item = types.ModuleType(name)
                item.__path__ = []
                sys.modules[name] = item
            return item

        common = module("navsim.common.dataclasses")
        common.Trajectory = type("Trajectory", (), {})
        loader = module("navsim.common.dataloader")
        loader.MetricCacheLoader = type("MetricCacheLoader", (), {})
        score = module("navsim.evaluate.pdm_score")
        score.pdm_score = lambda *args, **kwargs: None
        scorer = module("navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer")
        scorer.PDMScorerConfig = type("PDMScorerConfig", (), {"__init__": lambda self, **kwargs: None})
        scorer.PDMScorer = type("PDMScorer", (), {})
        simulator = module("navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator")
        simulator.PDMSimulator = type("PDMSimulator", (), {})
        sampling = module("nuplan.planning.simulation.trajectory.trajectory_sampling")
        sampling.TrajectorySampling = type("TrajectorySampling", (), {})

    def predict(self, obs):
        # ReCogDrive's released feature contract is four 0.5 s history states.
        times, history, velocity, acceleration = obs.history(4, 500_000)
        if self._front_name not in obs.frames or not obs.frames[self._front_name]:
            raise ValueError(f"Missing real front camera exposure: {self._front_name}")
        image = np.asarray(obs.frames[self._front_name][-1][1], dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB front image, got {image.shape}")

        # The official loader expects a path.  Persisting this exact current
        # observation also makes the image and timestamp auditable in the run.
        input_dir = Path(obs.output_dir) / "recogdrive_inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        image_path = input_dir / f"{int(obs.t0_us)}_front.png"
        Image.fromarray(image, mode="RGB").save(image_path)

        command = command_one_hot(obs.command)
        # Match the official ReCogDrive prompt and action-head state feature.
        command_names = ["turn left", "go straight", "turn right"]
        history_str = " ".join(
            f"   - t-{3-i}: ({self._fmt(p[0])}, {self._fmt(p[1])}, {self._fmt(p[2])})"
            for i, p in enumerate(history)
        )
        command_name = command_names[int(np.argmax(command))]
        question = (
            "<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:\n"
            "1. Visual perception from front camera view\n"
            f"2. Historical motion context (last 4 timesteps):{history_str}\n"
            f"3. Active navigation command: [{command_name.upper()}]"
            "\nOutput requirements:\n- Predict 8 future trajectory points\n"
            "- Each point format: (x:float, y:float, heading:float)\n"
            "- Use [PT, ...] to encapsulate the trajectory\n"
            "- Maintain numerical precision to 2 decimal places"
        )
        from navsim.agents.recogdrive.utils.internvl_preprocess import load_image
        import torch

        # The online planner uses stochastic diffusion sampling.  Seed before
        # both VLM and planner calls so an episode reset cannot inherit a
        # previous episode's CUDA RNG state.
        torch.manual_seed(int(obs.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(obs.seed))

        pixels = load_image(str(image_path), max_num=12)
        with torch.inference_mode():
            vlm_output = self.backbone(
                pixels.cuda(), [question], num_patches_list=[pixels.shape[0]]
            )
            hidden = vlm_output.hidden_states[-1].to(
                next(self.action_head.parameters()).dtype
            )
            status = torch.from_numpy(
                np.concatenate([command, velocity[-1], acceleration[-1]]).astype(np.float32)
            ).cuda().unsqueeze(0)
            history_tensor = torch.from_numpy(history.reshape(-1).astype(np.float32)).cuda().unsqueeze(0)
            action_input = self._BatchFeature(
                data={"state": torch.cat([status, history_tensor], dim=1),
                      "his_traj": history_tensor,
                      "status_feature": status}
            )
            prediction = self.action_head.get_action(hidden, action_input, deterministic=False)
        xyh = prediction["pred_traj"].float().cpu().numpy().squeeze(0)
        if xyh.shape != (8, 3):
            raise ValueError(f"Unexpected ReCogDrive trajectory shape {xyh.shape}")
        if not np.isfinite(xyh).all():
            raise ValueError("ReCogDrive produced non-finite trajectory")
        return Plan(
            xyh[None, ...],
            500_000,
            raw={"official_recogdrive_xyh": xyh, "history_xyh": history},
            details={
                "source_commit": self._source_commit,
                "official_mode": "online InternVL + DDIM diffusion planner",
                "planner_checkpoint": self.cfg["planner_checkpoint"],
                "vlm_revision": self.cfg.get("vlm_revision"),
                "camera_contract": [self._front_name],
                "history_timestamps_us": [int(t) for t in times],
                "history_span_s": float((times[-1] - times[0]) / 1e6),
                "trajectory_horizon_s": 4.0,
                "trajectory_step_s": 0.5,
                "lidar": False,
            },
        )

    @staticmethod
    def _fmt(value):
        return f"{float(value):+.2f}" if abs(float(value)) >= 0.01 else "0.0"
