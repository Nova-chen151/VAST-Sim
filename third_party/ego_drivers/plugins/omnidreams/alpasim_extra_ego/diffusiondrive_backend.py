"""Official DiffusionDrive bindings with a causal AlpaSim input contract.

The released NAVSIM code is kept as the model implementation.  This module only
adapts named AlpaSim observations to its feature tensors and converts its native
8-point, 0.5 s trajectory back to the driver ``Plan``.  It refuses to start when
any released artifact is missing; there is no random-weight or placeholder-plan
fallback.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from .contracts import Plan, command_one_hot
from .diffusiondrive_lidar import prepare_features


class _TrajectorySampling:
    def __init__(self, time_horizon: float = 4.0, interval_length: float = 0.5):
        self.time_horizon = time_horizon
        self.interval_length = interval_length
        self.num_poses = int(round(time_horizon / interval_length))


def _install_import_shims() -> None:
    """Make the official model importable before nuplan-devkit is installed.

    A normal deployment uses nuplan-devkit.  The shims cover only symbols used
    while importing the released model and never provide sensor or map data.
    They make the missing dependency explicit at load time instead of changing
    model behavior.
    """

    def module(name: str) -> types.ModuleType:
        existing = sys.modules.get(name)
        if existing is not None:
            return existing
        value = types.ModuleType(name)
        sys.modules[name] = value
        return value

    for name in (
        "nuplan",
        "nuplan.common",
        "nuplan.common.maps",
        "nuplan.common.actor_state",
        "nuplan.planning",
        "nuplan.planning.simulation",
        "nuplan.planning.simulation.trajectory",
    ):
        module(name)
    maps = module("nuplan.common.maps.abstract_map")
    if not hasattr(maps, "SemanticMapLayer"):
        maps.SemanticMapLayer = type(
            "SemanticMapLayer",
            (),
            {
                name: name
                for name in (
                    "LANE",
                    "INTERSECTION",
                    "WALKWAYS",
                    "LANE_CONNECTOR",
                )
            },
        )
    actors = module("nuplan.common.actor_state.tracked_objects_types")
    if not hasattr(actors, "TrackedObjectType"):
        actors.TrackedObjectType = type(
            "TrackedObjectType",
            (),
            {
                name: name
                for name in (
                    "CZONE_SIGN",
                    "BARRIER",
                    "TRAFFIC_CONE",
                    "GENERIC_OBJECT",
                    "VEHICLE",
                    "PEDESTRIAN",
                )
            },
        )
    sampling = module(
        "nuplan.planning.simulation.trajectory.trajectory_sampling"
    )
    if not hasattr(sampling, "TrajectorySampling"):
        sampling.TrajectorySampling = _TrajectorySampling

    # The model uses only these enum indices while constructing its heads.
    features = types.ModuleType(
        "navsim.agents.diffusiondrive.transfuser_features"
    )
    features.BoundingBox2DIndex = type(
        "BoundingBox2DIndex",
        (),
        {"POINT": 0, "HEADING": 2, "size": classmethod(lambda cls: 5)},
    )
    sys.modules[features.__name__] = features
    enums = types.ModuleType("navsim.common.enums")
    enums.StateSE2Index = type("StateSE2Index", (), {"HEADING": 2})
    sys.modules[enums.__name__] = enums

    # DiffusionDriveV2 RL imports PDM classes even for the trajectory denoiser.
    # They are replaced only as import-time types; the causal path below never
    # calls a scorer or reads a metric cache.
    for name in (
        "navsim.planning",
        "navsim.planning.simulation",
        "navsim.planning.simulation.planner",
        "navsim.planning.simulation.planner.pdm_planner",
        "navsim.planning.simulation.planner.pdm_planner.simulation",
        "navsim.planning.simulation.planner.pdm_planner.scoring",
        "navsim.planning.simulation.planner.pdm_planner.utils",
        "navsim.evaluate",
    ):
        module(name)
    sim = module(
        "navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator"
    )
    sim.PDMSimulator = type("PDMSimulator", (), {})
    scorer = module(
        "navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer"
    )
    scorer.PDMScorer = type("PDMScorer", (), {})
    score = module("navsim.evaluate.pdm_score")
    score.pdm_score = lambda *args, **kwargs: None
    score.pdm_score_para = lambda *args, **kwargs: None
    enums = module(
        "navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums"
    )
    enums.WeightedMetricIndex = type("WeightedMetricIndex", (), {"PROGRESS": 0})
    enums.MultiMetricIndex = type(
        "MultiMetricIndex",
        (),
        {
            "NO_COLLISION": 0,
            "DRIVABLE_AREA": 1,
            "TTC": 2,
            "COMFORTABLE": 3,
            "DRIVING_DIRECTION": 4,
        },
    )


def _latest_lidar(obs, logical_id: str) -> np.ndarray:
    scans = obs.lidar_frames.get(logical_id, [])
    if not scans:
        raise ValueError(f"Missing real LiDAR scan {logical_id!r}")
    timestamp_us, points = scans[-1]
    if timestamp_us > obs.t0_us:
        raise ValueError("LiDAR scan is newer than the planning observation")
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"LiDAR scan must be (N,3), got {points.shape}")
    if not len(points):
        raise ValueError("Empty real LiDAR scan is not a valid planner input")
    return np.ascontiguousarray(points)


def _checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint structure: {path}")
    normalized = {}
    for key, value in state.items():
        key = str(key)
        for prefix in ("agent._transfuser_model.", "_transfuser_model.", "agent."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        normalized[key] = value
    return normalized


def _load_state_strict(model: torch.nn.Module, checkpoint: Path) -> None:
    state = _checkpoint_state(checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # A released checkpoint may contain optimizer/training-only tensors, but
    # it must initialize every model parameter.  Reject silent random weights.
    if missing:
        raise RuntimeError(
            f"Released checkpoint left {len(missing)} model parameters missing; "
            f"first missing keys: {missing[:8]}"
        )
    if unexpected:
        # Unexpected training metadata is harmless, but record it for evidence.
        model._alpasim_unexpected_checkpoint_keys = tuple(unexpected)


class DiffusionDriveBackend:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.variant = cfg["model_id"]
        self.source_dir = Path(cfg["source_dir"]).expanduser()
        self.checkpoint = Path(cfg["checkpoint_path"]).expanduser()
        self.anchor_path = Path(cfg["plan_anchor_path"]).expanduser()
        self.backbone_path = Path(cfg["resnet34_path"]).expanduser()
        missing = [
            str(path)
            for path in (self.source_dir, self.checkpoint, self.anchor_path, self.backbone_path)
            if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "DiffusionDrive released assets are incomplete: " + ", ".join(missing)
            )
        if not torch.cuda.is_available():
            raise RuntimeError("DiffusionDrive inference requires a CUDA GPU")
        self.device = torch.device("cuda")
        self.model = self._load_model()
        self.model.eval().requires_grad_(False)

    def _load_model(self):
        sys.path.insert(0, str(self.source_dir))
        _install_import_shims()
        if self.variant == "diffusiondrive_navsim":
            module_name = "navsim.agents.diffusiondrive.transfuser_model_v2"
        elif self.variant == "diffusiondrivev2_rl":
            module_name = (
                "navsim.agents.diffusiondrivev2.diffusiondrivev2_model_rl"
            )
        else:
            raise ValueError(f"Unknown DiffusionDrive variant {self.variant}")

        import timm

        original_create_model = timm.create_model

        def local_create_model(name, *args, **kwargs):
            # The released source first tries the public timm URL and then
            # retries with its local ``bkb_path``.  Force the first branch to
            # fail immediately so an offline run cannot hang on a network call.
            if kwargs.get("pretrained") and "pretrained_cfg_overlay" not in kwargs:
                raise RuntimeError("offline: use the verified local ResNet-34")
            return original_create_model(name, *args, **kwargs)

        timm.create_model = local_create_model
        try:
            model_module = importlib.import_module(module_name)
            if self.variant == "diffusiondrive_navsim":
                from navsim.agents.diffusiondrive.transfuser_config import (
                    TransfuserConfig,
                )

                config = TransfuserConfig()
                config.plan_anchor_path = str(self.anchor_path)
                config.bkb_path = str(self.backbone_path)
                model = model_module.V2TransfuserModel(config)
            else:
                from navsim.agents.diffusiondrivev2.diffusiondrivev2_rl_config import (
                    TransfuserConfig,
                )

                config = TransfuserConfig()
                config.plan_anchor_path = str(self.anchor_path)
                config.bkb_path = str(self.backbone_path)
                # Prevent the constructor from creating an offline PDM pool.
                original_omega_load = model_module.OmegaConf.load
                original_instantiate = model_module.instantiate
                original_pool = model_module.cf.ProcessPoolExecutor
                model_module.OmegaConf.load = lambda _: SimpleNamespace(
                    simulator=None, scorer=None
                )
                model_module.instantiate = lambda _: None
                model_module.cf.ProcessPoolExecutor = type(
                    "NoPdmPool",
                    (),
                    {"__init__": lambda self, *a, **k: None},
                )
                try:
                    model = model_module.V2TransfuserModel(config)
                finally:
                    model_module.OmegaConf.load = original_omega_load
                    model_module.instantiate = original_instantiate
                    model_module.cf.ProcessPoolExecutor = original_pool
        finally:
            timm.create_model = original_create_model
        _load_state_strict(model, self.checkpoint)
        return model.to(self.device)

    def reset(self, session_id: str) -> None:
        del session_id

    @torch.inference_mode()
    def predict(self, obs) -> Plan:
        torch.manual_seed(int(obs.seed))
        torch.cuda.manual_seed_all(int(obs.seed))
        mapping = self.cfg["camera_mapping"]
        left = mapping["left"]
        front = mapping["front"]
        right = mapping["right"]
        points = _latest_lidar(obs, self.cfg["lidar_id"])
        features_np = prepare_features(
            obs.frames,
            points,
            left_id=left,
            front_id=front,
            right_id=right,
        )
        _, _, velocity, acceleration = obs.history(1, 100_000)
        features = {
            "camera_feature": torch.from_numpy(features_np["camera_feature"])
            .unsqueeze(0)
            .to(self.device),
            "lidar_feature": torch.from_numpy(features_np["lidar_feature"])
            .unsqueeze(0)
            .to(self.device),
            "status_feature": torch.from_numpy(
                np.concatenate(
                    [command_one_hot(obs.command), velocity[-1], acceleration[-1]]
                )
                .astype(np.float32)
            )
            .unsqueeze(0)
            .to(self.device),
        }
        if self.variant == "diffusiondrive_navsim":
            output = self.model(features)
            trajectory = output["trajectory"]
            if trajectory.ndim != 3:
                raise ValueError(f"Unexpected DiffusionDrive output {trajectory.shape}")
            xyh = trajectory.detach().float().cpu().numpy()
        else:
            xyh = self._predict_v2_causal(features)
        if xyh.shape[1:] != (8, 3):
            raise ValueError(f"Unexpected causal trajectory shape {xyh.shape}")
        return Plan(
            xyh=np.asarray(xyh, dtype=np.float64),
            step_us=500_000,
            raw=dict(
                model_trajectory=np.asarray(xyh),
                lidar_bev=features_np["lidar_feature"],
            ),
            details=dict(
                causal=True,
                lidar_id=self.cfg["lidar_id"],
                cameras=dict(mapping),
                horizon_s=4.0,
                point_count=int(len(points)),
            ),
        )

    def _predict_v2_causal(self, features: dict[str, torch.Tensor]) -> np.ndarray:
        """Run V2's diffusion denoiser without PDM or target/cache inputs."""
        model = self.model
        head = model._trajectory_head
        camera = features["camera_feature"]
        lidar = features["lidar_feature"]
        status = features["status_feature"]
        batch = status.shape[0]
        bev_up, bev, _ = model._backbone(camera, lidar)
        spatial = bev_up.shape[2:]
        bev_shape = bev.shape[2:]
        bev = model._bev_downscale(bev).flatten(-2, -1).permute(0, 2, 1)
        status_encoding = model._status_encoding(status)
        keyval = torch.concatenate([bev, status_encoding[:, None]], dim=1)
        keyval = keyval + model._keyval_embedding.weight[None, ...]
        cross = keyval[:, :-1].permute(0, 2, 1).contiguous().view(
            batch, -1, bev_shape[0], bev_shape[1]
        )
        cross = torch.nn.functional.interpolate(cross, size=spatial, mode="bilinear", align_corners=False)
        cross = torch.cat([cross, bev_up], dim=1)
        cross = model.bev_proj(cross.flatten(-2, -1).permute(0, 2, 1))
        cross = cross.permute(0, 2, 1).contiguous().view(batch, -1, spatial[0], spatial[1])
        query = model._query_embedding.weight[None, ...].repeat(batch, 1, 1)
        query_out = model._tf_decoder(query, keyval)
        ego_query, agents_query = query_out.split(model._query_splits, dim=1)

        step_num = 2
        # The released RL evaluator uses the ordinary scheduler for the
        # truncated-noise initialization, then its RL scheduler for each
        # reverse step.  Keep that exact denoiser path and omit only the PDM
        # scorer/metric-cache selection below.
        head.diffusion_scheduler.set_timesteps(1000, self.device)
        head.diffusionrl_scheduler.set_timesteps(1000, self.device)
        timesteps = torch.from_numpy(
            (np.arange(step_num) * (20 / step_num)).round()[::-1].copy().astype(np.int64)
        ).to(self.device)
        anchors = head.plan_anchor.unsqueeze(0).unsqueeze(0).repeat(
            batch, head.num_groups, 1, 1, 1
        )
        sample = head.norm_odo(anchors.view(batch, -1, *anchors.shape[3:]))
        sample = head.diffusion_scheduler.add_noise(
            sample, torch.randn_like(sample), torch.ones((batch,), device=self.device, dtype=torch.long) * 8
        )
        final_cls = None
        diffusion_mean = None
        for timestep in timesteps:
            noisy = head.denorm_odo(torch.clamp(sample, -1, 1))
            embed = head.plan_anchor_encoder(
                model_module_gen_sine(noisy).flatten(-2)
            ).view(batch, noisy.shape[1], -1)
            t = head.time_mlp(timestep.expand(batch)).view(batch, 1, -1)
            regs, classes = head.diff_decoder(
                embed, noisy, cross, spatial, agents_query, ego_query, t, status_encoding[:, None], None
            )
            final_reg, final_cls = regs[-1], classes[-1]
            x_start = head.norm_odo(final_reg[..., :2])
            step_result = head.diffusionrl_scheduler.step(
                model_output=x_start,
                timestep=timestep,
                sample=sample,
                eta=0.0,
            )
            # DDIMScheduler_with_logprob returns (sample, log_prob, mean),
            # while the upstream non-RL scheduler returns an object.  The RL
            # checkpoint's released evaluation path uses the third value as
            # the final deterministic sample before Bezier conversion.
            if isinstance(step_result, tuple):
                sample, _, diffusion_mean = step_result
            else:  # defensive compatibility with a future diffusers release
                sample = step_result.prev_sample
                diffusion_mean = sample
        if diffusion_mean is None:
            raise RuntimeError("Causal DiffusionDriveV2 produced no denoising step")
        result = head.denorm_odo(diffusion_mean)
        result = head.bezier_xyyaw(result)
        # Use the model's causal classification head, never PDM or future data.
        if final_cls is None or final_cls.shape != (batch, head.num_groups, head.ego_fut_mode):
            raise ValueError(f"Unexpected causal classification shape {getattr(final_cls, 'shape', None)}")
        index = final_cls.flatten(1).argmax(dim=1)
        selected = result[torch.arange(batch, device=self.device), index]
        return selected.detach().float().cpu().numpy()


def model_module_gen_sine(points: torch.Tensor) -> torch.Tensor:
    """Use the official positional embedding without importing training code."""
    from navsim.agents.diffusiondrive.modules.blocks import gen_sineembed_for_position

    return gen_sineembed_for_position(points, hidden_dim=64)
