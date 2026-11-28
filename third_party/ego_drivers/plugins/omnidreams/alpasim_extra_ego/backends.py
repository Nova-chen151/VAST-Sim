"""Thin bindings to pinned official inference implementations."""

import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from .contracts import Plan, command_one_hot
from .surround_contracts import (
    ALPASIM_CAMERA_BY_NUSCENE,
    NUSCENE_CAMERA_ORDER,
    validate_named_cameras,
)


def verified_directory(path, *, verify_sha256=False):
    path = Path(path)
    marker = path / "verified_files.json"
    if not marker.is_file():
        raise FileNotFoundError(
            f"Incomplete weights: {marker}; run scripts/fetch_weights.py"
        )
    manifest = json.loads(marker.read_text())
    for record in manifest["files"]:
        file = path / record["file"]
        if not file.is_file() or file.stat().st_size != record["size"]:
            raise ValueError(f"Weight missing or truncated: {file}")
        expected = record.get("sha256")
        if verify_sha256 and expected:
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Weight digest mismatch: {file}")
    return path


def load_backend(cfg):
    source = Path(cfg["source_dir"])
    if not source.is_dir():
        raise FileNotFoundError(source)
    sys.path.insert(0, str(source / "src"))
    if cfg["model_id"] in ("qwen_drive_sft", "qwen_drive_rl", "qwen_drive_sft_direct"):
        return QwenDrive(cfg)
    if cfg["model_id"] == "simwam":
        return SimWAM(cfg)
    if cfg["model_id"] == "drivewam":
        from .drivewam import DriveWAM

        return DriveWAM(cfg)
    if cfg["model_id"] == "recogdrive_rl":
        from .recogdrive import ReCogDriveRL

        return ReCogDriveRL(cfg)
    if cfg["model_id"] in ("diffusiondrive_navsim", "diffusiondrivev2_rl"):
        from .diffusiondrive_backend import DiffusionDriveBackend

        return DiffusionDriveBackend(cfg)
    if cfg["model_id"] in ("ego_uniad_b", "ego_vad_tiny", "ego_sparsedrive_s"):
        validate_named_cameras(
            cfg["cameras"],
            model_id=cfg["model_id"],
            required_order=NUSCENE_CAMERA_ORDER,
            mapping=ALPASIM_CAMERA_BY_NUSCENE,
        )
        from .legacy_mmdet_backend import LegacyMMDetBackend

        return LegacyMMDetBackend(cfg)
    raise ValueError(f"Unknown model: {cfg['model_id']}")


class QwenDrive:
    def __init__(self, cfg):
        from qwen_drive import QwenDriveForPlanning

        self.cfg = cfg
        root = verified_directory(cfg["weights_dir"])
        head = cfg["planner"]
        if head not in ("planner-sft", "planner-rl"):
            raise ValueError("Official planner directory required")
        if head == "planner-rl" and cfg["mode"] != "reasoning_planning":
            raise ValueError("RL checkpoint requires reasoning planning")
        self.model = (
            QwenDriveForPlanning.from_pretrained(
                str(root),
                planner=str(root / head),
                dtype=torch.bfloat16,
                attn_implementation=cfg["attention"],
                local_files_only=True,
            )
            .to("cuda")
            .eval()
        )
        self.model.requires_grad_(False)
        # Upstream suppresses loading warnings while attaching the separate
        # planner. Independently reject an uninitialized VLM parameter.
        from safetensors import safe_open

        with safe_open(str(root / "model.safetensors"), framework="pt") as f:
            keys = set(f.keys())
        missing = [
            name
            for name, _ in self.model.named_parameters()
            if not name.startswith("planning_expert.") and name not in keys
        ]
        if missing:
            raise ValueError(
                f"VLM parameters absent from released checkpoint: {missing}"
            )
        if (
            self.model.config.num_future_points != 50
            or self.model.config.trajectory_hz != 10
        ):
            raise ValueError("Unexpected released Qwen trajectory configuration")
        if self.model.config.num_history_points != 16:
            raise ValueError("Unexpected Qwen history configuration")

    def reset(self, session_id):
        # The official run() creates a new VLM cache for each call. No recurrent
        # scene state is retained on this model; noise is explicitly seeded below.
        pass

    @torch.inference_mode()
    def predict(self, obs):
        from qwen_drive import InferenceMode
        from qwen_drive.scene import CameraFrame, DrivingScene

        times, history, velocity, acceleration = obs.history(16, 100_000)
        views = {}
        for camera, view in self.cfg["view_tags"].items():
            views[view] = [
                CameraFrame(Image.fromarray(image)) for _, image in obs.frames[camera]
            ]
        scene = DrivingScene(
            views=views,
            history=history,
            history_velocity=velocity,
            history_acceleration=acceleration,
            ego_velocity=velocity[-1],
            ego_acceleration=acceleration[-1],
            driving_command=command_one_hot(obs.command),
            nav_command={0: 1, 1: 0, 2: 2}[obs.command],
            token=f"{obs.session_id}:{obs.t0_us}",
        )
        # Official reasoning uses greedy text decoding (do_sample=False,
        # num_beams=1, repetition_penalty=1), not the VQA decode defaults.
        mode = (
            InferenceMode.REASONING_PLANNING
            if self.cfg["mode"] == "reasoning_planning"
            else InferenceMode.DIRECT_PLANNING
        )
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(obs.seed)
            out = self.model.run(
                mode,
                scene=scene,
                num_samples=self.cfg["num_candidates"],
                num_steps=self.cfg["num_steps"],
                seed=obs.seed,
                max_new_tokens=self.cfg["max_reasoning_tokens"],
            )
        xyh = np.asarray(out.trajectories)
        if xyh.shape != (self.cfg["num_candidates"], 50, 3):
            raise ValueError(f"Unexpected official Qwen output {xyh.shape}")
        return Plan(
            xyh,
            100_000,
            raw=dict(official_trajectories=xyh, history_xyh=history),
            details=dict(
                reasoning=out.reasoning,
                mode=self.cfg["mode"],
                planner=self.cfg["planner"],
                history_span_s=float((times[-1] - times[0]) / 1e6),
                preprocessing="official QwenDriveProcessor pixel budgets",
            ),
        )


class SimWAM:
    def __init__(self, cfg):
        from simwam.models.wan22.simwam import SimWAM as OfficialSimWAM

        self.cfg = cfg
        weights = verified_directory(cfg["weights_dir"])
        wan = verified_directory(cfg["wan_dir"])
        context_path = Path(cfg["text_context"])
        if not context_path.is_file():
            raise FileNotFoundError(
                f"Missing official fixed-prompt T5 context: {context_path}"
            )
        with (Path(cfg["source_dir"]) / "configs/model/simwam_navsim.yaml").open() as f:
            official = yaml.safe_load(f)
        video = official["video_dit_config"]
        action = official["action_dit_config"]
        video["use_gradient_checkpointing"] = False
        action["use_gradient_checkpointing"] = False
        # Official loader exposes this path expressly for complete checkpoint
        # replacement. Require strict mot + proprio loads before any inference.
        self.model = OfficialSimWAM.from_wan22_pretrained(
            device="cuda",
            torch_dtype=torch.bfloat16,
            model_id=str(wan),
            tokenizer_model_id=str(wan),
            tokenizer_max_len=128,
            load_text_encoder=False,
            proprio_dim=8,
            redirect_common_files=False,
            video_dit_config=video,
            action_dit_config=action,
            action_dit_pretrained_path=None,
            skip_dit_load_from_pretrain=True,
            mot_checkpoint_mixed_attn=False,
            mot_attention_mask_mode="isolated",
            action_train_shift=5,
            action_infer_shift=5,
            action_num_train_timesteps=1000,
            action_prediction_type="velocity",
        )
        checkpoint = torch.load(
            weights / "weights/SimWAM-PAI-AV.pt", map_location="cpu", weights_only=True
        )
        self.model.mot.load_state_dict(checkpoint["mot"], strict=True)
        self.model.proprio_encoder.load_state_dict(
            checkpoint["proprio_encoder"], strict=True
        )
        del checkpoint
        self.model.eval().requires_grad_(False)
        self.context_data = torch.load(
            context_path, map_location="cpu", weights_only=True
        )
        self.context = self.context_data["context"].to(torch.bfloat16)
        mask = self.context_data["mask"].bool()
        self.context[~mask] = 0
        self.mask = torch.ones_like(mask)
        stats = json.loads(
            (weights / "data/physicalai_dataset_stats.json").read_text()
        )["future_traj_10hz"]
        self.low = np.array([stats[c]["q1"] for c in ("x", "y", "heading")])
        self.high = np.array([stats[c]["q99"] for c in ("x", "y", "heading")])

    def reset(self, session_id):
        # infer_action rebuilds current-image attention caches on every call.
        pass

    @torch.inference_mode()
    def predict(self, obs):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF

        image = Image.fromarray(obs.frames["camera_front_wide_120fov"][-1][1])
        # Matches experiments/physicalai/eval.py::_preprocess_image.
        tensor = TF.to_tensor(image)
        tensor = TF.resize(
            tensor, [384, 672], interpolation=InterpolationMode.BILINEAR, antialias=True
        )
        tensor = TF.normalize(tensor, [0.5] * 3, [0.5] * 3).contiguous()
        _, _, velocity, acceleration = obs.history(1, 100_000)
        proprio = torch.from_numpy(
            np.concatenate(
                [velocity[0], acceleration[0], command_one_hot(obs.command)]
            ).astype(np.float32)
        )
        raw = (
            self.model.infer_action(
                prompt=None,
                input_image=tensor,
                proprio=proprio,
                context=self.context,
                context_mask=self.mask,
                action_horizon=40,
                num_inference_steps=self.cfg["num_steps"],
                sigma_shift=None,
                rand_device="cpu",
                tiled=False,
                seed=obs.seed,
                num_samples=self.cfg["num_candidates"],
            )["action"]
            .detach()
            .cpu()
            .float()
            .numpy()
        )
        if raw.ndim == 2:
            raw = raw[None]
        xyh = (raw + 1) * 0.5 * (self.high - self.low) + self.low
        if xyh.shape != (self.cfg["num_candidates"], 40, 3):
            raise ValueError(f"Unexpected SimWAM action {xyh.shape}")
        return Plan(
            xyh,
            100_000,
            raw=dict(normalized_actions=raw),
            details=dict(
                mode="action_only",
                checkpoint="SimWAM-PAI-AV.pt",
                history_span_s=0,
                normalization="official PhysicalAI q1/q99 absolute xyh",
            ),
        )
