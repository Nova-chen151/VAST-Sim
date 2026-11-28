"""DriveWAM PhysicalAI streaming adapter, retaining video AND action denoising.

The official evaluator teacher-forces complete recorded clips. This adapter
executes the same chunk operations, then replaces predicted KV entries only once
that 4 s interval has actually executed in AlpaSim. No future log is accepted.
"""

import hashlib
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from alpasim_driver.observation_snapshot import pose_at
from einops import rearrange
from PIL import Image
from scipy.spatial.transform import Rotation

from .backends import verified_directory
from .contracts import InputError, Plan, denormalize_drivewam, sample_frames


class DriveWAM:
    def __init__(self, cfg):
        from copy import deepcopy

        from configs.physicalai_cfg import drivewam_physicalai_cfg
        from physicalai.eval import PhysicalAIEvaluator
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.cfg = cfg
        weights = verified_directory(cfg["weights_dir"])
        base = verified_directory(cfg["lingbot_dir"])
        vlm = verified_directory(cfg["vlm_dir"])
        official = deepcopy(drivewam_physicalai_cfg)
        official.wan22_pretrained_model_name_or_path = str(base)
        # fetch_weights preserves HF's physicalai/ layout. The official loader
        # wants checkpoint/transformer; materialize a local symlink in setup.
        self.engine = PhysicalAIEvaluator(
            official,
            str(weights / "online_checkpoint"),
            attn_mode="torch",
            device="cuda:0",
        )
        from safetensors import safe_open

        with safe_open(
            str(weights / "physicalai/diffusion_pytorch_model.safetensors"),
            framework="pt",
        ) as f:
            released_keys = set(f.keys())
        missing = set(self.engine.transformer.state_dict()) - released_keys
        if missing:
            raise ValueError(
                f"DriveWAM parameters absent from released weights: {sorted(missing)}"
            )
        self.vlm = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                str(vlm),
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .to("cuda")
            .eval()
            .requires_grad_(False)
        )
        self.processor = AutoProcessor.from_pretrained(
            str(vlm),
            local_files_only=True,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )
        self.sessions = {}

    def reset(self, session_id):
        old = self.sessions.pop(session_id, None)
        if old is not None:
            self.engine.transformer.clear_cache(old["cache_name"])

    def _guidance(self, obs, state, history_bev):
        from physicalai.vlm_preprocess.vlm_captioner import (
            SYSTEM_PROMPT,
            VLLMNavCaptioner,
            _clean,
            _process_vision,
        )

        if obs.command not in (0, 1, 2):
            raise InputError("DriveWAM requires a legal route command")
        payload = dict(
            route={0: "left", 1: "straight", 2: "right"}[obs.command],
            is_start_of_clip=state["chunk"] == 0,
            current_frame=obs.frames["camera_front_wide_120fov"][-1][1],
            history_bev_image=history_bev,
        )
        # Reuse the upstream prompt builder; only the VLM execution engine is
        # Transformers rather than offline vLLM batching (greedy in both).
        content = VLLMNavCaptioner._build_user_content(self, payload)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        image_inputs, video_inputs, video_kwargs = _process_vision(messages)
        # qwen-vl-utils 0.0.14 returns ``fps=[]`` when the prompt contains
        # images only.  Recent Transformers validates that field strictly and
        # rejects an empty list even though no video is being processed.
        # Omit empty video-only kwargs while preserving real video metadata.
        if not video_inputs:
            video_kwargs = {
                key: value
                for key, value in video_kwargs.items()
                if value not in (None, [])
            }
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            **video_kwargs,
        ).to("cuda")
        out = self.vlm.generate(
            **inputs, do_sample=False, max_new_tokens=self.cfg["vlm_max_new_tokens"]
        )
        text = _clean(
            self.processor.decode(
                out[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
        )
        if not text:
            raise ValueError("Online Qwen3-VL returned empty scene guidance")
        return text

    @staticmethod
    def _image_tensor(array):
        # Matches the upstream dataset's cv2 INTER_AREA resize and RGB order.
        return torch.from_numpy(
            cv2.resize(array, (448, 256), interpolation=cv2.INTER_AREA)
        ).permute(2, 0, 1)

    @torch.inference_mode()
    def predict(self, obs):
        from physicalai.vlm_preprocess.generate_bev import render_bev_to_array

        from utils import FlowMatchScheduler, data_seq_to_patch

        e = self.engine
        device, dtype = e.device, e.dtype
        state = self.sessions.get(obs.session_id)
        if state is None:
            state = dict(
                origin_us=obs.t0_us,
                last_us=obs.t0_us,
                chunk=0,
                images=[],
                velocity_acc=[],
                curvature=[],
                previous_prompt=None,
                cache_name="online_"
                + hashlib.sha256(obs.session_id.encode()).hexdigest()[:20],
            )
            self.sessions[obs.session_id] = state
        elif abs(obs.t0_us - state["last_us"] - 4_000_000) > self.cfg.get(
            "chunk_clock_tolerance_us", 0
        ):
            raise InputError(
                "DriveWAM streaming replans require actual 4 s chunk boundaries"
            )
        cache = state["cache_name"]
        chunk = state["chunk"]
        zero_t = torch.zeros((1, 1), device=device, dtype=torch.float32)
        action_cond = torch.zeros(1, 30, 1, 40, 1, device=device, dtype=dtype)
        if chunk == 0:
            state["images"].append(
                self._image_tensor(obs.frames["camera_front_wide_120fov"][-1][1])
            )
            actual_actions = action_cond
            history_bev = None
        else:
            frames = sample_frames(
                obs.available_frames["camera_front_wide_120fov"],
                obs.t0_us,
                [-3_000_000, -2_000_000, -1_000_000, 0],
            )
            state["images"].extend(self._image_tensor(im) for _, im in frames)
            # Sample the native 10 Hz history from measured past states.
            # Their validated cadence comes from this runtime RPC (e.g.
            # 266664 us with OmniDreams), not from the model sampling grid.
            # history() still requires both endpoints and rejects missing steps.
            times, recent, velocity, _ = obs.history(
                41, 100_000, max_gap_us=max(150_000, obs.control_interval_us)
            )
            previous_anchor = pose_at(obs.poses, state["last_us"])
            current_anchor = pose_at(obs.poses, obs.t0_us)
            recent_to_old = previous_anchor.inverse() @ current_anchor
            recent_xy = (
                Rotation.from_quat(recent_to_old.quat).apply(
                    np.column_stack([recent[:, :2], np.zeros(len(recent))])
                )[:, :2]
                + recent_to_old.vec3[:2]
            )
            history_bev = Image.fromarray(
                render_bev_to_array(
                    recent_xy,
                    np.linalg.norm(velocity, axis=1),
                    [0, 10, 20, 30, 40],
                    chunk - 1,
                    4.0,
                )
            )
            # Teacher forcing becomes feedback of the REAL executed action chunk.
            origin = pose_at(obs.poses, state["origin_us"])
            observed = []
            for t in times:
                rel = origin.inverse() @ pose_at(obs.poses, int(t))
                observed.append(
                    [*rel.vec3[:2], Rotation.from_quat(rel.quat).as_euler("xyz")[2]]
                )
            observed = np.asarray(observed)
            deltas = np.diff(observed, axis=0)
            q01 = np.asarray(e.config.norm_stat["q01"])
            q99 = np.asarray(e.config.norm_stat["q99"])
            normalized = (deltas - q01) / (q99 - q01 + 1e-6) * 2 - 1
            actual_actions = action_cond.clone()
            actual_actions[0, :3, 0, :, 0] = torch.from_numpy(normalized.T).to(
                device, dtype
            )
        # Encode only accumulated real observations, preserving VAE temporal context.
        images = torch.stack(state["images"])[None].to(device)
        actual_latents = e._encode_images(images)
        _, channels, _, height, width = actual_latents.shape
        if chunk == 0:
            e.transformer.create_empty_cache(
                cache,
                e.config.attn_window,
                (height // e.patch_size[1]) * (width // e.patch_size[2]),
                40,
                device,
                dtype,
                batch_size=1,
            )
        else:
            e.transformer.clear_pred_cache(cache)
        current = obs.state(obs.t0_us)
        # Curvature is yaw-rate / forward speed; at measured standstill it is
        # physically undefined, represented as zero as a stationary convention.
        vx = float(current.linear_velocity.x)
        curvature = float(current.angular_velocity.z) / vx if abs(vx) > 1e-3 else 0.0
        state["velocity_acc"].append(
            [
                vx,
                current.linear_velocity.y,
                current.linear_acceleration.x,
                current.linear_acceleration.y,
            ]
        )
        state["curvature"].append(curvature)
        t_start = time.perf_counter()
        guidance = self._guidance(obs, state, history_bev)
        vlm_seconds = time.perf_counter() - t_start
        prompt = e._encode_prompt([guidance])
        all_vel = torch.tensor([state["velocity_acc"]], device=device, dtype=dtype)
        all_curvature = torch.tensor([state["curvature"]], device=device, dtype=dtype)
        # Observed chunk registration retains its ORIGINAL conditioning prompt
        # and only past ego status, just like the upstream GT update.
        old_prompt = prompt if chunk == 0 else state["previous_prompt"]
        past_cond = e._gt_ego_cond(all_vel, all_curvature, chunk)
        e.transformer(
            e._make_video_input(
                actual_latents[:, :, -1:], zero_t, old_prompt, past_cond, chunk
            ),
            update_cache=2,
            cache_name=cache,
            action_mode=False,
        )
        e.transformer(
            e._make_action_input(actual_actions, zero_t, old_prompt, past_cond, chunk),
            update_cache=2,
            cache_name=cache,
            action_mode=True,
        )
        cond = e._gt_ego_cond(all_vel, all_curvature, chunk + 1)
        video_times = e._prepare_video_timesteps(
            self.cfg["num_video_steps"], self.cfg["video_denoise_fraction"]
        )
        action_scheduler = FlowMatchScheduler(
            shift=e.config.action_snr_shift, sigma_min=0, extra_one_step=True
        )
        action_scheduler.set_timesteps(self.cfg["num_steps"])
        action_times = F.pad(action_scheduler.timesteps, (0, 1), value=0)
        with torch.random.fork_rng(devices=[device.index]):
            torch.manual_seed(obs.seed)
            latents = torch.randn(
                1, channels, 1, height, width, device=device, dtype=dtype
            )
            for i, t in enumerate(video_times):
                last = i == len(video_times) - 1
                ts = torch.full(
                    (1, 1), float(t.item()), device=device, dtype=torch.float32
                )
                prediction = e.transformer(
                    e._make_video_input(latents, ts, prompt, cond, chunk + 1),
                    update_cache=1 if last else 0,
                    cache_name=cache,
                    action_mode=False,
                )
                if not last:
                    prediction = data_seq_to_patch(
                        e.patch_size, prediction, 1, height, width, batch_size=1
                    )
                    latents = e.video_scheduler.step(prediction, t, latents)
            mask = torch.zeros_like(action_cond, dtype=torch.bool)
            mask[:, :3] = True
            actions = torch.randn_like(action_cond).masked_fill(~mask, 0)
            for i, t in enumerate(action_times):
                last = i == len(action_times) - 1
                ts = torch.full(
                    (1, 1), float(t.item()), device=device, dtype=torch.float32
                )
                prediction = e.transformer(
                    e._make_action_input(actions, ts, prompt, cond, chunk + 1),
                    update_cache=1 if last else 0,
                    cache_name=cache,
                    action_mode=True,
                )
                if not last:
                    prediction = rearrange(prediction, "b (f n) c -> b c f n 1", f=1)
                    actions = action_scheduler.step(prediction, t, actions).masked_fill(
                        ~mask, 0
                    )
        raw = actions[0, :3, 0, :, 0].float().cpu().numpy().T
        xyh = denormalize_drivewam(
            raw,
            np.asarray(e.config.norm_stat["q01"]),
            np.asarray(e.config.norm_stat["q99"]),
        )
        # Deltas were learned in the clip-start frame. Express displacement in
        # the CURRENT rig before passing it to the common trajectory converter.
        transform = pose_at(obs.poses, obs.t0_us).inverse() @ pose_at(
            obs.poses, state["origin_us"]
        )
        xyh[:, :2] = Rotation.from_quat(transform.quat).apply(
            np.column_stack([xyh[:, :2], np.zeros(40)])
        )[:, :2]
        state.update(last_us=obs.t0_us, chunk=chunk + 1, previous_prompt=prompt)
        return Plan(
            xyh[None],
            100_000,
            raw=dict(
                normalized_actions=raw,
                generated_future_latent=latents.float().cpu().numpy(),
            ),
            details=dict(
                mode="online_autoregressive",
                chunk_index=chunk,
                control_interval_us=obs.control_interval_us,
                chunk_clock_tolerance_us=self.cfg.get("chunk_clock_tolerance_us", 0),
                guidance=guidance,
                online_vlm_seconds=vlm_seconds,
                online_vlm="Qwen/Qwen3-VL-8B-Instruct",
                online_vlm_frequency_s=4,
                conditioning="map route + current real image + executed past BEV",
                history_span_s=(obs.t0_us - state["origin_us"]) / 1e6,
            ),
        )
