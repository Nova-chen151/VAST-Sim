"""Online adapters for the released UniAD, VAD and SparseDrive models.

The three repositories use different legacy MMDetection3D data contracts.  This
module deliberately builds the small model-specific dictionaries at the RPC
boundary and calls the released detector/head code.  The images have already
gone through the AlpaSim named-camera f-theta rectifier; no image is copied,
mirrored, zero-filled, or replaced by a fallback policy.
"""

from __future__ import annotations

import contextlib
import copy
import os
import pickle
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation

from .backends import verified_directory
from .contracts import InputError, Plan, command_one_hot


class LegacyMMDetBackend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.source = Path(cfg["source_dir"])
        self.config_path = Path(cfg["official_config"])
        self.weights = verified_directory(
            cfg["weights_dir"], verify_sha256=cfg.get("verify_sha256", True)
        ) / cfg["official_checkpoint"]
        self._insert_source_paths()
        self._worker = None
        worker_python = os.environ.get("EXTRA_EGO_LEGACY_WORKER_PYTHON")
        if worker_python and not os.environ.get("EXTRA_EGO_LEGACY_WORKER_CHILD"):
            self._worker = subprocess.Popen(
                [worker_python, "-m", "alpasim_extra_ego.legacy_worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                env={**os.environ, "EXTRA_EGO_LEGACY_WORKER_CHILD": "1"},
                bufsize=0,
            )
            self.model = None
        else:
            self.model = self._load_official_model()

    def _insert_source_paths(self):
        for path in (self.source, self.source / "projects"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

    def _load_official_model(self):
        try:
            from mmcv import Config
            from mmcv.runner import load_checkpoint
            from mmdet3d.models import build_model
        except ImportError as exc:
            raise RuntimeError(
                f"{self.cfg['model_id']} needs the pinned legacy MMDetection3D "
                "environment; install it in the model-specific Slurm layer"
            ) from exc
        # SparseDrive resolves data/kmeans and ckpt paths relative to its
        # repository.  The official configs for the other two models also
        # import plugin modules relative to their checkout.
        with contextlib.ExitStack() as stack:
            stack.enter_context(_pushd(self.source))
            model_cfg = Config.fromfile(str(self.config_path))
            # The official repositories register their detector and custom
            # heads through this plugin import; MMDetection3D does not load it
            # from the config flag by itself.
            __import__("projects.mmdet3d_plugin")
            model = build_model(
                model_cfg.model,
                train_cfg=model_cfg.get("train_cfg"),
                test_cfg=model_cfg.get("test_cfg"),
            )
            load_checkpoint(model, str(self.weights), map_location="cpu", strict=False)
            if self.cfg["model_id"] == "ego_uniad_b" and hasattr(model, "seg_head"):
                # UniAD's released test wrapper computes segmentation IoU from
                # future labels.  Those labels are not available online; the
                # planner only needs the official lane query/args_tuple.  Keep
                # the released segmentation forward and postprocess, while
                # omitting the noncausal metric calculation.
                model.seg_head.forward_test = types.MethodType(
                    _online_panseg_forward_test, model.seg_head
                )
                model.occ_head.forward_test = types.MethodType(
                    _online_occ_forward_test, model.occ_head
                )
        model.cuda().eval()
        model.requires_grad_(False)
        self.official_cfg = model_cfg
        return model

    def reset(self, session_id):
        if self._worker is not None:
            self._worker_request({"op": "reset", "session_id": session_id})
            return
        # The official temporal memory is episode-local.  Do not retain it
        # across AlpaSim sessions.
        if hasattr(self.model, "reset_memory"):
            self.model.reset_memory()
        if hasattr(self.model, "prev_frame_info"):
            self.model.prev_frame_info = {
                "prev_bev": None,
                "scene_token": None,
                "prev_pos": 0,
                "prev_angle": 0,
            }
        for name in ("test_track_instances", "scene_token", "prev_bev"):
            if hasattr(self.model, name):
                setattr(self.model, name, None)
        queue = getattr(getattr(self.model, "head", None), "motion_plan_head", None)
        if queue is not None and hasattr(queue, "instance_queue"):
            queue.instance_queue.reset()

    @staticmethod
    def _has_pinhole(calibration):
        for spec in calibration.values():
            intr = spec.get("intrinsics", {})
            if "pinhole" not in intr and "camera_matrix" not in intr:
                return False
        return True

    @torch.inference_mode()
    def predict(self, obs):
        if self._worker is not None:
            packed = {
                "op": "predict",
                "session_id": obs.session_id,
                "t0_us": int(obs.t0_us),
                "seed": int(obs.seed),
                "command": int(obs.command),
                "frames": {
                    k: [(int(t), _pack_array(im)) for t, im in v]
                    for k, v in obs.frames.items()
                },
                "calibration": obs.calibration,
                "poses": [_pack_pose(p) for p in obs.poses],
                "dynamics": [(int(t), _pack_dynamic(d)) for t, d in obs.dynamics],
            }
            answer = self._worker_request(packed)
            if answer.get("error"):
                raise InputError(answer["error"])
            return Plan(
                np.asarray(answer["xyh"]), int(answer["step_us"]),
                raw={k: np.asarray(v) for k, v in answer.get("raw", {}).items()},
                details=answer.get("details", {}),
            )
        if self.cfg.get("requires_pinhole_projection", True) and not self.cfg.get("rectification"):
            raise InputError(
                f"{self.cfg['model_id']} requires a calibrated pinhole projection, "
                "but AlpaSim supplied native f-theta intrinsics. Add an audited "
                "rectification map and projection matrices before inference."
            )
        images, projection, image_wh = self._images_and_projection(obs)
        model_id = self.cfg["model_id"]
        if model_id == "ego_uniad_b":
            xy, raw = self._predict_uniad(obs, images, projection)
            step_us = int(self.cfg["trajectory_step_us"])
        elif model_id == "ego_vad_tiny":
            xy, raw = self._predict_vad(obs, images, projection)
            step_us = int(self.cfg["trajectory_step_us"])
        elif model_id == "ego_sparsedrive_s":
            xy, raw = self._predict_sparsedrive(obs, images, projection, image_wh)
            step_us = int(self.cfg["trajectory_step_us"])
        else:  # defensive: load_backend restricts the identifiers
            raise InputError(f"Unsupported legacy model {model_id}")
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] < 2 or xy.shape[0] < 1:
            raise InputError(f"{model_id} returned invalid trajectory shape {xy.shape}")
        xyh = add_heading(xy[:, :2])
        return Plan(
            xyh[None],
            step_us,
            raw={"official_xy": xy[:, :2], **raw},
            details={
                "official_camera_order": self.cfg["official_camera_order"],
                "real_camera_count": len(images),
                "rear_camera_delivered": True,
                "projection": "AlpaSim f-theta rectification plus explicit pinhole matrix",
                "model_id": model_id,
            },
        )

    def _worker_request(self, payload):
        if self._worker is None or self._worker.stdin is None or self._worker.stdout is None:
            raise RuntimeError("legacy model worker is not running")
        blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        self._worker.stdin.write(struct.pack("!Q", len(blob)) + blob)
        self._worker.stdin.flush()
        header = self._worker.stdout.read(8)
        if len(header) != 8:
            raise RuntimeError("legacy model worker exited without a response")
        size = struct.unpack("!Q", header)[0]
        answer = pickle.loads(self._worker.stdout.read(size))
        if not isinstance(answer, dict):
            raise RuntimeError("legacy model worker returned an invalid response")
        return answer

    def _images_and_projection(self, obs):
        """Prepare all six named views in the exact official camera order."""
        slot_to_name = {
            value["official_slot"]: name for name, value in self.cfg["cameras"].items()
        }
        images = []
        projections = []
        for slot in self.cfg["official_camera_order"]:
            name = slot_to_name.get(slot)
            if name is None or name not in obs.frames:
                raise InputError(f"Missing named camera for official slot {slot}")
            samples = obs.frames[name]
            if not samples:
                raise InputError(f"Camera {name} has no causal exposure")
            image = np.asarray(samples[-1][1])
            if image.ndim != 3 or image.shape[2] != 3:
                raise InputError(f"Camera {name} has invalid RGB shape {image.shape}")
            # Session.rectify_image returns RGB at the target pinhole resolution.
            # Keep the actual image and apply only the official model transform.
            images.append(image)
            projections.append(self._projection_for(name, obs.calibration[name]))
        return images, np.stack(projections), np.array(
            [[im.shape[1], im.shape[0]] for im in images], dtype=np.float32
        )

    def _projection_for(self, name, calibration):
        """Return K*[rig-to-camera] using the audited rectified target K."""
        target = self.cfg["rectification"]
        h, w = (int(x) for x in target["resolution_hw"])
        fx, fy = (float(x) for x in target["focal_length"])
        cx, cy = (float(x) for x in target["principal_point"])
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        try:
            pose = calibration["rig_to_camera"]
            vec = pose["vec"]
            quat = pose["quat"]
            R = Rotation.from_quat(
                [float(quat["x"]), float(quat["y"]), float(quat["z"]), float(quat["w"])]
            ).as_matrix()
            t = np.array([float(vec["x"]), float(vec["y"]), float(vec["z"])])
        except (KeyError, TypeError, ValueError) as exc:
            raise InputError(f"Camera {name} has no usable rig_to_camera calibration") from exc
        P = np.eye(4, dtype=np.float32)
        P[:3, :3] = (K @ R).astype(np.float32)
        P[:3, 3] = (K @ t).astype(np.float32)
        return P

    @staticmethod
    def _official_image_tensor(images, *, mean, std, to_rgb, size=None, pad=True):
        out = []
        for image in images:
            arr = image.astype(np.float32)
            if size is not None:
                arr = np.asarray(Image.fromarray(image).resize((size[1], size[0]), Image.Resampling.BILINEAR), dtype=np.float32)
            if to_rgb:
                # AlpaSim already supplies RGB. Official mmcv loaders read BGR
                # then convert to RGB, so the equivalent tensor is unchanged.
                pass
            else:
                # UniAD's official loader keeps BGR. Convert the RGB RPC image
                # to that exact channel order before applying its mean.
                arr = arr[..., ::-1]
            arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
            if pad:
                ph = (-arr.shape[0]) % 32
                pw = (-arr.shape[1]) % 32
                arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="constant")
            out.append(arr.transpose(2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(np.stack(out))).float().cuda()[None]

    def _base_meta(self, obs, projection, *, image_shape, scene_token):
        anchor = obs.poses[-1]
        # Pose exposes scipy-order quaternion through the Rust helper.  The
        # model only needs the current global rotation/translation for BEV
        # temporal shifts; use the existing geometry conversion as source.
        pose = anchor
        quat = np.asarray(pose.quat, dtype=np.float64)
        R = Rotation.from_quat(quat).as_matrix()
        can_bus = np.zeros(18, dtype=np.float32)
        can_bus[:3] = np.asarray(pose.vec3, dtype=np.float32)
        yaw = float(Rotation.from_quat(quat).as_euler("xyz")[2])
        can_bus[-2] = yaw
        can_bus[-1] = np.degrees(yaw)
        return {
            "scene_token": obs.session_id,
            "sample_idx": f"{obs.session_id}:{obs.t0_us}",
            "pts_filename": f"{obs.session_id}_{obs.t0_us}.bin",
            "can_bus": can_bus,
            "l2g_t": np.asarray(pose.vec3, dtype=np.float32),
            "l2g_r_mat": R.astype(np.float32),
            "lidar2img": [p.copy() for p in projection],
            "img_shape": [tuple(image_shape) for _ in projection],
            "ori_shape": [tuple(image_shape) for _ in projection],
            "pad_shape": [tuple(image_shape) for _ in projection],
            "box_type_3d": self._box_type_3d(),
            "scale_factor": 1.0,
        }

    @staticmethod
    def _box_type_3d():
        from mmdet3d.core.bbox import LiDARInstance3DBoxes

        return LiDARInstance3DBoxes

    def _predict_uniad(self, obs, images, projection):
        img = self._official_image_tensor(
            images, mean=[103.530, 116.280, 123.675], std=[1, 1, 1], to_rgb=False
        )
        meta = self._base_meta(obs, projection, image_shape=img.shape[-2:], scene_token=obs.session_id)
        # UniAD's official collated test tensor is B x queue x camera x C x H x W;
        # forward_test removes the batch dimension before passing the queue to
        # simple_test_track.  A one-frame online queue therefore needs this
        # explicit singleton queue dimension.
        result = self.model.forward_test(
            img=img[:, None],
            img_metas=[[meta]],
            l2g_t=torch.from_numpy(meta["l2g_t"])[None].cuda(),
            l2g_r_mat=torch.from_numpy(meta["l2g_r_mat"])[None].cuda(),
            timestamp=torch.tensor([obs.t0_us / 1e6], device="cuda"),
            command=torch.tensor([obs.command], dtype=torch.long, device="cuda"),
        )
        try:
            planning = result[0]["planning"]["result_planning"]["sdc_traj"]
        except (KeyError, TypeError) as exc:
            raise InputError("UniAD official forward returned no planning trajectory") from exc
        trajectory = planning.detach().float().cpu().numpy() if torch.is_tensor(planning) else np.asarray(planning)
        if trajectory.ndim == 3:
            trajectory = trajectory[0]
        if trajectory.shape[-1] < 2:
            raise InputError(f"UniAD planning shape {trajectory.shape}")
        return trajectory[:, :2], {"official_sdc_traj": trajectory}

    def _predict_vad(self, obs, images, projection):
        # VAD's test pipeline uses a deterministic 0.4 resize followed by
        # divisor-32 padding.  Its loader receives RGB after to_rgb=True.
        img = self._official_image_tensor(
            images, mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375],
            to_rgb=True, size=(360, 640)
        )
        meta = self._base_meta(obs, projection, image_shape=img.shape[-2:], scene_token=obs.session_id)
        meta["lidar2img"] = [p.copy() for p in projection]
        # Match VAD's navigation branch indexing: right=0, left=1, forward=2.
        vad_cmd = {0: 1, 1: 2, 2: 0}.get(obs.command)
        if vad_cmd is None:
            raise InputError("VAD requires a known navigation command")
        ego_his = torch.zeros((1, 1, 2), dtype=torch.float32, device="cuda")
        ego_lcf = torch.zeros((1, 1, 9), dtype=torch.float32, device="cuda")
        # We call the head directly for an online frame.  The official
        # forward_test wrapper removes its outer queue dimension before this
        # call, so the head must receive a flat batch list here.
        img_feats = self.model.extract_feat(img=img, img_metas=[meta])
        outs = self.model.pts_bbox_head(
            img_feats, [meta], prev_bev=getattr(self.model, "_alpasim_prev_bev", None),
            ego_his_trajs=ego_his, ego_lcf_feat=ego_lcf
        )
        self.model._alpasim_prev_bev = outs["bev_embed"].detach()
        preds = outs.get("ego_fut_preds")
        if preds is None:
            raise InputError("VAD official head returned no ego_fut_preds")
        selected = preds[0, vad_cmd].detach().float().cpu().numpy()
        xy = np.cumsum(selected[:, :2], axis=0)
        return xy, {"official_ego_fut_preds": preds.detach().float().cpu().numpy(), "vad_command": np.array(vad_cmd)}

    def _predict_sparsedrive(self, obs, images, projection, image_wh):
        # Official test augmentation: resize 0.44, centered crop to 704x256,
        # then RGB normalization.  This is deterministic test mode from the
        # released SparseDrive dataset class.
        transformed = []
        transformed_proj = []
        for image, P in zip(images, projection):
            resized = np.asarray(Image.fromarray(image).resize((704, 396), Image.Resampling.BILINEAR))
            cropped = resized[140:396, 0:704]
            arr = (cropped.astype(np.float32) - np.array([123.675, 116.28, 103.53], np.float32)) / np.array([58.395, 57.12, 57.375], np.float32)
            transformed.append(arr.transpose(2, 0, 1))
            A = np.eye(4, dtype=np.float32)
            A[0, 0] = A[1, 1] = 0.44
            A[1, 3] = -140.0
            transformed_proj.append(A @ P)
        img = torch.from_numpy(np.ascontiguousarray(np.stack(transformed))).float().cuda()[None]
        P = torch.from_numpy(np.stack(transformed_proj)).float().cuda()[None]
        wh = torch.tensor([[704.0, 256.0] for _ in images], device="cuda").unsqueeze(0)
        state = obs.state(obs.t0_us)
        ego_status = torch.tensor([[state.linear_acceleration.x, state.linear_acceleration.y, state.linear_acceleration.z,
                                    state.angular_velocity.x, state.angular_velocity.y, state.angular_velocity.z,
                                    state.linear_velocity.x, state.linear_velocity.y, state.linear_velocity.z, 0.0]],
                                   dtype=torch.float32, device="cuda")
        cmd = {0: 1, 1: 2, 2: 0}.get(obs.command)
        if cmd is None:
            raise InputError("SparseDrive requires a known navigation command")
        metas = [{"T_global": np.eye(4, dtype=np.float32), "T_global_inv": np.eye(4, dtype=np.float32), "timestamp": obs.t0_us / 1e6}]
        data = {
            "projection_mat": P, "image_wh": wh, "ego_status": ego_status,
            "gt_ego_fut_cmd": F.one_hot(torch.tensor([cmd], device="cuda"), num_classes=3).float(),
            "img_metas": metas, "timestamp": torch.tensor([obs.t0_us / 1e6], device="cuda"),
        }
        result = self.model.simple_test(img, **data)
        try:
            final = result[0]["img_bbox"]["final_planning"]
        except (KeyError, TypeError) as exc:
            raise InputError("SparseDrive official forward returned no final_planning") from exc
        trajectory = final.detach().float().cpu().numpy() if torch.is_tensor(final) else np.asarray(final)
        if trajectory.ndim == 3:
            trajectory = trajectory[0]
        return trajectory[:, :2], {"official_final_planning": trajectory, "sparsedrive_command": np.array(cmd)}


def add_heading(xy):
    """Convert an official relative x/y planning output to AlpaSim xyh."""

    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] < 2 or not len(xy):
        raise ValueError(f"Expected T x 2 planning output, got {xy.shape}")
    delta = np.diff(np.vstack([np.zeros((1, 2)), xy[:, :2]]), axis=0)
    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    heading[0] = heading[1] if len(heading) > 1 else 0.0
    return np.column_stack([xy[:, :2], heading])


@contextlib.contextmanager
def _pushd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _pack_pose(pose):
    return {
        "timestamp_us": int(pose.timestamp_us),
        "vec3": np.asarray(pose.vec3, dtype=np.float32).tolist(),
        "quat": np.asarray(pose.quat, dtype=np.float32).tolist(),
    }


def _pack_dynamic(dynamic):
    def vector(name):
        value = getattr(dynamic, name)
        return {"x": float(value.x), "y": float(value.y), "z": float(value.z)}

    return {
        name: vector(name)
        for name in ("angular_velocity", "linear_velocity", "linear_acceleration")
    }


def _pack_array(value):
    array = np.ascontiguousarray(value)
    return {"dtype": array.dtype.str, "shape": array.shape, "data": array.tobytes()}


def _online_panseg_forward_test(self, pts_feats=None, gt_lane_labels=None,
                                gt_lane_masks=None, img_metas=None, rescale=False):
    """Run UniAD's released panoptic head without future-label IoU scoring."""
    pred = self(pts_feats)
    results = self.get_bboxes(
        pred["outputs_classes"], pred["outputs_coords"], pred["enc_outputs_class"],
        pred["enc_outputs_coord"], pred["args_tuple"], pred["reference"],
        img_metas, rescale=rescale,
    )
    return [
        {"pts_bbox": result, "args_tuple": pred["args_tuple"], "ret_iou": {}}
        for result in results
    ]


def _online_occ_forward_test(self, bev_feat, outs_dict, no_query=False,
                             gt_segmentation=None, gt_instance=None,
                             gt_img_is_valid=None):
    """Run the released UniAD occupancy predictor without future GT labels."""
    if no_query:
        b = bev_feat.shape[1] if bev_feat.ndim == 3 else bev_feat.shape[0]
        return {"seg_out": bev_feat.new_zeros(
            (b, self.n_future + 1, 1, self.bev_size[0], self.bev_size[1]), dtype=torch.long
        )}
    ins_query = self.merge_queries(outs_dict, self.detach_query_pos)
    _, pred_ins_logits = self(bev_feat, ins_query=ins_query)
    sigmoid = pred_ins_logits[:, :, : 1 + self.n_future].sigmoid()
    if self.test_with_track_score:
        sigmoid = sigmoid * outs_dict["track_scores"].to(sigmoid)[:, :, None, None, None]
    score = sigmoid.max(1)[0]
    seg_out = (score > self.test_seg_thresh).long().unsqueeze(2)
    return {"seg_out": seg_out, "pred_ins_logits": pred_ins_logits,
            "pred_ins_sigmoid": sigmoid}
