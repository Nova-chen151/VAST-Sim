"""Causal LiDAR and camera preprocessing shared by DiffusionDrive variants.

The implementation mirrors the released NAVSIM ``TransfuserFeatureBuilder``:
the current real scan is rasterized into a 32 m x 32 m, 4 px/m histogram and
the current left/front/right images are cropped and stitched to 1024 x 256.
It intentionally accepts only named observations supplied by AlpaSim; no
missing camera or point cloud is replaced with a copy, mirror, or zero scan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class DiffusionDriveLidarConfig:
    lidar_min_x: float = -32.0
    lidar_max_x: float = 32.0
    lidar_min_y: float = -32.0
    lidar_max_y: float = 32.0
    pixels_per_meter: float = 4.0
    hist_max_per_pixel: int = 5
    max_height_lidar: float = 100.0
    lidar_split_height: float = 0.2
    use_ground_plane: bool = False
    image_width: int = 1024
    image_height: int = 256


def lidar_to_bev(
    points_xyz: np.ndarray,
    config: DiffusionDriveLidarConfig = DiffusionDriveLidarConfig(),
) -> np.ndarray:
    """Rasterize real rig-FLU points using the released feature builder.

    Returns ``(C, 256, 256)`` float32, where C is one by default and two when
    the optional ground-plane channel is enabled.  An actually empty scan
    produces an empty histogram and is preserved as such.
    """
    points = np.asarray(points_xyz, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_xyz must have shape (N, 3), got {points.shape}")
    points = points[points[:, 2] < config.max_height_lidar]
    xbins = np.linspace(
        config.lidar_min_x,
        config.lidar_max_x,
        int((config.lidar_max_x - config.lidar_min_x) * config.pixels_per_meter) + 1,
    )
    ybins = np.linspace(
        config.lidar_min_y,
        config.lidar_max_y,
        int((config.lidar_max_y - config.lidar_min_y) * config.pixels_per_meter) + 1,
    )

    def splat(cloud: np.ndarray) -> np.ndarray:
        hist = np.histogramdd(cloud[:, :2], bins=(xbins, ybins))[0]
        hist = np.minimum(hist, config.hist_max_per_pixel)
        return (hist / config.hist_max_per_pixel).astype(np.float32)

    below = points[points[:, 2] <= config.lidar_split_height]
    above = points[points[:, 2] > config.lidar_split_height]
    channels = [splat(above)]
    if config.use_ground_plane:
        channels.insert(0, splat(below))
    return np.ascontiguousarray(np.stack(channels, axis=0), dtype=np.float32)


def _latest_image(
    frames: Mapping[str, Sequence[tuple[int, np.ndarray]]], camera_id: str
) -> np.ndarray:
    if camera_id not in frames or not frames[camera_id]:
        raise ValueError(f"Missing causal camera frame for {camera_id}")
    image = np.asarray(frames[camera_id][-1][1])
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Camera {camera_id} must be HWC RGB, got {image.shape}")
    return image


def stitch_camera_triplet(
    frames: Mapping[str, Sequence[tuple[int, np.ndarray]]],
    *,
    left_id: str,
    front_id: str,
    right_id: str,
    config: DiffusionDriveLidarConfig = DiffusionDriveLidarConfig(),
) -> np.ndarray:
    """Apply the official left/front/right crop and stitch operation."""
    left = _latest_image(frames, left_id)
    front = _latest_image(frames, front_id)
    right = _latest_image(frames, right_id)
    if left.shape != front.shape or right.shape != front.shape:
        raise ValueError(
            "DiffusionDrive camera stitch requires equal native shapes, got "
            f"{left.shape}, {front.shape}, {right.shape}"
        )
    if front.shape[0] <= 56 or front.shape[1] <= 832:
        raise ValueError(f"Native camera render is too small for official crop: {front.shape}")
    left_crop = left[28:-28, 416:-416]
    front_crop = front[28:-28]
    right_crop = right[28:-28, 416:-416]
    stitched = np.concatenate([left_crop, front_crop, right_crop], axis=1)
    return np.ascontiguousarray(
        cv2.resize(stitched, (config.image_width, config.image_height)),
        dtype=np.uint8,
    )


def prepare_features(
    frames: Mapping[str, Sequence[tuple[int, np.ndarray]]],
    points_xyz: np.ndarray,
    *,
    left_id: str,
    front_id: str,
    right_id: str,
    config: DiffusionDriveLidarConfig = DiffusionDriveLidarConfig(),
) -> dict[str, np.ndarray]:
    """Build the released DiffusionDrive image and real-LiDAR features."""
    image = stitch_camera_triplet(
        frames,
        left_id=left_id,
        front_id=front_id,
        right_id=right_id,
        config=config,
    )
    # NAVSIM ToTensor: HWC uint8 -> CHW float32 in [0,1].
    image_tensor = np.transpose(image, (2, 0, 1)).astype(np.float32) / 255.0
    return {
        "camera_feature": image_tensor,
        "lidar_feature": lidar_to_bev(points_xyz, config),
    }
