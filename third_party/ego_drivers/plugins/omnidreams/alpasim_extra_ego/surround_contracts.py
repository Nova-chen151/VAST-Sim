"""Named camera contracts for the released surround-view models.

The official nuScenes loaders use semantic camera names.  This module keeps
that mapping explicit at the AlpaSim boundary and deliberately has no image
fallback path: a missing camera is an input error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw

from .contracts import InputError


NUSCENE_CAMERA_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)

# NuRec has no 70-degree centre-rear slot in the public six-camera preset.  Its
# real 200-degree rear fisheye is used for CAM_BACK and is rectified to the
# pinhole target declared in each model config.  Omitting that real camera must
# fail early.
ALPASIM_CAMERA_BY_NUSCENE = {
    "CAM_FRONT": "camera_front_wide_120fov",
    "CAM_FRONT_RIGHT": "camera_cross_right_120fov",
    "CAM_BACK_RIGHT": "camera_rear_right_70fov",
    "CAM_BACK": "camera_rear_fisheye_200fov",
    "CAM_BACK_LEFT": "camera_rear_left_70fov",
    "CAM_FRONT_LEFT": "camera_cross_left_120fov",
}

def _reject_fallbacks(cfg: Mapping, model_id: str) -> None:
    forbidden = {
        "fallback",
        "fallback_camera",
        "copy_from",
        "mirror_from",
        "zero_fill",
        "placeholder",
    }
    present = sorted(k for k in forbidden if k in cfg)
    if present:
        raise InputError(f"{model_id}: forbidden camera fallback fields: {present}")


def _reject_camera_fallbacks(cameras: Mapping[str, Mapping], model_id: str) -> None:
    """Reject fallback directives both at policy level and inside each camera."""

    _reject_fallbacks(cameras, model_id)
    for name, spec in cameras.items():
        if isinstance(spec, Mapping):
            _reject_fallbacks(spec, f"{model_id}:{name}")


def validate_named_cameras(
    cameras: Mapping[str, Mapping],
    *,
    model_id: str,
    required_order: tuple[str, ...] = NUSCENE_CAMERA_ORDER,
    mapping: Mapping[str, str] = ALPASIM_CAMERA_BY_NUSCENE,
) -> None:
    """Validate a model config before a service can bind an episode.

    ``cameras`` contains AlpaSim logical IDs.  The model-facing order and
    mapping are checked separately so changing a name cannot silently change
    which image is passed to the official model.
    """

    _reject_camera_fallbacks(cameras, model_id)
    expected = [mapping[k] for k in required_order]
    actual = list(cameras)
    missing = [name for name in expected if name not in cameras]
    extra = [name for name in actual if name not in expected]
    if missing:
        raise InputError(
            f"{model_id}: required named cameras are missing: {missing}; "
            f"official order={list(required_order)}"
        )
    if extra:
        raise InputError(f"{model_id}: unexpected policy cameras: {extra}")
    if len(set(actual)) != len(actual):
        raise InputError(f"{model_id}: duplicate policy camera IDs")
    for slot in required_order:
        spec = cameras[mapping[slot]]
        if spec.get("official_slot") != slot:
            raise InputError(
                f"{model_id}: {mapping[slot]} declares official_slot="
                f"{spec.get('official_slot')!r}, expected {slot!r}"
            )


def save_camera_mosaic(
    path: Path,
    frames: Mapping[str, list[tuple[int, np.ndarray]]],
    *,
    order: tuple[str, ...] | None = None,
    frame_label: str = "current",
) -> None:
    """Save a labelled real-input mosaic for auditing and video review."""

    names = tuple(order or frames)
    if not names or any(name not in frames or not frames[name] for name in names):
        raise InputError("Cannot create camera mosaic from missing frames")
    tile_w, tile_h, label_h = 320, 180, 42
    columns = 3 if len(names) > 3 else len(names)
    rows = (len(names) + columns - 1) // columns
    mosaic = Image.new("RGB", (columns * tile_w, rows * (tile_h + label_h)), "#111111")
    draw = ImageDraw.Draw(mosaic)
    for idx, name in enumerate(names):
        timestamp, array = frames[name][-1]
        image = Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")
        image.thumbnail((tile_w, tile_h), Image.Resampling.BILINEAR)
        x = (idx % columns) * tile_w
        y = (idx // columns) * (tile_h + label_h)
        mosaic.paste(image, (x + (tile_w - image.width) // 2, y))
        draw.rectangle((x, y + tile_h, x + tile_w, y + tile_h + label_h), fill="#111111")
        draw.text(
            (x + 4, y + tile_h + 3),
            f"{name}\n{frame_label}  t={int(timestamp)} us  {array.shape[1]}x{array.shape[0]}",
            fill="white",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    mosaic.save(path, quality=92)
