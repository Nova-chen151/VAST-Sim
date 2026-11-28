# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Shared data types used across alpasim packages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ImageWithMetadata:
    """Metadata for a camera image captured during simulation.

    This class is defined in alpasim_utils to avoid circular dependencies
    between runtime and eval packages.
    """

    start_timestamp_us: int
    end_timestamp_us: int
    image_bytes: bytes
    camera_logical_id: str

    def __repr__(self) -> str:
        return (
            "ImageWithMetadata("
            f"start_timestamp_us={self.start_timestamp_us:_d}, "
            f"end_timestamp_us={self.end_timestamp_us:_d}, "
            f"camera_logical_id={self.camera_logical_id}, "
            f"len(image_bytes)={len(self.image_bytes)})"
        )


@dataclass
class LidarPointCloud:
    """A real NuRec LiDAR scan in the ego rig FLU frame.

    ``points_xyz`` is an ``(N, 3)`` float32 array.  Empty scans are retained as
    empty arrays and are never replaced by synthetic points.
    """

    start_timestamp_us: int
    end_timestamp_us: int
    logical_id: str
    points_xyz: np.ndarray
    intensities: np.ndarray | None = None
    rig_to_lidar: np.ndarray | None = None

    def __post_init__(self) -> None:
        points = np.asarray(self.points_xyz, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points_xyz must have shape (N, 3), got {points.shape}")
        self.points_xyz = np.ascontiguousarray(points)
        if self.intensities is not None:
            intensities = np.asarray(self.intensities, dtype=np.float32).reshape(-1)
            if len(intensities) != len(points):
                raise ValueError(
                    "LiDAR intensity count must equal point count, got "
                    f"{len(intensities)} and {len(points)}"
                )
            self.intensities = np.ascontiguousarray(intensities)
