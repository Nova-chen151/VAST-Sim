# SPDX-License-Identifier: Apache-2.0
"""Load the source road map and its vector geometry for AlpaSim."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

CONTEXT_RADIUS_M = 50.0
CONTEXT_HEIGHT_M = 4.0
LANE_POINTS = 20
MAX_LANES = 32


def _resample_polyline(points, count=LANE_POINTS):
    # Arc-length resampling in world metres.
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2 or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('invalid polyline')
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-5]
    points = points[keep]
    if len(points) < 2:
        raise ValueError('zero length polyline')
    arclength = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    grid = np.linspace(0., arclength[-1], count)
    return np.stack([np.interp(grid, arclength, points[:, j]) for j in range(points.shape[1])], -1)


def extract_lane_rails(portable):
    if portable['units'] != 'world_metres':
        raise ValueError('Map must be in metres')
    rails, ids = [], []
    rejected = dict(missing_rail=0, invalid_polyline=0, unsupported_width=0)
    for lane in portable['lanes']:
        if lane['left_edge'] is None or lane['right_edge'] is None:
            rejected['missing_rail'] += 1
            continue
        try:
            left = _resample_polyline(lane['left_edge'])
            right = _resample_polyline(lane['right_edge'])
        except ValueError:
            rejected['invalid_polyline'] += 1
            continue
        if np.linalg.norm(left[0]-right[-1]) < np.linalg.norm(left[0]-right[0]):
            right = right[::-1]
        width = np.linalg.norm(left[:, :2]-right[:, :2], axis=-1)
        if np.any((width < 1) | (width > 15)):
            rejected['unsupported_width'] += 1
            continue
        rails.append(np.c_[(left+right)/2, width])
        ids.append(str(lane['id']))
    array = np.asarray(rails, dtype=np.float64).reshape(-1, LANE_POINTS, 4)
    return array, ids, rejected


def select_lane_indices(rails, origin):
    origin = np.asarray(origin, dtype=np.float64)
    if origin.shape[0] < 3 or not np.isfinite(origin[:3]).all():
        raise ValueError('Nonfinite current map-query position')
    distance = np.linalg.norm(rails[:, :, :2]-origin[:2], axis=-1).min(-1)
    eligible = np.flatnonzero((distance <= CONTEXT_RADIUS_M) &
        (np.abs(rails[:, :, 2]-origin[2]).min(-1) < CONTEXT_HEIGHT_M))
    return eligible[np.argsort(distance[eligible], kind='stable')[:MAX_LANES]], distance


class SceneVectorMap:
    def __init__(self, portable):
        self.portable = portable
        self.rails, self.lane_ids, self.rejected = extract_lane_rails(portable)

    @classmethod
    def from_assets(cls, scene_assets, *, usdz_path=None):
        source = Path(scene_assets) / 'map_portable.json.gz'
        with gzip.open(source, 'rt') as stream:
            portable = json.load(stream)
        if usdz_path is not None:
            from road_semantics import load_semantics
            portable['physical_road'] = load_semantics(usdz_path, portable)
        result = cls(portable)
        result.source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        return result
