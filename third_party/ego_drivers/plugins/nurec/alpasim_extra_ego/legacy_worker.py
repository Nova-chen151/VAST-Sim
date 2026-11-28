"""Length-prefixed worker for legacy Python/MMDetection3D model environments.

The AlpaSim service remains in the base Python environment so it can import the
native driver extension.  This process owns the model-specific Python runtime
and CUDA extensions.  It is single threaded and keeps one model instance alive
for the lifetime of the service.
"""

from __future__ import annotations

import os
import pickle
import struct
import sys
from types import SimpleNamespace

import numpy as np

from .contracts import Observation
from .legacy_mmdet_backend import LegacyMMDetBackend


class _Pose:
    def __init__(self, record):
        self.timestamp_us = int(record["timestamp_us"])
        self.vec3 = np.asarray(record["vec3"], dtype=np.float32)
        self.quat = np.asarray(record["quat"], dtype=np.float32)


class _Dynamic:
    def __init__(self, record):
        for name in ("angular_velocity", "linear_velocity", "linear_acceleration"):
            setattr(self, name, SimpleNamespace(**record[name]))


class _PackedObservation:
    def __init__(self, payload):
        self.session_id = payload["session_id"]
        self.t0_us = int(payload["t0_us"])
        self.seed = int(payload["seed"])
        self.command = int(payload["command"])
        self.frames = {
            name: [(int(t), _unpack_array(image)) for t, image in values]
            for name, values in payload["frames"].items()
        }
        self.calibration = payload["calibration"]
        self.poses = [_Pose(p) for p in payload["poses"]]
        self.dynamics = [(int(t), _Dynamic(d)) for t, d in payload["dynamics"]]

    def state(self, timestamp_us):
        if not self.dynamics:
            raise ValueError("packed observation has no dynamic state")
        return min(self.dynamics, key=lambda item: abs(item[0] - timestamp_us))[1]


def _read(stdin):
    header = stdin.buffer.read(8)
    if not header:
        return None
    if len(header) != 8:
        raise RuntimeError("truncated worker request")
    size = struct.unpack("!Q", header)[0]
    return pickle.loads(stdin.buffer.read(size))


def _write(stdout, answer):
    blob = pickle.dumps(answer, protocol=pickle.HIGHEST_PROTOCOL)
    stdout.buffer.write(struct.pack("!Q", len(blob)) + blob)
    stdout.buffer.flush()


def _unpack_array(record):
    return np.frombuffer(record["data"], dtype=np.dtype(record["dtype"])).reshape(record["shape"]).copy()


def main():
    config_path = os.environ.get("EXTRA_EGO_LEGACY_CONFIG")
    if not config_path:
        raise RuntimeError("EXTRA_EGO_LEGACY_CONFIG is required")
    import yaml

    cfg = yaml.safe_load(os.path.expandvars(open(config_path).read()))
    backend = LegacyMMDetBackend(cfg)
    for request in iter(lambda: _read(sys.stdin), None):
        try:
            if request["op"] == "reset":
                backend.reset(request["session_id"])
                _write(sys.stdout, {"ok": True})
            elif request["op"] == "predict":
                plan = backend.predict(_PackedObservation(request)).validate()
                _write(sys.stdout, {"ok": True, "xyh": plan.xyh, "step_us": plan.step_us,
                                    "raw": plan.raw, "details": plan.details})
            else:
                raise ValueError(f"unknown worker operation {request['op']}")
        except Exception as exc:  # return the exact failure to the RPC service
            _write(sys.stdout, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()


def _pack_pose(p):
    return {
        "timestamp_us": int(p.timestamp_us),
        "vec3": np.asarray(p.vec3, dtype=np.float32),
        "quat": np.asarray(p.quat, dtype=np.float32),
    }


def _pack_dynamic(d):
    def vec(name):
        v = getattr(d, name)
        return {"x": float(v.x), "y": float(v.y), "z": float(v.z)}

    return {name: vec(name) for name in ("angular_velocity", "linear_velocity", "linear_acceleration")}
