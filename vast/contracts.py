"""Lightweight delivery and command contracts (no ML imports)."""
from __future__ import annotations

from pathlib import Path
import hashlib
import re

EXPECTED_PARAMETERS = 4_375_413
ARCHITECTURE = "afm_prf_metric_v1"
ROOT = Path(__file__).resolve().parents[1]


def scenario_id(value):
    value = str(value)
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,128}", value):
        raise ValueError("scenario_id must be a safe ASCII basename (letters, digits, underscore, hyphen; 1..128 characters)")
    return value


def scene_seed(identifier, override=None):
    identifier = scenario_id(identifier)
    if override is not None:
        if not 0 <= int(override) < 2**31 - 1:
            raise ValueError("seed must be between 0 and 2147483646")
        return int(override)
    if re.fullmatch(r"[0-9a-fA-F]+", identifier):
        return (int(identifier, 16) + 20261025) % (2**31 - 1)
    return int.from_bytes(hashlib.sha256(identifier.encode("ascii")).digest()[:8], "big") % (2**31 - 1)


def input_files(path, limit=None):
    path = Path(path).expanduser().resolve()
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if path.is_dir():
        files = sorted(path.glob("*.pkl"))
    elif path.is_file() and path.suffix == ".pkl":
        files = [path]
    else:
        raise ValueError("input must be a .pkl file or directory of .pkl files")
    if not files:
        raise ValueError(f"no .pkl scenes found in {path}")
    return files if limit is None else files[:limit]


def profile_settings(name, *, has_road_edges):
    if name not in {"fast32", "paper32"}:
        raise ValueError("profile must be fast32 or paper32")
    if name == "paper32" and not has_road_edges:
        raise ValueError("paper32 requires nonempty static road_edges in the cache or --road-edges-dir")
    return {"candidate_count": 64 if name == "paper32" else 32,
            "retained_count": 32, "road_selection": name == "paper32",
            "noise_scale": 0.85, "ode_steps": 8, "commit_steps": 5}


def validate_delivery(payload):
    if payload.get("delivery", {}).get("weights") != "ema_materialized":
        raise ValueError("checkpoint must be an inference export with delivery.weights='ema_materialized'")
    config = payload.get("hyper_parameters", {}).get("model_config")
    if not isinstance(config, dict) or config.get("architecture_version") != ARCHITECTURE:
        raise ValueError(f"checkpoint architecture must be {ARCHITECTURE}")
    if payload.get("architecture_version", ARCHITECTURE) != ARCHITECTURE:
        raise ValueError("checkpoint architecture metadata disagrees with model_config")
    if not isinstance(payload.get("state_dict"), dict):
        raise ValueError("checkpoint is missing its materialized state_dict")
    return config
