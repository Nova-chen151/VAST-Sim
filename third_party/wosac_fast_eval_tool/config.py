"""Version-compatible loading of fast WOSAC metric configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from google.protobuf import text_format
from waymo_open_dataset.protos import sim_agents_metrics_pb2


class SimAgentMetricsConfigCompat:
    """Add 2025 fields when an older Waymo protobuf package is installed."""

    def __init__(self, base_config, traffic_light_violation) -> None:
        self._base_config = base_config
        self.traffic_light_violation = traffic_light_violation

    def __getattr__(self, name: str) -> Any:
        # Pickle probes special methods before restoring the instance state.
        # Bypass __getattr__ while the wrapped config is not present yet.
        base_config = object.__getattribute__(self, "_base_config")
        return getattr(base_config, name)


def load_metrics_config(
    path: str | Path,
    *,
    version: str,
):
    """Load a 2024/2025 config across old and new Waymo protobuf releases."""

    if version not in {"2024", "2025"}:
        raise ValueError(f"unsupported fast WOSAC version: {version!r}")
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    config = sim_agents_metrics_pb2.SimAgentMetricsConfig()
    supports_traffic_lights = any(
        field.name == "traffic_light_violation"
        for field in config.DESCRIPTOR.fields
    )
    if version == "2024" or supports_traffic_lights:
        text_format.Parse(text, config)
        return config

    # Waymo releases predating the 2025 challenge do not expose the new field
    # in their generated protobuf module. Parse all known fields, then attach
    # the 2025 FeatureConfig through a transparent compatibility wrapper.
    text_format.Parse(text, config, allow_unknown_field=True)
    traffic_light_config = (
        sim_agents_metrics_pb2.SimAgentMetricsConfig.FeatureConfig()
    )
    text_format.Parse(
        "bernoulli: {}\nmetametric_weight: 0.05",
        traffic_light_config,
    )
    return SimAgentMetricsConfigCompat(config, traffic_light_config)


__all__ = ["SimAgentMetricsConfigCompat", "load_metrics_config"]
