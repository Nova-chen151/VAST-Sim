"""PyTorch/GPU implementation of the WOSAC closed-loop metrics.

The public ``WOSACMetrics`` interface intentionally matches the evaluator that
used to live in :mod:`vast.metrics.wosac_metrics`.  Model code can
therefore switch to the fast backend without changing metric names, logging,
or distributed accumulation.
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import Tensor, tensor
from torchmetrics import Metric
from waymo_open_dataset.protos import (
    sim_agents_metrics_pb2,
    sim_agents_submission_pb2,
)

from vast.data.scenario_store import ScenarioStore, file_sha256
from third_party.wosac_fast_eval_tool.config import load_metrics_config
from third_party.wosac_fast_eval_tool.fast_sim_agents_metrics import metrics as fast_metric_api
from third_party.wosac_fast_eval_tool.scenario_gt_converter import (
    extract_gt_scenario,
    gt_scenario_to_device,
)

logger = logging.getLogger(__name__)

_TOOL_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "wosac_fast_eval_tool"

_BASE_METRIC_NAMES = (
    "metametric",
    "average_displacement_error",
    "min_average_displacement_error",
    "linear_speed_likelihood",
    "linear_acceleration_likelihood",
    "angular_speed_likelihood",
    "angular_acceleration_likelihood",
    "distance_to_nearest_object_likelihood",
    "collision_indication_likelihood",
    "time_to_collision_likelihood",
    "distance_to_road_edge_likelihood",
    "offroad_indication_likelihood",
    "simulated_collision_rate",
    "simulated_offroad_rate",
)
_2025_METRIC_NAMES = (
    "traffic_light_violation_likelihood",
    "simulated_traffic_light_violation_rate",
)
_BUCKET_FIELD_NAMES = (
    "realism_meta_metric",
    "kinematic_metrics",
    "interactive_metrics",
    "map_based_metrics",
    "min_ade",
)
_RATE_METRICS = {
    "simulated_collision_rate",
    "simulated_offroad_rate",
    "simulated_traffic_light_violation_rate",
}
_PROTOCOL_ALIASES = {
    "2024": "2024",
    "fast_2024": "2024",
    # Backwards-compatible configuration spelling.  It now selects the fast
    # backend and never imports the TensorFlow evaluator.
    "legacy_2024": "2024",
    "2025": "2025",
    "fast_2025": "2025",
}


def _unwrap_gt_scenario(wrapper: Any) -> dict[str, Any]:
    if hasattr(wrapper, "value"):
        return wrapper.value
    return wrapper


class WOSACMetrics(Metric):
    """Fast online WOSAC evaluator with 2024 and 2025 protocol support."""

    def __init__(
        self,
        prefix: str,
        ego_only: bool = False,
        wosac_metric: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        metric_cfg = dict(wosac_metric or {})
        protocol = str(metric_cfg.get("protocol", "fast_2024"))
        try:
            self.version = _PROTOCOL_ALIASES[protocol]
        except KeyError as exc:
            supported = ", ".join(sorted(_PROTOCOL_ALIASES))
            raise ValueError(
                f"unsupported fast WOSAC protocol {protocol!r}; choose one of: {supported}"
            ) from exc

        if protocol == "legacy_2024":
            logger.warning(
                "wosac_metric.protocol=legacy_2024 is deprecated; using the "
                "fast PyTorch 2024 evaluator. Rename it to fast_2024."
            )
        repeat_rollouts_to = int(metric_cfg.get("repeat_rollouts_to") or 0)
        if repeat_rollouts_to:
            logger.warning(
                "repeat_rollouts_to=%d is ignored by fast WOSAC; fast WOSAC "
                "evaluates the unique rollouts directly.",
                repeat_rollouts_to,
            )

        self.prefix = prefix
        self.ego_only = bool(ego_only)
        self.protocol = f"fast_{self.version}"
        self.metric_namespace = f"wosac_fast_{self.version}"
        self.metric_names = list(_BASE_METRIC_NAMES)
        if self.version == "2025":
            self.metric_names.extend(_2025_METRIC_NAMES)
        self.field_names = list(self.metric_names)
        self.bucket_field_names = list(_BUCKET_FIELD_NAMES)

        self.config_path = self.resolve_config_path(
            metric_cfg.get("config_path"), version=self.version
        )
        self.wosac_config = self.load_metrics_config(
            self.config_path, version=self.version
        )
        self.config_sha256 = file_sha256(self.config_path)
        self.scenario_store = ScenarioStore(max_cached_scenarios=64)

        for name in self.metric_names:
            self.add_state(
                f"{name}_sum",
                default=tensor(0.0, dtype=torch.float64),
                dist_reduce_fx="sum",
            )
        self.add_state(
            "scenario_counter",
            default=tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self._sample_values: dict[str, list[float]] = {
            **{name: [] for name in self.metric_names},
            **{name: [] for name in self.bucket_field_names},
        }
        self._min_ade_records: list[dict[str, Any]] = []
        # Process-local evidence only.  This deliberately is not a TorchMetrics
        # distributed state: callers gather and identity-check records explicitly.
        self._scenario_records: list[dict[str, object]] = []

        logger.info("WOSAC backend: fast PyTorch")
        logger.info("WOSAC protocol: %s", self.protocol)
        logger.info("Config path: %s", self.config_path)
        logger.info("Config SHA256: %s", self.config_sha256)

    @staticmethod
    def resolve_config_path(
        config_path: str | Path | None = None, *, version: str = "2024"
    ) -> Path:
        if version not in {"2024", "2025"}:
            raise ValueError(f"unsupported fast WOSAC version: {version!r}")
        filename = (
            "challenge_2024_config.textproto"
            if version == "2024"
            else "challenge_2025_sim_agents_config.textproto"
        )
        path = (
            Path(config_path).expanduser().resolve()
            if config_path
            else (_TOOL_ROOT / "fast_sim_agents_metrics" / filename).resolve()
        )
        if not path.is_file():
            raise FileNotFoundError(f"fast WOSAC config not found: {path}")
        return path

    @staticmethod
    def load_metrics_config(
        config_path: str | Path | None = None, *, version: str = "2024"
    ):
        path = WOSACMetrics.resolve_config_path(config_path, version=version)
        return load_metrics_config(path, version=version)

    def _load_scenario(
        self,
        scenario_file: str | Path,
        scenario_id: str,
        record_index: int | None = None,
    ):
        if not scenario_id:
            raise ValueError("fast WOSAC evaluation requires a scenario_id")
        if record_index is None:
            scenario = self.scenario_store.find_in_shard(
                scenario_id, scenario_file
            )
        else:
            scenario = self.scenario_store.get(
                scenario_id, scenario_file, int(record_index)
            )
        if str(scenario.scenario_id) != scenario_id:
            raise ValueError(
                f"scenario ID mismatch: requested={scenario_id}, "
                f"loaded={scenario.scenario_id}"
            )
        return scenario

    @staticmethod
    def _unbatch_agents(
        src: Tensor, batch: Tensor, *, dim: int, num_scenarios: int
    ) -> list[Tensor]:
        if batch.ndim != 1:
            raise ValueError("agent_batch must be one-dimensional")
        if batch.numel() and (
            int(batch.min()) < 0 or int(batch.max()) >= num_scenarios
        ):
            raise ValueError("agent_batch contains an out-of-range scenario index")
        sizes = torch.bincount(
            batch.to(dtype=torch.long), minlength=num_scenarios
        ).tolist()
        return list(src.split(sizes, dim=dim))

    def _prepare_gt_scenario(
        self,
        *,
        scenario_id: str,
        device: torch.device,
        scenario_file: str | Path | None,
        record_index: int | None,
        gt_scenario: Any | None,
    ) -> dict[str, Any]:
        if gt_scenario is None:
            if scenario_file is None:
                raise ValueError(
                    "either gt_scenarios or scenario_files must be provided"
                )
            scenario = self._load_scenario(
                scenario_file, scenario_id, record_index
            )
            gt = extract_gt_scenario(scenario, device=device)
        else:
            gt = gt_scenario_to_device(
                _unwrap_gt_scenario(gt_scenario), device=device
            )

        loaded_id = str(gt.get("scenario_id", ""))
        if loaded_id and loaded_id != scenario_id:
            raise ValueError(
                f"GT scenario ID mismatch: requested={scenario_id}, loaded={loaded_id}"
            )
        if self.ego_only:
            sdc_index = int(gt["sdc_track_index"])
            gt["predict_agent_ids"] = gt["object_ids"][sdc_index : sdc_index + 1]
        return gt

    @torch.no_grad()
    def _update_predictions(
        self,
        *,
        scenario_ids: Sequence[str],
        agent_id: Tensor,
        agent_batch: Tensor,
        simulated_states: Tensor,
        scenario_files: Sequence[str | Path] | None = None,
        record_indices: Sequence[int] | None = None,
        gt_scenarios: Iterable[Any] | None = None,
    ) -> None:
        """Accumulate a batch of GPU-native model rollouts.

        ``simulated_states`` has shape ``[rollout, agent, step, 4]`` with
        channels ``(x, y, z, heading)``.
        """

        scenario_ids = [str(item) for item in scenario_ids]
        num_scenarios = len(scenario_ids)
        if simulated_states.ndim != 4 or simulated_states.shape[-1] != 4:
            raise ValueError(
                "simulated_states must have shape [rollout, agent, step, 4]"
            )
        num_rollouts = int(simulated_states.shape[0])
        if not 1 <= num_rollouts <= 32:
            raise ValueError(
                f"fast WOSAC supports 1 to 32 rollouts, got {num_rollouts}"
            )
        if int(simulated_states.shape[1]) != int(agent_id.shape[0]):
            raise ValueError(
                "simulated_states agent dimension must match agent_id"
            )
        if int(agent_batch.shape[0]) != int(agent_id.shape[0]):
            raise ValueError("agent_batch and agent_id must have equal length")

        if scenario_files is None:
            files: list[str | Path | None] = [None] * num_scenarios
        else:
            files = list(scenario_files)
            if len(files) != num_scenarios:
                raise ValueError(
                    "scenario_files and scenario_ids must have equal length"
                )
        if record_indices is None:
            indices: list[int | None] = [None] * num_scenarios
        else:
            indices = [int(item) for item in record_indices]
            if len(indices) != num_scenarios:
                raise ValueError(
                    "record_indices and scenario_ids must have equal length"
                )
        if gt_scenarios is None:
            ground_truth: list[Any | None] = [None] * num_scenarios
        else:
            ground_truth = list(gt_scenarios)
            if len(ground_truth) != num_scenarios:
                raise ValueError(
                    "gt_scenarios and scenario_ids must have equal length"
                )

        agent_ids = self._unbatch_agents(
            agent_id, agent_batch, dim=0, num_scenarios=num_scenarios
        )
        states = self._unbatch_agents(
            simulated_states,
            agent_batch,
            dim=1,
            num_scenarios=num_scenarios,
        )
        device = simulated_states.device

        for index, scenario_id in enumerate(scenario_ids):
            gt = self._prepare_gt_scenario(
                scenario_id=scenario_id,
                device=device,
                scenario_file=files[index],
                record_index=indices[index],
                gt_scenario=ground_truth[index],
            )
            prediction = {
                "agent_id": agent_ids[index].to(device=device),
                "simulated_states": states[index].to(device=device),
            }
            scenario_metrics = fast_metric_api.compute_scenario_metrics_for_bundle(
                self.wosac_config,
                gt,
                prediction,
                self.version,
            )
            self._accumulate(scenario_id, scenario_metrics, num_rollouts)

    def update_predictions(
        self,
        *,
        scenario_ids: Sequence[str],
        agent_id: Tensor,
        agent_batch: Tensor,
        simulated_states: Tensor,
        scenario_files: Sequence[str | Path] | None = None,
        record_indices: Sequence[int] | None = None,
        gt_scenarios: Iterable[Any] | None = None,
    ) -> None:
        """Named compatibility entry point for TrajTok-style callers."""

        self.update(
            scenario_ids=scenario_ids,
            agent_id=agent_id,
            agent_batch=agent_batch,
            simulated_states=simulated_states,
            scenario_files=scenario_files,
            record_indices=record_indices,
            gt_scenarios=gt_scenarios,
        )

    @torch.no_grad()
    def update(
        self,
        scenario_files: Sequence[str | Path] | None = None,
        scenario_rollouts: Sequence[
            sim_agents_submission_pb2.ScenarioRollouts
        ] | None = None,
        scenario_ids: Sequence[str] | None = None,
        record_indices: Sequence[int] | None = None,
        *,
        agent_id: Tensor | None = None,
        agent_batch: Tensor | None = None,
        simulated_states: Tensor | None = None,
        gt_scenarios: Iterable[Any] | None = None,
    ) -> None:
        """Accumulate either GPU-native predictions or prebuilt Waymo protos."""

        if simulated_states is not None:
            if scenario_ids is None or agent_id is None or agent_batch is None:
                raise ValueError(
                    "scenario_ids, agent_id, and agent_batch are required "
                    "with simulated_states"
                )
            self._update_predictions(
                scenario_ids=scenario_ids,
                agent_id=agent_id,
                agent_batch=agent_batch,
                simulated_states=simulated_states,
                scenario_files=scenario_files,
                record_indices=record_indices,
                gt_scenarios=gt_scenarios,
            )
            return
        if scenario_files is None or scenario_rollouts is None:
            raise ValueError(
                "scenario_files and scenario_rollouts are required for "
                "protobuf-based fast WOSAC evaluation"
            )

        rollouts = list(scenario_rollouts)
        if scenario_ids is None:
            scenario_ids = [str(item.scenario_id) for item in rollouts]
        scenario_ids = [str(item) for item in scenario_ids]
        if len(rollouts) != len(scenario_ids):
            raise ValueError(
                "scenario_rollouts and scenario_ids must have equal length"
            )

        for index, (scenario_id, rollout) in enumerate(
            zip(scenario_ids, rollouts)
        ):
            if str(rollout.scenario_id) != scenario_id:
                raise ValueError(
                    f"prediction scenario ID mismatch: expected={scenario_id}, "
                    f"rollout={rollout.scenario_id}"
                )
            agent_ids, simulated_states = self._proto_to_tensors(rollout)
            agent_batch = torch.zeros(
                len(agent_ids), dtype=torch.long, device=agent_ids.device
            )
            self._update_predictions(
                scenario_ids=[scenario_id],
                agent_id=agent_ids,
                agent_batch=agent_batch,
                simulated_states=simulated_states,
                scenario_files=[scenario_files[index]],
                record_indices=(
                    [record_indices[index]]
                    if record_indices is not None
                    else None
                ),
            )

    @staticmethod
    def _proto_to_tensors(
        rollout: sim_agents_submission_pb2.ScenarioRollouts,
    ) -> tuple[Tensor, Tensor]:
        if not rollout.joint_scenes:
            raise ValueError("scenario rollout contains no joint scenes")
        first_scene = rollout.joint_scenes[0]
        if not first_scene.simulated_trajectories:
            raise ValueError("scenario rollout contains no simulated trajectories")
        agent_ids = [
            int(trajectory.object_id)
            for trajectory in first_scene.simulated_trajectories
        ]
        scenes: list[Tensor] = []
        for joint_scene in rollout.joint_scenes:
            by_id = {
                int(trajectory.object_id): trajectory
                for trajectory in joint_scene.simulated_trajectories
            }
            if set(by_id) != set(agent_ids):
                raise ValueError(
                    "all joint scenes must contain the same simulated agent IDs"
                )
            trajectories: list[Tensor] = []
            for object_id in agent_ids:
                trajectory = by_id[object_id]
                lengths = {
                    len(trajectory.center_x),
                    len(trajectory.center_y),
                    len(trajectory.center_z),
                    len(trajectory.heading),
                }
                if len(lengths) != 1:
                    raise ValueError(
                        f"trajectory channel lengths differ for agent {object_id}"
                    )
                trajectories.append(
                    torch.tensor(
                        list(
                            zip(
                                trajectory.center_x,
                                trajectory.center_y,
                                trajectory.center_z,
                                trajectory.heading,
                            )
                        ),
                        dtype=torch.float32,
                    )
                )
            scenes.append(torch.stack(trajectories, dim=0))
        return (
            torch.tensor(agent_ids, dtype=torch.long),
            torch.stack(scenes, dim=0),
        )

    def _accumulate(
        self,
        scenario_id: str,
        scenario_metrics: Mapping[str, float],
        rollout_count: int,
    ) -> None:
        bucket_metrics = fast_metric_api.aggregate_metrics_to_buckets(
            self.wosac_config, scenario_metrics
        )
        self.scenario_counter.add_(
            torch.ones(
                (), dtype=self.scenario_counter.dtype, device=self.scenario_counter.device
            )
        )
        for name in self.metric_names:
            value = float(scenario_metrics[name])
            state = getattr(self, f"{name}_sum")
            state.add_(
                torch.as_tensor(value, dtype=state.dtype, device=state.device)
            )
            self._sample_values[name].append(value)
        for name in self.bucket_field_names:
            self._sample_values[name].append(float(getattr(bucket_metrics, name)))
        self._min_ade_records.append(
            {
                "scenario_id": scenario_id,
                "min_ade": float(bucket_metrics.min_ade),
            }
        )
        self._scenario_records.append(
            {
                "scenario_id": str(scenario_id),
                "protocol": self.protocol,
                "rollout_count": int(rollout_count),
                "raw_metrics": {
                    name: float(scenario_metrics[name]) for name in self.metric_names
                },
                "bucket_metrics": {
                    name: float(getattr(bucket_metrics, name))
                    for name in self.bucket_field_names
                },
            }
        )

    def local_scenario_records(self) -> tuple[dict[str, object], ...]:
        """Return detached copies of this process's per-scenario evidence."""

        return tuple(copy.deepcopy(self._scenario_records))

    @staticmethod
    def _sample_stats(
        values: list[float], *, rate: bool = False
    ) -> dict[str, Any]:
        finite = [float(value) for value in values if math.isfinite(float(value))]
        sample_values = [100.0 * value for value in finite] if rate else finite
        count = len(finite)
        mean = (
            float(sum(sample_values) / count) if sample_values else None
        )
        if count > 1:
            variance = float(
                sum((value - mean) ** 2 for value in sample_values)
                / float(count - 1)
            )
        elif count == 1:
            variance = 0.0
        else:
            variance = None
        output: dict[str, Any] = {
            "value": mean,
            "mean": mean,
            "variance": variance,
            "std": float(math.sqrt(variance)) if variance is not None else None,
            "n": count,
            "denominator": count,
            "variance_type": "sample_ddof_1",
        }
        if rate:
            output.update(
                {
                    "unit": "%",
                    "variance_unit": "percentage_point_squared",
                    "rate_variance_unit": "percentage_point_squared",
                    "std_unit": "percentage_point",
                }
            )
        return output

    def compute(self) -> dict[str, Any]:
        scenario_counter = float(
            self.scenario_counter.detach().cpu().item()
        )
        if scenario_counter <= 0.0:
            raise RuntimeError("No WOSAC scenarios were accumulated.")

        mean_metrics = {
            name: float(
                (
                    getattr(self, f"{name}_sum") / self.scenario_counter
                )
                .detach()
                .cpu()
                .item()
            )
            for name in self.metric_names
        }
        final_metrics = fast_metric_api.aggregate_metrics_to_buckets(
            self.wosac_config,
            mean_metrics,
        )
        namespace = f"{self.prefix}/{self.metric_namespace}"
        output: dict[str, Any] = {
            f"{namespace}/realism_meta_metric": final_metrics.realism_meta_metric,
            f"{namespace}/kinematic_metrics": final_metrics.kinematic_metrics,
            f"{namespace}/interactive_metrics": final_metrics.interactive_metrics,
            f"{namespace}/map_based_metrics": final_metrics.map_based_metrics,
            f"{namespace}/min_ade": final_metrics.min_ade,
            f"{namespace}/scenario_counter": scenario_counter,
        }
        min_ade_topk = [
            {"rank": rank, **item}
            for rank, item in enumerate(
                sorted(
                    self._min_ade_records,
                    key=lambda record: float(
                        record.get("min_ade", float("-inf"))
                    ),
                    reverse=True,
                )[:3],
                start=1,
            )
        ]
        output[f"{namespace}/min_ade_topk"] = min_ade_topk
        output[f"{namespace}/wosac_min_ade_topk"] = min_ade_topk
        for name in self.bucket_field_names:
            output[f"{namespace}/{name}_stats"] = self._sample_stats(
                self._sample_values.get(name, [])
            )
        for name, value in mean_metrics.items():
            output[f"{namespace}/likelihood/{name}"] = value
            output[f"{namespace}/likelihood/{name}_stats"] = self._sample_stats(
                self._sample_values.get(name, []), rate=name in _RATE_METRICS
            )
        return output

    def reset(self) -> None:
        super().reset()
        for values in self._sample_values.values():
            values.clear()
        self._min_ade_records.clear()
        self._scenario_records.clear()


# Keep the singular class name used by TrajTok callers.
WOSACMetric = WOSACMetrics

__all__ = ["WOSACMetric", "WOSACMetrics"]
