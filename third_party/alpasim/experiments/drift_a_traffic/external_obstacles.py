# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation
"""Observed traffic participants, from the committed runtime states."""

import numpy as np
import torch


def capture_obstacle_states(actual, ids, predicted, anchor_us, dt_us=100000):
    """Read committed samples before static history padding."""
    records = {}
    for oid in ids:
        if oid in predicted:
            continue
        trajectory = actual.get(oid)
        if trajectory is None or trajectory.is_empty():
            records[oid] = dict(valid=False, reason="no_actual_history")
            continue
        timestamps = np.asarray(trajectory.timestamps_us)
        current = np.flatnonzero(timestamps == anchor_us)
        if not len(current):
            records[oid] = dict(
                valid=False,
                reason="no_committed_sample_at_anchor",
                last_observed_us=int(timestamps[-1]),
            )
            continue
        pose = trajectory.get_pose(int(current[-1]))
        previous = np.flatnonzero(timestamps == anchor_us - dt_us)
        records[oid] = dict(
            valid=True,
            timestamp_us=int(anchor_us),
            pose=[*pose.vec3.tolist(), float(pose.yaw())],
            previous_xy=(
                trajectory.get_pose(int(previous[-1])).vec3[:2].tolist()
                if len(previous)
                else None
            ),
            previous_timestamp_us=int(anchor_us - dt_us) if len(previous) else None,
            source="committed_runtime_samples_without_static_padding",
        )
    return records


def build_external_obstacles(
    payload, horizon=32, dt_us=100000, moving_horizon_us=1000000
):
    ids, predicted = payload["ids"], payload["predict_ids"]
    if len(ids) != len(set(ids)) or len(predicted) != len(set(predicted)):
        raise ValueError("Duplicate obstacle/model identities")
    times = np.asarray(payload["timestamps_us"], dtype=np.int64)
    anchor = int(payload["history_end_us"])
    if times[-1] != anchor or not np.all(np.diff(times) == dt_us):
        raise ValueError("Obstacle history time mismatch")
    dimensions = np.asarray(payload["lwh"], dtype=np.float64)
    metadata = payload["actor_metadata"]
    if "obstacle_actual_states" not in payload:
        raise ValueError("Missing committed obstacle state interface")
    actual_states = payload["obstacle_actual_states"]
    future = np.arange(1, horizon + 1) * dt_us
    names, positions, headings, extents, masks, records = [], [], [], [], [], []
    for row, oid in enumerate(ids):
        if oid in predicted:
            continue
        info = metadata[oid]
        # The observation mask excludes heavy trucks. Obstacle coverage uses
        # original object classes without changing the learned input mask.
        obstacle_participant = bool(payload["vehicle"][row]) or info.get("class") in {
            "automobile",
            "heavy_truck",
            "other_vehicle",
            "trailer",
            "rider",
            "person",
            "pedestrian",
            "bicycle",
            "motorcycle",
        }
        if not obstacle_participant:
            records.append(
                dict(
                    object_id=oid,
                    status="non_traffic_object_outside_scope",
                    object_class=info.get("class"),
                )
            )
            continue
        record = dict(
            object_id=oid,
            object_class=info.get("class"),
            static=bool(info["static"]),
            control_source=info.get("control_source", info.get("policy")),
            optimized=False,
        )
        observed = actual_states[oid]
        if not observed["valid"]:
            records.append(
                dict(record, status="no_current_actual_state", evidence=observed)
            )
            continue
        if observed["timestamp_us"] != anchor:
            raise ValueError("Stale committed obstacle state: " + oid)
        current_pose = np.asarray(observed["pose"], dtype=np.float64)
        if (
            current_pose.shape != (4,)
            or not np.isfinite(current_pose).all()
            or not np.isfinite(dimensions[row]).all()
            or np.any(dimensions[row] <= 0)
        ):
            raise ValueError("Invalid obstacle geometry: " + oid)
        if info["static"]:
            velocity = np.zeros(2)
            available = np.ones(horizon, dtype=bool)
            kind = "actual_fixed_pose"
        else:
            # Two committed consecutive poses are the minimum velocity evidence.
            if (
                observed["previous_timestamp_us"] != anchor - dt_us
                or observed["previous_xy"] is None
            ):
                records.append(
                    dict(
                        record,
                        status="insufficient_motion_reference",
                        handling="exclude_invalid_reference_not_freeze_vehicle",
                    )
                )
                continue
            previous_xy = np.asarray(observed["previous_xy"], dtype=np.float64)
            if previous_xy.shape != (2,) or not np.isfinite(previous_xy).all():
                raise ValueError("Invalid previous obstacle state: " + oid)
            velocity = (current_pose[:2] - previous_xy) / (dt_us / 1e6)
            available = future <= moving_horizon_us
            kind = "observed_world_velocity_constant_heading"
        names.append(oid)
        positions.append(current_pose[:2] + future[:, None] / 1e6 * velocity)
        headings.append(np.full(horizon, current_pose[3]))
        extents.append(dimensions[row, :2])
        masks.append(available)
        records.append(
            dict(
                record,
                status="included",
                reference=kind,
                velocity_world_mps=velocity.tolist(),
                valid_until_us=int(anchor + future[available][-1]),
                uncertainty=(
                    "fixed_by_runtime"
                    if info["static"]
                    else "short_term_estimate_no_external_plan"
                ),
            )
        )
    count = len(names)
    refs = dict(
        ids=names,
        model_ids=list(predicted),
        anchor_us=anchor,
        timestamps_us=torch.tensor(anchor + future, dtype=torch.int64),
        xy=torch.tensor(
            np.asarray(positions).reshape(count, horizon, 2), dtype=torch.float32
        ),
        yaw=torch.tensor(
            np.asarray(headings).reshape(count, horizon), dtype=torch.float32
        ),
        extent=torch.tensor(np.asarray(extents).reshape(count, 2), dtype=torch.float32),
        valid=torch.tensor(np.asarray(masks).reshape(count, horizon), dtype=torch.bool),
        scene_ids=torch.zeros(count, dtype=torch.int64),
        controlled_mask=torch.tensor(
            [oid != "EGO" for oid in predicted], dtype=torch.bool
        ),
    )
    return refs, records
