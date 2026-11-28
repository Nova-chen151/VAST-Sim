"""Raw current boxes for pre-takeover admission; no safety-margin changes."""
import numpy as np


def signed_box_gap(first, first_lwh, second, second_lwh):
    """Return the largest separating-axis gap of two yaw-oriented XY boxes."""
    centers = [np.asarray(value[:2], dtype=float) for value in (first, second)]
    axes = [np.asarray([[np.cos(value[3]), np.sin(value[3])],
                        [-np.sin(value[3]), np.cos(value[3])]])
            for value in (first, second)]
    halves = [np.asarray(value[:2], dtype=float) / 2 for value in (first_lwh, second_lwh)]
    gaps = [abs(float((centers[1] - centers[0]) @ axis))
            - sum(float(np.abs(basis @ axis) @ half)
                  for basis, half in zip(axes, halves))
            for axis in np.concatenate(axes)]
    return max(gaps)


def current_overlap_reports(actual, now, extents, candidate_ids):
    """Inspect only actual states at now, including all observable obstacles.

    Both original XY rectangles and their original vertical intervals must
    overlap strictly. Touching or small positive clearance is left to the
    unchanged downstream safety certificate. No boxes are inflated or removed.
    """
    current = {}
    for oid, trajectory in actual.items():
        if oid not in extents or trajectory is None or trajectory.is_empty():
            continue
        times = np.asarray(trajectory.timestamps_us)
        if not np.any(times == int(now)):
            continue
        pose = trajectory.interpolate_pose(int(now))
        state = np.r_[pose.vec3, pose.yaw()]
        size = np.asarray(extents[oid], dtype=float)
        if state.shape != (4,) or size.shape != (3,) or not np.isfinite(state).all() \
                or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError('Invalid original box for initial overlap admission: ' + str(oid))
        current[oid] = (state, size)
    reports = {}
    for oid in candidate_ids:
        if oid not in current:
            continue
        state, size = current[oid]
        overlaps = []
        for other, (other_state, other_size) in current.items():
            if other == oid:
                continue
            z_gap = abs(float(state[2] - other_state[2])) - float(size[2] + other_size[2]) / 2
            if z_gap >= 0:
                continue
            gap = signed_box_gap(state, size, other_state, other_size)
            if gap < 0:
                overlaps.append(dict(actor_id=other, raw_signed_xy_gap_m=float(gap),
                                     raw_signed_z_gap_m=float(z_gap)))
        reports[oid] = dict(timestamp_us=int(now), overlapping=bool(overlaps),
                            pairs=overlaps, size_inflation_m=0.0,
                            source='current_actual_state_and_original_source_lwh',
                            test='raw_xy_gap < 0 and raw_z_gap < 0')
    return reports
