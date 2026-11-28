"""Sourced birth admission and explicitly enabled, bounded replay warmup."""
from runtime_check_policy import extra_checks_disabled, policy_record, mode
from dataclasses import dataclass

import numpy as np
from alpasim_utils.geometry import Pose, Trajectory
from initial_overlap import current_overlap_reports
from background_clearance_policy import background_clearance_policy as resolve_clearance_policy


class AdmissionUnavailable(ValueError):
    pass


def committed_feedback(updates,query_us,execution_dt_us,*,model_dt_us=100000,history_us=2000000):
    """Separate the future ego endpoint, then sample supported executed history.

    NuRec's 100ms path is unchanged. A native video clock samples only inside
    the contiguous, already committed trajectory, with no pre-birth padding,
    future GT lookup, extrapolation, or bridging a missing execution step.
    """
    query_us,execution_dt_us=int(query_us),int(execution_dt_us)
    if execution_dt_us<=0:raise AdmissionUnavailable('Invalid execution timestep')
    now=query_us-execution_dt_us
    if 'EGO' not in updates:raise AdmissionUnavailable('Missing ego feedback')
    ego_times=np.asarray(updates['EGO'].timestamps_us,dtype=np.int64)
    past=ego_times[ego_times<query_us]
    if not len(past) or int(past[-1])!=now or int(ego_times[-1])!=query_us:
        raise AdmissionUnavailable('Ego feedback does not identify the configured current committed time')
    actual={};evidence={}
    for oid,trajectory in updates.items():
        times=np.asarray(trajectory.timestamps_us,dtype=np.int64)
        if oid!='EGO' and np.any(times>now):raise AdmissionUnavailable('Future background state in actual feedback: '+oid)
        observed=trajectory.filter(times<=now)
        raw_times=np.asarray(observed.timestamps_us,dtype=np.int64)
        if len(raw_times) and np.any(np.diff(raw_times)<=0):raise AdmissionUnavailable('Nonmonotonic actual history')
        if execution_dt_us==model_dt_us:
            actual[oid]=observed.clip(max(0,now-history_us),now+1)
            continue
        if not len(raw_times) or raw_times[-1]!=now:
            actual[oid]=observed
            evidence[oid]={'status':'no_current_observation','last_us':int(raw_times[-1]) if len(raw_times) else None}
            continue
        gaps=np.flatnonzero(np.diff(raw_times)>execution_dt_us)
        begin=int(raw_times[gaps[-1]+1]) if len(gaps) else int(raw_times[0])
        grid=now-np.arange(history_us//model_dt_us,-1,-1,dtype=np.int64)*model_dt_us
        grid=grid[(grid>=max(begin,0)) & (grid<=now)]
        actual[oid]=observed.interpolate(grid.astype(np.uint64))
        evidence[oid]={'status':'committed_trajectory_resampled','source_timestamps_us':raw_times.tolist(),
                       'sample_timestamps_us':grid.tolist(),'contiguous_start_us':begin,
                       'execution_dt_us':execution_dt_us,'model_dt_us':model_dt_us,'future_used':False}
    return now,actual,evidence



class DynamicVehicleAdmission:
    """Admit editable vehicles from committed observations, never source futures.

    Source intervals describe actor lifetime only. The thirteen model states
    must all be present in runtime feedback on the unchanged 0.1 s grid; source
    replay remains the existing background policy until this is true.
    """

    def __init__(self, object_ids, *, editable_ids, supported_ids, source_intervals,
                 initial_order=(), history_steps=13, dt_us=100000, map_support=None,
                 speed_bounds=None, original_extents=None, initial_road_support=None,
                 transactional=False, background_clearance_policy='enforce', execution_dt_us=None):
        self.object_ids = tuple(dict.fromkeys(str(oid) for oid in object_ids))
        known = set(self.object_ids)
        self.order = tuple(dict.fromkeys(
            [str(oid) for oid in initial_order if str(oid) in known]
            + list(self.object_ids)
        ))
        self.editable_ids = set(editable_ids) & known
        self.supported_ids = set(supported_ids) & known
        self.source_intervals = dict(source_intervals)
        self.history_steps, self.dt_us = int(history_steps), int(dt_us)
        self.execution_dt_us = int(execution_dt_us or dt_us)
        self.predict_ids = []
        self.first_observed_us = {}
        self.eligible_at_us = {}
        self.previous_status = {}
        self.events = []
        self.status = {}
        self.map_support = map_support
        self.speed_bounds = speed_bounds
        self.previous_map_state = {}
        self.ordinary_only_ids = []
        self.original_extents = original_extents
        self.initial_road_support = initial_road_support
        self.transactional = bool(transactional)
        self.background_clearance_policy = resolve_clearance_policy(background_clearance_policy)
        self.request_ids = []
        self.pending_ids = []
        self.deferred_until = {}
        self.committed_until = {}

    def _history_status(self, trajectory, now):
        if trajectory is None or trajectory.is_empty():
            return dict(reason='not_currently_observed', history_count=0, timestamps_us=[])
        times = np.asarray(trajectory.timestamps_us, dtype=np.int64)
        if np.any(np.diff(times) <= 0):
            raise AdmissionUnavailable('Nonmonotonic committed observation history')
        # A caller may retain a future endpoint for ego, but it must never
        # count towards a background vehicle's admission history.
        indices = np.flatnonzero(times <= int(now))
        if not len(indices) or int(times[indices[-1]]) != int(now):
            return dict(reason='not_currently_observed', history_count=0, timestamps_us=[])
        recent = []
        expected = int(now)
        invalid = None
        for index in reversed(indices.tolist()):
            if int(times[index]) != expected:
                invalid = 'noncontinuous_actual_history'
                break
            pose = trajectory.get_pose(index)
            if (not np.isfinite(pose.vec3).all() or not np.isfinite(pose.quat).all()
                    or not np.isfinite(pose.yaw())):
                invalid = 'nonfinite_actual_history'
                break
            recent.append(int(times[index]))
            expected -= self.dt_us
            if len(recent) == self.history_steps:
                break
        recent.reverse()
        reason = ('eligible' if len(recent) == self.history_steps else
                  invalid or 'insufficient_actual_history')
        return dict(reason=reason, history_count=len(recent), timestamps_us=recent)

    def update(self, actual, now, query, *, allow_prediction=True):
        now, query = int(now), int(query)
        if query - now != self.execution_dt_us:
            raise AdmissionUnavailable('Dynamic admission query differs from the configured execution clock')
        previous = set(self.predict_ids)
        overlaps = (current_overlap_reports(actual, now, self.original_extents,
                    [oid for oid in self.order if oid not in previous])
                    if allow_prediction and self.original_extents is not None
                    and not extra_checks_disabled() else {})
        statuses, desired = {}, []
        map_changed = False
        ordinary_only = []
        for oid in self.order:
            trajectory = actual.get(oid)
            if trajectory is not None and not trajectory.is_empty():
                past = np.asarray(trajectory.timestamps_us, dtype=np.int64)
                past = past[past <= now]
                if len(past):
                    self.first_observed_us.setdefault(oid, int(past[0]))
            status = self._history_status(trajectory, now)
            start, end = self.source_intervals[oid]
            if oid not in self.editable_ids:
                status['reason'] = 'not_editable'
            elif oid not in self.supported_ids:
                status['reason'] = 'unsupported_vehicle_class'
            elif query > int(end):
                status['reason'] = 'source_expired'
            elif query < int(start):
                status['reason'] = 'not_yet_present'
            elif not allow_prediction:
                status['reason'] = 'scene_warmup'
            elif oid in previous and status['reason'] != 'eligible':
                # A missing state for a still-present controlled body is a
                # technical fault, not permission to reset it to recorded GT.
                raise AdmissionUnavailable(
                    f'admitted_actor_missing_valid_feedback: {oid}: {status["reason"]}')
            if status['reason'] == 'eligible' and oid not in previous and oid in overlaps:
                status['initial_overlap'] = overlaps[oid]
                status['initial_overlap']['background_clearance_policy'] = self.background_clearance_policy
                blocking_pairs = [pair for pair in overlaps[oid]['pairs']
                                  if self.background_clearance_policy == 'enforce' or pair['actor_id'] == 'EGO']
                status['initial_overlap']['blocking_pairs'] = blocking_pairs
                if blocking_pairs:
                    # Keep the original controller and observation/obstacle
                    # role until its current source boxes separate. This gate
                    # never drops a body that has already been taken over.
                    status['reason'] = 'initial_actual_box_overlap'
            if status['reason'] == 'eligible' and self.speed_bounds is not None and not extra_checks_disabled():
                current = trajectory.interpolate_pose(now)
                past = trajectory.interpolate_pose(now - self.dt_us)
                delta = (current.vec3[:2] - past.vec3[:2]) / (self.dt_us / 1e6)
                speed = float(delta @ np.asarray([np.cos(current.yaw()), np.sin(current.yaw())]))
                lo, hi = self.speed_bounds
                in_range = bool(np.isfinite(speed) and lo <= speed <= hi)
                status['speed_admission'] = dict(raw_mps=speed, effective_mps=speed,
                    projected=False, in_runtime_range=in_range,
                    speed_bounds_mps=list(self.speed_bounds), sample_times_us=[now-self.dt_us, now])
                if not in_range:
                    if oid in previous:
                        # The model/certificate must reject unsupported
                        # continuation explicitly; never revert this body to GT.
                        status['ordinary_certificate_required'] = True
                        ordinary_only.append(oid)
                        map_changed = True
                    else:
                        status['reason'] = 'unsupported_generated_speed'
            if status['reason'] == 'eligible' and self.map_support is not None and not extra_checks_disabled():
                # Query only this committed state. New actors without model
                # context retain their source controller; existing bodies may
                # not snap back to GT and require certified ordinary output.
                current = trajectory.interpolate_pose(now)
                support = self.map_support(oid, current, now)
                status['map_support'] = support
                supported = bool(support['generation_supported'])
                state = (supported, support['reason'])
                changed_support = self.previous_map_state.get(oid) != state
                map_changed |= changed_support
                if changed_support:
                    self.events.append(dict(event='generation_map_support', id=oid,
                        timestamp_us=now, previously_controlled=oid in previous,
                        support=support, synchronous_replan=True))
                self.previous_map_state[oid] = state
                if not supported:
                    if oid in previous:
                        status['ordinary_certificate_required'] = True
                        if oid not in ordinary_only:
                            ordinary_only.append(oid)
                    else:
                        status['reason'] = 'insufficient_vector_map_support'
                        status['ordinary_certificate_required'] = False
            if (status['reason'] == 'eligible' and oid not in previous
                    and self.initial_road_support is not None and not extra_checks_disabled()):
                current = trajectory.interpolate_pose(now)
                support = self.initial_road_support(oid, current, now)
                status['initial_road_support'] = support
                if not support['supported']:
                    status['reason'] = support.get('admission_reason') or ('initial_source_road_unavailable'
                        if not support['map_support_available'] else
                        'initial_actual_footprint_unsupported')
            if mode() == 'normal_first':
                relaxable = {'initial_actual_box_overlap', 'unsupported_generated_speed',
                    'insufficient_vector_map_support', 'initial_source_road_unavailable',
                    'initial_actual_footprint_unsupported', 'initial_actual_height_unsupported'}
                if status['reason'] in relaxable:
                    status['normal_admission_rejection'] = status['reason']
                    status['reason'] = 'eligible'
                    status['admission_policy'] = 'provisional_after_extra_check_rejection'
                # Candidate selection must still try normal checks; a map flag
                # must not preemptively cancel a usable trajectory or reset ownership.
                if oid in ordinary_only:
                    status['normal_continuation_map_warning'] = True
                    ordinary_only.remove(oid)
            if status['reason'] == 'eligible':
                if (self.transactional and oid not in previous
                        and now < self.deferred_until.get(oid, -1)):
                    status['reason'] = 'awaiting_joint_admission_retry'
                    status['retry_after_us'] = self.deferred_until[oid]
                else:
                    desired.append(oid)
                self.eligible_at_us.setdefault(oid, now)
            status["runtime_check_policy"] = policy_record()
            status.update(first_observed_us=self.first_observed_us.get(oid),
                          first_eligible_at_us=self.eligible_at_us.get(oid),
                          editable=oid in self.editable_ids,
                          supported=oid in self.supported_ids)
            statuses[oid] = status
            if self.previous_status.get(oid) != status['reason']:
                self.events.append(dict(event='admission_status', id=oid,
                                        timestamp_us=now, **status))
            self.previous_status[oid] = status['reason']
        old_request = self.request_ids if self.transactional else self.predict_ids
        changed = desired != old_request or map_changed
        if changed:
            added = [oid for oid in desired if oid not in previous]
            removed = [oid for oid in self.predict_ids if oid not in set(desired)]
            self.events.append(dict(event='prediction_roster_changed', timestamp_us=now,
                                    added_ids=added, removed_ids=removed,
                                    previous_predict_ids=list(self.predict_ids),
                                    predict_ids=list(desired), synchronous_replan=True))
            for oid in added:
                self.events.append(dict(event='vehicle_pending_admission' if self.transactional else 'vehicle_admitted', id=oid,
                                        timestamp_us=now, **statuses[oid]))
            for oid in removed:
                self.events.append(dict(event='vehicle_exited', id=oid,
                                        timestamp_us=now, **statuses[oid]))
        self.request_ids, self.status = desired, statuses
        if self.transactional:
            self.predict_ids = [oid for oid in self.predict_ids if oid in desired]
            self.pending_ids = [oid for oid in desired if oid not in self.predict_ids]
        else:
            self.predict_ids = list(desired)
        self.ordinary_only_ids = ordinary_only
        return list(desired), changed

    def defer(self, ids, now, reason, retry_us=1_000_000):
        """Withdraw only provisional entrants, preserving their source owner."""
        ids = list(dict.fromkeys(str(x) for x in ids))
        if not self.transactional or not ids or not set(ids).issubset(self.pending_ids):
            raise AdmissionUnavailable('Cannot defer an already controlled or unknown actor')
        for oid in ids:
            self.deferred_until[oid] = int(now)+int(retry_us)
            self.events.append(dict(event='vehicle_admission_deferred', id=oid,
                timestamp_us=int(now), reason=reason, retry_after_us=self.deferred_until[oid],
                control_owner_unchanged=True, observation_and_obstacle_retained=True))
        self.request_ids = [oid for oid in self.request_ids if oid not in ids]
        self.pending_ids = [oid for oid in self.pending_ids if oid not in ids]

    def commit(self, ids, now, valid_until_us):
        """Commit the exact whole joint roster only after output preparation."""
        ids = list(ids)
        if not self.transactional or ids != self.request_ids or int(valid_until_us) <= int(now):
            raise AdmissionUnavailable('Prepared output and proposed admission roster disagree')
        if not set(self.predict_ids).issubset(ids):
            raise AdmissionUnavailable('Prepared output dropped an already controlled actor')
        added = [oid for oid in ids if oid not in self.predict_ids]
        for oid in added:
            self.events.append(dict(event='vehicle_admitted', id=oid, timestamp_us=int(now),
                valid_until_us=int(valid_until_us), transaction='certified_joint_output_ready',
                **self.status[oid]))
        self.predict_ids = ids
        self.pending_ids = []
        self.committed_until = {oid: int(valid_until_us) for oid in ids}
        return added


@dataclass(frozen=True)
class BirthState:
    timestamp_us: int
    pose: Pose
    velocity_world_mps: tuple[float, float, float] | None = None
    velocity_source: str | None = None

    def startup_pose(self, query_us: int, *, limit_us: int = 200000) -> Pose:
        """Constant world velocity startup, bounded to two 0.1 s steps.

        Keeping birth orientation is an explicit startup assumption, not a
        traffic prediction. A pose sample cannot supply an unmeasured velocity.
        """
        elapsed = query_us - self.timestamp_us
        if elapsed < 0:
            raise AdmissionUnavailable("Birth state requested before admission")
        if elapsed > limit_us:
            raise AdmissionUnavailable("Startup duration exceeded; actual history required")
        if self.velocity_world_mps is None or not self.velocity_source:
            raise AdmissionUnavailable("missing_birth_velocity: position and orientation available, velocity absent")
        velocity = np.asarray(self.velocity_world_mps, dtype=np.float64)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise AdmissionUnavailable("Invalid sourced birth velocity")
        yaw = self.pose.yaw()
        speed = velocity[:2] @ np.array([np.cos(yaw), np.sin(yaw)])
        if speed < -10:
            raise AdmissionUnavailable("Birth speed below the supported reverse-motion bound")
        return Pose(self.pose.vec3 + velocity * (elapsed / 1e6), self.pose.quat.copy())


class Lifecycle:
    """Track current observations separately from metadata about future births."""

    def __init__(self, births, end_us, static_ids, observation_start_us, *,
                 birth_histories=None, replay_warmup=False, replay_pose=None, warmup_limit_us=300000,
                 unsupported_class_ids=()):
        self.births = births
        self.end_us = end_us
        self.static_ids = set(static_ids)
        # Bodies the model has no motion token for never change owner: they keep
        # replaying their source motion instead of failing the handoff.
        self.unsupported_class_ids = set(unsupported_class_ids)
        self.replay_held = set()
        self.observation_start_us = observation_start_us
        self.seen = set()
        self.expired = set()
        self.events = []
        self.birth_histories = {} if birth_histories is None else birth_histories
        self.replay_warmup = bool(replay_warmup)
        self.replay_pose = replay_pose
        if not 0 < warmup_limit_us <= 300000:
            raise AdmissionUnavailable('Warmup limit must be in (0, 300000] microseconds')
        self.warmup_limit_us = warmup_limit_us
        self.initializing = {}
        self.velocity_inputs = {}
        self.controller_sources = {}


    def inspect(self, actual, now, query):
        if query - now != 100000:
            raise AdmissionUnavailable("Lifecycle requires the unchanged 0.1 s execution grid")
        current = {
            key for key, trajectory in actual.items()
            if key != "EGO" and not trajectory.is_empty()
            and int(trajectory.timestamps_us[-1]) == now
        }
        native = set(current - self.static_ids)
        pending = {}
        self.velocity_inputs = {}
        self.controller_sources = {}

        for oid, birth in self.births.items():
            if oid in self.static_ids:
                continue
            if oid in current:
                if now < birth.timestamp_us:
                    raise AdmissionUnavailable('Actor observed before legal birth: ' + oid)
                if oid in self.expired:
                    # A recycled ID must bring its new birth metadata; otherwise
                    # old history must not silently initialize a new lifetime.
                    raise AdmissionUnavailable("reappearance_requires_new_birth_state: " + oid)
                if oid not in self.seen and oid not in self.initializing and birth.timestamp_us >= self.observation_start_us:
                    if oid in self.unsupported_class_ids:
                        if not self.replay_warmup:
                            raise AdmissionUnavailable('unsupported_class_without_replay: ' + oid)
                        self.initializing[oid] = 'recorded_replay'
                    else:
                        history = actual[oid]
                        adjacent = len(history) >= 2 and int(history.timestamps_us[-1] - history.timestamps_us[-2]) == 100000
                        if not adjacent:
                            if birth.velocity_world_mps is not None and birth.velocity_source:
                                self.initializing[oid] = 'sourced_velocity_startup'
                            elif self.replay_warmup:
                                self.initializing[oid] = 'recorded_warmup'
                            else:
                                raise AdmissionUnavailable('missing_birth_velocity: ' + oid)
                self.seen.add(oid)
                if oid in self.initializing:
                    history = actual[oid]
                    mode = self.initializing[oid]
                    if mode == 'sourced_velocity_startup':
                        expected = birth.startup_pose(now)
                        observed = history.get_pose(len(history)-1)
                        yaw_error = np.arctan2(np.sin(observed.yaw()-expected.yaw()), np.cos(observed.yaw()-expected.yaw()))
                        if not np.allclose(observed.vec3, expected.vec3, atol=1e-4, rtol=0) or abs(yaw_error) > 1e-4:
                            raise AdmissionUnavailable('Startup feedback disagrees with executed plan: ' + oid)
                        velocity = np.asarray(birth.velocity_world_mps)
                        source = birth.velocity_source
                        yaw_rate = 0.
                        ready = True
                    else:
                        # The entry pose and committed observations are already
                        # in the past. No future source sample estimates speed.
                        times = history.timestamps_us
                        past = np.flatnonzero(times < now)
                        if len(past):
                            prev = int(past[-1])
                            velocity = (history.get_pose(len(history)-1).vec3 - history.get_pose(prev).vec3) / ((now-int(times[prev]))/1e6)
                            source = 'estimated_from_committed_warmup_states'
                            delta = history.get_pose(len(history)-1).yaw() - history.get_pose(prev).yaw()
                            yaw_rate = np.arctan2(np.sin(delta), np.cos(delta)) / ((now-int(times[prev]))/1e6)
                        else:
                            velocity, source = None, None
                        ready = len(past) > 0 and now-int(times[int(past[-1])]) == 100000
                        if mode == 'recorded_replay':
                            ready = False
                    if velocity is not None and mode != 'recorded_replay':
                        self.velocity_inputs[oid] = dict(timestamp_us=now, velocity_world_mps=np.asarray(velocity).tolist(), source=source, yaw_rate_rps=float(yaw_rate))
                    if mode != 'recorded_replay' and now - birth.timestamp_us > self.warmup_limit_us:
                        raise AdmissionUnavailable('Warmup duration exceeded before handoff: ' + oid)
                    if ready:
                        del self.initializing[oid]
                        self.events.append(dict(event='traffic_handoff', id=oid, timestamp_us=now, previous_controller=mode, velocity_source=source, birth_us=birth.timestamp_us, warmup_us=now-birth.timestamp_us, valid_observation_count=len(history), velocity_sample_times_us=([int(history.timestamps_us[-2]), now] if len(history)>1 else [now]), estimated_velocity_world_mps=np.asarray(velocity).tolist()))
                    else:
                        native.discard(oid)
                        pending[oid] = self._replay_at(oid, query)
                        self.controller_sources[oid] = mode
                continue
            if oid in self.seen:
                if self.end_us[oid] < now:
                    self.expired.add(oid)
                    self.events.append(dict(event="expired", id=oid, timestamp_us=now))
                    self.seen.remove(oid)
                    self.initializing.pop(oid, None)
                    continue
                raise AdmissionUnavailable("active_actor_missing_committed_state: " + oid)
            if oid in self.expired or self.end_us[oid] < now:
                continue
            if birth.timestamp_us > query:
                continue  # Not yet born; never require a current model state.
            if birth.timestamp_us <= now:
                raise AdmissionUnavailable("birth_state_not_admitted_at_first_execution_boundary: " + oid)
            # Direct admission uses only the entry record. Opt-in replay supplies
            # execution-time poses but never exposes its future to model history.
            event = dict(event="birth_due", id=oid, source_timestamp_us=birth.timestamp_us,
                         execution_boundary_us=query, service_now_us=now,
                         velocity_source=birth.velocity_source)
            self.events.append(event)
            try:
                if oid in self.unsupported_class_ids:
                    if not self.replay_warmup:
                        raise AdmissionUnavailable('unsupported_class_without_replay: ' + oid)
                    pending[oid] = self._replay_at(oid, query)
                    self.initializing[oid] = 'recorded_replay'
                elif birth.velocity_world_mps is not None and birth.velocity_source:
                    pending[oid] = birth.startup_pose(query)
                    self.initializing[oid] = 'sourced_velocity_startup'
                elif self.replay_warmup:
                    pending[oid] = self._replay_at(oid, query)
                    self.initializing[oid] = 'recorded_warmup'
                else:
                    pending[oid] = birth.startup_pose(query)
                self.controller_sources[oid] = self.initializing[oid]
            except AdmissionUnavailable as exc:
                raise AdmissionUnavailable(f"{oid}: {exc}; birth_us={birth.timestamp_us}, execution_us={query}") from exc
        return sorted(native), pending

    def _replay_at(self, oid, query):
        birth = self.births[oid]
        if not self.replay_warmup or self.replay_pose is None:
            raise AdmissionUnavailable('Replay warmup is disabled or has no source')
        if query < birth.timestamp_us or (
            oid not in self.unsupported_class_ids
            and query - birth.timestamp_us > self.warmup_limit_us
        ):
            raise AdmissionUnavailable('Warmup duration exceeded: ' + oid)
        if query > self.end_us[oid]:
            if oid not in self.unsupported_class_ids:
                raise AdmissionUnavailable('Warmup source expired: ' + oid)
            # The model has no motion token for this body and its recorded motion
            # has run out, so the last sourced pose is held; the body stays an
            # observer instead of stopping the run.
            if oid not in self.replay_held:
                self.replay_held.add(oid)
                self.events.append(dict(event='replay_source_exhausted', id=oid,
                                        timestamp_us=int(self.end_us[oid]),
                                        held_from_us=int(self.end_us[oid])))
            return self.replay_pose(oid, self.end_us[oid])
        # This is an execution-time replay pose, never a future model history.
        return self.replay_pose(oid, query)

    def augment_actual(self, actual, now):
        """Prepend lawful past entry/history; never mutate runtime feedback."""
        result = dict(actual)
        for oid in self.initializing:
            if oid not in result or result[oid].is_empty():
                continue
            first = int(result[oid].timestamps_us[0])
            history = self.birth_histories.get(oid)
            if history is None:
                birth = self.births[oid]
                history = Trajectory.from_poses(np.asarray([birth.timestamp_us], np.uint64), [birth.pose])
            prefix = history.filter((history.timestamps_us < first) & (history.timestamps_us <= now))
            if not prefix.is_empty():
                result[oid] = prefix.append(result[oid])
        return result

    def reset_identity(self, oid, birth, end_us):
        """Explicitly start a new lifetime without retaining the old history."""
        self.births[oid] = birth
        self.end_us[oid] = end_us
        self.initializing.pop(oid, None)
        self.velocity_inputs.pop(oid, None)
        self.birth_histories.pop(oid, None)
        self.seen.discard(oid)
        self.expired.discard(oid)
        return Trajectory.create_empty()


def load_birth_inputs(path, scene_uuid, objects):
    """Read explicit world-frame entry records; never infer from future samples."""
    import json
    from pathlib import Path

    payload = json.loads(Path(path).read_text())
    if payload['scene_uuid'] != scene_uuid:
        raise AdmissionUnavailable('Birth input scene mismatch')
    if (payload['timestamp_unit'], payload['position_unit'], payload['velocity_unit'],
            payload['coordinate_frame'], payload['reference_point']) != ('us', 'm', 'm/s', 'world', 'bbox_center'):
        raise AdmissionUnavailable('Birth input units/frame/reference point mismatch')
    result, histories = {}, {}
    for record in payload['objects']:
        oid = str(record['object_id'])
        if oid in result or oid not in objects:
            raise AdmissionUnavailable('Unknown or duplicate birth object: ' + oid)
        obj = objects[oid]
        stamp = int(record['timestamp_us'])
        original = obj.trajectory.get_pose(0)
        dims = np.asarray(record['dimensions_lwh_m'], dtype=float)
        position = np.asarray(record['position_world_m'], dtype=float)
        expected = np.array([obj.aabb.x, obj.aabb.y, obj.aabb.z], dtype=float)
        yaw_error = np.arctan2(np.sin(record['yaw_rad'] - original.yaw()), np.cos(record['yaw_rad'] - original.yaw()))
        if (not record['valid'] or not record['source'] or record['available_at_us'] > stamp
                or stamp != int(obj.trajectory.timestamps_us[0])
                or record['label_class'] != obj.label_class
                or dims.shape != (3,) or not np.allclose(dims, expected, atol=1e-4, rtol=0)
                or position.shape != (3,) or not np.allclose(position, original.vec3, atol=1e-4, rtol=0)
                or not np.isfinite(yaw_error) or abs(yaw_error) > 1e-4):
            raise AdmissionUnavailable('Birth identity, time, body or pose mismatch: ' + oid)
        samples = record.get('history', [])
        times, poses = [], []
        for sample in samples:
            t = int(sample['timestamp_us'])
            if (t > stamp or sample['available_at_us'] > stamp or not sample['valid']
                    or not sample['source'] or (times and t <= times[-1])):
                raise AdmissionUnavailable('Invalid or future birth history: ' + oid)
            pos = np.asarray(sample['position_world_m'], dtype=float)
            yaw = float(sample['yaw_rad'])
            if pos.shape != (3,) or not np.isfinite(pos).all() or not np.isfinite(yaw):
                raise AdmissionUnavailable('Nonfinite birth history: ' + oid)
            times.append(t); poses.append(Pose(pos, np.array([0., 0., np.sin(yaw/2), np.cos(yaw/2)])))
        if times and times[-1] == stamp:
            angle = poses[-1].yaw() - original.yaw()
            if (not np.allclose(poses[-1].vec3, original.vec3, atol=1e-4, rtol=0)
                    or abs(np.arctan2(np.sin(angle), np.cos(angle))) > 1e-4):
                raise AdmissionUnavailable('Historical endpoint disagrees with entry pose')
        else:
            times.append(stamp); poses.append(original)
        velocity = record.get('velocity_world_mps')
        source = record['source']
        if velocity is None:
            if len(times) < 2:
                raise AdmissionUnavailable('Missing sourced velocity and pre-birth history: ' + oid)
            velocity = (poses[-1].vec3 - poses[-2].vec3) / ((times[-1] - times[-2])/1e6)
            source = 'estimated_from_past_positions:' + source
        birth = BirthState(stamp, original, tuple(velocity), source)
        birth.startup_pose(stamp)  # Reuse the finite velocity and reverse-bound validation.
        result[oid] = birth
        histories[oid] = Trajectory.from_poses(np.asarray(times, np.uint64), poses)
    return result, histories
