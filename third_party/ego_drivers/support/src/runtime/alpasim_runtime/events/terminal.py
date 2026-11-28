"""Stop on official per-frame collision_any, retaining the committed camera frame."""
import json
import logging
from pathlib import Path

import numpy as np
from alpasim_runtime.events.base import EndSimulationException, Event
from alpasim_runtime.events.step import log_actor_poses
from alpasim_runtime.official_terminal import (
    official_frame_collision, terminal_condition_metadata,
)
from alpasim_runtime.terminal_geometry import contacts

logger = logging.getLogger(__name__)


def actual_frame(state, timestamp):
    """Use the same committed trajectories and AABB transform as actor_poses."""
    unbound = state.unbound
    ego = state.ego_trajectory.trajectory().transform(
        unbound.transform_ego_coords_ds_to_aabb, is_relative=True)
    objects = {'EGO': (ego, unbound.ego_aabb)}
    objects.update({key: (obj.trajectory,obj.aabb) for key,obj in state.traffic_objs.items()})
    actors = {}
    if len(ego.time_range_us) == 0:
        raise ValueError('No committed ego state at collision-check timestamp')
    ego_start = ego.time_range_us.start
    ego_end = ego.time_range_us.stop - 1
    if timestamp < ego_start or timestamp > ego_end:
        raise ValueError('No committed ego state at collision-check timestamp')
    for key,(trajectory,aabb) in objects.items():
        if len(trajectory.time_range_us) == 0:
            continue
        start = trajectory.time_range_us.start
        end = trajectory.time_range_us.stop - 1
        if timestamp < start or timestamp > end:
            continue
        pose = trajectory.interpolate_pose(timestamp)
        actors[key] = {'x': float(pose.vec3[0]), 'y': float(pose.vec3[1]),
            'z': float(pose.vec3[2]), 'heading': float(pose.yaw()),
            'quaternion_xyzw': pose.quat.tolist(), 'extent': [aabb.x,aabb.y], 'height': aabb.z}
    return {'timestamp_us': timestamp,
            'time': (timestamp-unbound.closed_loop_start_us)/1e6, 'actors': actors}


class FirstEgoContactEvent(Event):
    priority = 5  # committed prior step; before camera, policy, controller, traffic

    def __init__(self, timestamp_us, broadcaster, previous=None, detection_step_us=100_000):
        super().__init__(timestamp_us)
        self.previous = previous
        self.broadcaster = broadcaster
        self.detection_step_us = detection_step_us

    async def handle(self, state, queue):
        unbound = state.unbound
        directory = Path(unbound.save_path_root)/unbound.rollout_uuid
        directory.mkdir(parents=True,exist_ok=True)
        frame = actual_frame(state,self.timestamp_us)
        condition = terminal_condition_metadata(state.eval_config)
        invalid = [key for key,a in frame['actors'].items()
                   if not np.isfinite([a['x'], a['y'], a['z'], a['heading'],
                       *a['quaternion_xyzw'], *a['extent'], a['height']]).all()
                   or min([*a['extent'], a['height']]) <= 0
                   or np.linalg.norm(a['quaternion_xyzw']) == 0]
        hits, metrics, raw_hits, background = [], None, [], []
        collision_any = None
        technical_error = None
        raw_diagnostic_error = None
        if not invalid:
            try:
                official = official_frame_collision(frame, state.eval_config)
                hits, metrics = official.contacts, official.metrics
                collision_any = official.collision_any
            except Exception as exc:
                logger.exception('Official collision check failed at %s', self.timestamp_us)
                technical_error = {'type':type(exc).__name__, 'message':str(exc)}
            try:
                raw_hits, background = contacts(frame['actors'])
            except Exception as exc:
                logger.exception('Raw rectangle diagnostic failed at %s', self.timestamp_us)
                raw_diagnostic_error = {'type':type(exc).__name__, 'message':str(exc)}
        with (directory/'actual_contact_checks.jsonl').open('a') as stream:
            stream.write(json.dumps({'timestamp_us': self.timestamp_us, 'time_s':frame['time'],
                'terminal_condition': condition, 'collision_any': collision_any,
                'official_collision_metrics': metrics,
                'ego_contacts': hits, 'invalid_objects':invalid,
                'technical_error':technical_error,
                'background_pairs':background,
                'background_pairs_geometry':'raw_rectangle_intersects_diagnostic_v1',
                'background_pairs_used_for_termination':False,
                'raw_rectangle_diagnostics': {
                    'version': 'raw_rectangle_intersects_diagnostic_v1',
                    'used_for_termination': False,
                    'ego_contacts': raw_hits, 'background_pairs': background,
                    'technical_error':raw_diagnostic_error},
                })+'\n')
        initial = self.timestamp_us == unbound.closed_loop_start_us
        status = ('initialization_invalid' if initial and (invalid or collision_any) else
                  'technical_failure' if invalid or technical_error else 'collision_terminal' if collision_any else
                  'time_limit_no_collision' if self.timestamp_us == unbound.end_timestamp_us else None)
        if status:
            record = {'origin':'online_committed_state', 'status': status,
                'scene_id':unbound.scene_id, 'session_uuid':unbound.rollout_uuid,
                'timestamp_us':self.timestamp_us, 'time_s':frame['time'],
                'planned_end_us':unbound.end_timestamp_us,
                'valid_terminal':status in ['collision_terminal','time_limit_no_collision'],
                'terminal_condition':condition, 'collision_any':collision_any,
                'official_collision_metrics':metrics,
                'first_contacts':hits, 'invalid_objects':invalid,
                'technical_error':technical_error,
                'pre_contact_state':self.previous, 'contact_or_final_state':frame,
                'camera_capture_status':'pending', 'detection_step_us':self.detection_step_us,
                'geometry_tolerance_m':0.0}
            path = directory/'termination.json'
            path.write_text(json.dumps(record,indent=2))  # contact evidence precedes rendering
            queue.submit(FinishContactEvent(self.timestamp_us,path,record,self.broadcaster))
        else:
            next_timestamp_us = min(
                self.timestamp_us + self.detection_step_us,
                unbound.end_timestamp_us,
            )
            if next_timestamp_us > self.timestamp_us:
                queue.submit(
                    FirstEgoContactEvent(
                        next_timestamp_us,
                        self.broadcaster,
                        frame,
                        detection_step_us=self.detection_step_us,
                    )
                )


class FinishContactEvent(Event):
    priority = 15  # camera and bundled render complete; policy has not run

    def __init__(self,timestamp_us,path,record,broadcaster):
        super().__init__(timestamp_us)
        self.path, self.record = path, record
        self.broadcaster = broadcaster

    async def handle(self,state,queue):
        del queue
        if state.step_context is not None:
            await state.step_context.drain_outstanding_tasks()
        # Prior StepEvent normally logged this committed frame. Initial terminal
        # frames can precede InitialStepEvent, so broadcast exactly when missing.
        if self.timestamp_us not in state.logged_actor_pose_timestamps_us:
            await log_actor_poses(
                state, np.array([self.timestamp_us], dtype=np.uint64), self.broadcaster
            )
        logged = state.logged_actor_pose_timestamps_us
        if self.timestamp_us not in logged or any(ts > self.timestamp_us for ts in logged):
            message = 'Logged actor poses must include the terminal frame and end exactly there'
            self.record.update(status='technical_failure', valid_terminal=False,
                technical_error={'type':'RuntimeError', 'message':message})
            self.path.write_text(json.dumps(self.record,indent=2))
            raise RuntimeError(message)
        times = dict(state.last_camera_frame_us)
        expected = [c.logical_id for c in state.unbound.camera_configs]
        complete = all(times.get(c)==self.timestamp_us for c in expected)
        self.record.update(camera_timestamps_us=times,
            camera_capture_status='complete' if complete else 'missing_terminal_camera',
            no_further_pipeline_events=True, terminal_actor_poses_logged=True)
        self.path.write_text(json.dumps(self.record,indent=2))
        state.terminal_timestamp_us = self.timestamp_us
        logger.info('ACTUAL_TERMINAL %s', json.dumps({k:v for k,v in self.record.items()
            if k not in ['pre_contact_state','contact_or_final_state']}))
        raise EndSimulationException()
