import unittest
from check_rollout import validate_terminal
class TerminalAcceptanceTests(unittest.TestCase):
 def test_readiness_or_warmup_is_not_a_completed_loop(self):
  with self.assertRaises(ValueError):validate_terminal({'observation_start_us':100,'observation_end_us':300,'control_timestep_us':10},{'valid_terminal':True,'terminal_actor_poses_logged':True,'timestamp_us':100,'status':'time_limit_no_collision'})
 def test_short_timeout_fails_but_recorded_collision_is_reported(self):
  task={'observation_start_us':100,'observation_end_us':300,'control_timestep_us':10}
  term={'valid_terminal':True,'terminal_actor_poses_logged':True,'timestamp_us':200,'status':'time_limit_no_collision'}
  with self.assertRaises(ValueError):validate_terminal(task,term)
  term['status']='collision_terminal';validate_terminal(task,term)
 def test_full_time_limit_passes(self):
  validate_terminal({'observation_start_us':100,'observation_end_us':300,'control_timestep_us':10},{'valid_terminal':True,'terminal_actor_poses_logged':True,'timestamp_us':300,'status':'time_limit_no_collision'})
