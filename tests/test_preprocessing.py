"""Raw WOMD preprocessing invariants; runs in the supplied full environment."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
HAS_RAW_DEPS = bool(importlib.util.find_spec("torch") and
                    importlib.util.find_spec("waymo_open_dataset"))


@unittest.skipUnless(HAS_RAW_DEPS, "PyTorch and Waymo dependencies are not installed")
class RawScenarioBoundaryTests(unittest.TestCase):
    def make_scenario(self):
        from waymo_open_dataset.protos import scenario_pb2
        scenario = scenario_pb2.Scenario(scenario_id="0123456789abcdef", current_time_index=10,
                                         sdc_track_index=0)
        for identifier, y in ((14, 0.), (8, 10.)):
            track = scenario.tracks.add(id=identifier, object_type=1)
            for step in range(91):
                track.states.add(center_x=step * .2, center_y=y, center_z=1., length=4.,
                                 width=2., height=1.5, heading=0., velocity_x=2.,
                                 velocity_y=0., valid=True)
        scenario.timestamps_seconds.extend(step * .1 for step in range(91))
        feature = scenario.map_features.add(id=100)
        feature.road_edge.type = 1
        for x in range(21):
            feature.road_edge.polyline.add(x=float(x), y=-4., z=1.)
        scenario.tracks_to_predict.add(track_index=1, difficulty=1)
        scenario.objects_of_interest.append(8)
        return scenario

    def test_future_pose_shape_and_prediction_labels_cannot_change_cache(self):
        import torch
        from vast.preprocessing import scenario_to_cache
        source = self.make_scenario()
        first = scenario_to_cache(source)
        for track in source.tracks:
            for state in track.states[11:]:
                state.center_x = 999999.
                state.length = 999.
                state.heading = -2.
                state.valid = False
        source.ClearField("tracks_to_predict")
        source.ClearField("objects_of_interest")
        second = scenario_to_cache(source)
        self.assertEqual(len(source.tracks[0].states), 91)
        self.assertEqual(first["agent"]["position"].shape, (2, 11, 3))
        self.assertFalse(first["agent"]["role"][:, 1:].any())
        for key in ("position", "heading", "velocity", "valid_mask", "shape", "role"):
            torch.testing.assert_close(first["agent"][key], second["agent"][key])
        self.assertEqual(first["agent"]["id"].tolist(), [14, 8])
        self.assertEqual(tuple(first["road_edges"][0].shape), (21, 3))
        torch.testing.assert_close(first["road_edges"][0][0], torch.tensor([0., -4., 1.]))


if __name__ == "__main__":
    unittest.main()

@unittest.skipUnless(HAS_RAW_DEPS, 'PyTorch and Waymo dependencies are not installed')
class EmptyDynamicMapTests(unittest.TestCase):
    def test_no_signal_records_produce_an_empty_table(self):
        from vast.data_preprocess import process_dynamic_map
        table=process_dynamic_map({'lane_id':[], 'state':[]})
        self.assertEqual(list(table.columns),['lane_id','time_step','state'])
        self.assertTrue(table.empty)
