"""The visualizer must follow each renderer's committed execution clock."""
from pathlib import Path
import importlib.util
import unittest


path = Path(__file__).resolve().parents[1] / "integrations/alpasim/vendor/bev/export_media.py"
spec = importlib.util.spec_from_file_location("vast_bev_export", path)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class BevClockTests(unittest.TestCase):
    def intervals(self, controls, observed, step):
        helper = getattr(export, "control_intervals", None)
        self.assertTrue(callable(helper), "Exporter needs clock-aware execution intervals")
        return helper(controls, observed, {"control_timestep_us": step})

    def test_omni_control_remains_visible_between_committed_ticks(self):
        # Actual first three control timestamps from the supplied OmniDreams run.
        times = [18345441131, 18345707795, 18345974459]
        intervals = self.intervals(times, times, 266664)
        self.assertEqual(intervals, [[18345441131, 18345974459]])
        self.assertTrue(any(a <= 18345674498 <= b for a, b in intervals))

    def test_nurec_control_intervals_are_unchanged(self):
        times = [18345174498, 18345274498, 18345374498]
        self.assertEqual(self.intervals(times, times, 100000),
                         [[18345174498, 18345374498]])

    def test_missing_control_tick_remains_a_replay_gap(self):
        self.assertEqual(self.intervals([0, 266664, 799992],
                                        [0, 266664, 533328, 799992], 266664),
                         [[0, 266664], [799992, 799992]])

    def test_uncommitted_outputs_do_not_establish_control(self):
        self.assertEqual(self.intervals([0, 266664, 533328], [0, 533328], 266664),
                         [[0, 0], [533328, 533328]])
        self.assertEqual(self.intervals([], [0, 266664], 266664), [])

    def test_nurec_gap_bound_is_unchanged(self):
        self.assertEqual(export.interpolation_gap_us({"control_timestep_us": 100000}), 150001)

    def test_omni_supports_committed_frame_spacing_but_not_missing_ticks(self):
        limit = export.interpolation_gap_us({"control_timestep_us": 266664})
        self.assertGreaterEqual(limit, 310163)  # Initial logged bracket in supplied scene.
        self.assertLess(limit, 2 * 266664)  # A missing execution tick must remain a gap.

    def test_invalid_clock_is_rejected(self):
        with self.assertRaises(ValueError):
            export.interpolation_gap_us({"control_timestep_us": 0})


if __name__ == "__main__":
    unittest.main()
