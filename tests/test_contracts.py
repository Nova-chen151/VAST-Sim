"""Boundary checks; run with: python -m unittest discover -s tests -v."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vast.contracts import input_files, profile_settings, scene_seed, validate_delivery


class DeliveryContractTests(unittest.TestCase):
    def test_raw_training_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ema_materialized"):
            validate_delivery({"state_dict": {}, "delivery": {"weights": "raw"}})

    def test_export_must_declare_exact_architecture(self):
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_delivery({"delivery": {"weights": "ema_materialized"},
                               "hyper_parameters": {"model_config": {
                                   "architecture_version": "afm_prf_context_spatial_v2"}}})

    def test_paper_profile_requires_roads_before_generation(self):
        with self.assertRaisesRegex(ValueError, "road_edges"):
            profile_settings("paper32", has_road_edges=False)
        self.assertEqual(profile_settings("paper32", has_road_edges=True)["candidate_count"], 64)
        self.assertEqual(profile_settings("fast32", has_road_edges=False)["candidate_count"], 32)

    def test_scene_seed_matches_published_namespace(self):
        self.assertEqual(scene_seed("1"), 20261026)
        self.assertEqual(scene_seed("1", override=17), 17)
        with self.assertRaises(ValueError):
            scene_seed("../bad")

    def test_non_womd_demo_id_has_a_stable_seed_and_cannot_escape_output_directory(self):
        from vast.contracts import scenario_id
        self.assertEqual(scene_seed("synthetic_demo"), 1969533559)
        self.assertEqual(scenario_id("demo-A_1"), "demo-A_1")
        for unsafe in ("../demo", "x/y", "a\\b", ".", "a" * 129):
            with self.assertRaises(ValueError):
                scenario_id(unsafe)

    def test_directory_selection_is_sorted_and_limit_applies(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ("b.pkl", "a.pkl", "ignore.txt"):
                (folder / name).write_bytes(b"")
            self.assertEqual([p.name for p in input_files(folder, limit=1)], ["a.pkl"])
            with self.assertRaises(ValueError):
                input_files(folder, limit=0)

    def test_cli_help_does_not_import_cuda_or_tensorflow(self):
        root = Path(__file__).resolve().parents[1]
        for command in ("infer.py", "preprocess.py"):
            result = subprocess.run([sys.executable, str(root / command), "--help"],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--input", result.stdout)

    def test_device_selection_never_silently_uses_another_backend(self):
        from vast.runtime import execution_device_name
        self.assertEqual(execution_device_name("cpu"), "cpu")
        self.assertEqual(execution_device_name("cuda:2"), "cuda:2")
        with self.assertRaisesRegex(ValueError, "device"):
            execution_device_name("mps")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class HistoryBoundaryTests(unittest.TestCase):
    def make_scene(self):
        import torch
        return {"scenario_id": "1", "afm_cache_version": 2,
                "agent": {"num_nodes": 2, "id": torch.tensor([14, 8]),
                          "type": torch.tensor([0, 1]), "shape": torch.ones(2, 3),
                          "role": torch.ones(2, 3, dtype=torch.bool),
                          "position": torch.arange(2 * 91 * 3).reshape(2, 91, 3).float(),
                          "heading": torch.ones(2, 91), "velocity": torch.ones(2, 91, 2),
                          "valid_mask": torch.ones(2, 91, dtype=torch.bool)},
                "map_save": {"traj_pos": torch.ones(1, 3, 2), "traj_theta": torch.zeros(1)},
                "pt_token": {"num_nodes": 1, "type": torch.zeros(1, dtype=torch.long),
                             "pl_type": torch.zeros(1, dtype=torch.long),
                             "light_type": torch.zeros(1, dtype=torch.long)},
                "future_secret": "discard", "road_edges": [torch.zeros(2, 3)]}

    def test_future_and_target_roles_are_removed_without_mutating_input(self):
        import torch
        from vast.scene import history_scene
        source = self.make_scene()
        first = history_scene(source)
        source["agent"]["position"][:, 11:] = float("nan")
        source["agent"]["heading"][:, 11:] = 999
        source["agent"]["velocity"][:, 11:] = 999
        source["agent"]["valid_mask"][:, 11:] = False
        source["agent"]["role"][:, 1:] = False
        second = history_scene(source)
        self.assertEqual(first["agent"]["position"].shape, (2, 11, 3))
        self.assertNotIn("future_secret", first)
        self.assertFalse(first["agent"]["role"][:, 1:].any())
        for key in ("position", "heading", "velocity", "valid_mask", "role"):
            torch.testing.assert_close(first["agent"][key], second["agent"][key])
        self.assertTrue(source["agent"]["position"][:, :11].isfinite().all())

    def test_unproven_legacy_cache_is_rejected(self):
        from vast.scene import history_scene
        source = self.make_scene()
        del source["afm_cache_version"]
        with self.assertRaisesRegex(ValueError, "version 2"):
            history_scene(source)

    def test_padding_is_invalid_and_contains_no_future_values(self):
        import torch
        from vast.scene import history_scene, padded_model_scene
        original = history_scene(self.make_scene())
        padded = padded_model_scene(original)
        self.assertEqual(padded["agent"]["position"].shape, (2, 91, 3))
        self.assertFalse(padded["agent"]["valid_mask"][:, 11:].any())
        self.assertEqual(padded["agent"]["position"][:, 11:].abs().sum(), 0)
        torch.testing.assert_close(padded["agent"]["position"][:, :11], original["agent"]["position"])

    def test_duplicate_agent_ids_and_invalid_road_geometry_are_rejected(self):
        import torch
        from vast.scene import history_scene
        source = self.make_scene()
        source["agent"]["id"][:] = 8
        with self.assertRaisesRegex(ValueError, "unique"):
            history_scene(source)
        source = self.make_scene()
        source["road_edges"] = [torch.tensor([[0., 0., 0.], [1., float("nan"), 0.]])]
        with self.assertRaisesRegex(ValueError, "road_edges"):
            history_scene(source)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
class OutputBoundaryTests(unittest.TestCase):
    def test_npz_roundtrip_requires_no_python_pickle_and_preserves_agent_order(self):
        import json
        import numpy as np
        from vast.runtime import save_result
        arrays = {"agent_ids": np.asarray([14, 8]),
                  "global_xy": np.zeros((2, 32, 80, 2), dtype=np.float32),
                  "heading": np.zeros((2, 32, 80), dtype=np.float32),
                  "z": np.ones((2, 32, 80), dtype=np.float32),
                  "selected_indices": np.arange(32)}
        metadata = {"scenario_id": "a", "weights": "ema_materialized", "profile": "fast32"}
        with tempfile.TemporaryDirectory() as folder:
            path = save_result(folder, arrays, metadata)
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data["agent_ids"].tolist(), [14, 8])
                self.assertEqual(data["global_xy"].shape, (2, 32, 80, 2))
                self.assertEqual(json.loads(data["metadata_json"].item())["weights"], "ema_materialized")
            self.assertEqual(json.loads(path.with_suffix(".json").read_text())["profile"], "fast32")
            with self.assertRaises(FileExistsError):
                save_result(folder, arrays, metadata)


if __name__ == "__main__":
    unittest.main()
