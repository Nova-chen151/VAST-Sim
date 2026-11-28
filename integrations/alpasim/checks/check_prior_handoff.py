#!/usr/bin/env python3
"""Test publication ownership and interval boundaries with a deterministic forecast."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "../../third_party/alpasim/experiments/drift_a_traffic"))
from execution_contract import make_contract, require_query
from prior_worker import BACKEND, PriorWorker


class PublicationTest(unittest.TestCase):
    def test_background_row_order_and_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = PriorWorker.__new__(PriorWorker)
            worker.output = Path(directory)
            worker.scene_id, worker.takeover_us = "test_scene", 3_000_000
            worker.map_cache = {"assets": {}}
            worker.pending, worker.last_commit, worker.last_output = {}, {}, {}
            worker.model = object()
            poses = np.zeros((3, 80, 2))
            poses[:, :, 0] = np.array([4., 99., 6.])[:, None]
            headings = np.zeros((3, 80))
            request = {
                "mode": BACKEND, "session_id": "sample", "scene_assets": "assets",
                "payload": {"scene_id": worker.scene_id, "history_end_us": worker.takeover_us,
                            "predict_ids": ["EGO", "6", "4"],
                            "execution_contract": make_contract(worker.takeover_us, 3_400_000)},
            }
            with patch("prior_worker.observed_scene", return_value=({}, ["4", "EGO", "6"], {})):
                with patch("prior_worker.generate_joint_trajectories", return_value=(poses, headings)):
                    draft = worker.infer(request)
                    self.assertEqual(draft["ids"], ["6", "4"])
                    self.assertEqual(draft["positions"], [[[6., 0.]] * 4, [[4., 0.]] * 4])
                    require_query(draft["execution_contract"], 3_400_000)
                    with self.assertRaises(ValueError):
                        require_query(draft["execution_contract"], 3_500_000)
                    self.assertFalse(worker.last_output)
                    with self.assertRaises(ValueError):
                        worker.infer(request)
                    worker.abort({"session_id": "sample", "preparation_token": draft["preparation_token"]})
                    self.assertFalse(worker.pending)
                    draft = worker.infer(request)
                    worker.commit({"session_id": "sample", "preparation_token": draft["preparation_token"],
                                   "runtime_check_policy": draft["runtime_check_policy"]})
                    self.assertFalse(worker.pending)
                    self.assertEqual(worker.last_output["sample"]["ids"], ["6", "4"])
                    with self.assertRaises(ValueError):
                        worker.infer(request)
            row, = [json.loads(line) for line in (worker.output / "audit.jsonl").read_text().splitlines()]
            self.assertEqual(row["ids"], ["6", "4"])


if __name__ == "__main__":
    unittest.main()
