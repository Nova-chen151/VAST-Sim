"""Exercise container arguments without loading models or requiring a GPU."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class EgoLaunchTests(unittest.TestCase):
    def test_alpamayo15_resolves_cosmos_dependency_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            capture = folder / "capture.sh"
            capture.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            capture.chmod(0o755)
            env = dict(os.environ, ALPASIM_ROOT=str(folder / "alpasim"),
                       VAST_ROOT=str(ROOT), BENCH_MODEL="alpamayo1_5",
                       GT_EGO_DRIVER_SOURCE=str(folder / "driver"),
                       GT_EGO_SUPPORT_ROOT=str(folder / "support"),
                       CUDA_VISIBLE_DEVICES="0", NUREC_SEED="20260913",
                       SINGULARITY_BIN=str(capture))
            result = subprocess.run(
                ["bash", str(ROOT / "third_party/alpasim/experiments/drift_a_traffic/start_gt_ego.sh"),
                 str(folder / "run"), "12345"],
                env=env, capture_output=True, text=True, check=True)
            args = result.stdout.splitlines()
            self.assertIn("HF_HUB_CACHE=" + str(ROOT / "checkpoints/shared/hub_views/alpamayo15"), args)
            self.assertIn("HF_HUB_OFFLINE=1", args)
            self.assertIn(str(ROOT) + ":" + str(ROOT) + ":ro", args)


if __name__ == "__main__":
    unittest.main()
