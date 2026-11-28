"""Seed the isolated original driver process once, then use its native entry."""

import os
import json
import random
import runpy

import numpy as np
import torch

seed = int(os.environ["CCFM_NUREC_SEED"])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
print("Original AlpaSim driver process seed:", seed, flush=True)
if os.environ.get("BENCH_MODEL", "alpamayo_r1") == "alpamayo_r1" and (os.environ.get("CCFM_SIX_CAMERAS", "0") == "1" or os.environ.get("CCFM_AUDIT_R1_INPUT", "0") == "1"):
    from alpasim_driver.models.alpamayo_base import (
        AlpamayoBaseModel,
        CAMERA_NAME_TO_INDEX,
    )

    original_preprocess = AlpamayoBaseModel._preprocess_images

    def audited_preprocess(self, camera_images):
        result = original_preprocess(self, camera_images)
        ordered = sorted(self.camera_ids, key=lambda c: CAMERA_NAME_TO_INDEX[c])
        expected = [
            "camera_cross_left_120fov",
            "camera_front_wide_120fov",
            "camera_cross_right_120fov",
            "camera_front_tele_30fov",
        ]
        assert ordered == expected and set(camera_images) == set(expected)
        assert list(result.shape[:2]) == [4, 4]
        print(
            "R1_CAMERA_INPUT_AUDIT "
            + json.dumps(
                {
                    "camera_order": ordered,
                    "tensor_shape": list(result.shape),
                    "timestamps_by_camera": {
                        c: [int(t) for t, _ in camera_images[c]] for c in ordered
                    },
                    "observer_cameras_received": False,
                }
            ),
            flush=True,
        )
        return result

    AlpamayoBaseModel._preprocess_images = audited_preprocess
runpy.run_module("alpasim_driver.main", run_name="__main__")
