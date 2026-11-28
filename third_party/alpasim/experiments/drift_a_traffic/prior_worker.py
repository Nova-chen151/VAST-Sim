"""Serve joint trajectory forecasts for the NuRec traffic controller."""
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch

from execution_contract import DT_US, validate_contract
from interactive_flow_prior import generate_joint_trajectories, load_interactive_flow_prior, scene_seed
from native_inputs import native_map, observed_scene
from runtime_check_policy import policy_record, request_scope, verify_request
from worker_service import Worker, serve

BACKEND = "drift_a_traffic"


class PriorWorker(Worker):
    def __init__(self, output):
        self.output = Path(output)
        settings = json.loads(os.environ["DRIFT_A_RUNTIME_CONFIG"])
        self.scene_id = settings["scene_id"]
        self.takeover_us = settings["anchor_us"]
        self.execution_dt_us = int(settings.get("execution_dt_us", DT_US))
        self.usdz_path = Path(settings["usdz_path"])
        self.map_cache = {}
        self.pending, self.last_commit, self.last_output = {}, {}, {}
        self.model, prior_info = load_interactive_flow_prior(settings)
        self.metadata = {"backend": BACKEND, "model": "VAST-Sim Interactive Flow Prior",
                         "prior": prior_info}
        self.write("model_provenance.json", self.metadata)

    @torch.inference_mode()
    def infer(self, body):
        payload, session = body["payload"], body["session_id"]
        verify_request(payload)
        anchor = int(payload["history_end_us"])
        contract = validate_contract(payload["execution_contract"], anchor)
        if (body["mode"] != BACKEND or payload["scene_id"] != self.scene_id
                or session in self.pending or anchor <= self.last_commit.get(session, -1)):
            raise ValueError("Scene, transaction or request time mismatch")
        elapsed, remainder = divmod(anchor - self.takeover_us, DT_US)
        if anchor < self.takeover_us or (anchor-self.takeover_us) % self.execution_dt_us:
            raise ValueError("Request is outside the rollout time grid")
        requested = tuple(payload["predict_ids"])
        if len(requested) < 2 or requested[0] != "EGO" or len(set(requested)) != len(requested):
            raise ValueError("Expected EGO and unique background IDs")
        started = time.perf_counter()
        assets = body["scene_assets"]
        if assets not in self.map_cache:
            cache, _ = native_map(assets, self.usdz_path)
            self.map_cache[assets] = cache
            self.write("map_provenance.json", cache["metadata"])
        scene, ids, evidence = observed_scene(payload, self.map_cache[assets])
        seed = scene_seed(self.scene_id, elapsed)
        steps = contract["certified_steps"]
        publish_ids = list(requested[1:])
        publish_rows = [ids.index(oid) for oid in publish_ids]
        with request_scope():
            positions, headings = generate_joint_trajectories(self.model, scene, seed)
            if len(positions) != len(ids) or steps > positions.shape[1]:
                raise ValueError("Joint rollout does not match the model roster or time grid")
            candidate = {
                "candidate_id": 0,
                "positions": positions[publish_rows, :steps].tolist(),
                "yaws": headings[publish_rows, :steps].tolist(),
            }
            token = uuid.uuid4().hex
            result = {
                "status": "prepared", "backend": BACKEND, "ids": publish_ids,
                "history_end_us": anchor, **candidate,
                "execution_contract": contract, "preparation_token": token,
                "valid_until_us": contract["valid_until_us"],
                "runtime_check_policy": policy_record(),
                "normal_candidates": [candidate], "model_history": evidence,
                "seconds": time.perf_counter() - started,
            }
            folder = self.output / "requests" / f"{anchor}_{token}"
            self.write(str(folder.relative_to(self.output) / "request_index.json"),
                       {"input": evidence, "seed": seed, "controlled_ids": publish_ids,
                        "execution_contract": contract})
            previous = self.last_output.get(session)
            if previous:
                elapsed_us = anchor - previous["history_end_us"]
                previous_poses = {}
                if 0 < elapsed_us <= previous["valid_until_us"] - previous["history_end_us"]:
                    for oid, xy in zip(previous["ids"], previous["positions"]):
                        p = np.asarray(xy)
                        t = np.arange(1, len(p)+1)*DT_US
                        if t[0] <= elapsed_us <= t[-1]:
                            previous_poses[oid] = [np.interp(elapsed_us, t, p[:, j]) for j in (0, 1)]
                history = scene["agent"]["position"][:, -1, :2].numpy()
                errors = {oid: float(np.linalg.norm(history[row] - previous_poses[oid]))
                          for row, oid in enumerate(ids) if oid in previous_poses}
                if errors:
                    self.emit("actual_feedback_matches_publication", history_end_us=anchor,
                              xy_error_m=errors)
            self.pending[session] = {"token": token, "result": result,
                                     "anchor": anchor, "folder": folder}
            return result


if __name__ == "__main__":
    serve(PriorWorker)
