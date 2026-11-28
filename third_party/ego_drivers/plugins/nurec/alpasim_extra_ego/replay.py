"""Warm up with saved real RPC observations; no synthetic fallback inputs."""

import hashlib
import json
from pathlib import Path

from alpasim_grpc.v0 import egodriver_pb2 as ego


class LocalContext:
    def is_active(self):
        return True

    def time_remaining(self):
        return None

    def abort(self, code, message):
        raise RuntimeError(f"{code}: {message}")


def warmup(service, directory, prefix="warmup-"):
    directory = Path(directory)
    index = json.loads((directory / "index.json").read_text())
    if index["route_source"] != "MAP":
        raise ValueError("Warmup route must be MAP")
    kinds = dict(
        driver_session_request=("start_session", ego.DriveSessionRequest),
        driver_camera_image=("submit_image_observation", ego.RolloutCameraImage),
        driver_ego_trajectory=(
            "submit_egomotion_observation",
            ego.RolloutEgoTrajectory,
        ),
        route_request=("submit_route", ego.RouteRequest),
        driver_request=("drive", ego.DriveRequest),
    )
    session = None
    service.warming = True
    try:
        for item in index["records"]:
            method, cls = kinds[item["kind"]]
            data = (directory / item["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError("Changed warmup input")
            request = cls.FromString(data)
            request.session_uuid = prefix + request.session_uuid
            session = request.session_uuid
            if (
                method == "submit_image_observation"
                and request.camera_image.logical_id not in service.cfg["cameras"]
            ):
                continue
            getattr(service, method)(request, LocalContext())
        service.close_session(
            ego.DriveSessionCloseRequest(session_uuid=session), LocalContext()
        )
        service.event(session, "warmup_complete")
    finally:
        service.warming = False
