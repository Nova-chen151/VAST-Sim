"""Minimal import stub for offline local NAVSIM scoring.

NuPlan imports its optional S3 helpers at module import time.  The AlpaSim
metrics adapter reads local USDZ/ASL/map files and never calls S3, so the full
aioboto3 dependency is intentionally not pulled into the model environments.
Any accidental S3 use still fails loudly.
"""


class Session:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("aioboto3 is unavailable in the offline local scorer")
