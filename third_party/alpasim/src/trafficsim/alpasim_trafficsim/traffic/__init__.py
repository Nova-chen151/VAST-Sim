"""Neutral public traffic adapters used by the formal runtime.

The package initializer stays dependency-light because launch-time task
migration runs in the host Python before the GPU container is entered.
"""

__all__ = ["NuRecSceneAdapter", "preprocess_runtime_map"]


def __getattr__(name):
    if name in __all__:
        from .scene_adapter import NuRecSceneAdapter, preprocess_runtime_map

        return {"NuRecSceneAdapter": NuRecSceneAdapter,
                "preprocess_runtime_map": preprocess_runtime_map}[name]
    raise AttributeError(name)
