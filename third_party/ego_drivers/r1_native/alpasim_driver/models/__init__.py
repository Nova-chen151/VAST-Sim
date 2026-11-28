# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 NVIDIA Corporation

"""Model abstraction layer for trajectory prediction models.

The public package used to import every built-in model eagerly.  That makes a
service which only uses an external model inherit all optional model
dependencies (for example Alpamayo's newer Transformers API).  Keep the
lightweight data types eager, but load optional model implementations only
when their names are requested.  This preserves the public imports while
allowing isolated external-model environments to coexist with the driver.
"""

from .base import (
    BaseTrajectoryModel,
    CameraFrame,
    CameraImages,
    DriveCommand,
    ModelPrediction,
    PredictionInput,
)

__all__ = [
    "Alpamayo15Model",
    "Alpamayo1Model",
    "Alpamayo2Model",
    "BaseTrajectoryModel",
    "CameraFrame",
    "CameraImages",
    "DriveCommand",
    "ManualModel",
    "ModelPrediction",
    "PredictionInput",
    "VAMModel",
]

_LAZY_MODELS = {
    "Alpamayo15Model": (".alpamayo1_5_model", "Alpamayo15Model"),
    "Alpamayo1Model": (".alpamayo1_model", "Alpamayo1Model"),
    "Alpamayo2Model": (".alpamayo2_model", "Alpamayo2Model"),
    "ManualModel": (".manual_model", "ManualModel"),
    "VAMModel": (".vam_model", "VAMModel"),
}


def __getattr__(name):
    """Import optional built-in models on first use."""
    target = _LAZY_MODELS.get(name)
    if target is None:
        raise AttributeError(name)
    from importlib import import_module

    module_name, symbol = target
    value = getattr(import_module(module_name, __name__), symbol)
    globals()[name] = value
    return value
