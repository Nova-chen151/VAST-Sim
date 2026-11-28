"""Checkpointable exponential moving average for trainable model parameters."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

import torch
from torch import Tensor, nn


class ExponentialMovingAverage:
    """Maintain EMA copies of all parameters, including frozen warmup params.

    Module buffers are intentionally not averaged. During an EMA validation
    scope, buffers remain the model's current buffers; VAST has no learned
    BatchNorm-style running statistics, so this policy is deterministic and
    avoids duplicating non-parameter state.
    """

    def __init__(self, decay: float = 0.999) -> None:
        if not 0.0 <= float(decay) <= 1.0:
            raise ValueError("EMA decay must be in [0, 1]")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, Tensor] = {}

    @staticmethod
    def _parameters(module: nn.Module) -> dict[str, nn.Parameter]:
        # Grouped-LR warmup toggles ``requires_grad`` at runtime.  The EMA
        # parameter set must remain stable across that transition.
        return {name: value for name, value in module.named_parameters()}

    def initialize(self, module: nn.Module) -> None:
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in self._parameters(module).items()
        }
        self.num_updates = 0

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        parameters = self._parameters(module)
        if not self.shadow:
            self.initialize(module)
        if set(parameters) != set(self.shadow):
            missing = sorted(set(parameters) - set(self.shadow))
            extra = sorted(set(self.shadow) - set(parameters))
            raise RuntimeError(f"EMA parameter set changed; missing={missing}, extra={extra}")
        for name, parameter in parameters.items():
            shadow = self.shadow[name]
            if shadow.shape != parameter.shape:
                raise RuntimeError(f"EMA shape changed for {name}")
            if shadow.device != parameter.device or shadow.dtype != parameter.dtype:
                shadow = shadow.to(device=parameter.device, dtype=parameter.dtype)
                self.shadow[name] = shadow
            shadow.mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)
        self.num_updates += 1

    @torch.no_grad()
    def copy_to(self, module: nn.Module) -> None:
        parameters = self._parameters(module)
        if set(parameters) != set(self.shadow):
            raise RuntimeError("EMA parameter names do not match the destination model")
        for name, parameter in parameters.items():
            parameter.copy_(self.shadow[name].to(device=parameter.device, dtype=parameter.dtype))

    @contextmanager
    def average_parameters(self, module: nn.Module) -> Iterator[None]:
        """Temporarily install EMA weights and always restore raw weights."""

        parameters = self._parameters(module)
        backup = {name: parameter.detach().clone() for name, parameter in parameters.items()}
        self.copy_to(module)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in parameters.items():
                    parameter.copy_(backup[name])

    def to(self, *args, **kwargs) -> "ExponentialMovingAverage":
        self.shadow = {name: value.to(*args, **kwargs) for name, value in self.shadow.items()}
        return self

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "buffer_policy": "current_model_buffers_not_averaged",
            "shadow": {name: value.detach().clone() for name, value in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any], module: nn.Module | None = None) -> None:
        decay = float(state["decay"])
        if not 0.0 <= decay <= 1.0:
            raise ValueError("checkpoint EMA decay must be in [0, 1]")
        shadow = {str(name): torch.as_tensor(value).detach().clone() for name, value in state["shadow"].items()}
        if module is not None:
            parameters = self._parameters(module)
            if set(parameters) != set(shadow):
                raise RuntimeError("checkpoint EMA parameter names do not match model")
            for name, parameter in parameters.items():
                if parameter.shape != shadow[name].shape:
                    raise RuntimeError(f"checkpoint EMA shape mismatch for {name}")
                shadow[name] = shadow[name].to(device=parameter.device, dtype=parameter.dtype)
        self.decay = decay
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow = shadow


def materialize_ema_state_dict(
    model_state: Mapping[str, Tensor], ema_state: Mapping[str, Any]
) -> dict[str, Tensor]:
    """Return a model state whose trainable parameters are replaced by EMA."""

    aliases: dict[tuple, list[str]] = {}
    storage_keys = {}
    for name, value in model_state.items():
        # state_dict retains names for tied parameters; named_parameters and
        # the EMA shadow contain one name. Preserve all aliases on restoration.
        key = (
            value.device, value.dtype, value.untyped_storage().data_ptr(),
            value.storage_offset(), tuple(value.shape), tuple(value.stride()),
        ) if value.numel() else (name,)
        storage_keys[name] = key
        aliases.setdefault(key, []).append(name)
    output = {name: value.detach().clone() for name, value in model_state.items()}
    shadow = ema_state.get("shadow", {})
    missing = [name for name in shadow if name not in output]
    if missing:
        raise KeyError(f"EMA parameters absent from model state: {missing[:5]}")
    for name, value in shadow.items():
        reference = output[name]
        replacement = torch.as_tensor(value).to(
            device=reference.device, dtype=reference.dtype
        ).clone()
        for alias in aliases[storage_keys[name]]:
            output[alias] = replacement
    return output
