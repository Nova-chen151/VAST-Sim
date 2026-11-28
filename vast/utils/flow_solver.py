"""Dependency-free fixed-step solvers for the VAST velocity ODE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor


@dataclass
class FlowSolverResult:
    sample: Tensor
    nfe: int
    intermediates: Optional[Tensor] = None


def solve_flow_ode(
    velocity_fn: Callable[[Tensor, Tensor], Tensor],
    x0: Tensor,
    num_steps: int,
    method: str,
    valid_mask: Optional[Tensor] = None,
    *,
    return_intermediates: bool = False,
) -> FlowSolverResult:
    """Integrate from flow time 0 to 1 with Euler or explicit trapezoid/Heun."""

    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    method = method.lower()
    if method not in {"euler", "heun"}:
        raise ValueError("method must be 'euler' or 'heun'")
    if not (x0.is_floating_point() or x0.is_complex()):
        raise TypeError("x0 must use a floating dtype")
    if valid_mask is not None:
        if valid_mask.shape != x0.shape[:-1]:
            raise ValueError("valid_mask must match x0 except for its final channel")
        valid = valid_mask.bool().unsqueeze(-1)
        x = x0.masked_fill(~valid, 0.0)
    else:
        valid = None
        x = x0.clone()

    dt = x0.new_tensor(1.0 / float(num_steps))
    states = [x] if return_intermediates else None
    nfe = 0
    for step in range(num_steps):
        time = x0.new_tensor(step / float(num_steps))
        k1 = velocity_fn(x, time)
        nfe += 1
        if k1.shape != x.shape:
            raise ValueError("velocity_fn output shape must match x0")
        if valid is not None:
            k1 = k1.masked_fill(~valid, 0.0)
        if method == "euler":
            x = x + dt * k1
        else:
            predictor = x + dt * k1
            if valid is not None:
                predictor = predictor.masked_fill(~valid, 0.0)
            k2 = velocity_fn(predictor, time + dt)
            nfe += 1
            if k2.shape != x.shape:
                raise ValueError("velocity_fn output shape must match x0")
            if valid is not None:
                k2 = k2.masked_fill(~valid, 0.0)
            x = x + 0.5 * dt * (k1 + k2)
        if valid is not None:
            x = x.masked_fill(~valid, 0.0)
        if states is not None:
            states.append(x)
    return FlowSolverResult(
        sample=x,
        nfe=nfe,
        intermediates=torch.stack(states, dim=0) if states is not None else None,
    )
