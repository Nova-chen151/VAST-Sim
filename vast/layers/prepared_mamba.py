"""Compile valid segments once, then run independent stateless Mamba scans."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class PreparedMambaMask:
    """Caller-owned plan for one fixed mask, shape and device.

    Each group stores ``(segment_length, flat_token_indices)`` on the input
    device. Do not mutate these tensors. Reprepare after validity, shape or
    device changes; this object stores no recurrent state or live mask alias.
    """

    shape: tuple[int, int]
    device: torch.device
    full_valid: bool
    groups: tuple[tuple[int, Tensor], ...]


def prepare_mamba_mask(valid_mask: Tensor) -> PreparedMambaMask:
    """Compile every contiguous valid segment with one host mask inspection."""
    if valid_mask.ndim != 2 or 0 in valid_mask.shape:
        raise ValueError("valid mask must have nonempty shape [N,L]")
    if valid_mask.dtype != torch.bool:
        raise TypeError("valid mask must have bool dtype")
    shape = tuple(valid_mask.shape)
    host_mask = valid_mask.detach().to(device="cpu")
    if bool(host_mask.all()):
        return PreparedMambaMask(shape, valid_mask.device, True, ())
    grouped: dict[int, list[int]] = defaultdict(list)
    for row, values in enumerate(host_mask.tolist()):
        start = None
        for stop, valid in enumerate([*values, False]):
            if valid and start is None:
                start = stop
            elif not valid and start is not None:
                grouped[stop - start].extend(range(row * shape[1] + start, row * shape[1] + stop))
                start = None
    groups = tuple(
        (length, torch.tensor(indices, dtype=torch.long, device=valid_mask.device))
        for length, indices in sorted(grouped.items())
    )
    return PreparedMambaMask(shape, valid_mask.device, False, groups)


def apply_mamba(
    mixer: Callable[[Tensor], Tensor], x: Tensor, plan: PreparedMambaMask,
    *, reverse: bool = False,
) -> Tensor:
    """Scan each prepared segment from fresh state, optionally right to left.

    The caller selects a stateless mixer. No masks are inspected or recompiled
    here, and no state crosses gaps, agents or repeated calls.
    """
    if x.ndim != 3 or x.shape[:2] != plan.shape or x.shape[-1] == 0:
        raise ValueError("input shape must be [N,L,D] matching the prepared mask")
    if x.device != plan.device:
        raise ValueError("input device must match the prepared mask device")

    def scan(sequence: Tensor) -> Tensor:
        result = mixer(sequence.flip(1) if reverse else sequence)
        if not isinstance(result, Tensor) or result.shape != sequence.shape:
            raise ValueError("mixer must return a tensor with the input sequence shape")
        return result.flip(1) if reverse else result

    if plan.full_valid:
        return scan(x)
    if not plan.groups:
        # Preserve a zero gradient to x even when all invalid inputs are NaN.
        output = x.masked_fill(torch.ones((), dtype=torch.bool, device=x.device), 0.0)
        parameters = getattr(mixer, "parameters", None)
        if callable(parameters):
            # Empty DDP ranks must participate in every parameter reduction,
            # without invoking a kernel on padding or creating recurrent state.
            zero = output.new_zeros(())
            for parameter in parameters():
                if parameter.requires_grad:
                    # A slice also handles zero-sized and noncontiguous parameters.
                    zero = zero + (parameter.reshape(-1)[:1].sum() * 0.0).to(output)
            output = output + zero
        return output
    flat = x.reshape(-1, x.shape[-1])
    output = torch.zeros_like(flat)
    for length, indices in plan.groups:
        sequence = flat.index_select(0, indices).reshape(-1, length, x.shape[-1])
        result = scan(sequence).reshape(-1, x.shape[-1])
        output = output.index_copy(0, indices, result)
    return output.reshape_as(x)
