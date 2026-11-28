"""Mask-safe utilities for the last contiguous agent-history segment.

The functions in this module deliberately discard valid samples before the
last invalid gap.  This prevents a state-space model from carrying recurrent
state across padding or a tracking discontinuity.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F


Bucket = Tuple[Tensor, Tensor]


def get_last_contiguous_valid_length(valid_mask: Tensor) -> Tensor:
    """Return the length of each row's contiguous valid suffix.

    Args:
        valid_mask: Boolean-like tensor shaped ``[N, L]``.

    Returns:
        A ``long`` tensor shaped ``[N]``.  An invalid final sample therefore
        has length zero, even if older samples were valid.
    """

    if valid_mask.ndim != 2:
        raise ValueError("valid_mask must have shape [N, L]")
    valid = valid_mask.bool()
    # cumprod on the reversed mask becomes zero at and before the first gap.
    return valid.flip(1).to(torch.long).cumprod(dim=1).sum(dim=1)


def bucket_agent_sequences_by_length(
    x: Tensor, valid_mask: Tensor
) -> Dict[int, Bucket]:
    """Gather contiguous suffixes into batches keyed by their exact length.

    Each value is ``(agent_indices, sequences)`` where sequences has shape
    ``[bucket_size, length, D]``.  Length-zero agents are omitted.
    ``index_select`` preserves autograd connectivity to ``x``.
    """

    if x.ndim != 3:
        raise ValueError("x must have shape [N, L, D]")
    if valid_mask.shape != x.shape[:2]:
        raise ValueError("valid_mask must match x's [N, L] dimensions")
    lengths = get_last_contiguous_valid_length(valid_mask)
    buckets: Dict[int, Bucket] = {}
    for length in range(1, x.shape[1] + 1):
        indices = torch.nonzero(lengths == length, as_tuple=False).flatten()
        if indices.numel():
            buckets[length] = (indices, x.index_select(0, indices)[:, -length:])
    return buckets


def scatter_bucketed_sequences(
    bucketed_sequences: Mapping[int, Bucket],
    *,
    num_agents: int,
    sequence_length: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Scatter processed suffix buckets back to a zero-padded ``[N,L,D]``.

    The implementation is out-of-place and differentiable with respect to all
    bucket values.  Positions outside the selected suffix remain exactly zero.
    """

    output = torch.zeros(
        (num_agents, sequence_length, hidden_dim), device=device, dtype=dtype
    )
    for length, (indices, values) in bucketed_sequences.items():
        if values.shape != (indices.numel(), length, hidden_dim):
            raise ValueError(f"invalid bucket shape for length {length}")
        padded = F.pad(values, (0, 0, sequence_length - length, 0))
        if padded.dtype != output.dtype:
            padded = padded.to(dtype=output.dtype)
        output = output.index_copy(0, indices, padded)
    return output
