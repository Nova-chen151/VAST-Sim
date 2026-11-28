"""Minimal, mask-safe adapters around the public ``mamba_ssm.Mamba`` API."""
from __future__ import annotations
from typing import Callable, Optional, Type
import torch
from torch import Tensor, nn
from vast.utils.history_segments import bucket_agent_sequences_by_length, scatter_bucketed_sequences

def mamba_available() -> bool:
    try:
        import causal_conv1d
        import selective_scan_cuda
        from mamba_ssm import Mamba
    except (ImportError, OSError):
        return False
    return True

def _load_mamba_class() -> Type[nn.Module]:
    try:
        import causal_conv1d
        import selective_scan_cuda
        from mamba_ssm import Mamba
    except (ImportError, OSError) as exc:
        raise RuntimeError('MambaTemporalBlock requires working mamba_ssm, causal_conv1d, and selective_scan_cuda installations; no fallback mixer is used. See docs/mamba_environment_report.md.') from exc
    return Mamba
