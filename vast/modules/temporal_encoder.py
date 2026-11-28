"""PRF-inspired causal history Mamba replacing temporal graph attention."""

from __future__ import annotations

from typing import Mapping

from torch import Tensor, nn

from vast.layers.prepared_mamba import PreparedMambaMask, prepare_mamba_mask, apply_mamba
from vast.modules.agent_encoder import AgentEncoder


def build_temporal_norm(hidden_dim: int, norm: str) -> nn.Module:
    if norm not in {"rmsnorm", "layernorm"}:
        raise ValueError("norm must be rmsnorm or layernorm")
    norm_class = nn.RMSNorm if norm == "rmsnorm" else nn.LayerNorm
    return norm_class(hidden_dim, eps=1e-5)


class TemporalMambaBlock(nn.Module):
    """One pre-norm causal Mamba residual, with no temporal attention or FFN."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        norm: str = "rmsnorm",
        dropout: float = 0.0,
        residual_in_fp32: bool = True,
        execution_backend: str = "cuda",
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        if min(hidden_dim, d_state, d_conv, expand) <= 0:
            raise ValueError("Mamba dimensions must be positive")
        self.norm = build_temporal_norm(hidden_dim, norm)
        if execution_backend not in {"cuda", "torch_reference"}:
            raise ValueError("execution_backend must be cuda or torch_reference")
        if execution_backend == "torch_reference":
            from vast.layers.mamba_reference import TorchReferenceMamba

            mixer = TorchReferenceMamba
        else:
            from vast.layers.mamba_loader import _load_mamba_class

            mixer = _load_mamba_class()
        self.hidden_dim = int(hidden_dim)
        self.execution_backend = execution_backend
        self.residual_in_fp32 = bool(residual_in_fp32)
        self.mixer = mixer(
            d_model=hidden_dim, d_state=d_state, d_conv=d_conv,
            expand=expand, layer_idx=layer_idx,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid_mask: Tensor, plan: PreparedMambaMask) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.hidden_dim:
            raise ValueError(f"history features must be [N,L,{self.hidden_dim}]")
        if valid_mask.shape != x.shape[:2]:
            raise ValueError("history valid_mask must be [N,L]")
        if self.execution_backend == "cuda" and x.device.type != "cuda":
            raise RuntimeError("CUDA history Mamba requires CUDA inputs; select torch_reference explicitly for CPU")
        valid = valid_mask.bool().unsqueeze(-1)
        safe = x.masked_fill(~valid, 0.0)
        mixed = apply_mamba(self.mixer, self.norm(safe), plan)
        residual = safe.float() if self.residual_in_fp32 else safe
        return (residual + self.dropout(mixed).to(residual.dtype)).to(x.dtype).masked_fill(~valid, 0.0)


class HistoryMambaEncoder(AgentEncoder):
    """Encode history with Mamba, then mix current tokens with map and agents."""

    def __init__(self, *args, temporal_mamba: Mapping | None = None, **kwargs) -> None:
        super().__init__(
            *args, temporal_backend="prf_mamba", temporal_mamba=temporal_mamba, **kwargs,
        )
