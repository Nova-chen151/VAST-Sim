"""Small AdaLN-Zero transformer blocks for continuous action flow."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn

def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class FlowTimeEmbedding(nn.Module):
    """Continuous sinusoidal flow-time embedding followed by an MLP."""

    def __init__(self, hidden_dim: int, frequency_embedding_dim: int=128, max_period: float=10000.0) -> None:
        super().__init__()
        self.frequency_embedding_dim = int(frequency_embedding_dim)
        self.max_period = float(max_period)
        self.mlp = nn.Sequential(nn.Linear(self.frequency_embedding_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def sinusoidal_embedding(self, flow_time: Tensor) -> Tensor:
        if flow_time.ndim != 1:
            raise ValueError(f'flow_time must be [N], got {flow_time.shape}')
        half = self.frequency_embedding_dim // 2
        frequency = torch.exp(-math.log(self.max_period) * torch.arange(half, device=flow_time.device, dtype=torch.float32) / max(half, 1)).to(dtype=flow_time.dtype)
        phase = flow_time.unsqueeze(-1) * frequency.unsqueeze(0) * (2.0 * math.pi)
        embedding = torch.cat((phase.cos(), phase.sin()), dim=-1)
        if self.frequency_embedding_dim % 2:
            embedding = torch.cat((embedding, embedding.new_zeros((len(flow_time), 1))), dim=-1)
        return embedding

    def forward(self, flow_time: Tensor) -> Tensor:
        return self.mlp(self.sinusoidal_embedding(flow_time))
