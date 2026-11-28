"""Separate wheeled auxiliary lateral supervision from executed action features."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class ExecutionAwareVelocityHead(nn.Linear):
    """Keep primary weight/bias keys and preserve all three latent action channels.

    Vehicles/cyclists do not execute a_perp. Its auxiliary head reads detached
    features, while pedestrian lateral output keeps the ordinary gradient path.
    """

    def __init__(self, hidden_dim: int):
        super().__init__(hidden_dim, 3)
        # Copied weights need no random draw; preserve subsequent ablation seeds.
        with torch.random.fork_rng(devices=[]):
            self.auxiliary_lateral = nn.Linear(hidden_dim, 1)
        with torch.no_grad():
            self.auxiliary_lateral.weight.copy_(self.weight[1:2])
            self.auxiliary_lateral.bias.copy_(self.bias[1:2])

    def forward(self, features: Tensor, agent_type: Tensor) -> Tensor:
        if agent_type.shape != (features.shape[0],):
            raise ValueError('agent_type must have one value per agent')
        primary = super().forward(features)
        auxiliary = self.auxiliary_lateral(features.detach()).squeeze(-1)
        pedestrian = (agent_type.long() == 1).reshape(-1, *([1] * (features.ndim - 2)))
        lateral = torch.where(pedestrian, primary[..., 1], auxiliary)
        return torch.stack((primary[..., 0], lateral, primary[..., 2]), dim=-1)
