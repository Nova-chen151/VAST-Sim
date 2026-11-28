"""Attention-free conditional action flow, inspired by PRF's temporal mixer.

Unlike PRF's BiMamba fork, layers use official Mamba1 and alternate scan
orientation. Each layer scans once; all three action channels share the latent.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from vast.layers.prepared_mamba import PreparedMambaMask, prepare_mamba_mask, apply_mamba
from .flow_embedding import FlowTimeEmbedding, modulate


def _stamp(tensor: Tensor):
    try:
        return tensor._version
    except RuntimeError:  # Inference tensors have no version counter.
        return None


@dataclass(frozen=True)
class PreparedActionFlow:
    """One immutable scene/type/mask preparation, owned by one ODE solve.

    Source tensors must stay immutable during the solve, including in inference
    mode where PyTorch does not provide mutation counters. No SSM state is saved.
    """
    owner: object
    mask_plan: PreparedMambaMask
    condition: Tensor
    sources: tuple[Tensor, Tensor, Tensor]
    versions: tuple

    def validate(self, owner, context: Tensor, types: Tensor, valid: Tensor) -> None:
        current = (context, types, valid)
        if self.owner is not owner or any(a is not b for a, b in zip(self.sources, current)) or self.versions != tuple(_stamp(x) for x in current):
            raise ValueError('prepared flow context belongs to different or modified inputs')


class ConditionalMambaBlock(nn.Module):
    def __init__(self, hidden_dim, mixer_factory, *, reverse, **mamba_options):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.mixer = mixer_factory(d_model=hidden_dim, **mamba_options)
        self.reverse = reverse

    def forward(self, x, condition, plan):
        shift, scale = self.modulation(condition).chunk(2, dim=-1)
        normalized = modulate(self.norm(x), shift, scale)
        return x + apply_mamba(self.mixer, normalized, plan, reverse=self.reverse)


class ActionMambaFlowDecoder(nn.Module):
    def __init__(self, action_dim=3, prediction_horizon=20, commit_steps=5,
                 hidden_dim=64, context_dim=112, num_layers=2, d_state=8,
                 d_conv=4, expand=1, execution_backend='cuda', mixer_factory=None,
                 head_backend='shared', future_social=None):
        super().__init__()
        if action_dim != 3 or not 0 < commit_steps < prediction_horizon:
            raise ValueError('requires three action channels and 0 < B < H')
        if min(hidden_dim, num_layers, d_state, d_conv, expand) < 1:
            raise ValueError('Mamba dimensions and layer count must be positive')
        if execution_backend not in {'cuda', 'torch_reference'}:
            raise ValueError('execution_backend must be cuda or torch_reference')
        if mixer_factory is None:
            if execution_backend == 'torch_reference':
                from vast.layers.mamba_reference import TorchReferenceMamba
                mixer_factory = TorchReferenceMamba
            else:
                from mamba_ssm import Mamba
                mixer_factory = Mamba
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon
        self.commit_steps = commit_steps
        self.hidden_dim = hidden_dim
        self.execution_backend = execution_backend
        if head_backend not in {'shared', 'execution_aware'}:
            raise ValueError('head_backend must be shared or execution_aware')
        self.head_backend = head_backend
        self.context_projection = nn.Linear(context_dim, hidden_dim)
        self.type_embedding = nn.Embedding(3, hidden_dim)
        self.time_embedding = FlowTimeEmbedding(hidden_dim)
        self.action_projection = nn.Linear(action_dim, hidden_dim)
        self.position = nn.Parameter(torch.randn(1, prediction_horizon, hidden_dim) * 0.02)
        self.mamba_blocks = nn.ModuleList([
            ConditionalMambaBlock(hidden_dim, mixer_factory, reverse=bool(index % 2),
                                  d_state=d_state, d_conv=d_conv, expand=expand)
            for index in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(hidden_dim)
        if head_backend == 'execution_aware':
            from .execution_aware_velocity_head import ExecutionAwareVelocityHead
            self.velocity_head = ExecutionAwareVelocityHead(hidden_dim)
        else:
            self.velocity_head = nn.Linear(hidden_dim, action_dim)
        social_options = dict(future_social or {})
        self.future_social = None
        if bool(social_options.pop('enabled', False)):
            from .chunk_social_mixer import ChunkSocialMixer
            self.future_social = ChunkSocialMixer(
                hidden_dim=hidden_dim, chunk_size=commit_steps, **social_options,
            )

    def prepare_interaction_graph(self, **kwargs):
        return None if self.future_social is None else self.future_social.prepare_graph(**kwargs)

    def prepare_flow_context(self, agent_context, agent_type, future_valid):
        if future_valid.ndim != 2 or future_valid.shape != (agent_context.shape[0], self.prediction_horizon):
            raise ValueError('future_valid must be [N,H]')
        if agent_type.shape != (agent_context.shape[0],):
            raise ValueError('agent_type must be [N]')
        condition = self.context_projection(agent_context) + self.type_embedding(agent_type.long().clamp(0, 2))
        sources = (agent_context, agent_type, future_valid)
        return PreparedActionFlow(self, prepare_mamba_mask(future_valid.bool()), condition,
                                  sources, tuple(_stamp(x) for x in sources))

    def forward(self, noisy_action, flow_time, agent_context, agent_type, future_valid,
                *, prepared_flow_context=None, agent_batch=None, agent_position=None,
                agent_heading=None, num_graphs=None, interaction_graph=None, return_aux=False):
        if noisy_action.shape != (agent_context.shape[0], self.prediction_horizon, 3):
            raise ValueError('noisy_action must be [N,H,3]')
        if flow_time.shape != (noisy_action.shape[0],):
            raise ValueError('flow_time must be [N]')
        prepared = prepared_flow_context
        if prepared is None:
            prepared = self.prepare_flow_context(agent_context, agent_type, future_valid)
        else:
            prepared.validate(self, agent_context, agent_type, future_valid)
        valid = future_valid.bool().unsqueeze(-1)
        condition = prepared.condition + self.time_embedding(flow_time)
        x = self.action_projection(torch.nan_to_num(noisy_action).masked_fill(~valid, 0.))
        x = (x + self.position + condition.unsqueeze(1)).masked_fill(~valid, 0.)
        if self.future_social is not None and interaction_graph is None:
            if any(value is None for value in (agent_batch, agent_position, agent_heading, num_graphs)):
                raise ValueError('future social mixing requires current scene geometry')
            interaction_graph = self.prepare_interaction_graph(
                agent_position=agent_position, agent_heading=agent_heading,
                agent_type=agent_type, agent_batch=agent_batch,
                future_valid=future_valid, num_graphs=num_graphs,
            )
        for index, block in enumerate(self.mamba_blocks):
            x = block(x, condition, prepared.mask_plan).masked_fill(~valid, 0.)
            if index == 0 and self.future_social is not None:
                x = self.future_social(x, future_valid, interaction_graph)
        features = self.final_norm(x)
        velocity = (self.velocity_head(features, agent_type) if self.head_backend == 'execution_aware'
                    else self.velocity_head(features)).masked_fill(~valid, 0.)
        if return_aux:
            return {'velocity_field': velocity, 'base_velocity_field': velocity,
                    'type_velocity_residual': torch.zeros_like(velocity)}
        return velocity
