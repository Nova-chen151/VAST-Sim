"""History-only continuous agent scene encoder for VAST-Sim Mamba."""
from __future__ import annotations
from typing import Dict, Mapping, Optional
import torch
from torch import Tensor, nn
from torch_cluster import radius, radius_graph
from torch_geometric.utils import subgraph
from vast.layers import MLPLayer
from vast.layers.attention_layer import AttentionLayer
from vast.layers.fourier_embedding import FourierEmbedding
from vast.utils import angle_between_2d_vectors, weight_init, wrap_angle

class AgentEncoder(nn.Module):
    """Encode 10 Hz histories with temporal mixing and map/agent graph attention.

    The API intentionally has no future tensor argument, making future-pose
    leakage structurally impossible in the encoder.
    """

    def __init__(self, hidden_dim: int=128, num_historical_steps: int=11, time_span: Optional[int]=30, pl2a_radius: float=30.0, a2a_radius: float=60.0, num_freq_bands: int=64, num_layers: int=6, num_heads: int=8, head_dim: int=16, dropout: float=0.1, hist_drop_prob: float=0.1, temporal_backend: str='prf_mamba', temporal_mamba: Optional[Mapping]=None) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_historical_steps = int(num_historical_steps)
        self.time_span = int(time_span or num_historical_steps)
        self.pl2a_radius = float(pl2a_radius)
        self.a2a_radius = float(a2a_radius)
        self.num_layers = int(num_layers)
        self.hist_drop_prob = float(hist_drop_prob)
        if temporal_backend != 'prf_mamba':
            raise ValueError('VAST-Sim requires prf_mamba')
        self.temporal_backend = temporal_backend
        self.motion_emb = FourierEmbedding(7, hidden_dim, num_freq_bands)
        self.type_emb = nn.Embedding(3, hidden_dim)
        self.shape_emb = MLPLayer(3, hidden_dim, hidden_dim)
        self.r_pl2a_emb = FourierEmbedding(3, hidden_dim, num_freq_bands)
        self.r_a2a_emb = FourierEmbedding(3, hidden_dim, num_freq_bands)

        def attention(bipartite: bool) -> AttentionLayer:
            return AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout, bipartite=bipartite, has_pos_emb=True)
        self.map_agent_layers = nn.ModuleList([attention(True) for _ in range(self.num_layers)])
        self.agent_agent_layers = nn.ModuleList([attention(False) for _ in range(self.num_layers)])
        self.apply(weight_init)
        self._build_temporal_layers(attention, temporal_mamba)

    def _build_temporal_layers(self, attention_factory, temporal_mamba) -> None:
        from vast.modules.temporal_encoder import TemporalMambaBlock, build_temporal_norm
        config = dict(temporal_mamba or {})
        self.temporal_mamba = nn.ModuleList([TemporalMambaBlock(self.hidden_dim, layer_idx=layer, **config) for layer in range(self.num_layers)])
        self.temporal_norm = build_temporal_norm(self.hidden_dim, config.get('norm', 'rmsnorm'))

    def _prepare_temporal_context(self, position, heading, valid_mask):
        from vast.layers.prepared_mamba import prepare_mamba_mask
        return valid_mask, prepare_mamba_mask(valid_mask)

    def _mix_temporal_features(self, feature, context, layer):
        valid_mask, plan = context
        return self.temporal_mamba[layer](feature, valid_mask, plan)

    @staticmethod
    def motion_features(position: Tensor, heading: Tensor, velocity: Tensor, valid_mask: Tensor) -> Tensor:
        """Build `[N,L,7]` continuous body-frame motion features."""
        if position.ndim != 3 or position.shape[-1] != 2:
            raise ValueError('position must be [N,L,2]')
        if heading.shape != position.shape[:2] or velocity.shape != position.shape:
            raise ValueError('heading/velocity history shapes do not match position')
        if valid_mask.shape != heading.shape:
            raise ValueError('valid_mask must be [N,L]')
        safe_position = torch.nan_to_num(position)
        safe_heading = torch.nan_to_num(heading)
        safe_velocity = torch.nan_to_num(velocity)
        pair_valid = valid_mask[:, 1:] & valid_mask[:, :-1]
        delta = safe_position[:, 1:] - safe_position[:, :-1]
        previous_heading = safe_heading[:, :-1]
        parallel = torch.stack((previous_heading.cos(), previous_heading.sin()), dim=-1)
        lateral = torch.stack((-previous_heading.sin(), previous_heading.cos()), dim=-1)
        dx = (delta * parallel).sum(dim=-1)
        dy = (delta * lateral).sum(dim=-1)
        dh = wrap_angle(safe_heading[:, 1:] - safe_heading[:, :-1])
        dx = dx.masked_fill(~pair_valid, 0.0)
        dy = dy.masked_fill(~pair_valid, 0.0)
        dh = dh.masked_fill(~pair_valid, 0.0)
        zeros = torch.zeros_like(dx[:, :1])
        dx = torch.cat((zeros, dx), dim=1)
        dy = torch.cat((zeros, dy), dim=1)
        dh = torch.cat((zeros, dh), dim=1)
        current_parallel = torch.stack((safe_heading.cos(), safe_heading.sin()), dim=-1)
        current_lateral = torch.stack((-safe_heading.sin(), safe_heading.cos()), dim=-1)
        v_parallel = (safe_velocity * current_parallel).sum(dim=-1)
        v_lateral = (safe_velocity * current_lateral).sum(dim=-1)
        speed = torch.linalg.vector_norm(safe_velocity, dim=-1)
        feature = torch.stack((dx, dy, dh, v_parallel, v_lateral, speed, valid_mask.to(position.dtype)), dim=-1)
        return feature.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

    def build_interaction_edge(self, position: Tensor, heading: Tensor, valid_mask: Tensor, agent_batch: Tensor, num_graphs: int) -> tuple[Tensor, Tensor]:
        n_step = position.shape[1]
        time_major_position = position.transpose(0, 1).flatten(0, 1)
        time_major_heading = heading.transpose(0, 1).reshape(-1)
        time_major_valid = valid_mask.transpose(0, 1).reshape(-1)
        time_major_batch = torch.cat([agent_batch + num_graphs * step for step in range(n_step)], dim=0)
        edge_index = radius_graph(x=time_major_position, r=self.a2a_radius, batch=time_major_batch, loop=False, max_num_neighbors=300)
        edge_index = subgraph(time_major_valid, edge_index)[0]
        rel_position = time_major_position[edge_index[0]] - time_major_position[edge_index[1]]
        target_vector = torch.stack((time_major_heading[edge_index[1]].cos(), time_major_heading[edge_index[1]].sin()), dim=-1)
        rel = torch.stack((torch.linalg.vector_norm(rel_position, dim=-1), angle_between_2d_vectors(target_vector, rel_position), wrap_angle(time_major_heading[edge_index[0]] - time_major_heading[edge_index[1]])), dim=-1)
        return (edge_index, self.r_a2a_emb(rel, None))

    def build_map2agent_edge(self, map_feature: Dict[str, Tensor], position: Tensor, heading: Tensor, valid_mask: Tensor, agent_batch: Tensor, num_graphs: int) -> tuple[Tensor, Tensor]:
        n_step = position.shape[1]
        position_agent = position.transpose(0, 1).flatten(0, 1)
        heading_agent = heading.transpose(0, 1).reshape(-1)
        valid_agent = valid_mask.transpose(0, 1).reshape(-1)
        position_map = map_feature['position'].repeat(n_step, 1)
        orientation_map = map_feature['orientation'].repeat(n_step)
        batch_agent = torch.cat([agent_batch + num_graphs * step for step in range(n_step)], dim=0)
        batch_map = torch.cat([map_feature['batch'] + num_graphs * step for step in range(n_step)], dim=0)
        edge_index = radius(x=position_agent, y=position_map, r=self.pl2a_radius, batch_x=batch_agent, batch_y=batch_map, max_num_neighbors=300)
        edge_index = edge_index[:, valid_agent[edge_index[1]]]
        rel_position = position_map[edge_index[0]] - position_agent[edge_index[1]]
        target_vector = torch.stack((heading_agent[edge_index[1]].cos(), heading_agent[edge_index[1]].sin()), dim=-1)
        rel = torch.stack((torch.linalg.vector_norm(rel_position, dim=-1), angle_between_2d_vectors(target_vector, rel_position), wrap_angle(orientation_map[edge_index[0]] - heading_agent[edge_index[1]])), dim=-1)
        return (edge_index, self.r_pl2a_emb(rel, None))

    def forward(self, position: Tensor, heading: Tensor, velocity: Tensor, valid_mask: Tensor, agent_type: Tensor, agent_shape: Tensor, agent_batch: Tensor, num_graphs: int, map_feature: Dict[str, Tensor], agent_id: Optional[Tensor]=None) -> Dict[str, Tensor]:
        del agent_id
        (n_agent, n_step) = valid_mask.shape
        if n_step != self.num_historical_steps:
            raise ValueError(f'expected {self.num_historical_steps} history steps, got {n_step}')
        valid = valid_mask.bool() & torch.isfinite(position).all(-1) & torch.isfinite(heading)
        if self.training and self.hist_drop_prob > 0:
            keep = torch.rand_like(valid.float()) >= self.hist_drop_prob
            last = self._last_valid_index(valid)
            has_valid = valid.any(dim=1)
            keep[torch.arange(n_agent, device=valid.device)[has_valid], last[has_valid]] = True
            edge_valid = valid & keep
        else:
            edge_valid = valid
        feature = self.motion_features(position, heading, velocity, valid)
        type_feature = self.type_emb(agent_type.long().clamp(0, 2))
        shape_feature = self.shape_emb(torch.nan_to_num(agent_shape))
        feature = self.motion_emb(feature.reshape(-1, feature.shape[-1]), [type_feature.repeat_interleave(n_step, dim=0), shape_feature.repeat_interleave(n_step, dim=0)]).view(n_agent, n_step, self.hidden_dim)
        feature = feature.masked_fill(~valid.unsqueeze(-1), 0.0)
        return self._forward_prf(feature, position, heading, valid, edge_valid, agent_batch, int(num_graphs), map_feature)

    def _forward_prf(self, feature: Tensor, position: Tensor, heading: Tensor, valid: Tensor, edge_valid: Tensor, agent_batch: Tensor, num_graphs: int, map_feature: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Reduce the history before applying spatial stages to current tokens."""
        temporal_context = self._prepare_temporal_context(position, heading, edge_valid)
        for layer in range(self.num_layers):
            feature = self._mix_temporal_features(feature, temporal_context, layer)
        feature = self.temporal_norm(feature).masked_fill(~valid.unsqueeze(-1), 0.0)
        last = self._last_valid_index(valid)
        context_valid = valid.any(dim=1)
        context = feature[torch.arange(valid.shape[0], device=feature.device), last]
        current_valid = valid[:, -1:]
        context = context.masked_fill(~current_valid, 0.0)
        current_position = torch.nan_to_num(position[:, -1:])
        current_heading = torch.nan_to_num(heading[:, -1:])
        (interaction_edge, interaction_rel, map_edge, map_rel) = self._build_current_spatial_edges(current_position, current_heading, current_valid, agent_batch, num_graphs, map_feature)
        for layer in range(self.num_layers):
            context = self.map_agent_layers[layer]((map_feature['pt_token'], context), map_rel, map_edge)
            context = self.agent_agent_layers[layer](context, interaction_rel, interaction_edge)
            context = context.masked_fill(~current_valid, 0.0)
        return {'agent_context': context, 'agent_context_valid': context_valid, 'map_feature': map_feature}

    def _build_current_spatial_edges(self, position: Tensor, heading: Tensor, valid_mask: Tensor, agent_batch: Tensor, num_graphs: int, map_feature: Dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        active = torch.where(valid_mask[:, 0])[0]
        (interaction_edge, interaction_rel) = self.build_interaction_edge(position[active], heading[active], valid_mask[active], agent_batch[active], num_graphs)
        (map_edge, map_rel) = self.build_map2agent_edge(map_feature, position[active], heading[active], valid_mask[active], agent_batch[active], num_graphs)
        interaction_edge = active[interaction_edge]
        map_edge = torch.stack((map_edge[0], active[map_edge[1]]))
        return (interaction_edge, interaction_rel, map_edge, map_rel)

    @staticmethod
    def _last_valid_index(valid_mask: Tensor) -> Tensor:
        steps = torch.arange(valid_mask.shape[1], device=valid_mask.device)
        return torch.where(valid_mask, steps.unsqueeze(0), -1).max(dim=1).values.clamp_min(0)
