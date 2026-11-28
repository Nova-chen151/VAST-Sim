"""Sparse joint-hypothesis messages between aligned future-action chunks.

Only static current geometry is prepared once per ODE solve. Dynamic latent
messages are recomputed at every velocity evaluation; no recurrent state or
temporal attention is added. Valid positions within one chunk are pooled even
when separated by a missing step; Mamba's scan-state resets remain independent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_cluster import knn_graph


def _version(tensor: Tensor) -> int | None:
    try:
        return tensor._version
    except RuntimeError:
        # Inference-mode tensors require the caller's immutable-input contract.
        return None


@dataclass(frozen=True)
class PreparedSocialGraph:
    """One owner's graph for an immutable future-valid mask and one ODE solve.

    Source tensors and prepared tensors must remain immutable during the solve.
    Inference tensors have no version counter; this is not a cross-solve cache.
    """

    owner: object
    shape: tuple[int, int, int]
    device: torch.device
    src: Tensor
    dst: Tensor
    geometry_embedding: Tensor
    chunk_pair_mask: Tensor
    padded_valid: Tensor
    chunk_counts: Tensor
    future_valid_source: Tensor
    future_valid_version: int | None


class ChunkSocialMixer(nn.Module):
    def __init__(self, hidden_dim, chunk_size=5, message_dim=16, radius=60.,
                 max_num_neighbors=16, gate_max_value=.25):
        super().__init__()
        if min(hidden_dim, chunk_size, message_dim, max_num_neighbors) < 1:
            raise ValueError("social dimensions, chunk size and neighbor budget must be positive")
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("social radius must be finite and positive")
        if not math.isfinite(gate_max_value) or gate_max_value <= 0:
            raise ValueError("social gate bound must be finite and positive")
        self.hidden_dim, self.chunk_size = int(hidden_dim), int(chunk_size)
        self.message_dim = int(message_dim)
        self.radius, self.max_num_neighbors = float(radius), int(max_num_neighbors)
        self.gate_max_value = float(gate_max_value)
        self.gate = nn.Parameter(torch.zeros(()))
        self.geometry_embedding = nn.Sequential(
            nn.Linear(8, message_dim), nn.SiLU(), nn.Linear(message_dim, message_dim),
        )
        self.node_projection = nn.Linear(hidden_dim, message_dim)
        self.message_mlp = nn.Sequential(
            nn.Linear(3 * message_dim, message_dim), nn.SiLU(),
            nn.Linear(message_dim, message_dim),
        )
        self.output_projection = nn.Linear(message_dim, hidden_dim, bias=False)

    def _bounded_edges(self, position: Tensor, batch: Tensor,
                       active: Tensor, num_graphs: int) -> tuple[Tensor, Tensor]:
        """Nearest K within radius, with O(NK) retained candidates.

        The extra nearest neighbor detects ties crossing the K cutoff. Such a
        tied distance group is excluded in full rather than broken by row/ID.
        """
        if active.numel() < 2:
            return active[:0], active[:0]
        active = active[torch.argsort(batch[active], stable=True)]
        local = knn_graph(position[active], k=self.max_num_neighbors + 1,
                          batch=batch[active].long(), loop=False,
                          batch_size=num_graphs)
        src, dst = active[local[0]], active[local[1]]
        distance2 = (position[src] - position[dst]).square().sum(-1)
        within = distance2 < self.radius ** 2
        src, dst, distance2 = src[within], dst[within], distance2[within]
        order = torch.argsort(distance2, stable=True)
        order = order[torch.argsort(dst[order], stable=True)]
        src, dst, distance2 = src[order], dst[order], distance2[order]
        _, counts = torch.unique_consecutive(dst, return_counts=True)
        starts = counts.cumsum(0) - counts
        ranks = torch.arange(dst.numel(), device=dst.device) - torch.repeat_interleave(starts, counts)
        boundary_tie = ((ranks == self.max_num_neighbors)
                        & (dst == dst.roll(1))
                        & torch.isclose(distance2, distance2.roll(1), rtol=1e-6, atol=1e-8))
        cutoff = distance2.new_full((position.shape[0],), float("inf"))
        cutoff[dst[boundary_tie]] = distance2[boundary_tie]
        keep = ((ranks < self.max_num_neighbors)
                & ~torch.isclose(distance2, cutoff[dst], rtol=1e-6, atol=1e-8))
        return src[keep], dst[keep]

    def prepare_graph(self, *, agent_position: Tensor, agent_heading: Tensor,
                      agent_type: Tensor, agent_batch: Tensor,
                      future_valid: Tensor, num_graphs: int) -> PreparedSocialGraph:
        if future_valid.ndim != 2 or future_valid.shape[1] == 0:
            raise ValueError("future_valid must be [N,H] with positive H")
        if future_valid.dtype != torch.bool:
            raise TypeError("future_valid must have bool dtype")
        n_agent, horizon = future_valid.shape
        if agent_position.shape != (n_agent, 2) or any(
            value.shape != (n_agent,) for value in (agent_heading, agent_type, agent_batch)
        ):
            raise ValueError("social geometry/type/batch shapes must match N")
        if num_graphs < 1:
            raise ValueError("num_graphs must be positive")
        if any(value.device != future_valid.device for value in
               (agent_position, agent_heading, agent_type, agent_batch)):
            raise ValueError("social inputs must share the mask device")
        if agent_batch.dtype not in (torch.int32, torch.int64):
            raise TypeError("agent_batch must have integer dtype")
        if n_agent and bool(((agent_batch < 0) | (agent_batch >= num_graphs)).any()):
            raise ValueError("agent_batch is outside num_graphs")
        chunks = (horizon + self.chunk_size - 1) // self.chunk_size
        padded_valid = F.pad(future_valid, (0, chunks * self.chunk_size - horizon), value=False)
        padded_valid = padded_valid.reshape(n_agent, chunks, self.chunk_size)
        counts = padded_valid.sum(-1, keepdim=True)
        active = torch.where(future_valid.any(-1) & torch.isfinite(agent_position).all(-1)
                             & torch.isfinite(agent_heading))[0]
        src, dst = self._bounded_edges(agent_position, agent_batch, active, num_graphs)
        pair_mask = (padded_valid[src] & padded_valid[dst]).any(-1)
        has_overlap = pair_mask.any(-1)
        src, dst, pair_mask = src[has_overlap], dst[has_overlap], pair_mask[has_overlap]
        delta = agent_position[src] - agent_position[dst]
        heading = agent_heading[dst]
        local_x = delta[:, 0] * heading.cos() + delta[:, 1] * heading.sin()
        local_y = -delta[:, 0] * heading.sin() + delta[:, 1] * heading.cos()
        distance = torch.linalg.vector_norm(delta, dim=-1) / self.radius
        relative_heading = agent_heading[src] - heading
        types = agent_type.long().clamp(0, 2)
        geometry = torch.stack((
            local_x / self.radius, local_y / self.radius, distance,
            relative_heading.sin(), relative_heading.cos(),
            types[src].to(delta.dtype) / 2., types[dst].to(delta.dtype) / 2.,
            1. / (1. + distance),
        ), dim=-1)
        embedded = self.geometry_embedding(geometry.to(self.geometry_embedding[0].weight.dtype))
        return PreparedSocialGraph(
            self, (n_agent, horizon, chunks), future_valid.device, src, dst, embedded,
            pair_mask, padded_valid, counts, future_valid, _version(future_valid),
        )

    def forward(self, x: Tensor, future_valid: Tensor, plan: PreparedSocialGraph) -> Tensor:
        n_agent, horizon, chunks = plan.shape
        if x.shape != (n_agent, horizon, self.hidden_dim):
            raise ValueError("social input shape must match prepared [N,H,D]")
        if x.device != plan.device or future_valid.device != plan.device:
            raise ValueError("social input device must match the prepared graph")
        if (plan.owner is not self or future_valid is not plan.future_valid_source
                or _version(future_valid) != plan.future_valid_version):
            raise ValueError("prepared social graph belongs to different or modified inputs")
        valid = future_valid.unsqueeze(-1)
        safe = x.masked_fill(~valid, 0.)
        if not plan.src.numel():
            # Empty-rank DDP still sees every branch parameter, with zero gradient.
            zero = sum(parameter.reshape(-1)[0] * 0. for parameter in self.parameters())
            return safe + zero.to(dtype=safe.dtype)
        padded = F.pad(safe, (0, 0, 0, chunks * self.chunk_size - horizon))
        chunk_mean = padded.reshape(n_agent, chunks, self.chunk_size, self.hidden_dim).sum(2)
        chunk_mean = chunk_mean / plan.chunk_counts.to(chunk_mean.dtype).clamp_min(1)
        projected = self.node_projection(chunk_mean)
        geometry = plan.geometry_embedding.to(projected.dtype).unsqueeze(1).expand(-1, chunks, -1)
        message = self.message_mlp(torch.cat((projected[plan.src], projected[plan.dst], geometry), -1))
        pair_valid = plan.chunk_pair_mask.unsqueeze(-1)
        message = message.masked_fill(~pair_valid, 0.)
        summed = projected.new_zeros(n_agent, chunks, self.message_dim).index_add(0, plan.dst, message)
        degree = projected.new_zeros(n_agent, chunks, 1).index_add(0, plan.dst, pair_valid.to(projected.dtype))
        update = self.output_projection(summed / degree.clamp_min(1))
        update = update.masked_fill(degree == 0, 0.)
        update = update.unsqueeze(2).expand(-1, -1, self.chunk_size, -1)
        update = update.reshape(n_agent, chunks * self.chunk_size, self.hidden_dim)[:, :horizon]
        gate = self.gate_max_value * self.gate.tanh()
        return (safe + gate * update).masked_fill(~valid, 0.)
