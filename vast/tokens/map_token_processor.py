"""Map polyline tokenization used by the VAST-Sim Mamba encoder."""

from __future__ import annotations

import os
import pickle
from typing import Dict

import torch
from omegaconf import DictConfig
from torch import Tensor
from torch.distributions import Categorical
from torch_geometric.data import HeteroData

from vast.utils import transform_to_local


class MapTokenProcessor(torch.nn.Module):
    """Quantize map polylines with the pretrained map token schema."""

    def __init__(
        self,
        map_token_file: str,
        map_token_sampling: DictConfig,
        argmin_sample_len: int = 3,
    ) -> None:
        super().__init__()
        self.map_token_sampling = map_token_sampling
        path = map_token_file
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(__file__), path)
        self.init_map_token(path, argmin_sample_len=argmin_sample_len)

    def init_map_token(self, map_token_traj_path: str, argmin_sample_len: int = 3) -> None:
        with open(map_token_traj_path, "rb") as handle:
            map_token_traj = pickle.load(handle)["traj_src"]
        indices = torch.linspace(
            0, map_token_traj.shape[1] - 1, steps=argmin_sample_len
        ).long()
        self.register_buffer(
            "map_token_traj_src",
            torch.tensor(map_token_traj, dtype=torch.float32).flatten(1, 2),
            persistent=False,
        )
        self.register_buffer(
            "map_token_sample_pt",
            torch.tensor(map_token_traj[:, indices], dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )

    @torch.no_grad()
    def forward(self, data: HeteroData) -> Dict[str, Tensor]:
        traj_pos = data["map_save"]["traj_pos"]  # [P,3,2]
        traj_theta = data["map_save"]["traj_theta"]  # [P]
        traj_pos_local, _ = transform_to_local(
            pos_global=traj_pos,
            head_global=None,
            pos_now=traj_pos[:, 0],
            head_now=traj_theta,
        )
        dist = torch.sum(
            (self.map_token_sample_pt - traj_pos_local.unsqueeze(1)) ** 2,
            dim=(-2, -1),
        )
        if self.training and int(self.map_token_sampling.num_k) > 1:
            topk_dists, topk_indices = torch.topk(
                dist,
                int(self.map_token_sampling.num_k),
                dim=-1,
                largest=False,
                sorted=False,
            )
            logits = (-1e-6 - topk_dists) / float(self.map_token_sampling.temp)
            samples = Categorical(logits=logits).sample()
            token_idx = topk_indices[
                torch.arange(len(samples), device=samples.device), samples
            ].contiguous()
        else:
            token_idx = torch.argmin(dist, dim=-1)

        return {
            "position": traj_pos[:, 0].contiguous(),
            "orientation": traj_theta,
            "token_idx": token_idx,
            "token_traj_src": self.map_token_traj_src,
            "type": data["pt_token"]["type"].long(),
            "pl_type": data["pt_token"]["pl_type"].long(),
            "light_type": data["pt_token"]["light_type"].long(),
            "batch": data["pt_token"]["batch"],
        }
