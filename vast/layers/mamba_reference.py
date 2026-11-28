"""Explicit stateless PyTorch reference for official Mamba1 CPU validation."""

from mamba_ssm import Mamba
from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
import torch
from torch import Tensor


class TorchReferenceMamba(Mamba):
    """Keep official parameters and initialization, replacing only kernel execution.

    Callers must select this class explicitly. It is a validation backend, with
    no inference cache or automatic fallback from the production CUDA backend.
    """

    def forward(self, hidden_states: Tensor, inference_params=None) -> Tensor:
        if inference_params is not None:
            raise NotImplementedError(
                "TorchReferenceMamba is stateless; inference_params caches are unsupported"
            )
        batch, length, _ = hidden_states.shape
        x, z = self.in_proj(hidden_states).transpose(1, 2).chunk(2, dim=1)
        x = self.act(self.conv1d(x)[..., :length])
        projected = self.x_proj(x.transpose(1, 2).reshape(-1, self.d_inner))
        delta, B, C = torch.split(
            projected, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = (self.dt_proj.weight @ delta.t()).reshape(
            self.d_inner, batch, length
        ).transpose(0, 1)
        B = B.reshape(batch, length, self.d_state).transpose(1, 2).contiguous()
        C = C.reshape(batch, length, self.d_state).transpose(1, 2).contiguous()
        y = selective_scan_ref(
            x,
            delta,
            -torch.exp(self.A_log.float()),
            B,
            C,
            self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
        )
        return self.out_proj(y.transpose(1, 2))
