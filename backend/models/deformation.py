"""Lightweight spatiotemporal deformation MLP predicting (delta_mu, delta_r, delta_s)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from backend.config import DeformationConfig, HexPlaneConfig
from backend.models.hexplane import HexPlaneEncoder


@dataclass(frozen=True)
class DeformedState:
    """Deformed Gaussian parameters at timestamp t."""

    means: Float[Tensor, "N 3"]
    scales: Float[Tensor, "N 3"]
    quats: Float[Tensor, "N 4"]
    delta_means: Float[Tensor, "N 3"]
    delta_scales: Float[Tensor, "N 3"]
    delta_quats: Float[Tensor, "N 4"]


def sinusoidal_time_encoding(
    t: Float[Tensor, "N 1"],
    dim: int,
) -> Float[Tensor, "N D"]:
    """Sinusoidal Fourier time embedding of dimension `dim`."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=t.dtype) * (-math.log(1000.0) / max(1, half - 1))
    )
    angles = t * freqs.unsqueeze(0) * (2.0 * math.pi)
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if emb.shape[-1] < dim:
        emb = torch.cat([emb, t], dim=-1)
    return emb[:, :dim]


def quaternion_multiply(
    q1: Float[Tensor, "N 4"],
    q2: Float[Tensor, "N 4"],
) -> Float[Tensor, "N 4"]:
    """Hamilton product q1 * q2 for (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


class DeformationNetwork(nn.Module):
    """Combines HexPlane features and time embedding to predict Gaussian deformations."""

    def __init__(self, hex_cfg: HexPlaneConfig, def_cfg: DeformationConfig) -> None:
        super().__init__()
        self.def_cfg = def_cfg
        self.hexplane = HexPlaneEncoder(hex_cfg)

        in_dim = self.hexplane.output_dim + def_cfg.time_embed_dim
        layers: list[nn.Module] = []
        cur_dim = in_dim
        for _ in range(def_cfg.num_layers):
            layers.append(nn.Linear(cur_dim, def_cfg.hidden_dim))
            layers.append(nn.SiLU(inplace=True))
            cur_dim = def_cfg.hidden_dim
        self.trunk = nn.Sequential(*layers)

        self.head_pos = nn.Linear(def_cfg.hidden_dim, 3)
        self.head_scale = nn.Linear(def_cfg.hidden_dim, 3)
        self.head_rot = nn.Linear(def_cfg.hidden_dim, 4)

        if def_cfg.zero_init_output:
            # Near-zero output heads keep initial motion tiny while preserving gradient flow to HexPlane
            for head in (self.head_pos, self.head_scale, self.head_rot):
                nn.init.normal_(head.weight, mean=0.0, std=1e-3)
                nn.init.zeros_(head.bias)

    def hexplane_parameters(self) -> list[nn.Parameter]:
        return list(self.hexplane.parameters())

    def mlp_parameters(self) -> list[nn.Parameter]:
        return (
            list(self.trunk.parameters())
            + list(self.head_pos.parameters())
            + list(self.head_scale.parameters())
            + list(self.head_rot.parameters())
        )

    def predict_deltas(
        self,
        canonical_means: Float[Tensor, "N 3"],
        t: Float[Tensor, "N 1"] | float,
    ) -> tuple[Float[Tensor, "N 3"], Float[Tensor, "N 3"], Float[Tensor, "N 4"]]:
        """Predict bounded (delta_mu, delta_log_s, delta_q) for canonical positions at time t."""
        n = canonical_means.shape[0]
        if n == 0:
            empty3 = torch.empty((0, 3), device=canonical_means.device, dtype=canonical_means.dtype)
            empty4 = torch.empty((0, 4), device=canonical_means.device, dtype=canonical_means.dtype)
            return empty3, empty3, empty4

        if isinstance(t, (float, int)):
            t_tensor = torch.full(
                (n, 1), float(t), device=canonical_means.device, dtype=canonical_means.dtype
            )
        else:
            t_tensor = t.view(n, 1).to(device=canonical_means.device, dtype=canonical_means.dtype)

        hex_feat = self.hexplane(canonical_means, t_tensor)
        t_emb = sinusoidal_time_encoding(t_tensor, self.def_cfg.time_embed_dim)
        h = self.trunk(torch.cat([hex_feat, t_emb], dim=-1))

        d_pos = torch.tanh(self.head_pos(h)) * self.def_cfg.pos_delta_scale
        d_scale = torch.tanh(self.head_scale(h)) * self.def_cfg.scale_delta_scale
        d_rot = torch.tanh(self.head_rot(h)) * self.def_cfg.rot_delta_scale
        return d_pos, d_scale, d_rot

    def forward(
        self,
        canonical_means: Float[Tensor, "N 3"],
        canonical_scales_raw: Float[Tensor, "N 3"],
        canonical_quats: Float[Tensor, "N 4"],
        t: Float[Tensor, "N 1"] | float,
        min_scale: float = 0.0005,
        max_scale: float = 0.35,
    ) -> DeformedState:
        """Apply predicted spatiotemporal deformations to canonical Gaussians at time t."""
        d_pos, d_scale, d_rot = self.predict_deltas(canonical_means, t)

        means = canonical_means + d_pos
        scales = torch.exp(canonical_scales_raw + d_scale).clamp(min_scale, max_scale)

        # Perturb unit quaternion cleanly via additive tangent + normalization
        identity_q = torch.zeros_like(canonical_quats)
        identity_q[:, 0] = 1.0
        delta_q = identity_q + d_rot
        delta_q = delta_q / delta_q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        quats = quaternion_multiply(canonical_quats, delta_q)
        quats = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        return DeformedState(
            means=means,
            scales=scales,
            quats=quats,
            delta_means=d_pos,
            delta_scales=d_scale,
            delta_quats=d_rot,
        )
