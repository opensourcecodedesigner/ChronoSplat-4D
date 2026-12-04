"""Multi-resolution 4D spatiotemporal HexPlane encoder (x, y, z, t).

Architectural reference: third_party/4DGaussians/scene/hexplane.py
Re-implemented cleanly in modern PyTorch with strict typing, dtype safety under
FP16 autocast, and temporal total-variation regularization.
"""

from __future__ import annotations

import itertools
from typing import Final

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from backend.config import HexPlaneConfig

PLANE_PAIRS: Final[tuple[tuple[int, int], ...]] = tuple(itertools.combinations(range(4), 2))
TEMPORAL_PLANE_INDICES: Final[tuple[int, ...]] = tuple(
    idx for idx, pair in enumerate(PLANE_PAIRS) if 3 in pair
)


def _sample_2d_plane(
    plane: Float[Tensor, "1 C H W"],
    coords_2d: Float[Tensor, "N 2"],
) -> Float[Tensor, "N C"]:
    """Bilinearly sample a single 2D feature plane at normalized [-1, 1] coordinates."""
    n = coords_2d.shape[0]
    grid = coords_2d.to(dtype=plane.dtype).view(1, 1, n, 2)
    sampled = F.grid_sample(
        plane,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.view(plane.shape[1], n).transpose(0, 1)


class HexPlaneEncoder(nn.Module):
    """Multi-resolution 6-plane spatiotemporal feature encoder for (x, y, z, t)."""

    def __init__(self, cfg: HexPlaneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        aabb_min = torch.tensor(cfg.aabb_min, dtype=torch.float32)
        aabb_max = torch.tensor(cfg.aabb_max, dtype=torch.float32)
        self.register_buffer("aabb_min", aabb_min)
        self.register_buffer("aabb_max", aabb_max)

        self.scales = nn.ModuleList()
        for mult in cfg.multires:
            rx, ry, rz, rt = cfg.base_resolution
            # Scale spatial axes by mult; keep temporal resolution bounded for VRAM efficiency
            reso = (rx * mult, ry * mult, rz * mult, max(rt, rt * min(mult, 2)))
            planes = nn.ParameterList()
            for c0, c1 in PLANE_PAIRS:
                # Shape [1, C, H=reso[c1], W=reso[c0]] matching F.grid_sample (x=c0, y=c1)
                param = nn.Parameter(torch.empty(1, cfg.feature_dim, reso[c1], reso[c0]))
                if c1 == 3 or c0 == 3:
                    nn.init.ones_(param)
                else:
                    nn.init.uniform_(param, a=0.1, b=0.5)
                planes.append(param)
            self.scales.append(planes)

        self.output_dim: int = (
            cfg.feature_dim * len(cfg.multires)
            if cfg.reduce == "prod_concat"
            else cfg.feature_dim
        )

    def normalize_coords(
        self,
        xyz: Float[Tensor, "N 3"],
        t: Float[Tensor, "N 1"] | float,
    ) -> Float[Tensor, "N 4"]:
        """Normalize (x, y, z, t) into [-1, 1]^4 within the configured AABB."""
        n = xyz.shape[0]
        if isinstance(t, (float, int)):
            t_tensor = torch.full((n, 1), float(t), device=xyz.device, dtype=xyz.dtype)
        else:
            t_tensor = t.view(n, 1).to(device=xyz.device, dtype=xyz.dtype)
        pts4 = torch.cat([xyz, t_tensor], dim=-1)
        span = (self.aabb_max - self.aabb_min).clamp_min(1e-6)
        return (pts4 - self.aabb_min) * (2.0 / span) - 1.0

    def set_spatial_aabb(self, xyz_min: Float[Tensor, "3"], xyz_max: Float[Tensor, "3"]) -> None:
        """Update spatial bounds dynamically while keeping temporal [t_min, t_max] intact."""
        self.aabb_min[:3].copy_(xyz_min.to(self.aabb_min.device))
        self.aabb_max[:3].copy_(xyz_max.to(self.aabb_max.device))

    def forward(
        self,
        xyz: Float[Tensor, "N 3"],
        t: Float[Tensor, "N 1"] | float,
    ) -> Float[Tensor, "N D"]:
        """Query multi-resolution HexPlane spatiotemporal features at (xyz, t)."""
        if xyz.shape[0] == 0:
            return torch.empty((0, self.output_dim), device=xyz.device, dtype=xyz.dtype)

        coords = self.normalize_coords(xyz, t)
        scale_feats: list[Tensor] = []

        for planes in self.scales:
            prod: Tensor | None = None
            for plane, (c0, c1) in zip(planes, PLANE_PAIRS):
                feat = _sample_2d_plane(plane, coords[:, (c0, c1)])
                prod = feat if prod is None else (prod * feat)
            assert prod is not None
            scale_feats.append(prod)

        if self.cfg.reduce == "prod_concat":
            return torch.cat(scale_feats, dim=-1)
        out = scale_feats[0]
        for s in scale_feats[1:]:
            out = out + s
        return out

    def temporal_tv_loss(self) -> Float[Tensor, ""]:
        """Compute L1 total-variation smoothness loss along temporal axis of XT/YT/ZT planes."""
        device = self.aabb_min.device
        loss = torch.zeros((), device=device, dtype=torch.float32)
        count = 0
        for planes in self.scales:
            for idx in TEMPORAL_PLANE_INDICES:
                # Temporal axis is always c1=3 -> H dimension (dim=2)
                p = planes[idx].float()
                loss = loss + (p[:, :, 1:, :] - p[:, :, :-1, :]).abs().mean()
                count += 1
        return loss / max(1, count)
