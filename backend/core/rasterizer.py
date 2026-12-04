"""gsplat CUDA differentiable rasterizer wrapper with FP16 autocast and VRAM telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from gsplat import rasterization
from jaxtyping import Float
from torch import Tensor

from backend.config import HardwareConfig, RasterizerConfig
from backend.core.camera import Camera


@dataclass(frozen=True)
class RenderOutput:
    """Rendered RGB image, alpha matte, and GPU profiling telemetry."""

    rgb: Float[Tensor, "H W 3"]
    alpha: Float[Tensor, "H W 1"]
    latency_ms: float
    allocated_vram_gb: float
    peak_vram_gb: float
    info: dict[str, Any]


class GaussianRasterizer:
    """Thin, profiled wrapper around gsplat.rasterization enforcing FP16 & VRAM bounds."""

    def __init__(self, r_cfg: RasterizerConfig, hw_cfg: HardwareConfig) -> None:
        self.r_cfg = r_cfg
        self.hw_cfg = hw_cfg
        self._bg_cache: dict[torch.device, Tensor] = {}

    def _get_background(self, device: torch.device) -> Float[Tensor, "1 3"]:
        if device not in self._bg_cache:
            self._bg_cache[device] = torch.tensor(
                [list(self.r_cfg.background)], device=device, dtype=torch.float32
            )
        return self._bg_cache[device]

    def render(
        self,
        means: Float[Tensor, "N 3"],
        quats: Float[Tensor, "N 4"],
        scales: Float[Tensor, "N 3"],
        opacities: Float[Tensor, "N"],
        sh_coeffs: Float[Tensor, "N K 3"],
        camera: Camera,
        sh_degree: int = 2,
        retain_means2d_grad: bool = False,
    ) -> RenderOutput:
        """Render 3D Gaussians from a single Camera using gsplat with FP16 mixed precision."""
        device = means.device
        is_cuda = device.type == "cuda"
        cam = camera.to(device)
        viewmats = cam.viewmat.unsqueeze(0)
        Ks = cam.K.unsqueeze(0)
        bg = self._get_background(device)

        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        with torch.amp.autocast(
            device_type="cuda" if is_cuda else "cpu",
            dtype=self.hw_cfg.torch_dtype,
            enabled=is_cuda and self.hw_cfg.mixed_precision,
        ):
            rgb_batch, alpha_batch, info = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=sh_coeffs,
                viewmats=viewmats,
                Ks=Ks,
                width=cam.width,
                height=cam.height,
                near_plane=self.r_cfg.near_plane,
                far_plane=self.r_cfg.far_plane,
                sh_degree=sh_degree,
                packed=self.r_cfg.packed,
                absgrad=self.r_cfg.absgrad,
                rasterize_mode="antialiased" if self.r_cfg.antialiased else "classic",
                backgrounds=None,
            )
            rgb_batch = rgb_batch + (1.0 - alpha_batch) * bg.view(1, 1, 1, 3)

        if retain_means2d_grad and "means2d" in info and info["means2d"].requires_grad:
            info["means2d"].retain_grad()

        if is_cuda:
            torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        alloc_gb = torch.cuda.memory_allocated(device) / (1024.0**3) if is_cuda else 0.0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3) if is_cuda else 0.0

        if is_cuda and peak_gb > self.hw_cfg.vram_ceiling_gb:
            raise MemoryError(
                f"VRAM ceiling breached during rasterization: {peak_gb:.3f} GB > "
                f"{self.hw_cfg.vram_ceiling_gb:.2f} GB"
            )

        return RenderOutput(
            rgb=rgb_batch[0].clamp(0.0, 1.0),
            alpha=alpha_batch[0],
            latency_ms=latency_ms,
            allocated_vram_gb=alloc_gb,
            peak_vram_gb=peak_gb,
            info=info,
        )
