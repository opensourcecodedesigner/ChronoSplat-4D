"""Deterministic configuration schema and YAML loader for ChronoSplat-4D."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import BaseModel, Field, field_validator


class HardwareConfig(BaseModel):
    """Hardware & VRAM budget constraints."""

    device: Literal["cuda", "cpu"] = "cuda"
    gpu_name_expected: str = "RTX 4050"
    total_vram_gb: float = Field(default=6.0, gt=0.0)
    vram_ceiling_gb: float = Field(default=4.2, gt=0.0, le=6.0)
    vram_emergency_prune_gb: float = Field(default=3.6, gt=0.0)
    mixed_precision: bool = True
    amp_dtype: Literal["float16", "bfloat16"] = "float16"

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float16 if self.amp_dtype == "float16" else torch.bfloat16


class GaussianStoreConfig(BaseModel):
    """Canonical 3D Gaussian storage and bounded adaptive densification/pruning."""

    max_splats: int = Field(default=180_000, ge=1_000, le=500_000)
    init_splats: int = Field(default=30_000, ge=100)
    sh_degree: int = Field(default=2, ge=0, le=3)
    min_opacity: float = Field(default=0.015, gt=0.0, lt=1.0)
    max_world_scale: float = Field(default=0.35, gt=0.0)
    min_world_scale: float = Field(default=0.0005, gt=0.0)
    prune_interval: int = Field(default=100, ge=1)
    densify_interval: int = Field(default=100, ge=1)
    densify_from_iter: int = Field(default=200, ge=0)
    densify_until_iter: int = Field(default=2000, ge=0)
    grad_threshold: float = Field(default=0.00025, gt=0.0)
    opacity_reset_interval: int = Field(default=1200, ge=100)
    percent_dense: float = Field(default=0.01, gt=0.0, lt=1.0)


class HexPlaneConfig(BaseModel):
    """Multi-resolution 4D spatiotemporal HexPlane encoder settings."""

    base_resolution: tuple[int, int, int, int] = (32, 32, 32, 16)
    multires: tuple[int, ...] = (1, 2, 4)
    feature_dim: int = Field(default=16, ge=4, le=64)
    aabb_min: tuple[float, float, float, float] = (-2.0, -2.0, -2.0, 0.0)
    aabb_max: tuple[float, float, float, float] = (2.0, 2.0, 2.0, 1.0)
    reduce: Literal["prod_sum", "prod_concat"] = "prod_sum"

    @field_validator("base_resolution")
    @classmethod
    def _validate_res(cls, v: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        if any(dim <= 1 for dim in v):
            raise ValueError("All HexPlane resolutions must be > 1.")
        return v


class DeformationConfig(BaseModel):
    """Lightweight deformation MLP predicting (delta_mu, delta_r, delta_s)."""

    hidden_dim: int = Field(default=64, ge=16, le=256)
    num_layers: int = Field(default=2, ge=1, le=6)
    time_embed_dim: int = Field(default=16, ge=4, le=64)
    pos_delta_scale: float = Field(default=2.0, gt=0.0)
    scale_delta_scale: float = Field(default=0.5, gt=0.0)
    rot_delta_scale: float = Field(default=0.5, gt=0.0)
    zero_init_output: bool = True


class ForecasterConfig(BaseModel):
    """Continuous trajectory extrapolator settings (t -> t + horizon_sec)."""

    horizon_sec: float = Field(default=1.5, gt=0.0, le=5.0)
    num_future_steps: int = Field(default=15, ge=2, le=60)
    history_samples: int = Field(default=6, ge=3, le=32)
    velocity_damping: float = Field(default=0.75, ge=0.0, le=5.0)
    max_anchor_splats: int = Field(default=1024, ge=32, le=16384)
    min_motion_threshold: float = Field(default=0.06, ge=0.0)
    spatial_smooth_k: int = Field(default=12, ge=1, le=64)
    spatial_smooth_sigma: float = Field(default=0.25, gt=0.0)
    curvature_blend: float = Field(default=0.85, ge=0.0, le=1.0)
    max_angular_vel: float = Field(default=4.0, ge=0.0, le=20.0)
    max_step_displacement: float = Field(default=0.08, gt=0.0, le=1.0)
    max_total_displacement: float = Field(default=0.90, gt=0.0, le=3.0)
    max_fit_error: float = Field(default=0.15, gt=0.0)
    active_bounds_min: tuple[float, float, float] = (-1.85, -1.25, -1.85)
    active_bounds_max: tuple[float, float, float] = (1.85, 0.75, 1.85)


class RasterizerConfig(BaseModel):
    """gsplat differentiable rasterizer configuration."""

    width: int = Field(default=960, ge=64)
    height: int = Field(default=540, ge=64)
    near_plane: float = Field(default=0.05, gt=0.0)
    far_plane: float = Field(default=100.0, gt=1.0)
    packed: bool = True
    absgrad: bool = False
    antialiased: bool = False
    background: tuple[float, float, float] = (0.04, 0.05, 0.08)


class TrainerConfig(BaseModel):
    """4D dynamic training hyperparameters."""

    iterations: int = Field(default=2400, ge=10)
    warmup_static_iters: int = Field(default=250, ge=0)
    batch_size: int = Field(default=1, ge=1)
    lr_means: float = 0.00016
    lr_scales: float = 0.005
    lr_quats: float = 0.001
    lr_opacities: float = 0.05
    lr_sh0: float = 0.0025
    lr_shN: float = 0.000125
    lr_hexplane: float = 0.003
    lr_deformation: float = 0.0008
    ssim_weight: float = 0.2
    temporal_tv_weight: float = 0.002
    velocity_smooth_weight: float = 0.001
    log_interval: int = 100
    use_bf16: bool = True
    use_fused_adam: bool = True
    coarse_to_fine: bool = True
    static_dynamic_masking: bool = True
    motion_threshold: float = Field(default=0.004, ge=0.0)
    min_dynamic_ratio: float = Field(default=0.15, gt=0.0, le=1.0)
    lambda_opacity_entropy: float = Field(default=1e-4, ge=0.0)
    scale_clamp_interval: int = Field(default=250, ge=0)
    scale_shrink_factor: float = Field(default=0.92, gt=0.0, le=1.0)


class StreamingConfig(BaseModel):
    """WebSocket streaming & playback parameters."""

    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1024, le=65535)
    target_fps: int = Field(default=30, ge=1, le=120)
    max_stream_splats: int = Field(default=150_000, ge=1_000)
    trajectory_stride: int = Field(default=3, ge=1)
    playback_duration_sec: float = Field(default=4.0, gt=0.1)


class EngineConfig(BaseModel):
    """Top-level configuration for ChronoSplat-4D."""

    seed: int = 42
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    gaussian_store: GaussianStoreConfig = Field(default_factory=GaussianStoreConfig)
    hexplane: HexPlaneConfig = Field(default_factory=HexPlaneConfig)
    deformation: DeformationConfig = Field(default_factory=DeformationConfig)
    forecaster: ForecasterConfig = Field(default_factory=ForecasterConfig)
    rasterizer: RasterizerConfig = Field(default_factory=RasterizerConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "rtx4050_6gb.yaml"


def load_config(path: str | Path | None = None) -> EngineConfig:
    """Load and validate an EngineConfig from a YAML file."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return EngineConfig.model_validate(raw)
