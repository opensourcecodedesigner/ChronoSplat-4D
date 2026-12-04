"""Phase 3 Verification Tests: TrajectoryForecaster, Dynamic4DTrainer, and .c4d/.splat export."""

from __future__ import annotations

from pathlib import Path

import torch

from backend.config import load_config
from backend.core.gaussian_store import GaussianStore
from backend.core.rasterizer import GaussianRasterizer
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import TrajectoryForecaster
from backend.pipeline.exporter import export_c4d_replay, export_splat_file, load_c4d_replay
from backend.pipeline.scene_data import build_kinematic_4d_dataset
from backend.pipeline.trainer_4d import Dynamic4DTrainer


def test_forecaster_constant_velocity_extrapolation() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class LinearMotionDeform(DeformationNetwork):
        def predict_deltas(self, canonical_means, t):
            n = canonical_means.shape[0]
            if isinstance(t, (float, int)):
                t_val = torch.full((n, 1), float(t), device=canonical_means.device)
            else:
                t_val = t.view(n, 1).to(canonical_means.device)
            # Velocity = +2.0 * playback_duration_sec along +X => dx/dt_sec = 0.5
            dx = torch.cat([t_val * 2.0, torch.zeros_like(t_val), torch.zeros_like(t_val)], dim=-1)
            zeros3 = torch.zeros_like(canonical_means)
            zeros4 = torch.zeros((n, 4), device=canonical_means.device)
            return dx, zeros3, zeros4

    net = LinearMotionDeform(cfg.hexplane, cfg.deformation).to(device)
    cfg.forecaster.velocity_damping = 0.001
    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=4.0).to(device)
    pts = torch.zeros((16, 3), device=device)

    fc = forecaster.forecast(net, pts, t_norm=0.5, stride=1)
    assert fc.future_positions.shape[1] == cfg.forecaster.num_future_steps
    # At t_norm=0.5 over playback_duration=4.0s, x(t)=1.0 and vx = 2.0/4.0 = 0.5 units/sec
    # At horizon_sec=1.5s, expected x ~ 1.0 + 0.5 * 1.5 = 1.75
    end_x = fc.future_positions[0, -1, 0].item()
    assert 1.65 < end_x < 1.85, f"Unexpected extrapolated x={end_x}"


def test_forecaster_stationary_gate_and_curved_arc() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class MixedStaticAndCircularDeform(DeformationNetwork):
        def predict_deltas(self, canonical_means, t):
            n = canonical_means.shape[0]
            if isinstance(t, (float, int)):
                t_val = torch.full((n, 1), float(t), device=canonical_means.device)
            else:
                t_val = t.view(n, 1).to(canonical_means.device)
            # Static cluster sits at y=-0.8; orbiting cluster sits at y=0.0
            is_mover = canonical_means[:, 1] > -0.4
            omega = 2.5
            theta = omega * (t_val * 4.0)
            orb_x = 0.8 * torch.cos(theta)
            orb_z = 0.8 * torch.sin(theta)
            dx = torch.zeros_like(canonical_means)
            dx[is_mover, 0] = orb_x[is_mover, 0] - canonical_means[is_mover, 0]
            dx[is_mover, 2] = orb_z[is_mover, 0] - canonical_means[is_mover, 2]
            zeros3 = torch.zeros_like(canonical_means)
            zeros4 = torch.zeros((n, 4), device=canonical_means.device)
            return dx, zeros3, zeros4

    net = MixedStaticAndCircularDeform(cfg.hexplane, cfg.deformation).to(device)
    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=4.0).to(device)
    pts = torch.zeros((64, 3), device=device)
    # Give static points and orbiting points distinct spatial clusters
    pts[:32, 1] = -0.8
    pts[32:, 0] = 0.8

    fc = forecaster.forecast(net, pts, t_norm=0.5, stride=1)
    # Stationary points [0..31] must be strictly gated out
    assert (fc.anchor_indices >= 32).all(), "Static points leaked past velocity magnitude gate!"
    assert fc.anchor_indices.numel() == 32

    # Curved arc rollout must stay bounded near orbit radius rather than shooting out tangentially
    radii = torch.hypot(fc.future_positions[:, :, 0], fc.future_positions[:, :, 2])
    assert radii.max().item() < 1.35, f"Curved trajectory overshot tangentially: max_r={radii.max().item()}"
    # Also verify pure stationary scene returns 0 anchors
    pts_static = torch.zeros((16, 3), device=device)
    fc_empty = forecaster.forecast(DeformationNetwork(cfg.hexplane, cfg.deformation).to(device), pts_static, t_norm=0.5)
    assert fc_empty.anchor_indices.numel() == 0


def test_trainer_4d_and_binary_export(tmp_path: Path) -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_kinematic_4d_dataset(
        width=320,
        height=180,
        num_train_views=24,
        num_test_views=4,
        num_timestamps=12,
        init_num_points=8000,
        device=device,
    )
    cfg.rasterizer.width = 320
    cfg.rasterizer.height = 180
    cfg.trainer.warmup_static_iters = 40

    store = GaussianStore(cfg.gaussian_store, device=device)
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    rast = GaussianRasterizer(cfg.rasterizer, cfg.hardware)
    trainer = Dynamic4DTrainer(cfg, store, deform_net, rast)

    metrics = trainer.train(dataset, iterations=320, verbose=False)
    assert metrics.peak_vram_gb < cfg.hardware.vram_ceiling_gb
    assert metrics.final_num_splats <= cfg.gaussian_store.max_splats
    assert metrics.test_psnr_db > 14.5
    assert metrics.test_ssim > 0.80

    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=4.0).to(device)
    splat_out = export_splat_file(
        tmp_path / "test.splat", store.means, store.scales, store.quats, store.opacities, store.sh0
    )
    assert splat_out.exists() and splat_out.stat().st_size == store.num_splats * 32

    c4d_out = export_c4d_replay(
        tmp_path / "test.c4d", store, deform_net, forecaster, num_keyframes=4, max_splats=2000
    )
    meta, opa_u8, rgb_u8, frames = load_c4d_replay(c4d_out)
    assert meta["num_frames"] == 4
    assert len(frames) == 4
    assert opa_u8.shape[0] == rgb_u8.shape[0]
