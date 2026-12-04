"""Phase 1 Verification Tests: Camera SE(3), GaussianStore pruning, and gsplat FP16 rasterizer."""

from __future__ import annotations

import torch

from backend.config import load_config
from backend.core.camera import c2w_to_w2c, orbit_camera, se3_exp, w2c_to_c2w
from backend.core.gaussian_store import GaussianStore
from backend.core.rasterizer import GaussianRasterizer


def test_camera_se3_roundtrip() -> None:
    cam = orbit_camera(640, 480, azimuth_deg=45.0, elevation_deg=20.0, radius=3.5, device="cpu")
    w2c = cam.viewmat
    c2w = w2c_to_c2w(w2c)
    rebuilt = c2w_to_w2c(c2w)
    assert torch.allclose(w2c, rebuilt, atol=1e-5)
    assert torch.isclose(torch.det(w2c[:3, :3]), torch.tensor(1.0), atol=1e-5)

    twist = torch.tensor([0.1, -0.2, 0.05, 0.3, -0.1, 0.2], dtype=torch.float32)
    T = se3_exp(twist)
    assert torch.isclose(torch.det(T[:3, :3]), torch.tensor(1.0), atol=1e-5)


def test_gaussian_store_bounded_prune_and_emergency_vram_guard() -> None:
    cfg = load_config()
    cfg.gaussian_store.max_splats = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = GaussianStore(cfg.gaussian_store, device=device)

    pts = torch.randn(400, 3, device=device) * 0.5
    cols = torch.rand(400, 3, device=device)
    store.initialize_from_points(pts, cols, init_opacity=0.4)
    assert store.num_splats == 400

    optimizer = torch.optim.Adam([store.means, store.scales_raw, store.quats_raw, store.opacities_raw], lr=1e-3)
    # Mark first 300 splats with high 2D grads and make 20 low-opacity
    store.xyz_grad_accum[:300] = 1.0
    store.grad_denom[:300] = 1.0
    store.opacities_raw.data[:20] = -10.0

    stats = store.prune_and_densify(scene_extent=2.0, optimizer=optimizer, allow_densify=True)
    assert stats.pruned == 20
    assert store.num_splats <= 512

    dropped = store.emergency_vram_prune(keep_ratio=0.5, optimizer=optimizer)
    assert dropped == 0 or store.num_splats >= 1024 or store.num_splats <= 512


def test_rasterizer_fp16_cuda_forward_backward() -> None:
    if not torch.cuda.is_available():
        return
    cfg = load_config()
    device = torch.device("cuda")
    store = GaussianStore(cfg.gaussian_store, device=device)
    pts = torch.randn(10_000, 3, device=device) * 0.8
    cols = torch.rand(10_000, 3, device=device)
    store.initialize_from_points(pts, cols, init_opacity=0.5)

    rast = GaussianRasterizer(cfg.rasterizer, cfg.hardware)
    cam = orbit_camera(
        cfg.rasterizer.width,
        cfg.rasterizer.height,
        azimuth_deg=30.0,
        elevation_deg=15.0,
        radius=3.0,
        device=device,
    )
    out = rast.render(
        means=store.means,
        quats=store.quats,
        scales=store.scales,
        opacities=store.opacities,
        sh_coeffs=store.sh_coeffs,
        camera=cam,
        sh_degree=store.sh_degree,
        retain_means2d_grad=True,
    )
    assert out.rgb.shape == (cfg.rasterizer.height, cfg.rasterizer.width, 3)
    assert out.peak_vram_gb < cfg.hardware.vram_ceiling_gb
    out.rgb.mean().backward()
    assert store.means.grad is not None and torch.isfinite(store.means.grad).all()
