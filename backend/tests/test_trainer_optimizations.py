"""Fast unit tests for CUDA bf16, Fused Adam, coarse-to-fine, static/dynamic masking, entropy & scale clamping."""

from __future__ import annotations

import torch

from backend.config import load_config
from backend.core.camera import orbit_camera
from backend.core.gaussian_store import GaussianStore
from backend.core.rasterizer import GaussianRasterizer
from backend.models.deformation import DeformationNetwork
from backend.pipeline.scene_data import build_kinematic_4d_dataset
from backend.pipeline.trainer_4d import (
    Dynamic4DTrainer,
    compute_coarse_to_fine_scale,
    compute_opacity_entropy_loss,
    scale_camera_and_image,
)


def test_bf16_autocast_fused_adam_and_float32_raster_inputs() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_kinematic_4d_dataset(
        width=160,
        height=96,
        num_train_views=4,
        num_test_views=2,
        num_timestamps=4,
        init_num_points=400,
        device=device,
    )
    cfg.rasterizer.width = 160
    cfg.rasterizer.height = 96
    cfg.trainer.warmup_static_iters = 2
    cfg.trainer.use_bf16 = True
    cfg.trainer.use_fused_adam = True

    store = GaussianStore(cfg.gaussian_store, device=device)
    store.initialize_from_points(dataset.init_points, dataset.init_colors, init_opacity=0.45)
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    rast = GaussianRasterizer(cfg.rasterizer, cfg.hardware)

    seen_dtypes: list[tuple[torch.dtype, torch.dtype, torch.dtype]] = []
    orig_render = rast.render

    def _spy_render(*, means, quats, scales, **kwargs):
        seen_dtypes.append((means.dtype, scales.dtype, quats.dtype))
        return orig_render(means=means, quats=quats, scales=scales, **kwargs)

    rast.render = _spy_render  # type: ignore[method-assign]
    trainer = Dynamic4DTrainer(cfg, store, deform_net, rast)

    opt = trainer._build_optimizer()
    assert opt.defaults.get("fused", False) is (device.type == "cuda")

    metrics = trainer.train(dataset, iterations=12, verbose=False)
    assert metrics.iterations == 12
    assert seen_dtypes and all(d == (torch.float32, torch.float32, torch.float32) for d in seen_dtypes)
    # Verify finite gradients reached both canonical parameters and deformation network
    assert torch.isfinite(store.means).all() and torch.isfinite(store.opacities_raw).all()
    for p in deform_net.parameters():
        assert torch.isfinite(p).all()


def test_coarse_to_fine_resolution_schedule_and_eval_full_res() -> None:
    assert compute_coarse_to_fine_scale(1, 100, enabled=True) == 0.50
    assert compute_coarse_to_fine_scale(25, 100, enabled=True) == 0.50
    assert compute_coarse_to_fine_scale(26, 100, enabled=True) == 0.75
    assert compute_coarse_to_fine_scale(55, 100, enabled=True) == 0.75
    assert compute_coarse_to_fine_scale(56, 100, enabled=True) == 1.0
    assert compute_coarse_to_fine_scale(100, 100, enabled=True) == 1.0
    assert compute_coarse_to_fine_scale(10, 100, enabled=False) == 1.0

    cam = orbit_camera(320, 180, azimuth_deg=20.0, elevation_deg=15.0, radius=2.5, device="cpu")
    img = torch.rand((180, 320, 3), dtype=torch.float32)

    cam_half, img_half = scale_camera_and_image(cam, img, 0.50)
    assert (cam_half.width, cam_half.height) == (160, 90)
    assert tuple(img_half.shape) == (90, 160, 3)
    assert abs(cam_half.fx - cam.fx * 0.50) < 1e-3
    assert abs(cam_half.cx - 80.0) < 1e-3

    cam_3q, img_3q = scale_camera_and_image(cam, img, 0.75)
    assert (cam_3q.width, cam_3q.height) == (240, 135)
    assert tuple(img_3q.shape) == (135, 240, 3)
    assert abs(cam_3q.fy - cam.fy * 0.75) < 1e-3

    # Verify trainer uses 0.50 -> 0.75 -> 1.00 in train and keeps 1.00x in evaluate()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_kinematic_4d_dataset(
        width=160,
        height=96,
        num_train_views=4,
        num_test_views=2,
        num_timestamps=4,
        init_num_points=300,
        device=device,
    )
    cfg.rasterizer.width = 160
    cfg.rasterizer.height = 96
    cfg.trainer.warmup_static_iters = 2
    cfg.trainer.coarse_to_fine = True

    store = GaussianStore(cfg.gaussian_store, device=device)
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    rast = GaussianRasterizer(cfg.rasterizer, cfg.hardware)

    rendered_sizes: list[tuple[int, int]] = []
    orig_render = rast.render

    def _track_sizes(*, camera, **kwargs):
        rendered_sizes.append((camera.width, camera.height))
        return orig_render(camera=camera, **kwargs)

    rast.render = _track_sizes  # type: ignore[method-assign]
    trainer = Dynamic4DTrainer(cfg, store, deform_net, rast)
    trainer.train(dataset, iterations=20, verbose=False)

    # First 5 iters (<=25%) at 0.50x = (80, 48); mid (25-55%) at 0.75x = (120, 72); last + 2 eval at (160, 96)
    assert rendered_sizes[0] == (80, 48)
    assert (120, 72) in rendered_sizes[5:11]
    assert rendered_sizes[-1] == (160, 96)
    assert rendered_sizes[-2] == (160, 96)


def test_static_dynamic_masking_and_prune_shape_safety() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = GaussianStore(cfg.gaussian_store, device=device)
    pts = torch.zeros((200, 3), device=device)
    pts[:160, 1] = -0.8
    pts[160:, 1] = 0.4
    store.initialize_from_points(pts, torch.rand((200, 3), device=device), init_opacity=0.5)

    class SpySelectiveDeform(DeformationNetwork):
        def __init__(self, hex_cfg, def_cfg):
            super().__init__(hex_cfg, def_cfg)
            self.forward_batch_sizes: list[int] = []

        def predict_deltas(self, canonical_means, t):
            n = canonical_means.shape[0]
            if isinstance(t, (float, int)):
                t_val = torch.full((n, 1), float(t), device=canonical_means.device, dtype=canonical_means.dtype)
            else:
                t_val = t.view(n, 1).to(device=canonical_means.device, dtype=canonical_means.dtype)
            is_dyn = (canonical_means[:, 1] > 0.0).float().unsqueeze(-1)
            d_pos = torch.cat([t_val * 0.5 * is_dyn, torch.zeros_like(t_val), torch.zeros_like(t_val)], dim=-1)
            zeros3 = torch.zeros_like(canonical_means)
            zeros4 = torch.zeros((n, 4), device=canonical_means.device, dtype=canonical_means.dtype)
            return d_pos, zeros3, zeros4

        def forward(self, canonical_means, canonical_scales_raw, canonical_quats, t, min_scale=0.0005, max_scale=0.35):
            self.forward_batch_sizes.append(int(canonical_means.shape[0]))
            return super().forward(canonical_means, canonical_scales_raw, canonical_quats, t, min_scale, max_scale)

    deform_net = SpySelectiveDeform(cfg.hexplane, cfg.deformation).to(device)
    rast = GaussianRasterizer(cfg.rasterizer, cfg.hardware)
    trainer = Dynamic4DTrainer(cfg, store, deform_net, rast)

    # First 160 splats have 0 motion, last 40 splats move by 0.5 > 0.004 -> exactly 40 (20% >= 15% floor) active
    mask = trainer.compute_dynamic_mask(motion_threshold=0.004, min_dynamic_ratio=0.15)
    assert mask.shape == (200,)
    assert int(mask.sum().item()) == 40
    assert bool(mask[160:].all()) and not bool(mask[:160].any())

    means, scales, quats, vel_reg = trainer._deform_gaussians(0.5, dynamic_mask=mask, use_bf16=False)
    assert deform_net.forward_batch_sizes == [40]
    assert means.shape == (200, 3) and scales.shape == (200, 3) and quats.shape == (200, 4)
    assert torch.allclose(means[:160], store.means[:160])
    assert torch.allclose(means[160:, 0], store.means[160:, 0] + 0.25, atol=1e-5)
    assert vel_reg.item() > 0.0

    # Verify 15% safety floor when all splats are stationary
    pts_static = torch.zeros((100, 3), device=device)
    store.initialize_from_points(pts_static, torch.rand((100, 3), device=device), init_opacity=0.5)
    floor_mask = trainer.compute_dynamic_mask(motion_threshold=0.004, min_dynamic_ratio=0.15)
    assert int(floor_mask.sum().item()) == 15

    # Verify prune_and_densify size change stays safe when recomputing dynamic_mask
    store.opacities_raw.data[:20] = -10.0
    stats = store.prune_and_densify(scene_extent=2.0, optimizer=None, allow_densify=False)
    assert stats.pruned == 20 and store.num_splats == 80
    recomputed = trainer.compute_dynamic_mask()
    assert recomputed.shape == (80,) and int(recomputed.sum().item()) == 12


def test_opacity_entropy_and_scale_shrink_clamp() -> None:
    p_mid = torch.full((16,), 0.5)
    p_sharp = torch.cat([torch.full((8,), 0.02), torch.full((8,), 0.98)])
    assert compute_opacity_entropy_loss(p_mid) > compute_opacity_entropy_loss(p_sharp)

    cfg = load_config()
    cfg.gaussian_store.max_world_scale = 0.08
    cfg.gaussian_store.min_world_scale = 0.001
    store = GaussianStore(cfg.gaussian_store, device="cpu")
    store.initialize_from_points(torch.randn((64, 3)), torch.rand((64, 3)), init_opacity=0.5)
    with torch.no_grad():
        store.scales_raw.data[:10] = float(torch.log(torch.tensor(0.20)))  # oversized > 0.08
        store.scales_raw.data[10:20] = float(torch.log(torch.tensor(0.07)))  # > 0.70 * 0.08 = 0.056
        store.scales_raw.data[20:] = float(torch.log(torch.tensor(0.02)))  # small, unaffected

    affected = store.shrink_and_clamp_scales(shrink_factor=0.90, trigger_ratio=0.70)
    assert affected == 20
    assert float(store.scales.max().item()) <= cfg.gaussian_store.max_world_scale + 1e-6
    assert float(store.scales[10:20].max().item()) < 0.068
