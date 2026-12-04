"""Dynamic 4D Gaussian Splatting training loop with FP16 AMP & strict < 4.2 GB VRAM guard."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from typing import Callable

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from backend.config import EngineConfig
from backend.core.camera import Camera
from backend.core.gaussian_store import GaussianStore
from backend.core.rasterizer import GaussianRasterizer
from backend.models.deformation import DeformationNetwork
from backend.pipeline.scene_data import DynamicObservation, DynamicSceneDataset


@dataclass(frozen=True)
class TrainingMetrics:
    """Summary metrics produced by 4D dynamic training and held-out evaluation."""

    iterations: int
    final_num_splats: int
    train_time_sec: float
    peak_vram_gb: float
    avg_render_ms: float
    render_fps: float
    test_psnr_db: float
    test_ssim: float
    emergency_prunes: int


def _to_float_rgb(img: Tensor, device: torch.device) -> Float[Tensor, "H W 3"]:
    """Move CPU uint8 or float32 [H, W, 3] image to target device normalized in [0, 1]."""
    t = img.to(device, non_blocking=True)
    if t.dtype == torch.uint8:
        return t.float() / 255.0
    return t


def _gaussian_window(window_size: int, channels: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * 1.5**2))
    g = g / g.sum()
    win_2d = g[:, None] * g[None, :]
    return win_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compute_ssim(
    pred: Float[Tensor, "H W 3"],
    target: Float[Tensor, "H W 3"],
    window_size: int = 11,
) -> Float[Tensor, ""]:
    """Differentiable structural similarity index (SSIM) in [0, 1] computed in FP32."""
    with torch.amp.autocast("cuda", enabled=False):
        img1 = pred.permute(2, 0, 1).unsqueeze(0).float()
        img2 = target.permute(2, 0, 1).unsqueeze(0).float()
        c = img1.shape[1]
        win = _gaussian_window(window_size, c, img1.device, torch.float32)
        pad = window_size // 2

        mu1 = F.conv2d(img1, win, padding=pad, groups=c)
        mu2 = F.conv2d(img2, win, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        sigma1_sq = (F.conv2d(img1 * img1, win, padding=pad, groups=c) - mu1_sq).clamp_min(0.0)
        sigma2_sq = (F.conv2d(img2 * img2, win, padding=pad, groups=c) - mu2_sq).clamp_min(0.0)
        sigma12 = F.conv2d(img1 * img2, win, padding=pad, groups=c) - mu1_mu2

        c1, c2 = 0.01**2, 0.03**2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        return (num / den.clamp_min(1e-8)).mean()


def compute_psnr(pred: Float[Tensor, "H W 3"], target: Float[Tensor, "H W 3"]) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB)."""
    mse = F.mse_loss(pred.float(), target.float()).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def compute_coarse_to_fine_scale(step: int, total_iters: int, enabled: bool = True) -> float:
    """Return resolution multiplier: 0.50x (0-25%), 0.75x (25-55%), 1.00x (55-100%)."""
    if not enabled or total_iters <= 0:
        return 1.0
    frac = step / float(total_iters)
    if frac <= 0.25:
        return 0.50
    if frac <= 0.55:
        return 0.75
    return 1.0


def scale_camera_and_image(
    camera: Camera,
    gt_img: Float[Tensor, "H W 3"],
    res_scale: float,
) -> tuple[Camera, Float[Tensor, "Hs Ws 3"]]:
    """Scale camera intrinsics/dimensions and area-downsample target RGB image cleanly."""
    if res_scale >= 0.999:
        return camera, gt_img
    w_scaled = max(32, int(round(camera.width * res_scale)))
    h_scaled = max(32, int(round(camera.height * res_scale)))
    if w_scaled == camera.width and h_scaled == camera.height:
        return camera, gt_img
    sx = w_scaled / max(1, camera.width)
    sy = h_scaled / max(1, camera.height)
    scaled_cam = Camera(
        width=w_scaled,
        height=h_scaled,
        fx=camera.fx * sx,
        fy=camera.fy * sy,
        cx=camera.cx * sx,
        cy=camera.cy * sy,
        viewmat=camera.viewmat,
        timestamp=camera.timestamp,
    )
    img_bchw = gt_img.permute(2, 0, 1).unsqueeze(0).float()
    down = F.interpolate(img_bchw, size=(h_scaled, w_scaled), mode="area")
    return scaled_cam, down.squeeze(0).permute(1, 2, 0).contiguous()


def compute_opacity_entropy_loss(opacities: Float[Tensor, "N"]) -> Float[Tensor, ""]:
    """Binary opacity entropy pushing semi-transparent floaters toward 0 or 1."""
    if opacities.numel() == 0:
        return torch.zeros((), device=opacities.device, dtype=torch.float32)
    p = opacities.float().clamp(1e-5, 1.0 - 1e-5)
    return -(p * torch.log(p) + (1.0 - p) * torch.log1p(-p)).mean()


class Dynamic4DTrainer:
    """End-to-end 4D Gaussian + HexPlane + Deformation trainer bounded for RTX 4050 6GB."""

    def __init__(
        self,
        cfg: EngineConfig,
        store: GaussianStore,
        deform_net: DeformationNetwork,
        rasterizer: GaussianRasterizer,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.deform_net = deform_net
        self.rasterizer = rasterizer
        self.device = torch.device(cfg.hardware.device)
        self.dynamic_mask: Tensor | None = None

    def _build_optimizer(self) -> torch.optim.Adam:
        tc = self.cfg.trainer
        use_fused = bool(self.device.type == "cuda" and tc.use_fused_adam)
        return torch.optim.Adam(
            [
                {"params": [self.store.means], "lr": tc.lr_means, "name": "means"},
                {"params": [self.store.scales_raw], "lr": tc.lr_scales, "name": "scales_raw"},
                {"params": [self.store.quats_raw], "lr": tc.lr_quats, "name": "quats_raw"},
                {"params": [self.store.opacities_raw], "lr": tc.lr_opacities, "name": "opacities_raw"},
                {"params": [self.store.sh0], "lr": tc.lr_sh0, "name": "sh0"},
                {"params": [self.store.shN], "lr": tc.lr_shN, "name": "shN"},
                {"params": self.deform_net.hexplane_parameters(), "lr": tc.lr_hexplane, "name": "hexplane"},
                {"params": self.deform_net.mlp_parameters(), "lr": tc.lr_deformation, "name": "deform_mlp"},
            ],
            lr=0.0,
            eps=1e-15,
            fused=use_fused,
        )

    @torch.no_grad()
    def compute_dynamic_mask(
        self,
        motion_threshold: float | None = None,
        min_dynamic_ratio: float | None = None,
    ) -> Tensor:
        """Probe 4 timestamps to partition dynamic splats from static background."""
        n = self.store.num_splats
        if n == 0:
            self.dynamic_mask = torch.zeros((0,), dtype=torch.bool, device=self.device)
            return self.dynamic_mask

        tc = self.cfg.trainer
        thresh = tc.motion_threshold if motion_threshold is None else motion_threshold
        min_ratio = tc.min_dynamic_ratio if min_dynamic_ratio is None else min_dynamic_ratio
        is_cuda = self.device.type == "cuda"

        with torch.amp.autocast(
            device_type="cuda" if is_cuda else "cpu",
            dtype=torch.bfloat16,
            enabled=bool(is_cuda and tc.use_bf16),
        ):
            probes = [
                self.deform_net.predict_deltas(self.store.means, tp)[0].float()
                for tp in (0.0, 0.33, 0.67, 1.0)
            ]
        stack_d = torch.stack(probes, dim=0)
        disp_span = (stack_d.max(dim=0).values - stack_d.min(dim=0).values).norm(dim=-1)
        disp_peak = stack_d.norm(dim=-1).max(dim=0).values
        max_disp = torch.maximum(disp_span, disp_peak)

        mask = max_disp > thresh
        min_keep = min(n, max(1, int(math.ceil(n * min_ratio))))
        if int(mask.sum().item()) < min_keep:
            top_idx = torch.topk(max_disp, k=min_keep).indices
            mask = torch.zeros((n,), dtype=torch.bool, device=self.device)
            mask[top_idx] = True

        self.dynamic_mask = mask
        return mask

    def _deform_gaussians(
        self,
        timestamp: float,
        dynamic_mask: Tensor | None,
        use_bf16: bool,
    ) -> tuple[Float[Tensor, "N 3"], Float[Tensor, "N 3"], Float[Tensor, "N 4"], Float[Tensor, ""]]:
        """Run HexPlane+MLP (only on dynamic splats when masked) under bf16 and return float32 state."""
        is_cuda = self.device.type == "cuda"
        dt_probe = 0.02
        t_probe = min(1.0, timestamp + dt_probe)
        min_s = self.cfg.gaussian_store.min_world_scale
        max_s = self.cfg.gaussian_store.max_world_scale

        if dynamic_mask is not None and not bool(dynamic_mask.all()):
            dyn_idx = torch.nonzero(dynamic_mask, as_tuple=False).squeeze(-1)
            if dyn_idx.numel() == 0:
                return (
                    self.store.means.float(),
                    self.store.scales.float(),
                    self.store.quats.float(),
                    torch.zeros((), device=self.device, dtype=torch.float32),
                )
            with torch.amp.autocast(
                device_type="cuda" if is_cuda else "cpu",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                dyn_state = self.deform_net(
                    self.store.means[dyn_idx],
                    self.store.scales_raw[dyn_idx],
                    self.store.quats[dyn_idx],
                    timestamp,
                    min_scale=min_s,
                    max_scale=max_s,
                )
                d_pos_next, _, _ = self.deform_net.predict_deltas(self.store.means[dyn_idx], t_probe)

            means = self.store.means.float().index_copy(0, dyn_idx, dyn_state.means.float())
            scales = self.store.scales.float().index_copy(0, dyn_idx, dyn_state.scales.float())
            quats = self.store.quats.float().index_copy(0, dyn_idx, dyn_state.quats.float())
            vel_reg = ((d_pos_next.float() - dyn_state.delta_means.float()) / dt_probe).pow(2).mean() * 0.01
            return means, scales, quats, vel_reg

        with torch.amp.autocast(
            device_type="cuda" if is_cuda else "cpu",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            state = self.deform_net(
                self.store.means,
                self.store.scales_raw,
                self.store.quats,
                timestamp,
                min_scale=min_s,
                max_scale=max_s,
            )
            d_pos_next, _, _ = self.deform_net.predict_deltas(self.store.means, t_probe)

        means = state.means.float()
        scales = state.scales.float()
        quats = state.quats.float()
        vel_reg = ((d_pos_next.float() - state.delta_means.float()) / dt_probe).pow(2).mean() * 0.01
        return means, scales, quats, vel_reg

    def _set_aabb_from_store(self) -> None:
        with torch.no_grad():
            pts = self.store.means
            pad = 0.6
            self.deform_net.hexplane.set_spatial_aabb(pts.min(dim=0).values - pad, pts.max(dim=0).values + pad)

    def train(
        self,
        dataset: DynamicSceneDataset,
        iterations: int | None = None,
        verbose: bool = True,
        progress_callback: Callable[[int, int], None] | None = None,
        progressive_t: bool = False,
    ) -> TrainingMetrics:
        """Run joint canonical + 4D HexPlane optimization with live VRAM enforcement."""
        torch.manual_seed(self.cfg.seed)
        random.seed(self.cfg.seed)

        self.store.initialize_from_points(dataset.init_points, dataset.init_colors, init_opacity=0.35)
        self._set_aabb_from_store()

        total_iters = iterations if iterations is not None else self.cfg.trainer.iterations
        optimizer = self._build_optimizer()
        is_cuda = self.device.type == "cuda"
        tc = self.cfg.trainer
        use_bf16 = bool(is_cuda and tc.use_bf16)
        # GradScaler is disabled under bf16 (dynamic range matches float32) and used only for fp16 fallback
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=bool(is_cuda and self.cfg.hardware.mixed_precision and not use_bf16),
        )
        self.dynamic_mask = None
        probe_iter = max(300, int(0.20 * total_iters))
        refresh_iter = self.cfg.gaussian_store.densify_until_iter + 1

        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        obs_pool: list[DynamicObservation] = dataset.train_obs
        static_pool = [o for o in obs_pool if o.timestamp <= 0.15] or obs_pool

        t_start = time.perf_counter()
        render_ms_accum = 0.0
        emergency_prunes = 0
        global_peak_vram = 0.0

        for step in range(1, total_iters + 1):
            is_warmup = step <= self.cfg.trainer.warmup_static_iters
            if is_warmup:
                obs = random.choice(static_pool)
            elif progressive_t:
                prog_end = max(self.cfg.trainer.warmup_static_iters + 1, int(0.78 * total_iters))
                if step <= prog_end:
                    prog_frac = (step - self.cfg.trainer.warmup_static_iters) / max(
                        1, prog_end - self.cfg.trainer.warmup_static_iters
                    )
                    t_cap = min(1.0, 0.08 + 0.92 * prog_frac)
                    frontier = [o for o in obs_pool if (t_cap - 0.12) <= o.timestamp <= t_cap + 1e-4]
                    sub_pool = [o for o in obs_pool if o.timestamp <= t_cap + 1e-4] or obs_pool
                    obs = random.choice(frontier if (frontier and random.random() < 0.75) else sub_pool)
                else:
                    obs = random.choice(obs_pool)
            else:
                obs = random.choice(obs_pool)
            gt_img = _to_float_rgb(obs.image, self.device)
            res_scale = compute_coarse_to_fine_scale(step, total_iters, enabled=tc.coarse_to_fine)
            train_cam, train_gt = scale_camera_and_image(obs.camera, gt_img, res_scale)

            if tc.static_dynamic_masking and step in (probe_iter, refresh_iter):
                self.compute_dynamic_mask()
            if self.dynamic_mask is not None and self.dynamic_mask.shape[0] != self.store.num_splats:
                self.compute_dynamic_mask()

            optimizer.zero_grad(set_to_none=True)

            if is_warmup:
                means = self.store.means.float()
                scales = self.store.scales.float()
                quats = self.store.quats.float()
                vel_reg = torch.zeros((), device=self.device)
            else:
                means, scales, quats, vel_reg = self._deform_gaussians(
                    obs.timestamp,
                    dynamic_mask=self.dynamic_mask if tc.static_dynamic_masking else None,
                    use_bf16=use_bf16,
                )

            with torch.amp.autocast(
                device_type="cuda" if is_cuda else "cpu",
                dtype=self.cfg.hardware.torch_dtype,
                enabled=is_cuda and self.cfg.hardware.mixed_precision,
            ):
                out = self.rasterizer.render(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=self.store.opacities,
                    sh_coeffs=self.store.sh_coeffs,
                    camera=train_cam,
                    sh_degree=self.store.sh_degree,
                    retain_means2d_grad=(step <= self.cfg.gaussian_store.densify_until_iter),
                )
                l1_loss = F.l1_loss(out.rgb, train_gt)
                ssim_val = compute_ssim(out.rgb, train_gt)
                loss = (1.0 - tc.ssim_weight) * l1_loss + tc.ssim_weight * (1.0 - ssim_val)
                if tc.lambda_opacity_entropy > 0.0:
                    loss = loss + tc.lambda_opacity_entropy * compute_opacity_entropy_loss(self.store.opacities)
                if not is_warmup:
                    loss = (
                        loss
                        + tc.temporal_tv_weight * self.deform_net.hexplane.temporal_tv_loss()
                        + tc.velocity_smooth_weight * vel_reg
                    )

            scaler.scale(loss).backward()

            # Accumulate 2D screen-space gradient norms for adaptive densification
            if (
                step <= self.cfg.gaussian_store.densify_until_iter
                and "means2d" in out.info
                and out.info["means2d"].grad is not None
            ):
                self.store.record_2d_stats(
                    out.info["means2d"].grad,
                    out.info["radii"],
                    gaussian_ids=out.info.get("gaussian_ids"),
                )

            scaler.step(optimizer)
            scaler.update()

            render_ms_accum += out.latency_ms
            if is_cuda:
                cur_alloc = torch.cuda.memory_allocated(self.device) / (1024.0**3)
                cur_peak = torch.cuda.max_memory_allocated(self.device) / (1024.0**3)
                global_peak_vram = max(global_peak_vram, cur_peak)
                if cur_alloc > self.cfg.hardware.vram_emergency_prune_gb:
                    dropped = self.store.emergency_vram_prune(keep_ratio=0.80, optimizer=optimizer)
                    if dropped > 0:
                        emergency_prunes += 1
                        if verbose:
                            print(
                                f"[VRAM GUARD iter={step}] alloc={cur_alloc:.3f} GB -> "
                                f"emergency pruned {dropped} splats (remaining={self.store.num_splats})"
                            )

            # Bounded adaptive densification and pruning
            gs_cfg = self.cfg.gaussian_store
            prev_num_splats = self.store.num_splats
            if step >= gs_cfg.densify_from_iter and step % gs_cfg.prune_interval == 0:
                allow_densify = step <= gs_cfg.densify_until_iter
                self.store.prune_and_densify(
                    scene_extent=dataset.scene_extent,
                    optimizer=optimizer,
                    allow_densify=allow_densify,
                )

            if (
                tc.scale_clamp_interval > 0
                and step >= gs_cfg.densify_from_iter
                and step <= gs_cfg.densify_until_iter
                and step % tc.scale_clamp_interval == 0
            ):
                self.store.shrink_and_clamp_scales(shrink_factor=tc.scale_shrink_factor)

            if self.dynamic_mask is not None and self.store.num_splats != prev_num_splats:
                self.compute_dynamic_mask()

            if step % gs_cfg.opacity_reset_interval == 0 and step < total_iters:
                self.store.reset_opacities(max_opacity=0.05)

            if verbose and (step % self.cfg.trainer.log_interval == 0 or step == total_iters):
                print(
                    f"[iter {step:>4d}/{total_iters}] loss={loss.item():.4f} | "
                    f"splats={self.store.num_splats:>6d} | "
                    f"render={out.latency_ms:.2f}ms | peak_vram={global_peak_vram:.3f}GB"
                )
            if progress_callback is not None and (step % 25 == 0 or step == total_iters):
                progress_callback(step, total_iters)

        train_time_sec = time.perf_counter() - t_start
        avg_render_ms = render_ms_accum / max(1, total_iters)
        test_psnr, test_ssim, eval_ms = self.evaluate(dataset.test_obs)
        final_render_ms = eval_ms if eval_ms > 0.0 else avg_render_ms

        return TrainingMetrics(
            iterations=total_iters,
            final_num_splats=self.store.num_splats,
            train_time_sec=train_time_sec,
            peak_vram_gb=global_peak_vram,
            avg_render_ms=final_render_ms,
            render_fps=1000.0 / max(final_render_ms, 1e-3),
            test_psnr_db=test_psnr,
            test_ssim=test_ssim,
            emergency_prunes=emergency_prunes,
        )

    @torch.no_grad()
    def evaluate(self, test_obs: list[DynamicObservation]) -> tuple[float, float, float]:
        """Evaluate PSNR, SSIM, and render latency on held-out views and timestamps."""
        if not test_obs:
            return 0.0, 0.0, 0.0

        psnrs: list[float] = []
        ssims: list[float] = []
        latencies: list[float] = []
        for obs in test_obs:
            state = self.deform_net(
                self.store.means,
                self.store.scales_raw,
                self.store.quats,
                obs.timestamp,
                min_scale=self.cfg.gaussian_store.min_world_scale,
                max_scale=self.cfg.gaussian_store.max_world_scale,
            )
            out = self.rasterizer.render(
                means=state.means,
                quats=state.quats,
                scales=state.scales,
                opacities=self.store.opacities,
                sh_coeffs=self.store.sh_coeffs,
                camera=obs.camera,
                sh_degree=self.store.sh_degree,
            )
            gt = _to_float_rgb(obs.image, self.device)
            psnrs.append(compute_psnr(out.rgb, gt))
            ssims.append(float(compute_ssim(out.rgb, gt).item()))
            latencies.append(out.latency_ms)

        return (
            sum(psnrs) / len(psnrs),
            sum(ssims) / len(ssims),
            sum(latencies) / len(latencies),
        )
