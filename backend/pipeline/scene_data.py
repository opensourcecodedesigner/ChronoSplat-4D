"""Dynamic 4D multi-view dataset loaders (D-NeRF JSON + analytical multi-body kinematic simulator)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from PIL import Image
from torch import Tensor

from backend.core.camera import Camera, c2w_to_w2c, make_intrinsics, orbit_camera


@dataclass(frozen=True)
class DynamicObservation:
    """Single calibrated multi-view RGB observation (float32 [0,1] or uint8 [0,255]) at t in [0, 1]."""

    camera: Camera
    image: Tensor
    timestamp: float


@dataclass(frozen=True)
class DynamicSceneDataset:
    """Train/test split of calibrated dynamic observations and initial sparse points."""

    train_obs: list[DynamicObservation]
    test_obs: list[DynamicObservation]
    init_points: Float[Tensor, "N 3"]
    init_colors: Float[Tensor, "N 3"]
    scene_extent: float


def _sample_kinematic_bodies(
    t: float,
    device: torch.device,
    samples_per_body: int = 9000,
) -> tuple[Float[Tensor, "M 3"], Float[Tensor, "M 3"]]:
    """Evaluate exact 3D surface points & albedo colors of a multi-body 4D kinematic scene at time t.

    Contains four distinct physical motion regimes:
      1. Static calibrated checkerboard pedestal (ground reference)
      2. Precessing gyroscope ring (coupled rigid rotation + nutation)
      3. Harmonic damped pendulum bob (nonlinear oscillatory arc)
      4. Deforming elastic breathing sphere (non-rigid anisotropic stretch)
    """
    gen = torch.Generator(device=device).manual_seed(1337)
    pts_list: list[Tensor] = []
    cols_list: list[Tensor] = []

    # 1. Static pedestal disc (y = -0.75)
    n_floor = samples_per_body
    r = torch.sqrt(torch.rand(n_floor, device=device, generator=gen)) * 1.45
    theta = torch.rand(n_floor, device=device, generator=gen) * (2.0 * math.pi)
    fx = r * torch.cos(theta)
    fz = r * torch.sin(theta)
    fy = torch.full_like(fx, -0.75)
    floor_pts = torch.stack([fx, fy, fz], dim=-1)
    checker = (((fx * 2.5).floor() + (fz * 2.5).floor()) % 2 == 0).float()
    floor_cols = torch.stack(
        [0.18 + 0.16 * checker, 0.22 + 0.16 * checker, 0.28 + 0.18 * checker],
        dim=-1,
    )
    pts_list.append(floor_pts)
    cols_list.append(floor_cols)

    # 2. Precessing torus gyroscope ring
    n_torus = samples_per_body
    u = torch.rand(n_torus, device=device, generator=gen) * (2.0 * math.pi)
    v = torch.rand(n_torus, device=device, generator=gen) * (2.0 * math.pi)
    R_maj, r_min = 0.62, 0.12
    tx = (R_maj + r_min * torch.cos(v)) * torch.cos(u)
    ty = r_min * torch.sin(v)
    tz = (R_maj + r_min * torch.cos(v)) * torch.sin(u)
    torus = torch.stack([tx, ty, tz], dim=-1)

    ang_y = 2.0 * math.pi * t
    ang_x = 0.45 * math.sin(2.0 * math.pi * t)
    cy, sy = math.cos(ang_y), math.sin(ang_y)
    cx, sx = math.cos(ang_x), math.sin(ang_x)
    Ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=device)
    Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], device=device)
    torus_world = (torus @ Rx.T) @ Ry.T + torch.tensor([0.0, 0.05, 0.0], device=device)
    torus_cols = torch.stack(
        [
            0.90 - 0.35 * torch.cos(u),
            0.35 + 0.40 * torch.sin(u).abs(),
            0.25 + 0.55 * (0.5 + 0.5 * torch.sin(v)),
        ],
        dim=-1,
    ).clamp(0.05, 0.98)
    pts_list.append(torus_world)
    cols_list.append(torus_cols)

    # 3. Harmonic oscillating pendulum sphere
    n_pend = samples_per_body // 2
    phi = torch.acos(1.0 - 2.0 * torch.rand(n_pend, device=device, generator=gen))
    lam = torch.rand(n_pend, device=device, generator=gen) * (2.0 * math.pi)
    rad = 0.22
    sx_l = rad * torch.sin(phi) * torch.cos(lam)
    sy_l = rad * torch.sin(phi) * torch.sin(lam)
    sz_l = rad * torch.cos(phi)
    sphere = torch.stack([sx_l, sy_l, sz_l], dim=-1)

    pend_angle = 0.85 * math.sin(2.0 * math.pi * t)
    pivot = torch.tensor([0.0, 0.95, 0.0], device=device)
    arm_len = 0.90
    bob_center = pivot + torch.tensor(
        [arm_len * math.sin(pend_angle), -arm_len * math.cos(pend_angle), 0.25 * math.cos(2.0 * math.pi * t)],
        device=device,
    )
    pend_cols = torch.stack(
        [
            0.15 + 0.15 * torch.cos(lam),
            0.78 + 0.18 * torch.sin(phi),
            0.88 - 0.20 * torch.cos(phi),
        ],
        dim=-1,
    ).clamp(0.05, 0.98)
    pts_list.append(sphere + bob_center)
    cols_list.append(pend_cols)

    # 4. Deforming elastic satellite orbiting along a figure-8 path
    n_sat = samples_per_body // 2
    phi2 = torch.acos(1.0 - 2.0 * torch.rand(n_sat, device=device, generator=gen))
    lam2 = torch.rand(n_sat, device=device, generator=gen) * (2.0 * math.pi)
    stretch_x = 1.0 + 0.35 * math.sin(4.0 * math.pi * t)
    stretch_y = 1.0 / math.sqrt(stretch_x)
    sat = torch.stack(
        [
            0.18 * stretch_x * torch.sin(phi2) * torch.cos(lam2),
            0.18 * stretch_y * torch.sin(phi2) * torch.sin(lam2),
            0.18 * stretch_y * torch.cos(phi2),
        ],
        dim=-1,
    )
    sat_center = torch.tensor(
        [
            0.78 * math.cos(2.0 * math.pi * t),
            0.30 + 0.22 * math.sin(4.0 * math.pi * t),
            -0.55 * math.sin(2.0 * math.pi * t),
        ],
        device=device,
    )
    sat_cols = torch.stack(
        [
            0.95 - 0.15 * torch.cos(phi2),
            0.65 + 0.25 * torch.sin(lam2),
            0.15 + 0.20 * torch.cos(lam2).abs(),
        ],
        dim=-1,
    ).clamp(0.05, 0.98)
    pts_list.append(sat + sat_center)
    cols_list.append(sat_cols)

    return torch.cat(pts_list, dim=0), torch.cat(cols_list, dim=0)


@torch.no_grad()
def _render_ground_truth_view(
    pts: Float[Tensor, "M 3"],
    cols: Float[Tensor, "M 3"],
    camera: Camera,
    background: tuple[float, float, float] = (0.04, 0.05, 0.08),
) -> Float[Tensor, "H W 3"]:
    """Render an occlusion-aware surface splat image using gsplat as ground-truth sensor."""
    from gsplat import rasterization

    device = pts.device
    n = pts.shape[0]
    quats = torch.zeros((n, 4), device=device, dtype=torch.float32)
    quats[:, 0] = 1.0
    scales = torch.full((n, 3), 0.018, device=device, dtype=torch.float32)
    opacities = torch.full((n,), 0.98, device=device, dtype=torch.float32)
    bg = torch.tensor([list(background)], device=device, dtype=torch.float32)

    cam = camera.to(device)
    rgb, alpha, _ = rasterization(
        means=pts,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=cols,
        viewmats=cam.viewmat.unsqueeze(0),
        Ks=cam.K.unsqueeze(0),
        width=cam.width,
        height=cam.height,
        sh_degree=None,
        packed=True,
        backgrounds=None,
    )
    rgb_out = rgb[0] + (1.0 - alpha[0]) * bg.view(1, 1, 3)
    return rgb_out.clamp(0.0, 1.0)


def build_kinematic_4d_dataset(
    width: int = 960,
    height: int = 540,
    num_train_views: int = 24,
    num_test_views: int = 6,
    num_timestamps: int = 16,
    init_num_points: int = 18_000,
    background: tuple[float, float, float] = (0.04, 0.05, 0.08),
    device: torch.device | str = "cuda",
) -> DynamicSceneDataset:
    """Create a calibrated multi-view 4D benchmark dataset with held-out views & times."""
    dev = torch.device(device)
    train_obs: list[DynamicObservation] = []
    test_obs: list[DynamicObservation] = []

    # Pre-sample surface geometry at discrete timestamps and render calibrated cameras
    t_grid = [i / max(1, num_timestamps - 1) for i in range(num_timestamps)]
    for ti, t in enumerate(t_grid):
        pts, cols = _sample_kinematic_bodies(t, dev, samples_per_body=8000)

        # Pick 2-3 views per timestamp for memory-compact multi-view coverage
        views_per_t = max(2, math.ceil(num_train_views / num_timestamps) + 1)
        for vi in range(views_per_t):
            az = ((ti * 47 + vi * 123) % 360) * 1.0
            el = 14.0 + ((ti + vi) % 4) * 9.0
            cam = orbit_camera(
                width=width,
                height=height,
                azimuth_deg=az,
                elevation_deg=el,
                radius=3.1,
                fov_x_deg=55.0,
                timestamp=t,
                device=dev,
            )
            img = _render_ground_truth_view(pts, cols, cam, background=background)
            # Keep image tensors on CPU pinned-free to keep VRAM lean during dataset storage
            train_obs.append(DynamicObservation(camera=cam.to("cpu"), image=img.cpu(), timestamp=t))

    # Held-out test cameras at unseen elevations/azimuths and intermediate timestamps
    for k in range(num_test_views):
        t_test = (k + 0.5) / num_test_views
        pts, cols = _sample_kinematic_bodies(t_test, dev, samples_per_body=8000)
        cam = orbit_camera(
            width=width,
            height=height,
            azimuth_deg=22.5 + k * 57.0,
            elevation_deg=26.0,
            radius=3.25,
            fov_x_deg=55.0,
            timestamp=t_test,
            device=dev,
        )
        img = _render_ground_truth_view(pts, cols, cam, background=background)
        test_obs.append(DynamicObservation(camera=cam.to("cpu"), image=img.cpu(), timestamp=t_test))

    # Initialize from noisy t=0 sparse point cloud (simulating SfM / Splatt3R bootstrap)
    pts0, cols0 = _sample_kinematic_bodies(0.0, dev, samples_per_body=6000)
    idx = torch.randperm(pts0.shape[0], device=dev)[: min(init_num_points, pts0.shape[0])]
    jitter = torch.randn_like(pts0[idx]) * 0.012
    init_pts = (pts0[idx] + jitter).cpu()
    init_cols = cols0[idx].cpu()

    return DynamicSceneDataset(
        train_obs=train_obs,
        test_obs=test_obs,
        init_points=init_pts,
        init_colors=init_cols,
        scene_extent=2.2,
    )


def load_dnerf_dataset(
    data_dir: str | Path,
    width: int = 960,
    height: int = 540,
    init_num_points: int = 25_000,
) -> DynamicSceneDataset:
    """Load a D-NeRF formatted multi-view dynamic dataset (transforms_train/test.json)."""
    root = Path(data_dir)

    def _load_split(split_name: str) -> list[DynamicObservation]:
        meta_path = root / f"transforms_{split_name}.json"
        if not meta_path.exists():
            return []
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fov_x = float(meta["camera_angle_x"])
        fov_deg = math.degrees(fov_x)
        fx, fy, cx, cy, _ = make_intrinsics(width, height, fov_x_deg=fov_deg)

        obs_list: list[DynamicObservation] = []
        for frame in meta["frames"]:
            rel = frame["file_path"]
            img_path = root / (rel if rel.endswith(".png") else f"{rel}.png")
            if not img_path.exists():
                continue
            pil = Image.open(img_path).convert("RGBA").resize((width, height), Image.Resampling.BILINEAR)
            arr = np.asarray(pil, dtype=np.float32) / 255.0
            rgb = arr[..., :3] * arr[..., 3:4] + (1.0 - arr[..., 3:4]) * np.array([0.04, 0.05, 0.08])

            c2w_gl = np.array(frame["transform_matrix"], dtype=np.float32)
            # OpenGL (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
            c2w_cv = c2w_gl.copy()
            c2w_cv[:3, 1:3] *= -1.0
            w2c = c2w_to_w2c(torch.from_numpy(c2w_cv))
            t = float(frame.get("time", 0.0))

            cam = Camera(
                width=width,
                height=height,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                viewmat=w2c,
                timestamp=t,
            )
            obs_list.append(
                DynamicObservation(
                    camera=cam,
                    image=torch.from_numpy(rgb.astype(np.float32)),
                    timestamp=t,
                )
            )
        return obs_list

    train_obs = _load_split("train")
    test_obs = _load_split("test")
    if not train_obs:
        raise FileNotFoundError(f"No valid training frames found in {root}")

    gen = torch.Generator().manual_seed(42)
    init_pts = (torch.rand(init_num_points, 3, generator=gen) * 2.0 - 1.0) * 1.2
    init_cols = torch.full((init_num_points, 3), 0.5, dtype=torch.float32)
    return DynamicSceneDataset(
        train_obs=train_obs,
        test_obs=test_obs,
        init_points=init_pts,
        init_colors=init_cols,
        scene_extent=2.4,
    )
