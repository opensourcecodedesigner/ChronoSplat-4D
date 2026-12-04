"""Pinhole camera intrinsics and SE(3) pose utilities (OpenCV convention for gsplat)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor


@dataclass(frozen=True)
class Camera:
    """Single calibrated camera view in OpenCV convention (+X right, +Y down, +Z forward)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    viewmat: Float[Tensor, "4 4"]
    timestamp: float = 0.0

    @property
    def K(self) -> Float[Tensor, "3 3"]:
        """Return 3x3 pinhole intrinsic matrix on the same device/dtype as viewmat."""
        return torch.tensor(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            device=self.viewmat.device,
            dtype=torch.float32,
        )

    @property
    def c2w(self) -> Float[Tensor, "4 4"]:
        """Return camera-to-world SE(3) matrix."""
        return w2c_to_c2w(self.viewmat)

    @property
    def position(self) -> Float[Tensor, "3"]:
        """Return camera optical center in world coordinates."""
        return self.c2w[:3, 3]

    def to(self, device: torch.device | str) -> Camera:
        """Move camera pose tensor to target device."""
        return Camera(
            width=self.width,
            height=self.height,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            viewmat=self.viewmat.to(device=device, dtype=torch.float32),
            timestamp=self.timestamp,
        )


def make_intrinsics(
    width: int,
    height: int,
    fov_x_deg: float = 55.0,
    device: torch.device | str = "cpu",
) -> tuple[float, float, float, float, Float[Tensor, "3 3"]]:
    """Compute pinhole intrinsics (fx, fy, cx, cy, K) from horizontal FoV in degrees."""
    fov_rad = math.radians(fov_x_deg)
    fx = 0.5 * width / math.tan(0.5 * fov_rad)
    fy = fx
    cx = 0.5 * width
    cy = 0.5 * height
    K = torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        device=device,
        dtype=torch.float32,
    )
    return fx, fy, cx, cy, K


def look_at_w2c(
    eye: Float[Tensor, "3"],
    target: Float[Tensor, "3"],
    world_up: Float[Tensor, "3"] | None = None,
) -> Float[Tensor, "4 4"]:
    """Construct a world-to-camera SE(3) matrix in OpenCV coordinates."""
    device = eye.device
    if world_up is None:
        world_up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)

    forward = target - eye
    forward = forward / forward.norm().clamp_min(1e-8)

    right = torch.cross(forward, world_up, dim=-1)
    if right.norm() < 1e-6:
        fallback_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
        right = torch.cross(forward, fallback_up, dim=-1)
    right = right / right.norm().clamp_min(1e-8)

    down = torch.cross(forward, right, dim=-1)
    down = down / down.norm().clamp_min(1e-8)

    R = torch.stack([right, down, forward], dim=0)
    t = -R @ eye

    viewmat = torch.eye(4, device=device, dtype=torch.float32)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = t
    return viewmat


def w2c_to_c2w(viewmat: Float[Tensor, "4 4"]) -> Float[Tensor, "4 4"]:
    """Invert an orthonormal SE(3) world-to-camera matrix analytically."""
    R = viewmat[:3, :3]
    t = viewmat[:3, 3]
    c2w = torch.eye(4, device=viewmat.device, dtype=viewmat.dtype)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -(R.T @ t)
    return c2w


def c2w_to_w2c(c2w: Float[Tensor, "4 4"]) -> Float[Tensor, "4 4"]:
    """Invert an orthonormal SE(3) camera-to-world matrix analytically."""
    R = c2w[:3, :3]
    t = c2w[:3, 3]
    w2c = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -(R.T @ t)
    return w2c


def se3_exp(twist: Float[Tensor, "6"]) -> Float[Tensor, "4 4"]:
    """Exponential map from se(3) [wx, wy, wz, vx, vy, vz] to SE(3)."""
    omega = twist[:3]
    v = twist[3:]
    theta = omega.norm()
    eye3 = torch.eye(3, device=twist.device, dtype=twist.dtype)

    skew = torch.tensor(
        [
            [0.0, -omega[2], omega[1]],
            [omega[2], 0.0, -omega[0]],
            [-omega[1], omega[0], 0.0],
        ],
        device=twist.device,
        dtype=twist.dtype,
    )

    if theta < 1e-6:
        R = eye3 + skew + 0.5 * (skew @ skew)
        V = eye3 + 0.5 * skew + (1.0 / 6.0) * (skew @ skew)
    else:
        sin_t = torch.sin(theta)
        cos_t = torch.cos(theta)
        t2 = theta * theta
        t3 = t2 * theta
        R = eye3 + (sin_t / theta) * skew + ((1.0 - cos_t) / t2) * (skew @ skew)
        V = eye3 + ((1.0 - cos_t) / t2) * skew + ((theta - sin_t) / t3) * (skew @ skew)

    out = torch.eye(4, device=twist.device, dtype=twist.dtype)
    out[:3, :3] = R
    out[:3, 3] = V @ v
    return out


def orbit_camera(
    width: int,
    height: int,
    azimuth_deg: float,
    elevation_deg: float = 18.0,
    radius: float = 3.6,
    target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fov_x_deg: float = 55.0,
    timestamp: float = 0.0,
    device: torch.device | str = "cuda",
) -> Camera:
    """Create a calibrated Camera on a spherical orbit around target."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    tgt = torch.tensor(target, device=device, dtype=torch.float32)
    offset = torch.tensor(
        [
            radius * math.cos(el) * math.sin(az),
            radius * math.sin(el),
            radius * math.cos(el) * math.cos(az),
        ],
        device=device,
        dtype=torch.float32,
    )
    eye = tgt + offset
    viewmat = look_at_w2c(eye, tgt)
    fx, fy, cx, cy, _ = make_intrinsics(width, height, fov_x_deg=fov_x_deg, device=device)
    return Camera(
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        viewmat=viewmat,
        timestamp=timestamp,
    )
