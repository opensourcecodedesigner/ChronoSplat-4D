"""Real-time laptop webcam 4D depth-lifting, ring-buffer chronophotography & ghost-echo generator."""

from __future__ import annotations

import gc
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from backend.core.camera import make_intrinsics

DEPTH_ANYTHING_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# 5 evenly spaced past captures from the 18-frame ring buffer (-0.60s..t) + 1 damped +0.12s lead
WEBCAM_GHOST_OFFSETS_SEC: tuple[float, ...] = (-0.60, -0.45, -0.30, -0.18, -0.08, 0.12)


@dataclass(frozen=True)
class Webcam4DPacketData:
    """Single depth-lifted webcam frame ready for CS4D v2 binary encoding."""

    means: Tensor  # [N, 3]
    scales: Tensor  # [N, 3]
    quats: Tensor  # [N, 4]
    rgb_u8: Tensor  # [N, 3] uint8
    opa_u8: Tensor  # [N] uint8
    anc_pos: Tensor  # [M, 3]
    fut_pos: Tensor  # [M, S, 3]
    conf: Tensor  # [M]
    ghost_offsets: Tensor  # [G] float32
    ghost_indices: Tensor  # [K] int64
    ghost_positions: Tensor  # [G, K, 3]


class LiveWebcam4DEngine:
    """Resident FP16 DepthAnythingV2 + 18-frame rolling ring-buffer 4D ghost-echo generator."""

    def __init__(
        self,
        device: torch.device,
        proc_width: int = 384,
        proc_height: int = 216,
        max_splats: int = 38_000,
        max_ghost_splats: int = 8_192,
        max_world_scale: float = 0.022,
        ring_buffer_frames: int = 18,
    ) -> None:
        self.device = device
        self.proc_w = proc_width
        self.proc_h = proc_height
        self.max_splats = max_splats
        self.max_ghost_splats = max_ghost_splats
        self.max_world_scale = max_world_scale
        self.ring_buffer_frames = ring_buffer_frames

        self._cap: cv2.VideoCapture | None = None
        self._model: torch.nn.Module | None = None
        self._prev_gray: np.ndarray | None = None
        self._prev_z: np.ndarray | None = None
        self._last_good_packet: Webcam4DPacketData | None = None
        self._ring_buffer: deque[Tensor] = deque(maxlen=ring_buffer_frames)

        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        fx, fy, cx, cy, _ = make_intrinsics(self.proc_w, self.proc_h, fov_x_deg=55.0, device="cpu")
        self._fx = float(fx)
        self._fy = float(fy)
        self._cx = float(cx)
        self._cy = float(cy)

        # Precompute normalized image pixel grid + smooth border fade mask (bottom 12% & sides 6%)
        ys, xs = np.mgrid[0 : self.proc_h, 0 : self.proc_w]
        self._grid_x = (xs.astype(np.float32) - self._cx) / self._fx
        self._grid_y = (ys.astype(np.float32) - self._cy) / self._fy

        side_margin = max(1.0, 0.06 * self.proc_w)
        bottom_margin = max(1.0, 0.12 * self.proc_h)
        dist_side = np.minimum(xs.astype(np.float32), (self.proc_w - 1) - xs.astype(np.float32))
        dist_bottom = (self.proc_h - 1) - ys.astype(np.float32)
        side_fade = np.clip(dist_side / side_margin, 0.0, 1.0) ** 1.5
        bottom_fade = np.clip(dist_bottom / bottom_margin, 0.0, 1.0) ** 1.5
        self._edge_fade = (side_fade * bottom_fade).astype(np.float32)

        self._mean_t = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std_t = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._ghost_offsets_t = torch.tensor(WEBCAM_GHOST_OFFSETS_SEC, dtype=torch.float32, device=self.device)

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self, camera_index: int = 0) -> None:
        """Open local webcam and keep Depth Anything V2 Small resident in FP16 on CUDA."""
        if self.is_open and self._model is not None:
            return

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"No webcam device found at index {camera_index}.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._prev_gray = None
        self._prev_z = None
        self._last_good_packet = None
        self._ring_buffer.clear()

        if self._model is None:
            from transformers import AutoModelForDepthEstimation

            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self._model = AutoModelForDepthEstimation.from_pretrained(
                DEPTH_ANYTHING_MODEL_ID, torch_dtype=dtype
            ).to(self.device)
            self._model.eval()
            with torch.no_grad():
                dummy = torch.zeros((1, 3, 224, 392), device=self.device, dtype=dtype)
                _ = self._model(pixel_values=dummy)

    def close(self) -> None:
        """Release camera capture, ring buffer, and free resident depth model VRAM cleanly."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._prev_gray = None
        self._prev_z = None
        self._last_good_packet = None
        self._ring_buffer.clear()

    @torch.no_grad()
    def _infer_depth_and_disparity(self, rgb_u8_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run fast FP16 DepthAnythingV2 directly on GPU tensor (<15 ms)."""
        assert self._model is not None
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        img_t = torch.from_numpy(rgb_u8_np).to(self.device, non_blocking=True)
        x = img_t.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = F.interpolate(x, size=(224, 392), mode="bilinear", align_corners=False)
        x = ((x - self._mean_t) / self._std_t).to(dtype=dtype)

        disp = self._model(pixel_values=x).predicted_depth
        disp_full = F.interpolate(
            disp.unsqueeze(1).float(), size=(self.proc_h, self.proc_w), mode="bilinear", align_corners=False
        )[0, 0]
        disp_np = disp_full.clamp_min(1e-4).cpu().numpy()

        d95 = float(np.percentile(disp_np, 95))
        d15 = float(np.percentile(disp_np, 15))
        d10 = float(np.percentile(disp_np, 10))
        inv_near, inv_far = 1.0 / 0.85, 1.0 / 3.8
        a = (inv_near - inv_far) / max(1e-3, d95 - d15)
        b = inv_near - a * d95
        inv_z = np.clip(a * disp_np + b, 1.0 / 4.8, 1.0 / 0.70)
        z_map = (1.0 / inv_z).astype(np.float32)
        disp_norm = np.clip((disp_np - d10) / max(1e-3, d95 - d10), 0.0, 1.0).astype(np.float32)
        return z_map, disp_norm

    def _segment_coherent_foreground(
        self, disp_norm: np.ndarray, flow_mag: np.ndarray
    ) -> np.ndarray:
        """Isolate closest coherent foreground cluster with clean morphological boundaries."""
        # Focus on closest salient depth cluster + active mid-foreground motion
        flow_score = np.clip((flow_mag - 0.55) / 5.0, 0.0, 1.0)
        fg_score = 0.88 * np.clip((disp_norm - 0.42) / 0.45, 0.0, 1.0) + 0.35 * flow_score
        fg_mask = (fg_score >= 0.36) & (disp_norm >= 0.24) & (self._edge_fade > 0.04)

        mask_u8 = fg_mask.astype(np.uint8) * 255
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, self._close_kernel)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, self._open_kernel)

        # Keep only coherent foreground connected components >= 0.8% frame area
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        min_area = int(0.008 * self.proc_h * self.proc_w)
        coherent = np.zeros_like(mask_u8, dtype=bool)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                coherent |= labels == lbl

        coherent &= self._edge_fade > 0.04
        if int(coherent.sum()) < 2048:
            coherent = (disp_norm >= float(np.percentile(disp_norm, 65))) & (self._edge_fade > 0.04)
        return coherent

    @staticmethod
    def _resample_points(pts: Tensor, target_k: int) -> Tensor:
        """Uniformly resample [N, 3] point tensor to fixed [target_k, 3] size."""
        n = int(pts.shape[0])
        if n == target_k:
            return pts
        idx = torch.linspace(0, max(0, n - 1), target_k, dtype=torch.int64, device=pts.device)
        return pts[idx]

    @torch.no_grad()
    def step(self, dt_wall: float, horizon_sec: float = 1.5, num_future_steps: int = 15) -> Webcam4DPacketData:
        """Capture webcam frame, lift coherent foreground + 18-frame ring-buffer ghost echoes."""
        if not self.is_open or self._model is None:
            raise RuntimeError("LiveWebcam4DEngine is not open.")
        assert self._cap is not None

        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            if self._last_good_packet is not None:
                return self._last_good_packet
            raise RuntimeError("Failed to capture frame from webcam.")

        # Mirror horizontally so waving/leaning feels natural like a studio mirror
        bgr_flipped = cv2.flip(bgr, 1)
        bgr_small = cv2.resize(bgr_flipped, (self.proc_w, self.proc_h), interpolation=cv2.INTER_AREA)
        rgb_np = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        gray_flow = cv2.resize(gray, (self.proc_w // 2, self.proc_h // 2), interpolation=cv2.INTER_AREA)

        z_map, disp_norm = self._infer_depth_and_disparity(rgb_np)
        dt_sec = min(0.1, max(0.015, dt_wall))

        if self._prev_gray is not None and self._prev_z is not None:
            flow_half = cv2.calcOpticalFlowFarneback(
                self._prev_gray,
                gray_flow,
                None,
                pyr_scale=0.5,
                levels=2,
                winsize=11,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            flow = cv2.resize(flow_half, (self.proc_w, self.proc_h), interpolation=cv2.INTER_LINEAR) * 2.0
            du = cv2.GaussianBlur(flow[..., 0], (7, 7), 1.8)
            dv = cv2.GaussianBlur(flow[..., 1], (7, 7), 1.8)
            dz = cv2.GaussianBlur(z_map - self._prev_z, (7, 7), 1.8)
            flow_mag = np.hypot(du, dv)
        else:
            du = np.zeros((self.proc_h, self.proc_w), dtype=np.float32)
            dv = np.zeros_like(du)
            dz = np.zeros_like(du)
            flow_mag = np.zeros_like(du)

        self._prev_gray = gray_flow
        self._prev_z = z_map.copy()

        fg_mask = self._segment_coherent_foreground(disp_norm, flow_mag)
        ys, xs = np.nonzero(fg_mask)
        fg_count = len(ys)
        if fg_count > self.max_splats:
            sel = np.linspace(0, fg_count - 1, self.max_splats, dtype=np.int64)
            ys, xs = ys[sel], xs[sel]

        z_fg = z_map[ys, xs]
        z_anchor = float(np.median(z_fg))
        x_w = self._grid_x[ys, xs] * z_fg
        y_w = -self._grid_y[ys, xs] * z_fg
        z_w = -(z_fg - z_anchor)
        means_np = np.stack([x_w, y_w, z_w], axis=-1).astype(np.float32)

        # Slightly fuller solid screen-space coverage up to max_world_scale = 0.022
        pix_footprint = np.clip((z_fg / self._fx) * 1.95, 0.0045, self.max_world_scale)
        scales_np = np.stack([pix_footprint, pix_footprint, pix_footprint * 0.78], axis=-1).astype(np.float32)

        n_pts = means_np.shape[0]
        quats_np = np.zeros((n_pts, 4), dtype=np.float32)
        quats_np[:, 0] = 1.0

        rgb_fg = rgb_np[ys, xs]
        edge_w = self._edge_fade[ys, xs]
        opa_raw = (0.80 + 0.20 * disp_norm[ys, xs]) * edge_w
        opa_fg = np.clip(opa_raw * 255.0, 0, 255).astype(np.uint8)

        # Heavily smoothed velocity solely for the single +0.12s lead echo and optional trails
        vx = (du[ys, xs] / self._fx) * z_fg / dt_sec
        vy = -(dv[ys, xs] / self._fy) * z_fg / dt_sec
        vz = np.clip(-dz[ys, xs] / dt_sec, -0.35, 0.35)
        vel_np = np.stack([vx, vy, vz], axis=-1).astype(np.float32)
        speed_np = np.linalg.norm(vel_np, axis=-1)
        vel_np[speed_np < 0.16] = 0.0
        over = speed_np > 1.15
        if over.any():
            vel_np[over] *= (1.15 / speed_np[over])[:, None]

        means_t = torch.from_numpy(means_np).to(self.device)
        scales_t = torch.from_numpy(scales_np).to(self.device)
        quats_t = torch.from_numpy(quats_np).to(self.device)
        rgb_t = torch.from_numpy(rgb_fg).to(self.device)
        opa_t = torch.from_numpy(opa_fg).to(self.device)
        vel_t = torch.from_numpy(vel_np).to(self.device)

        k_ghost = min(self.max_ghost_splats, n_pts)
        ghost_idx = torch.linspace(0, max(0, n_pts - 1), k_ghost, dtype=torch.int64, device=self.device)
        g_pos0 = means_t[ghost_idx]  # [K, 3]
        g_vel = vel_t[ghost_idx]  # [K, 3]

        # Push current captured foreground frame [K, 3] into the 18-frame rolling ring buffer
        self._ring_buffer.append(g_pos0.clone())
        buf_list = list(self._ring_buffer)
        buf_len = len(buf_list)

        # 5 evenly spaced past poses from the rolling ring buffer (oldest -> -0.08s) + 1 gently damped +0.12s lead
        echo_layers: list[Tensor] = []
        past_slots = 5
        hist_max = max(0, buf_len - 2)  # prefer strictly earlier captures when buffer >= 2
        for si in range(past_slots):
            frac = si / max(1, past_slots - 1)
            b_idx = int(round(frac * hist_max)) if buf_len > 1 else 0
            past_pts = self._resample_points(buf_list[b_idx], k_ghost)
            echo_layers.append(past_pts)

        # Single gently damped +0.12s forward lead pose
        lead_dt = 0.12
        lead_disp = g_vel * (lead_dt * 0.85)
        lead_norm = lead_disp.norm(dim=-1, keepdim=True)
        lead_disp = torch.where(lead_norm > 0.22, lead_disp * (0.22 / lead_norm.clamp_min(1e-6)), lead_disp)
        echo_layers.append(g_pos0 + lead_disp)

        ghost_positions = torch.stack(echo_layers, dim=0)  # [6, K, 3]

        # Bounded, non-spiky trajectory ribbons when [T] TRAILS is manually enabled
        speed_t = vel_t.norm(dim=-1)
        moving_idx = torch.nonzero(speed_t >= 0.24, as_tuple=False).squeeze(-1)
        if moving_idx.numel() > 0:
            if moving_idx.numel() > 384:
                top_m = torch.topk(speed_t[moving_idx], 384).indices
                moving_idx = moving_idx[top_m]
            anc_pos = means_t[moving_idx]
            anc_vel = vel_t[moving_idx]
            lead_horizon = min(0.45, horizon_sec)
            t_steps = torch.linspace(0.0, lead_horizon, num_future_steps + 1, device=self.device)[1:].view(
                1, num_future_steps, 1
            )
            step_damp = torch.exp(-1.1 * t_steps)
            fut_pos = anc_pos.unsqueeze(1) + anc_vel.unsqueeze(1) * t_steps * step_damp
            conf = (speed_t[moving_idx] / 1.0).clamp(0.25, 1.0)
        else:
            anc_pos = torch.empty((0, 3), dtype=torch.float32, device=self.device)
            fut_pos = torch.empty((0, num_future_steps, 3), dtype=torch.float32, device=self.device)
            conf = torch.empty((0,), dtype=torch.float32, device=self.device)

        pkt = Webcam4DPacketData(
            means=means_t,
            scales=scales_t,
            quats=quats_t,
            rgb_u8=rgb_t,
            opa_u8=opa_t,
            anc_pos=anc_pos,
            fut_pos=fut_pos,
            conf=conf,
            ghost_offsets=self._ghost_offsets_t,
            ghost_indices=ghost_idx,
            ghost_positions=ghost_positions,
        )
        self._last_good_packet = pkt
        return pkt
