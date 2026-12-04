"""Continuous curvature-aware 4D trajectory extrapolator (t -> t + 1.5s)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
from jaxtyping import Float, Int64
from torch import Tensor

from backend.config import ForecasterConfig
from backend.models.deformation import DeformationNetwork

DEFAULT_GHOST_OFFSETS_SEC: tuple[float, ...] = (-0.30, -0.15, 0.0, 0.15, 0.30, 0.45)


@dataclass(frozen=True)
class TrajectoryForecast:
    """Predicted future 3D motion trails for high-motion anchor Gaussians."""

    anchor_indices: Int64[Tensor, "M"]
    current_positions: Float[Tensor, "M 3"]
    future_positions: Float[Tensor, "M S 3"]
    velocities: Float[Tensor, "M 3"]
    confidences: Float[Tensor, "M"]
    dt_step_sec: float


def _rodrigues_rotate(
    vec: Float[Tensor, "M 3"],
    rot_vec: Float[Tensor, "M 3"],
) -> Float[Tensor, "M 3"]:
    """Rotate vectors `vec` by axis-angle vectors `rot_vec` using Rodrigues' formula."""
    angle = rot_vec.norm(dim=-1, keepdim=True)
    small = angle < 1e-6
    safe_angle = angle.clamp_min(1e-6)
    axis = rot_vec / safe_angle
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)
    rotated = (
        vec * cos_a
        + torch.cross(axis, vec, dim=-1) * sin_a
        + axis * (axis * vec).sum(dim=-1, keepdim=True) * (1.0 - cos_a)
    )
    return torch.where(small, vec + torch.cross(rot_vec, vec, dim=-1), rotated)


class TrajectoryForecaster(nn.Module):
    """Extrapolates continuous deformation fields from t to [t + dt, ..., t + horizon_sec].

    Pipeline:
      1. Evaluates the learned HexPlane + DeformationNetwork over a causal history window.
      2. Fits local weighted kinematic derivatives (velocity + acceleration) in normalized time.
      3. Applies strict velocity magnitude gating, active sky/boundary suppression, and
         fit-error rejection so static road/sky splats emit zero jitter trails.
      4. Pools neighbor velocities & accelerations via 3D k-NN Gaussian kernel smoothing.
      5. Integrates curvature-aware Rodrigues arc rotation with exponential velocity damping
         and strict per-step / total displacement caps.
    """

    def __init__(self, cfg: ForecasterConfig, playback_duration_sec: float = 4.0) -> None:
        super().__init__()
        self.cfg = cfg
        self.playback_duration_sec = playback_duration_sec
        self.vel_gain = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.acc_gain = nn.Parameter(torch.ones(1, dtype=torch.float32))

    @staticmethod
    def _empty_forecast(device: torch.device, num_steps: int, dt_step_sec: float) -> TrajectoryForecast:
        return TrajectoryForecast(
            anchor_indices=torch.empty((0,), dtype=torch.int64, device=device),
            current_positions=torch.empty((0, 3), dtype=torch.float32, device=device),
            future_positions=torch.empty((0, num_steps, 3), dtype=torch.float32, device=device),
            velocities=torch.empty((0, 3), dtype=torch.float32, device=device),
            confidences=torch.empty((0,), dtype=torch.float32, device=device),
            dt_step_sec=dt_step_sec,
        )

    def _spatial_smooth_kinematics(
        self,
        p0: Float[Tensor, "M 3"],
        v0: Float[Tensor, "M 3"],
        a0: Float[Tensor, "M 3"],
        conf: Float[Tensor, "M"],
    ) -> tuple[Float[Tensor, "M 3"], Float[Tensor, "M 3"]]:
        """Smooth per-splat velocities and accelerations across 3D spatial k-NN neighborhoods."""
        m = int(p0.shape[0])
        k_nn = min(self.cfg.spatial_smooth_k, m)
        if m <= 1 or k_nn <= 1:
            return v0, a0

        inv_2sigma2 = 1.0 / max(1e-6, 2.0 * (self.cfg.spatial_smooth_sigma**2))
        blend = self.cfg.curvature_blend

        if m <= 2048:
            dist_sq = torch.cdist(p0, p0, p=2.0).pow(2)
            knn_d2, knn_idx = torch.topk(dist_sq, k=k_nn, dim=-1, largest=False)
            weights = torch.exp(-knn_d2 * inv_2sigma2) * conf[knn_idx].clamp_min(0.1)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            v_pool = (weights.unsqueeze(-1) * v0[knn_idx]).sum(dim=1)
            a_pool = (weights.unsqueeze(-1) * a0[knn_idx]).sum(dim=1)
        else:
            # Chunked pooling against evenly strided spatial seeds to bound peak VRAM
            seed_step = max(1, m // 1024)
            seeds = torch.arange(0, m, seed_step, device=p0.device, dtype=torch.int64)
            p_ref, v_ref, a_ref, c_ref = p0[seeds], v0[seeds], a0[seeds], conf[seeds]
            k_ref = min(k_nn, int(p_ref.shape[0]))
            v_chunks: list[Tensor] = []
            a_chunks: list[Tensor] = []
            for start in range(0, m, 1024):
                end = min(m, start + 1024)
                d2 = torch.cdist(p0[start:end], p_ref, p=2.0).pow(2)
                kd2, kidx = torch.topk(d2, k=k_ref, dim=-1, largest=False)
                w = torch.exp(-kd2 * inv_2sigma2) * c_ref[kidx].clamp_min(0.1)
                w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                v_chunks.append((w.unsqueeze(-1) * v_ref[kidx]).sum(dim=1))
                a_chunks.append((w.unsqueeze(-1) * a_ref[kidx]).sum(dim=1))
            v_pool = torch.cat(v_chunks, dim=0)
            a_pool = torch.cat(a_chunks, dim=0)

        v_smooth = (1.0 - blend) * v0 + blend * v_pool
        a_smooth = (1.0 - blend) * a0 + blend * a_pool
        return v_smooth, a_smooth

    def _fit_kinematics_window(
        self,
        deform_net: DeformationNetwork,
        sub_means: Float[Tensor, "N 3"],
        t_center: float,
        window_dir: float = -1.0,
    ) -> tuple[Float[Tensor, "N 3"], Float[Tensor, "N 3"], Float[Tensor, "N 3"], Float[Tensor, "N"]]:
        """Evaluate HexPlane across a local temporal window and fit (pos, vel, acc, fit_err)."""
        device = sub_means.device
        n_sub = int(sub_means.shape[0])
        history_span_sec = min(0.24, 0.18 * self.cfg.horizon_sec)
        history_span_norm = history_span_sec / max(0.1, self.playback_duration_sec)
        k = self.cfg.history_samples

        if window_dir < 0.0:
            rel_offsets_sec = torch.linspace(-history_span_sec, 0.0, k, device=device, dtype=torch.float32)
            t_samples = (t_center + torch.linspace(-history_span_norm, 0.0, k, device=device)).clamp(0.0, 1.0)
            anchor_row = -1
        else:
            rel_offsets_sec = torch.linspace(0.0, history_span_sec, k, device=device, dtype=torch.float32)
            t_samples = (t_center + torch.linspace(0.0, history_span_norm, k, device=device)).clamp(0.0, 1.0)
            anchor_row = 0

        batched_means = sub_means.unsqueeze(0).expand(k, n_sub, 3).reshape(k * n_sub, 3)
        batched_t = t_samples.view(k, 1, 1).expand(k, n_sub, 1).reshape(k * n_sub, 1)
        d_pos_all, _, _ = deform_net.predict_deltas(batched_means, batched_t)
        P = (batched_means + d_pos_all).float().view(k, n_sub, 3)
        current_pos = P[anchor_row]

        u = rel_offsets_sec / max(1e-4, history_span_sec)
        A = torch.stack([torch.ones_like(u), u, 0.5 * u * u], dim=-1)
        w = torch.exp((u if window_dir < 0.0 else -u) * 1.5).unsqueeze(-1)
        Aw = A * w
        ATA = Aw.T @ A + 1e-6 * torch.eye(3, device=device, dtype=torch.float32)
        pinv = torch.linalg.solve(ATA, Aw.T)

        coeffs_u = torch.einsum("ck,knd->cnd", pinv, P)
        vel = (coeffs_u[1] / max(1e-4, history_span_sec)) * self.vel_gain
        acc = (coeffs_u[2] / max(1e-8, history_span_sec * history_span_sec)) * self.acc_gain
        fit_pred_all = torch.einsum("kc,cnd->knd", A, coeffs_u)
        fit_err_all = (fit_pred_all - P).norm(dim=-1).mean(dim=0)
        return current_pos, vel, acc, fit_err_all

    def _rollout_curved_arc(
        self,
        p0: Float[Tensor, "M 3"],
        v0: Float[Tensor, "M 3"],
        a0: Float[Tensor, "M 3"],
        dt_step_sec: float,
        num_steps: int,
        b_min: Float[Tensor, "3"],
        b_max: Float[Tensor, "3"],
    ) -> Float[Tensor, "M S 3"]:
        """Roll out damped curvature-aware Rodrigues arc trajectories with step/total bounds."""
        v_mag2 = v0.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        v_mag = v_mag2.sqrt()
        v_hat = v0 / v_mag
        a_tan = (a0 * v_hat).sum(dim=-1, keepdim=True) * v_hat
        a_perp = a0 - a_tan

        omega = torch.cross(v0, a_perp, dim=-1) / v_mag2
        omega_mag = omega.norm(dim=-1, keepdim=True)
        max_omega = self.cfg.max_angular_vel
        omega = torch.where(
            omega_mag > max_omega,
            omega * (max_omega / omega_mag.clamp_min(1e-6)),
            omega,
        )

        gamma = max(0.0, self.cfg.velocity_damping)
        decay_step = float(torch.exp(torch.tensor(-gamma * dt_step_sec)).item())
        cur_pos = p0.clone()
        cur_vel = v0.clone()
        max_vel_mag = v_mag * 1.35
        max_step = self.cfg.max_step_displacement
        max_total = self.cfg.max_total_displacement

        future_steps: list[Tensor] = []
        for step_idx in range(num_steps):
            t_elapsed = (step_idx + 0.5) * dt_step_sec
            curv_decay = float(torch.exp(torch.tensor(-0.5 * gamma * t_elapsed)).item())

            v_next = cur_vel * decay_step + a_tan * (dt_step_sec * decay_step * curv_decay)
            v_next_mag = v_next.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v_next = torch.where(v_next_mag > max_vel_mag, v_next * (max_vel_mag / v_next_mag), v_next)
            v_next = _rodrigues_rotate(v_next, omega * dt_step_sec)

            delta_step = 0.5 * (cur_vel + v_next) * dt_step_sec
            step_norm = delta_step.norm(dim=-1, keepdim=True)
            delta_step = torch.where(
                step_norm > max_step,
                delta_step * (max_step / step_norm.clamp_min(1e-6)),
                delta_step,
            )

            next_pos = cur_pos + delta_step
            total_vec = next_pos - p0
            total_norm = total_vec.norm(dim=-1, keepdim=True)
            next_pos = torch.where(
                total_norm > max_total,
                p0 + total_vec * (max_total / total_norm.clamp_min(1e-6)),
                next_pos,
            )
            next_pos = torch.clamp(next_pos, min=b_min, max=b_max)

            cur_pos = next_pos
            cur_vel = v_next
            future_steps.append(cur_pos.clone())

        return torch.stack(future_steps, dim=1)

    @torch.no_grad()
    def forecast(
        self,
        deform_net: DeformationNetwork,
        canonical_means: Float[Tensor, "N 3"],
        t_norm: float,
        stride: int = 1,
    ) -> TrajectoryForecast:
        """Forecast future 3D positions for moving splats over [t, t + horizon_sec]."""
        device = canonical_means.device
        n_total = canonical_means.shape[0]
        dt_future_sec = self.cfg.horizon_sec / self.cfg.num_future_steps

        if n_total == 0:
            return self._empty_forecast(device, self.cfg.num_future_steps, dt_future_sec)

        sub_idx = torch.arange(0, n_total, max(1, stride), device=device, dtype=torch.int64)
        sub_means = canonical_means[sub_idx]
        current_pos, vel, acc, fit_err_all = self._fit_kinematics_window(
            deform_net, sub_means, t_norm, window_dir=-1.0
        )

        # Suppress sky / far-boundary splats + static splats below velocity threshold
        b_min = torch.tensor(self.cfg.active_bounds_min, device=device, dtype=torch.float32)
        b_max = torch.tensor(self.cfg.active_bounds_max, device=device, dtype=torch.float32)
        in_bounds = ((current_pos >= b_min) & (current_pos <= b_max)).all(dim=-1)

        speed = vel.norm(dim=-1)
        moving_mask = (
            in_bounds
            & (speed >= self.cfg.min_motion_threshold)
            & (fit_err_all <= self.cfg.max_fit_error)
        )
        if not moving_mask.any():
            return self._empty_forecast(device, self.cfg.num_future_steps, dt_future_sec)

        moving_local = torch.nonzero(moving_mask, as_tuple=False).squeeze(-1)
        if moving_local.numel() > self.cfg.max_anchor_splats:
            top_local = torch.topk(speed[moving_local], self.cfg.max_anchor_splats).indices
            sel_local = moving_local[top_local]
        else:
            sel_local = moving_local

        anchor_idx = sub_idx[sel_local]
        p0 = current_pos[sel_local]
        v_raw = vel[sel_local]
        a_raw = acc[sel_local]
        conf = torch.exp(-12.0 * fit_err_all[sel_local]).clamp(0.05, 1.0)

        # Spatial neighborhood velocity & acceleration smoothing
        v0, a0 = self._spatial_smooth_kinematics(p0, v_raw, a_raw, conf)

        # Re-gate post-smoothing in case isolated noise averaged below threshold
        smooth_speed = v0.norm(dim=-1)
        keep_smooth = smooth_speed >= (0.5 * self.cfg.min_motion_threshold)
        if not keep_smooth.any():
            return self._empty_forecast(device, self.cfg.num_future_steps, dt_future_sec)

        anchor_idx = anchor_idx[keep_smooth]
        p0 = p0[keep_smooth]
        v0 = v0[keep_smooth]
        a0 = a0[keep_smooth]
        conf = conf[keep_smooth]

        future_pos = self._rollout_curved_arc(
            p0, v0, a0, dt_future_sec, self.cfg.num_future_steps, b_min, b_max
        )

        return TrajectoryForecast(
            anchor_indices=anchor_idx,
            current_positions=p0,
            future_positions=future_pos,
            velocities=v0,
            confidences=conf,
            dt_step_sec=dt_future_sec,
        )

    @torch.no_grad()
    def predict_ghost_echoes(
        self,
        deform_net: DeformationNetwork,
        ghost_canonical_means: Float[Tensor, "K 3"],
        t_norm: float,
        offsets_sec: Sequence[float] = DEFAULT_GHOST_OFFSETS_SEC,
    ) -> Float[Tensor, "G K 3"]:
        """Evaluate foreground splat poses at temporal offsets [t - 0.30s .. t + 0.45s].

        Uses learned HexPlane deformation inside [0, 1] and smoothed curved-arc extrapolation
        from the TrajectoryForecaster when temporal offsets cross [0, 1] boundaries.
        """
        device = ghost_canonical_means.device
        k_pts = int(ghost_canonical_means.shape[0])
        g = len(offsets_sec)
        if k_pts == 0 or g == 0:
            return torch.empty((g, k_pts, 3), dtype=torch.float32, device=device)

        dur = max(0.1, self.playback_duration_sec)
        b_min = torch.tensor(self.cfg.active_bounds_min, device=device, dtype=torch.float32)
        b_max = torch.tensor(self.cfg.active_bounds_max, device=device, dtype=torch.float32)

        echoes: list[Tensor] = []
        in_clip_indices: list[int] = []
        in_clip_ts: list[float] = []
        past_out: list[tuple[int, float]] = []
        fut_out: list[tuple[int, float]] = []

        for gi, dt_sec in enumerate(offsets_sec):
            tq = t_norm + float(dt_sec) / dur
            if 0.0 <= tq <= 1.0:
                in_clip_indices.append(gi)
                in_clip_ts.append(tq)
            elif tq < 0.0:
                past_out.append((gi, -tq * dur))
            else:
                fut_out.append((gi, (tq - 1.0) * dur))

        echo_slots: list[Tensor | None] = [None] * g
        if in_clip_indices:
            m_in = len(in_clip_ts)
            batched_means = ghost_canonical_means.unsqueeze(0).expand(m_in, k_pts, 3).reshape(m_in * k_pts, 3)
            t_tensor = torch.tensor(in_clip_ts, device=device, dtype=torch.float32).view(m_in, 1, 1)
            batched_t = t_tensor.expand(m_in, k_pts, 1).reshape(m_in * k_pts, 1)
            d_pos, _, _ = deform_net.predict_deltas(batched_means, batched_t)
            pos_in = (batched_means + d_pos).float().view(m_in, k_pts, 3)
            for idx_local, gi in enumerate(in_clip_indices):
                echo_slots[gi] = pos_in[idx_local]

        if fut_out:
            p1, v1, a1, err1 = self._fit_kinematics_window(deform_net, ghost_canonical_means, 1.0, window_dir=-1.0)
            conf1 = torch.exp(-12.0 * err1).clamp(0.05, 1.0)
            v1_s, a1_s = self._spatial_smooth_kinematics(p1, v1, a1, conf1)
            active1 = (v1_s.norm(dim=-1) >= 0.5 * self.cfg.min_motion_threshold) & (err1 <= self.cfg.max_fit_error)
            v1_s = torch.where(active1.unsqueeze(-1), v1_s, torch.zeros_like(v1_s))
            a1_s = torch.where(active1.unsqueeze(-1), a1_s, torch.zeros_like(a1_s))
            for gi, dt_over in fut_out:
                steps = max(2, int(round(dt_over / 0.05)))
                arc = self._rollout_curved_arc(p1, v1_s, a1_s, dt_over / steps, steps, b_min, b_max)
                echo_slots[gi] = arc[:, -1, :]

        if past_out:
            p0, v0, a0, err0 = self._fit_kinematics_window(deform_net, ghost_canonical_means, 0.0, window_dir=1.0)
            conf0 = torch.exp(-12.0 * err0).clamp(0.05, 1.0)
            v0_s, a0_s = self._spatial_smooth_kinematics(p0, v0, a0, conf0)
            active0 = (v0_s.norm(dim=-1) >= 0.5 * self.cfg.min_motion_threshold) & (err0 <= self.cfg.max_fit_error)
            v0_s = torch.where(active0.unsqueeze(-1), v0_s, torch.zeros_like(v0_s))
            a0_s = torch.where(active0.unsqueeze(-1), a0_s, torch.zeros_like(a0_s))
            for gi, dt_under in past_out:
                steps = max(2, int(round(dt_under / 0.05)))
                arc = self._rollout_curved_arc(p0, -v0_s, a0_s, dt_under / steps, steps, b_min, b_max)
                echo_slots[gi] = arc[:, -1, :]

        for slot in echo_slots:
            assert slot is not None
            echoes.append(slot)
        return torch.stack(echoes, dim=0)
