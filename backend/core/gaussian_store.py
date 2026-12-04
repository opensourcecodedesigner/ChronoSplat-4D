"""Canonical 3D Gaussian store with bounded adaptive densification, pruning, and VRAM guards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int64
from scipy.spatial import cKDTree
from torch import Tensor

from backend.config import GaussianStoreConfig

C0 = 0.28209479177387814


def rgb_to_sh0(rgb: Float[Tensor, "N 3"]) -> Float[Tensor, "N 3"]:
    """Convert linear RGB in [0, 1] to degree-0 Spherical Harmonics coefficients."""
    return (rgb - 0.5) / C0


def sh0_to_rgb(sh0: Float[Tensor, "N 3"]) -> Float[Tensor, "N 3"]:
    """Convert degree-0 SH coefficients back to clamped RGB in [0, 1]."""
    return (sh0 * C0 + 0.5).clamp(0.0, 1.0)


def inverse_sigmoid(x: Tensor) -> Tensor:
    """Numerically safe logit transform for opacity initialization."""
    x_clamped = x.clamp(1e-5, 1.0 - 1e-5)
    return torch.log(x_clamped / (1.0 - x_clamped))


def build_rotation_from_quats(quats: Float[Tensor, "N 4"]) -> Float[Tensor, "N 3 3"]:
    """Convert unit quaternions (w, x, y, z) to 3x3 rotation matrices."""
    q = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


@dataclass(frozen=True)
class PruneDensifyStats:
    """Telemetry returned after an adaptive densify/prune step."""

    before_count: int
    cloned: int
    split: int
    pruned: int
    after_count: int
    emergency_pruned: bool = False


class GaussianStore(nn.Module):
    """Canonical 3D Gaussian scene store bounded by a strict max_splats VRAM budget."""

    def __init__(self, cfg: GaussianStoreConfig, device: torch.device | str = "cuda") -> None:
        super().__init__()
        self.cfg = cfg
        self._device = torch.device(device)
        self.sh_degree = cfg.sh_degree
        self.num_sh_rest = (cfg.sh_degree + 1) ** 2 - 1

        # Empty placeholders replaced by initialize_from_points()
        self.means = nn.Parameter(torch.empty((0, 3), device=self._device, dtype=torch.float32))
        self.scales_raw = nn.Parameter(torch.empty((0, 3), device=self._device, dtype=torch.float32))
        self.quats_raw = nn.Parameter(torch.empty((0, 4), device=self._device, dtype=torch.float32))
        self.opacities_raw = nn.Parameter(torch.empty((0, 1), device=self._device, dtype=torch.float32))
        self.sh0 = nn.Parameter(torch.empty((0, 1, 3), device=self._device, dtype=torch.float32))
        self.shN = nn.Parameter(
            torch.empty((0, self.num_sh_rest, 3), device=self._device, dtype=torch.float32)
        )

        self.register_buffer("xyz_grad_accum", torch.empty((0,), device=self._device, dtype=torch.float32))
        self.register_buffer("grad_denom", torch.empty((0,), device=self._device, dtype=torch.float32))
        self.register_buffer("max_radii2d", torch.empty((0,), device=self._device, dtype=torch.float32))

    @property
    def num_splats(self) -> int:
        return int(self.means.shape[0])

    @property
    def scales(self) -> Float[Tensor, "N 3"]:
        return torch.exp(self.scales_raw).clamp(self.cfg.min_world_scale, self.cfg.max_world_scale)

    @property
    def quats(self) -> Float[Tensor, "N 4"]:
        return self.quats_raw / self.quats_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @property
    def opacities(self) -> Float[Tensor, "N"]:
        return torch.sigmoid(self.opacities_raw).squeeze(-1)

    @property
    def sh_coeffs(self) -> Float[Tensor, "N K 3"]:
        if self.num_sh_rest == 0:
            return self.sh0
        return torch.cat([self.sh0, self.shN], dim=1)

    def initialize_from_points(
        self,
        points: Float[Tensor, "N 3"],
        colors: Float[Tensor, "N 3"],
        init_opacity: float = 0.35,
    ) -> None:
        """Initialize canonical Gaussians from a point cloud using k-NN isotropic scales."""
        if points.shape[0] > self.cfg.max_splats:
            idx = torch.randperm(points.shape[0], device=points.device)[: self.cfg.max_splats]
            points = points[idx]
            colors = colors[idx]

        n = int(points.shape[0])
        pts_np = points.detach().cpu().numpy().astype(np.float32)
        k = min(4, n)
        if n >= 4:
            tree = cKDTree(pts_np)
            dists, _ = tree.query(pts_np, k=k)
            mean_sq_dist = np.mean(np.square(dists[:, 1:]), axis=1)
            init_scale = np.sqrt(np.clip(mean_sq_dist, 1e-6, self.cfg.max_world_scale**2))
        else:
            init_scale = np.full((n,), 0.02, dtype=np.float32)

        scales_t = torch.from_numpy(init_scale).to(device=self._device, dtype=torch.float32)
        log_scales = torch.log(scales_t.clamp(self.cfg.min_world_scale, self.cfg.max_world_scale))
        log_scales = log_scales.unsqueeze(-1).repeat(1, 3)

        quats = torch.zeros((n, 4), device=self._device, dtype=torch.float32)
        quats[:, 0] = 1.0

        opacities = inverse_sigmoid(
            torch.full((n, 1), init_opacity, device=self._device, dtype=torch.float32)
        )
        sh0 = rgb_to_sh0(colors.to(device=self._device, dtype=torch.float32).clamp(0.0, 1.0)).unsqueeze(1)
        shN = torch.zeros((n, self.num_sh_rest, 3), device=self._device, dtype=torch.float32)

        self.means = nn.Parameter(points.to(device=self._device, dtype=torch.float32).clone())
        self.scales_raw = nn.Parameter(log_scales)
        self.quats_raw = nn.Parameter(quats)
        self.opacities_raw = nn.Parameter(opacities)
        self.sh0 = nn.Parameter(sh0)
        self.shN = nn.Parameter(shN)

        self._reset_stats(n)

    def initialize_from_open3d(self, pcd: Any, init_opacity: float = 0.35) -> None:
        """Initialize canonical Gaussians from an open3d.geometry.PointCloud."""
        pts = np.asarray(pcd.points, dtype=np.float32)
        if pcd.has_colors():
            cols = np.asarray(pcd.colors, dtype=np.float32)
        else:
            cols = np.full_like(pts, 0.7)
        self.initialize_from_points(
            torch.from_numpy(pts),
            torch.from_numpy(cols),
            init_opacity=init_opacity,
        )

    def _reset_stats(self, n: int) -> None:
        self.xyz_grad_accum = torch.zeros((n,), device=self._device, dtype=torch.float32)
        self.grad_denom = torch.zeros((n,), device=self._device, dtype=torch.float32)
        self.max_radii2d = torch.zeros((n,), device=self._device, dtype=torch.float32)

    @torch.no_grad()
    def record_2d_stats(
        self,
        means2d_grad: Tensor,
        radii: Tensor,
        gaussian_ids: Int64[Tensor, "M"] | None = None,
    ) -> None:
        """Accumulate screen-space gradient norms and max projected radii."""
        if gaussian_ids is not None:
            # packed=True: means2d_grad is [M, 2] or [1, M, 2], radii is [M] or [M, 2]
            grad_norm = means2d_grad.reshape(-1, 2).norm(dim=-1)
            if radii.ndim == 2:
                rad = radii.max(dim=-1).values.float()
            else:
                rad = radii.reshape(-1).float()
            valid = rad > 0
            ids = gaussian_ids[valid]
            self.xyz_grad_accum.index_add_(0, ids, grad_norm[valid])
            self.grad_denom.index_add_(0, ids, torch.ones_like(grad_norm[valid]))
            current_max = self.max_radii2d[ids]
            self.max_radii2d[ids] = torch.maximum(current_max, rad[valid])
        else:
            # packed=False: means2d_grad is [C, N, 2], radii is [C, N] or [C, N, 2]
            grad_norm = means2d_grad.norm(dim=-1).sum(dim=0)
            rad = radii.max(dim=-1).values if radii.ndim == 3 else radii
            rad_max = rad.max(dim=0).values.float()
            visible = rad_max > 0
            self.xyz_grad_accum[visible] += grad_norm[visible]
            self.grad_denom[visible] += 1.0
            self.max_radii2d[visible] = torch.maximum(self.max_radii2d[visible], rad_max[visible])

    def _param_dict(self) -> dict[str, nn.Parameter]:
        return {
            "means": self.means,
            "scales_raw": self.scales_raw,
            "quats_raw": self.quats_raw,
            "opacities_raw": self.opacities_raw,
            "sh0": self.sh0,
            "shN": self.shN,
        }

    def _replace_parameters(
        self,
        new_tensors: dict[str, Tensor],
        optimizer: torch.optim.Optimizer | None = None,
        keep_mask: Bool[Tensor, "N"] | None = None,
        append_count: int = 0,
    ) -> None:
        """Replace parameter tensors and synchronize Adam optimizer state safely."""
        param_map = self._param_dict()
        for name, tensor in new_tensors.items():
            old_param = param_map[name]
            new_param = nn.Parameter(tensor.detach().requires_grad_(True))
            setattr(self, name, new_param)

            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                for i, p in enumerate(group["params"]):
                    if p is old_param:
                        old_state = optimizer.state.pop(old_param, None)
                        group["params"][i] = new_param
                        if old_state:
                            new_state: dict[str, Any] = {}
                            for k, v in old_state.items():
                                if isinstance(v, Tensor) and v.ndim > 0 and keep_mask is not None:
                                    kept = v[keep_mask]
                                    if append_count > 0:
                                        pad_shape = (append_count, *kept.shape[1:])
                                        pad = torch.zeros(pad_shape, device=kept.device, dtype=kept.dtype)
                                        new_state[k] = torch.cat([kept, pad], dim=0)
                                    else:
                                        new_state[k] = kept
                                else:
                                    new_state[k] = v
                            optimizer.state[new_param] = new_state
                        break

    @torch.no_grad()
    def prune_and_densify(
        self,
        scene_extent: float,
        optimizer: torch.optim.Optimizer | None = None,
        allow_densify: bool = True,
    ) -> PruneDensifyStats:
        """Adaptive gradient densification + bounded opacity/scale pruning."""
        before = self.num_splats
        if before == 0:
            return PruneDensifyStats(0, 0, 0, 0, 0)

        avg_grad = self.xyz_grad_accum / self.grad_denom.clamp_min(1.0)
        scales_act = self.scales
        max_scale = scales_act.max(dim=-1).values
        opacities_act = self.opacities

        n_cloned = 0
        n_split = 0
        headroom = max(0, self.cfg.max_splats - before)

        new_parts: dict[str, list[Tensor]] = {
            k: [] for k in ("means", "scales_raw", "quats_raw", "opacities_raw", "sh0", "shN")
        }

        if allow_densify and headroom > 0:
            high_grad = avg_grad >= self.cfg.grad_threshold
            size_thresh = self.cfg.percent_dense * scene_extent

            clone_mask = high_grad & (max_scale <= size_thresh)
            split_mask = high_grad & (max_scale > size_thresh)

            clone_idx = torch.nonzero(clone_mask, as_tuple=False).squeeze(-1)
            split_idx = torch.nonzero(split_mask, as_tuple=False).squeeze(-1)

            # Respect strict max_splats headroom (prioritize highest gradients)
            if clone_idx.numel() + split_idx.numel() * 2 > headroom:
                clone_budget = min(clone_idx.numel(), headroom // 2)
                if clone_idx.numel() > clone_budget:
                    top = torch.topk(avg_grad[clone_idx], clone_budget).indices
                    clone_idx = clone_idx[top]
                rem_budget = max(0, headroom - clone_idx.numel())
                split_budget = min(split_idx.numel(), rem_budget // 2)
                if split_idx.numel() > split_budget:
                    top = torch.topk(avg_grad[split_idx], split_budget).indices
                    split_idx = split_idx[top]

            if clone_idx.numel() > 0:
                n_cloned = int(clone_idx.numel())
                new_parts["means"].append(self.means[clone_idx])
                new_parts["scales_raw"].append(self.scales_raw[clone_idx])
                new_parts["quats_raw"].append(self.quats_raw[clone_idx])
                new_parts["opacities_raw"].append(self.opacities_raw[clone_idx])
                new_parts["sh0"].append(self.sh0[clone_idx])
                new_parts["shN"].append(self.shN[clone_idx])

            if split_idx.numel() > 0:
                n_split = int(split_idx.numel())
                num_samples = 2
                stds = scales_act[split_idx].repeat(num_samples, 1)
                samples = torch.randn_like(stds) * stds
                rots = build_rotation_from_quats(self.quats[split_idx]).repeat(num_samples, 1, 1)
                split_means = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.means[split_idx].repeat(
                    num_samples, 1
                )
                split_scales_raw = torch.log(
                    (scales_act[split_idx] / (0.8 * num_samples)).clamp(
                        self.cfg.min_world_scale, self.cfg.max_world_scale
                    )
                ).repeat(num_samples, 1)

                new_parts["means"].append(split_means)
                new_parts["scales_raw"].append(split_scales_raw)
                new_parts["quats_raw"].append(self.quats_raw[split_idx].repeat(num_samples, 1))
                new_parts["opacities_raw"].append(self.opacities_raw[split_idx].repeat(num_samples, 1))
                new_parts["sh0"].append(self.sh0[split_idx].repeat(num_samples, 1, 1))
                new_parts["shN"].append(self.shN[split_idx].repeat(num_samples, 1, 1))

        # Prune invalid, transparent, or oversized splats from existing set
        finite_mask = torch.isfinite(self.means).all(dim=-1) & torch.isfinite(self.scales_raw).all(dim=-1)
        keep_existing = (
            finite_mask
            & (opacities_act >= self.cfg.min_opacity)
            & (max_scale <= self.cfg.max_world_scale)
        )
        n_pruned = int((~keep_existing).sum().item())

        current = self._param_dict()
        merged: dict[str, Tensor] = {}
        appended = sum(t.shape[0] for t in new_parts["means"])
        for name, param in current.items():
            kept = param.data[keep_existing]
            if appended > 0:
                merged[name] = torch.cat([kept, *new_parts[name]], dim=0)
            else:
                merged[name] = kept

        # Strictly clamp world scales after densification so clones/updates never grow giant floaters
        min_log_s = math.log(self.cfg.min_world_scale)
        max_log_s = math.log(self.cfg.max_world_scale)
        merged["scales_raw"] = merged["scales_raw"].clamp(min_log_s, max_log_s)

        # Hard cap enforcement
        if merged["means"].shape[0] > self.cfg.max_splats:
            keep_top = torch.topk(
                torch.sigmoid(merged["opacities_raw"]).squeeze(-1), self.cfg.max_splats
            ).indices
            for name in merged:
                merged[name] = merged[name][keep_top]
            appended = 0
            keep_existing = None

        self._replace_parameters(merged, optimizer=optimizer, keep_mask=keep_existing, append_count=appended)
        self._reset_stats(self.num_splats)

        return PruneDensifyStats(
            before_count=before,
            cloned=n_cloned,
            split=n_split,
            pruned=n_pruned,
            after_count=self.num_splats,
        )

    @torch.no_grad()
    def emergency_vram_prune(
        self,
        keep_ratio: float = 0.80,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> int:
        """Drop lowest-opacity splats immediately when GPU VRAM nears ceiling."""
        before = self.num_splats
        target = max(1024, int(math.floor(before * keep_ratio)))
        if target >= before:
            return 0
        scores = self.opacities
        top_idx = torch.topk(scores, target).indices.sort().values
        keep_mask = torch.zeros(before, dtype=torch.bool, device=self._device)
        keep_mask[top_idx] = True

        merged = {name: param.data[keep_mask] for name, param in self._param_dict().items()}
        self._replace_parameters(merged, optimizer=optimizer, keep_mask=keep_mask, append_count=0)
        self._reset_stats(self.num_splats)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return before - self.num_splats

    @torch.no_grad()
    def shrink_and_clamp_scales(
        self,
        shrink_factor: float = 0.92,
        trigger_ratio: float = 0.70,
    ) -> int:
        """Gently shrink oversized Gaussians and clamp scales to [min_world_scale, max_world_scale]."""
        if self.num_splats == 0:
            return 0
        min_log_s = math.log(self.cfg.min_world_scale)
        max_log_s = math.log(self.cfg.max_world_scale)
        max_axis = self.scales.max(dim=-1).values
        oversized = max_axis > (self.cfg.max_world_scale * trigger_ratio)
        affected = int(oversized.sum().item())
        if affected > 0 and 0.0 < shrink_factor < 1.0:
            self.scales_raw.data[oversized] += math.log(shrink_factor)
        self.scales_raw.data.clamp_(min_log_s, max_log_s)
        return affected

    @torch.no_grad()
    def reset_opacities(self, max_opacity: float = 0.05) -> None:
        """Softly reset overly opaque Gaussians to encourage cleaner geometry."""
        target_raw = inverse_sigmoid(
            torch.full_like(self.opacities_raw, max_opacity)
        )
        self.opacities_raw.data.copy_(torch.minimum(self.opacities_raw.data, target_raw))

    @torch.no_grad()
    def export_fp16_arrays(
        self,
        deformed_means: Float[Tensor, "N 3"] | None = None,
        deformed_scales: Float[Tensor, "N 3"] | None = None,
        deformed_quats: Float[Tensor, "N 4"] | None = None,
        max_splats: int | None = None,
    ) -> dict[str, Tensor]:
        """Return compact FP16 tensors suitable for WebSocket streaming or binary export."""
        means = deformed_means if deformed_means is not None else self.means
        scales = deformed_scales if deformed_scales is not None else self.scales
        quats = deformed_quats if deformed_quats is not None else self.quats
        opacities = self.opacities
        rgb = sh0_to_rgb(self.sh0.squeeze(1))

        if max_splats is not None and means.shape[0] > max_splats:
            idx = torch.topk(opacities, max_splats).indices
            means = means[idx]
            scales = scales[idx]
            quats = quats[idx]
            opacities = opacities[idx]
            rgb = rgb[idx]

        return {
            "means_f16": means.to(torch.float16).contiguous(),
            "scales_f16": scales.to(torch.float16).contiguous(),
            "quats_f16": quats.to(torch.float16).contiguous(),
            "opacities_u8": (opacities.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous(),
            "rgb_u8": (rgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous(),
        }
