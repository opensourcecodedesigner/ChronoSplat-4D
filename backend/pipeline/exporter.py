"""Compact binary 4D replay (.c4d) and standard 3D Gaussian (.splat) exporter."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from backend.core.gaussian_store import GaussianStore, sh0_to_rgb
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import DEFAULT_GHOST_OFFSETS_SEC, TrajectoryForecaster

C4D_MAGIC = b"C4D1"
C4D_VERSION = 2
# Standard 32-byte .splat record used by @mkkellogg/gaussian-splats-3d / antimatter15:
# float32 xyz (12B) + float32 scale (12B) + uint8 rgba (4B) + uint8 rot_u8 (4B) = 32 bytes
SPLAT_RECORD_BYTES = 32


@dataclass(frozen=True)
class C4DReplayFrame:
    """Single decoded keyframe from a .c4d replay archive."""

    timestamp_norm: float
    means_f16: np.ndarray  # [N, 3] float16
    scales_f16: np.ndarray  # [N, 3] float16
    quats_f16: np.ndarray  # [N, 4] float16
    anchor_indices: np.ndarray  # [M] uint32
    future_positions_f16: np.ndarray  # [M, S, 3] float16
    ghost_positions_f16: np.ndarray | None = None  # [G, K, 3] float16


def export_splat_file(
    path: str | Path,
    means: Float[Tensor, "N 3"],
    scales: Float[Tensor, "N 3"],
    quats: Float[Tensor, "N 4"],
    opacities: Float[Tensor, "N"],
    sh0: Float[Tensor, "N 1 3"],
) -> Path:
    """Export static or single-timestamp Gaussians to standard 32-byte .splat format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        # Sort descending by scale*opacity importance as recommended for web splat loaders
        importance = opacities * scales.prod(dim=-1).clamp_min(1e-12)
        order = torch.argsort(importance, descending=True)

        xyz = means[order].detach().cpu().numpy().astype(np.float32)
        scl = scales[order].detach().cpu().numpy().astype(np.float32)
        rgb = sh0_to_rgb(sh0[order].squeeze(1)).detach().cpu().numpy()
        opa = opacities[order].detach().cpu().numpy()
        rgba = np.clip(np.concatenate([rgb, opa[:, None]], axis=-1) * 255.0, 0, 255).astype(np.uint8)

        q = quats[order].detach().cpu().numpy()
        q_norm = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8, None)
        rot_u8 = np.clip(q_norm * 128.0 + 128.0, 0, 255).astype(np.uint8)

        n = xyz.shape[0]
        rec = np.empty(
            n,
            dtype=np.dtype(
                [
                    ("xyz", np.float32, 3),
                    ("scale", np.float32, 3),
                    ("rgba", np.uint8, 4),
                    ("rot", np.uint8, 4),
                ]
            ),
        )
        rec["xyz"] = xyz
        rec["scale"] = scl
        rec["rgba"] = rgba
        rec["rot"] = rot_u8
        out_path.write_bytes(rec.tobytes())

    return out_path


def select_ghost_splat_indices(
    canonical_means: Float[Tensor, "N 3"],
    opacities: Float[Tensor, "N"],
    deform_net: DeformationNetwork,
    max_ghost_splats: int = 8192,
) -> Tensor:
    """Select balanced high-motion + surface-strided foreground splat indices for ghost echoes."""
    n = int(canonical_means.shape[0])
    target_k = min(max_ghost_splats, n)
    if n == 0 or target_k == 0:
        return torch.empty((0,), dtype=torch.int64, device=canonical_means.device)
    if target_k == n:
        return torch.arange(n, dtype=torch.int64, device=canonical_means.device)

    with torch.no_grad():
        visible = opacities >= 0.06
        vis_idx = torch.nonzero(visible, as_tuple=False).squeeze(-1)
        if vis_idx.numel() < min(256, target_k):
            vis_idx = torch.arange(n, dtype=torch.int64, device=canonical_means.device)

        if vis_idx.numel() <= target_k:
            return vis_idx.sort().values

        # Score temporal displacement variance across the clip so moving limbs/objects get dense echoes
        probe_pts = canonical_means[vis_idx]
        t_probes = (0.0, 0.25, 0.5, 0.75, 1.0)
        deltas = [deform_net.predict_deltas(probe_pts, tp)[0].float() for tp in t_probes]
        stack_d = torch.stack(deltas, dim=0)  # [5, V, 3]
        motion_span = (stack_d.max(dim=0).values - stack_d.min(dim=0).values).norm(dim=-1)

        half_k = target_k // 2
        top_motion_local = torch.topk(motion_span, min(half_k, vis_idx.numel())).indices
        chosen_mask = torch.zeros(vis_idx.numel(), dtype=torch.bool, device=canonical_means.device)
        chosen_mask[top_motion_local] = True

        rem_needed = target_k - int(chosen_mask.sum().item())
        if rem_needed > 0:
            rem_local = torch.nonzero(~chosen_mask, as_tuple=False).squeeze(-1)
            stride_idx = torch.linspace(0, rem_local.numel() - 1, rem_needed, dtype=torch.int64, device=canonical_means.device)
            chosen_mask[rem_local[stride_idx]] = True

        return vis_idx[chosen_mask].sort().values


def export_c4d_replay(
    path: str | Path,
    store: GaussianStore,
    deform_net: DeformationNetwork,
    forecaster: TrajectoryForecaster,
    num_keyframes: int = 32,
    max_splats: int = 150_000,
    max_ghost_splats: int = 8192,
) -> Path:
    """Export a compact binary FP16 .c4d 4D replay archive with baked trajectories & 6 ghost echoes.

    Binary layout (v2):
      - Header: magic(4s='C4D1'), version(u32=2), num_splats(u32), num_frames(u32),
                num_future_steps(u32), horizon_sec(f32)
      - Ghost header (v2): num_ghost_offsets(u32=G), num_ghost_splats(u32=K),
                ghost_offsets_sec[G, f32], ghost_indices[K, u32]
      - Base static appearance: opacities_u8[N], rgb_u8[N, 3]
      - Per keyframe (num_frames):
          t_norm(f32), num_anchors(u32),
          means_f16[N, 3], scales_f16[N, 3], quats_f16[N, 4],
          anchor_indices[M, u32], future_positions_f16[M, S, 3],
          ghost_positions_f16[G, K, 3]
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        n_total = store.num_splats
        if n_total > max_splats:
            keep = torch.topk(store.opacities, max_splats).indices.sort().values
        else:
            keep = torch.arange(n_total, device=store.means.device)

        n = int(keep.numel())
        c_means = store.means[keep]
        c_scales_raw = store.scales_raw[keep]
        c_quats = store.quats[keep]
        c_opas = store.opacities[keep]
        opacities_u8 = (c_opas.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        rgb_u8 = (
            (sh0_to_rgb(store.sh0[keep].squeeze(1)).clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .cpu()
            .numpy()
        )

        num_steps = forecaster.cfg.num_future_steps
        horizon = forecaster.cfg.horizon_sec

        offsets_sec = DEFAULT_GHOST_OFFSETS_SEC
        ghost_idx = select_ghost_splat_indices(c_means, c_opas, deform_net, max_ghost_splats=max_ghost_splats)
        ghost_c_means = c_means[ghost_idx] if ghost_idx.numel() > 0 else c_means[:0]
        g_count = len(offsets_sec)
        k_count = int(ghost_idx.numel())
        offsets_f32 = np.asarray(offsets_sec, dtype=np.float32)
        ghost_idx_u32 = ghost_idx.to(torch.int64).cpu().numpy().astype(np.uint32)

        with out_path.open("wb") as fh:
            fh.write(struct.pack("<4sIIIIf", C4D_MAGIC, C4D_VERSION, n, num_keyframes, num_steps, horizon))
            fh.write(struct.pack("<II", g_count, k_count))
            fh.write(offsets_f32.tobytes())
            fh.write(ghost_idx_u32.tobytes())
            fh.write(opacities_u8.tobytes())
            fh.write(rgb_u8.tobytes())

            for fi in range(num_keyframes):
                t_norm = float(fi) / max(1, num_keyframes - 1)
                state = deform_net(
                    c_means,
                    c_scales_raw,
                    c_quats,
                    t_norm,
                    min_scale=store.cfg.min_world_scale,
                    max_scale=store.cfg.max_world_scale,
                )
                forecast = forecaster.forecast(deform_net, c_means, t_norm, stride=16)
                ghost_pos = forecaster.predict_ghost_echoes(
                    deform_net, ghost_c_means, t_norm, offsets_sec=offsets_sec
                )

                m_f16 = state.means.to(torch.float16).cpu().numpy()
                s_f16 = state.scales.to(torch.float16).cpu().numpy()
                q_f16 = state.quats.to(torch.float16).cpu().numpy()
                anc = forecast.anchor_indices.to(torch.int64).cpu().numpy().astype(np.uint32)
                fut = forecast.future_positions.to(torch.float16).cpu().numpy()
                gh_f16 = ghost_pos.to(torch.float16).cpu().numpy()

                fh.write(struct.pack("<fI", t_norm, int(anc.shape[0])))
                fh.write(m_f16.tobytes())
                fh.write(s_f16.tobytes())
                fh.write(q_f16.tobytes())
                fh.write(anc.tobytes())
                fh.write(fut.tobytes())
                fh.write(gh_f16.tobytes())

    return out_path


def load_c4d_replay(path: str | Path) -> tuple[dict[str, object], np.ndarray, np.ndarray, list[C4DReplayFrame]]:
    """Load and validate a v1 or v2 .c4d binary 4D replay archive."""
    raw = Path(path).read_bytes()
    header_sz = struct.calcsize("<4sIIIIf")
    magic, version, n, num_frames, num_steps, horizon = struct.unpack("<4sIIIIf", raw[:header_sz])
    if magic != C4D_MAGIC or version not in (1, 2):
        raise ValueError(f"Invalid .c4d header: magic={magic!r}, version={version}")
    offset = header_sz

    g_count = 0
    k_count = 0
    ghost_offsets_sec = np.empty((0,), dtype=np.float32)
    ghost_indices = np.empty((0,), dtype=np.uint32)
    if version >= 2:
        g_count, k_count = struct.unpack("<II", raw[offset : offset + 8])
        offset += 8
        ghost_offsets_sec = np.frombuffer(raw, dtype=np.float32, count=g_count, offset=offset).copy()
        offset += g_count * 4
        ghost_indices = np.frombuffer(raw, dtype=np.uint32, count=k_count, offset=offset).copy()
        offset += k_count * 4

    opacities_u8 = np.frombuffer(raw, dtype=np.uint8, count=n, offset=offset).copy()
    offset += n
    rgb_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3, offset=offset).reshape(n, 3).copy()
    offset += n * 3

    frames: list[C4DReplayFrame] = []
    for _ in range(num_frames):
        t_norm, m_count = struct.unpack("<fI", raw[offset : offset + 8])
        offset += 8
        means_f16 = np.frombuffer(raw, dtype=np.float16, count=n * 3, offset=offset).reshape(n, 3).copy()
        offset += n * 3 * 2
        scales_f16 = np.frombuffer(raw, dtype=np.float16, count=n * 3, offset=offset).reshape(n, 3).copy()
        offset += n * 3 * 2
        quats_f16 = np.frombuffer(raw, dtype=np.float16, count=n * 4, offset=offset).reshape(n, 4).copy()
        offset += n * 4 * 2
        anchor_indices = np.frombuffer(raw, dtype=np.uint32, count=m_count, offset=offset).copy()
        offset += m_count * 4
        future_f16 = (
            np.frombuffer(raw, dtype=np.float16, count=m_count * num_steps * 3, offset=offset)
            .reshape(m_count, num_steps, 3)
            .copy()
        )
        offset += m_count * num_steps * 3 * 2

        ghost_pos_f16: np.ndarray | None = None
        if version >= 2 and g_count > 0 and k_count > 0:
            ghost_pos_f16 = (
                np.frombuffer(raw, dtype=np.float16, count=g_count * k_count * 3, offset=offset)
                .reshape(g_count, k_count, 3)
                .copy()
            )
            offset += g_count * k_count * 3 * 2

        frames.append(
            C4DReplayFrame(
                timestamp_norm=t_norm,
                means_f16=means_f16,
                scales_f16=scales_f16,
                quats_f16=quats_f16,
                anchor_indices=anchor_indices,
                future_positions_f16=future_f16,
                ghost_positions_f16=ghost_pos_f16,
            )
        )

    meta: dict[str, object] = {
        "version": version,
        "num_splats": n,
        "num_frames": num_frames,
        "num_future_steps": num_steps,
        "horizon_sec": horizon,
        "num_ghost_offsets": g_count,
        "num_ghost_splats": k_count,
        "ghost_offsets_sec": ghost_offsets_sec,
        "ghost_indices": ghost_indices,
    }
    return meta, opacities_u8, rgb_u8, frames
