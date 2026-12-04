"""Compact binary FP16 frame + trajectory + ghost-echo wire protocol (CS4D v1/v2)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np
import torch
from jaxtyping import Float, UInt8
from torch import Tensor

CS4D_MAGIC = b"CS4D"
CS4D_VERSION = 1
CS4D_VERSION_GHOST = 2
HEADER_FORMAT = "<4sIIIIIffffff"
HEADER_BYTES = struct.calcsize(HEADER_FORMAT)  # 48 bytes
GHOST_META_FORMAT = "<II"
GHOST_META_BYTES = struct.calcsize(GHOST_META_FORMAT)  # 8 bytes


@dataclass(frozen=True)
class TelemetryPacket:
    """Per-frame GPU & latency telemetry packed into the CS4D header."""

    frame_id: int
    timestamp_norm: float
    horizon_sec: float
    fps: float
    latency_ms: float
    vram_used_gb: float
    vram_ceiling_gb: float


@dataclass(frozen=True)
class DecodedStreamFrame:
    """Decoded CS4D frame for verification and testing."""

    telemetry: TelemetryPacket
    means_f16: np.ndarray  # [N, 3] float16
    scales_f16: np.ndarray  # [N, 3] float16
    quats_f16: np.ndarray  # [N, 4] float16
    rgba_u8: np.ndarray  # [N, 4] uint8
    anchor_positions_f16: np.ndarray  # [M, 3] float16
    future_positions_f16: np.ndarray  # [M, S, 3] float16
    confidences_u8: np.ndarray  # [M] uint8
    ghost_offsets_f32: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
    ghost_indices_u32: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.uint32))
    ghost_positions_f16: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 3), dtype=np.float16))


def encode_stream_frame(
    telemetry: TelemetryPacket,
    means: Float[Tensor, "N 3"],
    scales: Float[Tensor, "N 3"],
    quats: Float[Tensor, "N 4"],
    rgb_u8: UInt8[Tensor, "N 3"],
    opacities_u8: UInt8[Tensor, "N"],
    anchor_positions: Float[Tensor, "M 3"],
    future_positions: Float[Tensor, "M S 3"],
    confidences: Float[Tensor, "M"],
    ghost_offsets: Float[Tensor, "G"] | None = None,
    ghost_indices: Tensor | None = None,
    ghost_positions: Float[Tensor, "G K 3"] | None = None,
) -> bytes:
    """Serialize deformed 3D Gaussians + future trajectories (+ optional v2 ghost echoes) into CS4D."""
    n = int(means.shape[0])
    m = int(anchor_positions.shape[0])
    s = int(future_positions.shape[1]) if m > 0 else int(future_positions.shape[1] if future_positions.ndim == 3 else 0)

    has_ghost = (
        ghost_offsets is not None
        and ghost_indices is not None
        and ghost_positions is not None
        and ghost_offsets.numel() > 0
        and ghost_indices.numel() > 0
    )
    version = CS4D_VERSION_GHOST if has_ghost else CS4D_VERSION

    header = struct.pack(
        HEADER_FORMAT,
        CS4D_MAGIC,
        version,
        int(telemetry.frame_id),
        n,
        m,
        s,
        float(telemetry.timestamp_norm),
        float(telemetry.horizon_sec),
        float(telemetry.fps),
        float(telemetry.latency_ms),
        float(telemetry.vram_used_gb),
        float(telemetry.vram_ceiling_gb),
    )

    chunks: list[bytes] = [header]
    with torch.no_grad():
        if has_ghost:
            assert ghost_offsets is not None and ghost_indices is not None and ghost_positions is not None
            g_cnt = int(ghost_offsets.shape[0])
            k_cnt = int(ghost_indices.shape[0])
            chunks.append(struct.pack(GHOST_META_FORMAT, g_cnt, k_cnt))
            chunks.append(ghost_offsets.detach().to(torch.float32).cpu().numpy().tobytes())

        geom_f16 = (
            torch.cat(
                [
                    means.detach().reshape(-1).to(torch.float16),
                    scales.detach().reshape(-1).to(torch.float16),
                    quats.detach().reshape(-1).to(torch.float16),
                ]
            )
            .cpu()
            .numpy()
        )
        rgba_np = torch.cat([rgb_u8, opacities_u8.unsqueeze(-1)], dim=-1).detach().to(torch.uint8).cpu().numpy()
        traj_f16 = (
            torch.cat(
                [
                    anchor_positions.detach().reshape(-1).to(torch.float16),
                    future_positions.detach().reshape(-1).to(torch.float16),
                ]
            )
            .cpu()
            .numpy()
        )
        conf_np = (confidences.clamp(0.0, 1.0) * 255.0).round().detach().to(torch.uint8).cpu().numpy()

        chunks.extend([geom_f16.tobytes(), rgba_np.tobytes(), traj_f16.tobytes(), conf_np.tobytes()])

        if has_ghost:
            assert ghost_indices is not None and ghost_positions is not None
            chunks.append(ghost_indices.detach().to(torch.int64).cpu().numpy().astype(np.uint32).tobytes())
            chunks.append(ghost_positions.detach().reshape(-1).to(torch.float16).cpu().numpy().tobytes())

    return b"".join(chunks)


def decode_stream_frame(payload: bytes) -> DecodedStreamFrame:
    """Decode a binary CS4D v1 or v2 frame back into numpy arrays (used in tests & diagnostics)."""
    if len(payload) < HEADER_BYTES:
        raise ValueError(f"Packet too short: {len(payload)} < {HEADER_BYTES}")

    (
        magic,
        version,
        frame_id,
        n,
        m,
        s,
        t_norm,
        horizon_sec,
        fps,
        latency_ms,
        vram_used_gb,
        vram_ceiling_gb,
    ) = struct.unpack(HEADER_FORMAT, payload[:HEADER_BYTES])

    if magic != CS4D_MAGIC or version not in (CS4D_VERSION, CS4D_VERSION_GHOST):
        raise ValueError(f"Invalid CS4D header: magic={magic!r}, version={version}")

    off = HEADER_BYTES
    g_cnt = 0
    k_cnt = 0
    ghost_offsets_f32 = np.empty((0,), dtype=np.float32)
    ghost_indices_u32 = np.empty((0,), dtype=np.uint32)
    ghost_positions_f16 = np.empty((0, 0, 3), dtype=np.float16)

    if version >= CS4D_VERSION_GHOST:
        g_cnt, k_cnt = struct.unpack(GHOST_META_FORMAT, payload[off : off + GHOST_META_BYTES])
        off += GHOST_META_BYTES
        ghost_offsets_f32 = np.frombuffer(payload, dtype=np.float32, count=g_cnt, offset=off).copy()
        off += g_cnt * 4

    means_f16 = np.frombuffer(payload, dtype=np.float16, count=n * 3, offset=off).reshape(n, 3).copy()
    off += n * 3 * 2
    scales_f16 = np.frombuffer(payload, dtype=np.float16, count=n * 3, offset=off).reshape(n, 3).copy()
    off += n * 3 * 2
    quats_f16 = np.frombuffer(payload, dtype=np.float16, count=n * 4, offset=off).reshape(n, 4).copy()
    off += n * 4 * 2
    rgba_u8 = np.frombuffer(payload, dtype=np.uint8, count=n * 4, offset=off).reshape(n, 4).copy()
    off += n * 4

    anchor_positions_f16 = (
        np.frombuffer(payload, dtype=np.float16, count=m * 3, offset=off).reshape(m, 3).copy()
    )
    off += m * 3 * 2
    future_positions_f16 = (
        np.frombuffer(payload, dtype=np.float16, count=m * s * 3, offset=off).reshape(m, s, 3).copy()
    )
    off += m * s * 3 * 2
    confidences_u8 = np.frombuffer(payload, dtype=np.uint8, count=m, offset=off).copy()
    off += m

    if version >= CS4D_VERSION_GHOST and g_cnt > 0 and k_cnt > 0:
        ghost_indices_u32 = np.frombuffer(payload, dtype=np.uint32, count=k_cnt, offset=off).copy()
        off += k_cnt * 4
        ghost_positions_f16 = (
            np.frombuffer(payload, dtype=np.float16, count=g_cnt * k_cnt * 3, offset=off)
            .reshape(g_cnt, k_cnt, 3)
            .copy()
        )

    return DecodedStreamFrame(
        telemetry=TelemetryPacket(
            frame_id=frame_id,
            timestamp_norm=t_norm,
            horizon_sec=horizon_sec,
            fps=fps,
            latency_ms=latency_ms,
            vram_used_gb=vram_used_gb,
            vram_ceiling_gb=vram_ceiling_gb,
        ),
        means_f16=means_f16,
        scales_f16=scales_f16,
        quats_f16=quats_f16,
        rgba_u8=rgba_u8,
        anchor_positions_f16=anchor_positions_f16,
        future_positions_f16=future_positions_f16,
        confidences_u8=confidences_u8,
        ghost_offsets_f32=ghost_offsets_f32,
        ghost_indices_u32=ghost_indices_u32,
        ghost_positions_f16=ghost_positions_f16,
    )
