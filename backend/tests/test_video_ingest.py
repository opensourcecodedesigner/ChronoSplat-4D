"""Verification tests for real-world video ingestion pipeline (backend/pipeline/video_ingest.py)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from backend.config import load_config
from backend.pipeline.exporter import load_c4d_replay
from backend.pipeline.video_ingest import extract_video_frames, ingest_video


def _write_test_mp4(path: Path, width: int = 800, height: int = 450, num_frames: int = 36) -> Path:
    """Render an authentic MP4 clip with a moving textured foreground and static background."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 24.0, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"

    # Static textured background (checkerboard + subtle gradient)
    yy, xx = np.mgrid[0:height, 0:width]
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    checker = (((xx // 40) + (yy // 40)) % 2).astype(np.uint8)
    bg[..., 0] = 35 + 25 * checker
    bg[..., 1] = 45 + 30 * checker
    bg[..., 2] = 65 + 35 * checker

    for i in range(num_frames):
        frame = bg.copy()
        t = i / max(1, num_frames - 1)
        # Camera pan / parallax + moving colored disc
        cx = int(width * (0.28 + 0.44 * t))
        cy = int(height * (0.45 + 0.14 * np.sin(2.0 * np.pi * t)))
        cv2.circle(frame, (cx, cy), 56, (30, 190, 245), -1)
        cv2.circle(frame, (cx - 14, cy - 12), 18, (245, 220, 90), -1)
        writer.write(frame)
    writer.release()
    return path


def test_video_extract_and_ingest_to_c4d(tmp_path: Path) -> None:
    video_path = _write_test_mp4(tmp_path / "sample_clip.mp4", width=800, height=450, num_frames=36)
    frames, timestamps, (w, h) = extract_video_frames(video_path, num_frames=30, max_width=640, max_height=360)
    assert len(frames) == 30
    assert (w, h) == (640, 360)
    assert abs(timestamps[0] - 0.0) < 1e-6 and abs(timestamps[-1] - 1.0) < 1e-6

    out_c4d = tmp_path / "real_scene.c4d"
    res = ingest_video(
        video_path=video_path,
        output_c4d=out_c4d,
        num_frames=30,
        max_width=640,
        max_height=360,
        iterations=120,
        verbose=False,
    )

    cfg = load_config()
    assert res.c4d_path.exists()
    assert res.splat_path.exists()
    assert res.resolution == (640, 360)
    assert res.metrics.peak_vram_gb < cfg.hardware.vram_ceiling_gb
    assert torch.cuda.is_available() is False or res.metrics.final_num_splats <= cfg.gaussian_store.max_splats

    meta, opa_u8, rgb_u8, c4d_frames = load_c4d_replay(res.c4d_path)
    assert meta["num_frames"] >= 12
    assert len(c4d_frames) == meta["num_frames"]
    assert opa_u8.shape[0] == rgb_u8.shape[0] > 0
