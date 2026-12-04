"""Unit and integration tests for Meta DyNeRF multi-camera ingestion (backend/pipeline/dynerf_ingest.py)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from backend.config import load_config
from backend.pipeline.dynerf_ingest import (
    build_dynerf_dataset,
    ingest_dynerf_scene,
    load_llff_poses_bounds,
)
from backend.pipeline.exporter import load_c4d_replay


def _make_llff_pose_row(
    eye: np.ndarray,
    target: np.ndarray,
    h_src: float = 2028.0,
    w_src: float = 2704.0,
    focal_src: float = 1900.0,
    near: float = 1.2,
    far: float = 12.0,
) -> np.ndarray:
    """Build one LLFF poses_bounds row [down, right, backwards | t | H, W, f | near, far]."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    up = up / np.linalg.norm(up)
    down = -up
    backwards = -fwd

    pose_3x5 = np.zeros((3, 5), dtype=np.float64)
    pose_3x5[:, 0] = down
    pose_3x5[:, 1] = right
    pose_3x5[:, 2] = backwards
    pose_3x5[:, 3] = eye
    pose_3x5[:, 4] = np.array([h_src, w_src, focal_src], dtype=np.float64)
    return np.concatenate([pose_3x5.reshape(15), np.array([near, far], dtype=np.float64)])


def _write_synthetic_dynerf_scene(scene_dir: Path, num_cams: int = 4, num_frames: int = 8) -> Path:
    scene_dir.mkdir(parents=True, exist_ok=True)
    target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    rows: list[np.ndarray] = []

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w_vid, h_vid = 338, 254

    for ci in range(num_cams):
        x_off = -0.6 + 0.4 * ci
        eye = np.array([x_off, 0.15, 3.0], dtype=np.float64)
        rows.append(_make_llff_pose_row(eye=eye, target=target, near=1.5, far=8.0))

        vpath = scene_dir / f"cam{ci:02d}.mp4"
        writer = cv2.VideoWriter(str(vpath), fourcc, 30.0, (w_vid, h_vid))
        assert writer.isOpened()
        for fi in range(num_frames):
            img = np.full((h_vid, w_vid, 3), (38, 48, 62), dtype=np.uint8)
            cv2.rectangle(img, (24, 24), (w_vid - 24, h_vid - 24), (72, 84, 96), 2)
            cx = int(w_vid * (0.35 + 0.3 * (fi / max(1, num_frames - 1))) - ci * 8)
            cy = int(h_vid * 0.5)
            cv2.circle(img, (cx, cy), 34, (40, 190, 245), -1)
            writer.write(img)
        writer.release()

    np.save(str(scene_dir / "poses_bounds.npy"), np.stack(rows, axis=0))
    return scene_dir


def test_llff_poses_bounds_to_opencv_w2c(tmp_path: Path) -> None:
    eye = np.array([0.5, 0.2, 3.5], dtype=np.float64)
    target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    row0 = _make_llff_pose_row(eye=eye, target=target, h_src=2028.0, w_src=2704.0, focal_src=1920.0)
    row1 = _make_llff_pose_row(eye=eye + np.array([0.4, 0.0, 0.0]), target=target)
    np.save(str(tmp_path / "poses_bounds.npy"), np.stack([row0, row1], axis=0))

    specs = load_llff_poses_bounds(tmp_path, target_width=676, target_height=507)
    assert len(specs) == 2
    s0 = specs[0]
    assert (s0.width, s0.height) == (676, 507)
    assert abs(s0.fx - 480.0) < 1e-4 and abs(s0.fy - 480.0) < 1e-4
    assert abs(s0.cx - 338.0) < 1e-4 and abs(s0.cy - 253.5) < 1e-4
    assert np.isclose(np.linalg.det(s0.w2c_cv[:3, :3]), 1.0, atol=1e-5)

    # Known target point strictly along camera optical forward ray must project near principal point
    p_hom = np.array([target[0], target[1], target[2], 1.0], dtype=np.float32)
    p_cam = (s0.w2c_cv @ p_hom)[:3]
    assert p_cam[2] > 0.0
    u = s0.fx * (p_cam[0] / p_cam[2]) + s0.cx
    v = s0.fy * (p_cam[1] / p_cam[2]) + s0.cy
    assert abs(u - s0.cx) < 1e-2 and abs(v - s0.cy) < 1e-2

    # Point shifted +right and +down in world must yield positive OpenCV +X and +Y offsets
    right_world = s0.c2w_cv[:3, 0]
    down_world = s0.c2w_cv[:3, 1]
    p_offset = np.append(target + 0.25 * right_world + 0.15 * down_world, 1.0).astype(np.float32)
    p_off_cam = (s0.w2c_cv @ p_offset)[:3]
    assert p_off_cam[0] > 0.20 and p_off_cam[1] > 0.10


def test_dynerf_cam00_holdout_and_multiview_ingest(tmp_path: Path) -> None:
    scene_dir = _write_synthetic_dynerf_scene(tmp_path / "sear_steak_synth", num_cams=4, num_frames=8)

    dataset, n_cams, n_t = build_dynerf_dataset(
        scene_dir=scene_dir,
        start_frame=1,
        num_frames=6,
        target_width=338,
        target_height=254,
        holdout_cam=0,
        use_depth_anything=False,
        device="cpu",
    )
    assert n_cams == 4
    assert n_t == 6
    # cam00 is held out exclusively in test_obs (6 frames); cam01..cam03 in train_obs (18 frames)
    assert len(dataset.test_obs) == 6
    assert len(dataset.train_obs) == 18
    assert dataset.train_obs[0].image.dtype == torch.uint8
    assert tuple(dataset.train_obs[0].image.shape) == (254, 338, 3)
    assert abs(dataset.test_obs[0].timestamp - 0.0) < 1e-6
    assert abs(dataset.test_obs[-1].timestamp - 1.0) < 1e-6
    assert dataset.init_points.shape[0] > 5_000

    # Ensure test camera extrinsics match none of the training camera extrinsics
    test_pos = dataset.test_obs[0].camera.position
    train_positions = torch.stack([obs.camera.position for obs in dataset.train_obs])
    min_dist = (train_positions - test_pos).norm(dim=-1).min().item()
    assert min_dist > 0.1, "Held-out cam00 leaked into train_obs!"

    out_c4d = tmp_path / "dynerf_test.c4d"
    res = ingest_dynerf_scene(
        scene_dir=scene_dir,
        output_c4d=out_c4d,
        start_frame=1,
        num_frames=6,
        target_width=338,
        target_height=254,
        iterations=40,
        holdout_cam=0,
        use_depth_anything=False,
        verbose=False,
    )
    cfg = load_config()
    assert res.c4d_path.exists()
    assert res.splat_path.exists()
    assert res.metrics.peak_vram_gb < cfg.hardware.vram_ceiling_gb
    assert res.metrics.test_psnr_db > 5.0
    meta, _, _, frames = load_c4d_replay(res.c4d_path)
    assert meta["version"] == 2
    assert len(frames) >= 12
