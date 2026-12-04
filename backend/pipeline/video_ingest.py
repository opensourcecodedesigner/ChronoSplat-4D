"""Real-world video ingestion pipeline: Frame extraction -> Depth Anything V2 / Splatt3R / SfM -> Trainer4D -> .c4d."""

from __future__ import annotations

import argparse
import gc
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import imageio.v2 as imageio
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from jaxtyping import Float
from PIL import Image
from torch import Tensor

from backend.config import EngineConfig, load_config
from backend.core.camera import Camera, make_intrinsics
from backend.core.gaussian_store import GaussianStore
from backend.core.rasterizer import GaussianRasterizer
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import TrajectoryForecaster
from backend.pipeline.exporter import export_c4d_replay, export_splat_file
from backend.pipeline.scene_data import DynamicObservation, DynamicSceneDataset
from backend.pipeline.splatt3r_init import SPLATT3R_ROOT, bootstrap_from_image_pair, is_splatt3r_available
from backend.pipeline.trainer_4d import Dynamic4DTrainer, TrainingMetrics

DEPTH_ANYTHING_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


@dataclass(frozen=True)
class IngestionResult:
    """Outputs and telemetry produced by video_ingest."""

    c4d_path: Path
    splat_path: Path
    num_frames_extracted: int
    resolution: tuple[int, int]
    bootstrap_method: str
    metrics: TrainingMetrics


def _compute_target_size(src_w: int, src_h: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Compute aspect-preserving even dimensions bounded by (max_w, max_h)."""
    scale = min(max_w / max(1, src_w), max_h / max(1, src_h), 1.0)
    w = max(64, int(round(src_w * scale)) // 2 * 2)
    h = max(64, int(round(src_h * scale)) // 2 * 2)
    return w, h


def extract_video_frames(
    video_path: str | Path,
    num_frames: int = 40,
    max_width: int = 640,
    max_height: int = 360,
) -> tuple[list[np.ndarray], list[float], tuple[int, int]]:
    """Extract evenly spaced RGB float32 frames in [0, 1] from an .mp4/.mov video."""
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    raw_frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(vpath))
    if cap.isOpened():
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            target_n = min(max(4, num_frames), total)
            indices = np.unique(np.linspace(0, total - 1, target_n, dtype=int))
            for idx in indices.tolist():
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()

    if not raw_frames:
        reader = imageio.get_reader(str(vpath))
        try:
            all_imgs = [np.asarray(fr)[..., :3] for fr in reader]
        finally:
            reader.close()
        if not all_imgs:
            raise RuntimeError(f"Could not decode any frames from {vpath}")
        target_n = min(max(4, num_frames), len(all_imgs))
        indices = np.unique(np.linspace(0, len(all_imgs) - 1, target_n, dtype=int))
        raw_frames = [all_imgs[i] for i in indices.tolist()]

    if len(raw_frames) > num_frames:
        indices = np.unique(np.linspace(0, len(raw_frames) - 1, num_frames, dtype=int))
        raw_frames = [raw_frames[i] for i in indices.tolist()]

    src_h, src_w = raw_frames[0].shape[:2]
    dst_w, dst_h = _compute_target_size(src_w, src_h, max_width, max_height)

    frames_f32: list[np.ndarray] = []
    for rgb in raw_frames:
        if (rgb.shape[1], rgb.shape[0]) != (dst_w, dst_h):
            rgb = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        frames_f32.append(rgb.astype(np.float32) / 255.0)

    n = len(frames_f32)
    timestamps = [i / max(1, n - 1) for i in range(n)]
    return frames_f32, timestamps, (dst_w, dst_h)


def _find_cached_splatt3r_ckpt(explicit_ckpt: str | Path | None) -> Path | None:
    """Locate local Splatt3R checkpoint without making blocking network requests."""
    if explicit_ckpt is not None:
        p = Path(explicit_ckpt)
        return p if p.exists() else None
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id="brandonsmart/splatt3r_v1.0",
            filename="epoch=19-step=1200.ckpt",
            local_files_only=True,
        )
        return Path(cached)
    except Exception:
        return None


def _try_splatt3r_points(
    frames: list[np.ndarray],
    explicit_ckpt: str | Path | None,
    device: torch.device,
) -> tuple[Float[Tensor, "N 3"], Float[Tensor, "N 3"]] | None:
    """Attempt offline-safe Splatt3R geometry bootstrap from keyframe pair."""
    if not is_splatt3r_available():
        return None
    ckpt = _find_cached_splatt3r_ckpt(explicit_ckpt)
    if ckpt is None:
        return None

    try:
        with tempfile.TemporaryDirectory(prefix="splatt3r_pair_") as tmp:
            p0 = Path(tmp) / "frame_0.png"
            p1 = Path(tmp) / "frame_1.png"
            mid = max(1, len(frames) // 4)
            Image.fromarray((frames[0] * 255.0).clip(0, 255).astype(np.uint8)).save(p0)
            Image.fromarray((frames[mid] * 255.0).clip(0, 255).astype(np.uint8)).save(p1)
            return bootstrap_from_image_pair((p0, p1), checkpoint_path=ckpt, device=device)
    except Exception as exc:
        print(f"[video_ingest] Splatt3R unavailable ({exc}); using DepthAnythingV2 + SfM.")
        return None


def _predict_depth_anything_v2(
    frames_rgb: list[np.ndarray],
    frame_indices: list[int],
    device: torch.device,
    batch_size: int = 8,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]] | None:
    """Predict dense monocular depth maps z_cam(u, v) and normalized disparity via Depth Anything V2 Small (FP16).

    Processes frames in small batches so peak VRAM stays well under < 1.0 GB, then releases
    weights before 4DGS training begins.
    """
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        is_cuda = device.type == "cuda"
        dtype = torch.float16 if is_cuda else torch.float32
        processor = AutoImageProcessor.from_pretrained(DEPTH_ANYTHING_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(
            DEPTH_ANYTHING_MODEL_ID, torch_dtype=dtype
        ).to(device)
        model.eval()

        h, w = frames_rgb[0].shape[:2]
        depth_maps: dict[int, np.ndarray] = {}
        disp_norm_maps: dict[int, np.ndarray] = {}
        with torch.no_grad():
            for start in range(0, len(frame_indices), batch_size):
                batch_idx = frame_indices[start : start + batch_size]
                pils = [
                    Image.fromarray((frames_rgb[ki] * 255.0).clip(0, 255).astype(np.uint8))
                    for ki in batch_idx
                ]
                inputs = processor(images=pils, return_tensors="pt")
                inputs = {
                    k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
                    for k, v in inputs.items()
                }
                disp = model(**inputs).predicted_depth  # [B, H', W'], higher = closer
                disp_full = F.interpolate(
                    disp.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
                ).squeeze(1)

                for b_i, ki in enumerate(batch_idx):
                    disp_np = disp_full[b_i].clamp_min(1e-4).cpu().numpy()
                    d95 = float(np.percentile(disp_np, 95))
                    d15 = float(np.percentile(disp_np, 15))
                    d10 = float(np.percentile(disp_np, 10))
                    inv_near, inv_far = 1.0 / 1.15, 1.0 / 5.2
                    a = (inv_near - inv_far) / max(1e-3, d95 - d15)
                    b = inv_near - a * d95
                    inv_z = np.clip(a * disp_np + b, 1.0 / 7.5, 1.0 / 0.9)
                    depth_maps[ki] = (1.0 / inv_z).astype(np.float32)
                    disp_norm_maps[ki] = np.clip((disp_np - d10) / max(1e-3, d95 - d10), 0.0, 1.0).astype(
                        np.float32
                    )

        del model, processor
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        return depth_maps, disp_norm_maps
    except Exception as exc:
        print(f"[video_ingest] DepthAnythingV2 unavailable ({exc}); falling back to flow depth prior.")
        return None


def _estimate_relative_poses_cv(
    frames: list[np.ndarray],
    K_np: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
    """Estimate OpenCV relative SE(3) poses (R_cv_k, t_cv_k) wrt frame 0 + compensated optical flow."""
    n = len(frames)
    grays = [cv2.cvtColor((fr * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY) for fr in frames]

    poses_cv: list[tuple[np.ndarray, np.ndarray]] = [(np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32))]
    pair_flow_rel: list[np.ndarray] = []

    for i in range(1, n):
        prev_g = grays[i - 1]
        cur_g = grays[i]
        prev_R, prev_t = poses_cv[-1]

        flow = cv2.calcOpticalFlowFarneback(
            prev_g, cur_g, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        # Subtract median global flow so camera pan doesn't mark static background as moving
        med_uv = np.median(flow.reshape(-1, 2), axis=0)
        flow_rel = np.linalg.norm(flow - med_uv, axis=-1).astype(np.float32)
        pair_flow_rel.append(flow_rel)

        cur_R, cur_t = prev_R.copy(), prev_t.copy()
        corners = cv2.goodFeaturesToTrack(prev_g, maxCorners=600, qualityLevel=0.01, minDistance=8)
        if corners is not None and len(corners) >= 24:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, corners, None)
            good = status.reshape(-1) == 1
            p1 = corners[good].reshape(-1, 2)
            p2 = next_pts[good].reshape(-1, 2)
            if len(p1) >= 20:
                median_disp = float(np.median(np.linalg.norm(p2 - p1, axis=-1)))
                p25_disp = float(np.percentile(np.linalg.norm(p2 - p1, axis=-1), 25))
                if median_disp >= 2.0 and p25_disp >= 0.8:
                    E, mask = cv2.findEssentialMat(
                        p1, p2, K_np, method=cv2.RANSAC, prob=0.999, threshold=1.5
                    )
                    if E is not None and mask is not None and int(mask.sum()) >= 20:
                        inlier_count, R_rel, t_rel, _ = cv2.recoverPose(E, p1, p2, K_np, mask=mask)
                        if inlier_count >= 16:
                            step_scale = min(0.08, max(0.01, median_disp * 0.003))
                            cur_R = (R_rel @ prev_R).astype(np.float32)
                            cur_t = (R_rel @ prev_t + t_rel.reshape(3) * step_scale).astype(np.float32)

        poses_cv.append((cur_R, cur_t))

    # Map pairwise optical flow to symmetric per-frame motion maps [0..N-1]
    frame_flow_mags: list[np.ndarray] = []
    if not pair_flow_rel:
        h, w = frames[0].shape[:2]
        frame_flow_mags = [np.zeros((h, w), dtype=np.float32) for _ in range(n)]
    else:
        for i in range(n):
            if i == 0:
                frame_flow_mags.append(pair_flow_rel[0])
            elif i == n - 1:
                frame_flow_mags.append(pair_flow_rel[-1])
            else:
                frame_flow_mags.append(np.maximum(pair_flow_rel[i - 1], pair_flow_rel[i]))

    return poses_cv, frame_flow_mags


def _compute_foreground_masks(
    frames: list[np.ndarray],
    disp_norm_maps: dict[int, np.ndarray] | None,
    flow_mags: list[np.ndarray],
) -> list[np.ndarray]:
    """Segment foreground subject(s) using Depth Anything V2 disparity + optical flow magnitude.

    Strips distant background, walls, and sky while preserving close foreground relief and
    actively moving limbs/objects. Returns per-frame soft alpha masks in [0.0, 1.0].
    """
    h, w = frames[0].shape[:2]
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    masks: list[np.ndarray] = []

    for i, _ in enumerate(frames):
        f_mag = flow_mags[i]
        f_hi = max(1.2, float(np.percentile(f_mag, 97)))
        flow_score = np.clip((f_mag - 0.35) / max(0.8, f_hi - 0.35), 0.0, 1.0).astype(np.float32)

        if disp_norm_maps is not None and i in disp_norm_maps:
            d_norm = disp_norm_maps[i]
            fg_depth = np.clip((d_norm - 0.32) / 0.52, 0.0, 1.0)
            # Combine close volumetric relief + active non-sky motion
            score = np.maximum(
                0.76 * fg_depth + 0.52 * flow_score,
                np.where(d_norm > 0.14, 0.92 * flow_score, 0.0),
            ).astype(np.float32)
        else:
            score = flow_score

        thresh = 0.42
        fg_bin = score >= thresh
        fg_frac = float(fg_bin.mean())
        if fg_frac < 0.08:
            # Ensure minimum foreground coverage on subtle motion / flat depth clips
            thresh_adj = max(0.12, float(np.percentile(score, 80)))
            fg_bin = score >= thresh_adj
        elif fg_frac > 0.68:
            # Strip distant wall/background if foreground score was overly permissive
            thresh_adj = float(np.percentile(score, 40))
            fg_bin = score >= thresh_adj

        mask_u8 = (fg_bin.astype(np.uint8)) * 255
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_kernel)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_kernel)
        # Keep slight safety margin around limbs/objects, feather cleanly for pitch-black void
        mask_u8 = cv2.dilate(mask_u8, open_kernel, iterations=1)
        alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (7, 7), 1.4)
        masks.append(np.clip(alpha, 0.0, 1.0).astype(np.float32))

    return masks


def _rotation_between_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute SO(3) rotation matrix aligning unit vector src to unit vector dst."""
    a = src / max(1e-8, float(np.linalg.norm(src)))
    b = dst / max(1e-8, float(np.linalg.norm(dst)))
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-6:
        return np.eye(3, dtype=np.float32) if c > 0 else np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    s = float(np.linalg.norm(v))
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float32,
    )
    R = np.eye(3, dtype=np.float32) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
    return R.astype(np.float32)


def _fit_ground_alignment_and_normalize(
    pts_yup: np.ndarray,
    road_pts_yup: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit dominant road plane via Open3D RANSAC and return (R_align, offset, scale_s) to place road on XZ (+Y up)."""
    R_align = np.eye(3, dtype=np.float32)
    if road_pts_yup.shape[0] >= 100:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(road_pts_yup.astype(np.float64))
        plane_model, inliers = pcd.segment_plane(distance_threshold=0.06, ransac_n=3, num_iterations=300)
        if len(inliers) >= max(40, int(0.25 * road_pts_yup.shape[0])):
            normal = np.array(plane_model[:3], dtype=np.float32)
            normal /= max(1e-8, float(np.linalg.norm(normal)))
            if normal[1] < 0.0:
                normal = -normal
            # Align only if plane normal is within 65 deg of +Y_up (true ground plane)
            if normal[1] > 0.42:
                R_align = _rotation_between_vectors(normal, np.array([0.0, 1.0, 0.0], dtype=np.float32))

    pts_rot = pts_yup @ R_align.T
    road_rot = road_pts_yup @ R_align.T if road_pts_yup.shape[0] > 0 else pts_rot

    # Center horizontally around road centroid and place road plane near y = -0.55
    cx_w = float(np.median(road_rot[:, 0]))
    cz_w = float(np.median(road_rot[:, 2]))
    ry_w = float(np.median(road_rot[:, 1]))

    r_horiz = np.hypot(pts_rot[:, 0] - cx_w, pts_rot[:, 2] - cz_w)
    r85 = max(0.5, float(np.percentile(r_horiz, 85)))
    scale_s = float(np.clip(1.25 / r85, 0.15, 2.5))
    offset = np.array([-cx_w, -ry_w - 0.50 / scale_s, -cz_w], dtype=np.float32)
    return R_align, offset, scale_s


def _lift_3d_cloud_with_depth(
    frames: list[np.ndarray],
    poses_cv: list[tuple[np.ndarray, np.ndarray]],
    flow_mags: list[np.ndarray],
    depth_maps: dict[int, np.ndarray] | None,
    fg_masks: list[np.ndarray] | None,
    K_np: np.ndarray,
    num_samples: int = 45_000,
    fg_only: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Unproject keyframes into aligned (+Y up, horizontal XZ) 3D points & consistent w2c poses."""
    rng = np.random.default_rng(42)
    h, w = frames[0].shape[:2]
    fx, fy, cx, cy = float(K_np[0, 0]), float(K_np[1, 1]), float(K_np[0, 2]), float(K_np[1, 2])
    R_cv_to_yup = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

    n_fr = len(frames)
    key_indices = sorted({0, n_fr // 4, n_fr // 2, (3 * n_fr) // 4, n_fr - 1})
    per_key = max(3000, num_samples // len(key_indices))

    pts_yup_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    road_pts_yup_list: list[np.ndarray] = []

    for ki in key_indices:
        rgb = frames[ki]
        R_cv, t_cv = poses_cv[ki]
        gray = cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_salience = np.sqrt(gx * gx + gy * gy)

        flow_idx = min(ki, max(0, len(flow_mags) - 1))
        flow_norm = (
            flow_mags[flow_idx] / max(1e-3, float(np.percentile(flow_mags[flow_idx], 95)))
            if flow_mags
            else np.zeros((h, w), dtype=np.float32)
        )

        if depth_maps is not None and ki in depth_maps:
            z_map = depth_maps[ki]
            fg_weight = np.where(z_map < 6.2, 1.0, 0.12)
        else:
            ys_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            z_map = np.broadcast_to(3.6 - 1.6 * ys_grid, (h, w)).copy()
            fg_weight = np.ones((h, w), dtype=np.float32)

        salience = 0.25 + 0.55 * np.clip(grad_salience, 0.0, 1.0) + 0.65 * np.clip(flow_norm, 0.0, 1.0)
        if fg_only and fg_masks is not None:
            fg_bin = (fg_masks[ki] >= 0.45).astype(np.float32)
            if float(fg_bin.sum()) >= 64.0:
                prob = fg_bin * salience
            else:
                prob = np.clip(fg_masks[ki], 1e-4, 1.0) * salience
        else:
            prob = fg_weight * salience

        prob_sum = float(prob.sum())
        if prob_sum <= 1e-8:
            prob = np.ones((h, w), dtype=np.float32)
            prob_sum = float(prob.sum())
        prob_flat = (prob / prob_sum).ravel()
        nonzero_count = int((prob_flat > 0.0).sum())
        draw_n = min(per_key, nonzero_count)
        chosen = rng.choice(h * w, size=draw_n, replace=False, p=prob_flat)
        ys = chosen // w
        xs = chosen % w

        z_cam = z_map[ys, xs]
        x_cam = (xs.astype(np.float32) - cx) / fx * z_cam
        y_cam = (ys.astype(np.float32) - cy) / fy * z_cam
        p_cam_k = np.stack([x_cam, y_cam, z_cam], axis=-1)

        p_cam_0 = (p_cam_k - t_cv) @ R_cv
        p_yup = p_cam_0 @ R_cv_to_yup.T

        pts_yup_list.append(p_yup.astype(np.float32))
        cols_list.append(rgb[ys, xs].astype(np.float32))

        road_mask = (ys >= int(0.55 * h)) & (ys <= int(0.95 * h)) & (xs >= int(0.15 * w)) & (xs <= int(0.85 * w)) & (z_cam < 5.8)
        if road_mask.any():
            road_pts_yup_list.append(p_yup[road_mask].astype(np.float32))

    pts_yup_all = np.concatenate(pts_yup_list, axis=0)
    cols_all = np.concatenate(cols_list, axis=0)
    road_yup = np.concatenate(road_pts_yup_list, axis=0) if road_pts_yup_list else pts_yup_all

    R_align, offset, scale_s = _fit_ground_alignment_and_normalize(pts_yup_all, road_yup)
    pts_final = ((pts_yup_all @ R_align.T) + offset) * scale_s

    w2c_aligned: list[np.ndarray] = []
    R_world_to_cv0 = R_cv_to_yup.T @ R_align.T
    for R_cv, t_cv in poses_cv:
        R_w2c = (R_cv @ R_world_to_cv0).astype(np.float32)
        t_w2c = ((t_cv - R_w2c @ offset) * scale_s).astype(np.float32)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = t_w2c
        w2c_aligned.append(w2c)

    return pts_final.astype(np.float32), cols_all.astype(np.float32), w2c_aligned


def build_video_4d_dataset(
    video_path: str | Path,
    num_frames: int = 40,
    max_width: int = 640,
    max_height: int = 360,
    fov_x_deg: float = 55.0,
    splatt3r_ckpt: str | Path | None = None,
    use_depth_anything: bool = True,
    fg_only: bool = True,
    device: torch.device | str = "cuda",
) -> tuple[DynamicSceneDataset, str, tuple[int, int]]:
    """Build a DynamicSceneDataset from a real-world .mp4/.mov video."""
    dev = torch.device(device)
    frames, timestamps, (w, h) = extract_video_frames(
        video_path, num_frames=num_frames, max_width=max_width, max_height=max_height
    )
    fx, fy, cx, cy, K_t = make_intrinsics(w, h, fov_x_deg=fov_x_deg, device="cpu")
    K_np = K_t.numpy()

    poses_cv, flow_mags = _estimate_relative_poses_cv(frames, K_np)

    splatt3r_res = _try_splatt3r_points(frames, splatt3r_ckpt, dev) if not fg_only else None
    if splatt3r_res is not None:
        init_pts, init_cols = splatt3r_res
        R_cv_to_yup = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        w2c_list = []
        for R_cv, t_cv in poses_cv:
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = R_cv @ R_cv_to_yup.T
            w2c[:3, 3] = t_cv
            w2c_list.append(w2c)
        bootstrap_method = f"Splatt3R ({SPLATT3R_ROOT.name})"
    else:
        depth_res = (
            _predict_depth_anything_v2(frames, list(range(len(frames))), dev)
            if use_depth_anything
            else None
        )
        depth_maps, disp_norm_maps = depth_res if depth_res is not None else (None, None)
        fg_masks = _compute_foreground_masks(frames, disp_norm_maps, flow_mags) if fg_only else None

        if fg_only and fg_masks is not None:
            # Composite stripped background onto pure #000000 void so 4DGS never grows smoky bg splats
            frames = [
                (fr * alpha[..., None]).astype(np.float32)
                for fr, alpha in zip(frames, fg_masks)
            ]

        pts_np, cols_np, w2c_list = _lift_3d_cloud_with_depth(
            frames,
            poses_cv,
            flow_mags,
            depth_maps,
            fg_masks,
            K_np,
            num_samples=45_000 if fg_only else 28_000,
            fg_only=fg_only,
        )
        init_pts = torch.from_numpy(pts_np)
        init_cols = torch.from_numpy(cols_np)
        if depth_maps is not None:
            bootstrap_method = "DepthAnythingV2-Small+FGStrip" if fg_only else "DepthAnythingV2-Small+GroundAlign"
        else:
            bootstrap_method = "OpticalFlow+FGStrip" if fg_only else "OpticalFlow+GroundAlign"

    init_pts = init_pts.clamp(-1.85, 1.85)

    train_obs: list[DynamicObservation] = []
    test_obs: list[DynamicObservation] = []
    for idx, (fr, t, w2c_np) in enumerate(zip(frames, timestamps, w2c_list)):
        cam = Camera(
            width=w,
            height=h,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            viewmat=torch.from_numpy(w2c_np),
            timestamp=t,
        )
        obs = DynamicObservation(camera=cam, image=torch.from_numpy(fr), timestamp=t)
        if idx > 0 and idx < len(frames) - 1 and idx % 6 == 0:
            test_obs.append(obs)
        else:
            train_obs.append(obs)

    if not test_obs:
        test_obs = [train_obs[len(train_obs) // 2]]

    dataset = DynamicSceneDataset(
        train_obs=train_obs,
        test_obs=test_obs,
        init_points=init_pts,
        init_colors=init_cols,
        scene_extent=2.4,
    )
    return dataset, bootstrap_method, (w, h)


def ingest_video(
    video_path: str | Path,
    output_c4d: str | Path,
    config_path: str | Path | None = None,
    num_frames: int = 40,
    max_width: int = 640,
    max_height: int = 360,
    iterations: int = 1200,
    splatt3r_ckpt: str | Path | None = None,
    use_depth_anything: bool = True,
    fg_only: bool = True,
    verbose: bool = True,
    progress_callback: Callable[[int, str], None] | None = None,
) -> IngestionResult:
    """Ingest a real video clip, train 4D Gaussians within <4.2 GB VRAM, and export .c4d."""
    cfg: EngineConfig = load_config(config_path)
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")

    if progress_callback is not None:
        progress_callback(5, "Extracting frames & running depth segmentation...")

    dataset, bootstrap_method, (w, h) = build_video_4d_dataset(
        video_path=video_path,
        num_frames=num_frames,
        max_width=max_width,
        max_height=max_height,
        splatt3r_ckpt=splatt3r_ckpt,
        use_depth_anything=use_depth_anything,
        fg_only=fg_only,
        device=device,
    )

    cfg.rasterizer.width = w
    cfg.rasterizer.height = h
    cfg.trainer.warmup_static_iters = min(120, max(20, iterations // 6))
    if fg_only:
        cfg.rasterizer.background = (0.0, 0.0, 0.0)
        cfg.gaussian_store.max_world_scale = min(cfg.gaussian_store.max_world_scale, 0.018)

    if verbose:
        print(
            f"[video_ingest] Extracted {len(dataset.train_obs) + len(dataset.test_obs)} frames "
            f"at {w}x{h} | bootstrap={bootstrap_method} | fg_only={fg_only} "
            f"| max_scale={cfg.gaussian_store.max_world_scale:.4f} | init_pts={dataset.init_points.shape[0]}"
        )

    store = GaussianStore(cfg.gaussian_store, device=device)
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    rasterizer = GaussianRasterizer(cfg.rasterizer, cfg.hardware)
    forecaster = TrajectoryForecaster(
        cfg.forecaster, playback_duration_sec=cfg.streaming.playback_duration_sec
    ).to(device)

    trainer = Dynamic4DTrainer(cfg, store, deform_net, rasterizer)
    if progress_callback is not None:
        progress_callback(15, "Training 4D Gaussians...")

    def _on_train_step(step: int, total: int) -> None:
        if progress_callback is not None:
            pct = 15 + int(70 * (step / max(1, total)))
            progress_callback(min(85, pct), f"Training 4D Gaussians ({step}/{total})...")

    metrics = trainer.train(dataset, iterations=iterations, verbose=verbose, progress_callback=_on_train_step)

    if progress_callback is not None:
        progress_callback(88, "Baking .c4d trajectory & ghost echoes...")

    out_c4d = Path(output_c4d)
    num_keyframes = min(32, max(12, len(dataset.train_obs) + len(dataset.test_obs)))
    c4d_path = export_c4d_replay(
        out_c4d,
        store,
        deform_net,
        forecaster,
        num_keyframes=num_keyframes,
        max_splats=cfg.streaming.max_stream_splats,
    )
    with torch.no_grad():
        s0 = deform_net(
            store.means,
            store.scales_raw,
            store.quats,
            0.0,
            min_scale=cfg.gaussian_store.min_world_scale,
            max_scale=cfg.gaussian_store.max_world_scale,
        )
    splat_path = export_splat_file(
        out_c4d.with_suffix(".splat"),
        s0.means,
        s0.scales,
        s0.quats,
        store.opacities,
        store.sh0,
    )

    if verbose:
        print(
            f"[video_ingest] Exported {c4d_path} ({c4d_path.stat().st_size / (1024**2):.2f} MB) | "
            f"PSNR={metrics.test_psnr_db:.2f} dB | SSIM={metrics.test_ssim:.4f} | "
            f"peak_vram={metrics.peak_vram_gb:.3f} GB (< {cfg.hardware.vram_ceiling_gb:.2f} GB)"
        )

    return IngestionResult(
        c4d_path=c4d_path,
        splat_path=splat_path,
        num_frames_extracted=len(dataset.train_obs) + len(dataset.test_obs),
        resolution=(w, h),
        bootstrap_method=bootstrap_method,
        metrics=metrics,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChronoSplat-4D Real-World Video Ingestion CLI")
    parser.add_argument("--video", type=Path, required=True, help="Input .mp4/.mov video path")
    parser.add_argument("--output", type=Path, default=Path("outputs/real_scene.c4d"), help="Output .c4d path")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path")
    parser.add_argument("--num-frames", type=int, default=40, help="Number of frames to sample (30-60 recommended)")
    parser.add_argument("--max-width", type=int, default=640, help="Max downscaled frame width")
    parser.add_argument("--max-height", type=int, default=360, help="Max downscaled frame height")
    parser.add_argument("--iters", type=int, default=1200, help="4D training iterations")
    parser.add_argument("--splatt3r-ckpt", type=Path, default=None, help="Optional local Splatt3R checkpoint")
    parser.add_argument("--no-depth-anything", action="store_true", help="Disable Depth Anything V2 lifting")
    parser.add_argument(
        "--fg-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip background/sky/walls so Gaussians spawn only on foreground subject(s)",
    )
    args = parser.parse_args(argv)

    ingest_video(
        video_path=args.video,
        output_c4d=args.output,
        config_path=args.config,
        num_frames=args.num_frames,
        max_width=args.max_width,
        max_height=args.max_height,
        iterations=args.iters,
        splatt3r_ckpt=args.splatt3r_ckpt,
        use_depth_anything=not args.no_depth_anything,
        fg_only=args.fg_only,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
