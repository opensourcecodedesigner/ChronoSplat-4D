"""Meta Neural 3D Video (DyNeRF / Plenoptic Video) multi-camera ingestion pipeline.

Parses LLFF `poses_bounds.npy`, extracts synchronized multi-camera windows (`cam00.mp4`
held out strictly for unseen-view PSNR/SSIM evaluation), lifts a calibrated multi-view
3D point cloud via FP16 Depth Anything V2 + Open3D voxel downsampling, trains full-scene
4D Gaussians within the 4.20 GB RTX 4050 VRAM cap, and exports a .c4d v2 replay.
"""

from __future__ import annotations

import argparse
import gc
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from PIL import Image

from backend.config import EngineConfig, load_config
from backend.core.camera import Camera
from backend.core.gaussian_store import GaussianStore
from backend.core.rasterizer import GaussianRasterizer
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import TrajectoryForecaster
from backend.pipeline.clean_c4d import clean_c4d_archive
from backend.pipeline.exporter import export_c4d_replay, export_splat_file
from backend.pipeline.scene_data import DynamicObservation, DynamicSceneDataset
from backend.pipeline.trainer_4d import Dynamic4DTrainer, TrainingMetrics

DEPTH_ANYTHING_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
# LLFF basis [down, right, backwards] -> OpenCV basis [right, down, forward]
_LLFF_TO_OPENCV = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class LLFFCameraSpec:
    """Calibrated camera parameters converted from LLFF poses_bounds.npy to OpenCV."""

    cam_index: int
    c2w_cv: np.ndarray  # [4, 4] float32
    w2c_cv: np.ndarray  # [4, 4] float32
    near: float
    far: float
    src_height: int
    src_width: int
    src_focal: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class DyNeRFIngestionResult:
    """Outputs and unseen-camera evaluation metrics produced by dynerf_ingest."""

    c4d_path: Path
    splat_path: Path
    num_cameras: int
    num_train_cameras: int
    num_frames_per_cam: int
    resolution: tuple[int, int]
    init_num_points: int
    metrics: TrainingMetrics


def _natural_cam_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 10**9, path.name)


def discover_camera_videos(scene_dir: Path, expected_count: int) -> list[Path]:
    """Discover sorted cam*.mp4 video files matching rows of poses_bounds.npy."""
    videos = sorted(scene_dir.glob("cam*.mp4"), key=_natural_cam_key)
    if not videos:
        raise FileNotFoundError(f"No cam*.mp4 files found in {scene_dir}")
    if len(videos) != expected_count:
        raise ValueError(
            f"Camera video count ({len(videos)}) does not match poses_bounds.npy rows ({expected_count})."
        )
    return videos


def load_llff_poses_bounds(
    scene_dir: str | Path,
    target_width: int = 676,
    target_height: int = 507,
) -> list[LLFFCameraSpec]:
    """Parse LLFF poses_bounds.npy ([N, 17]) into OpenCV c2w/w2c poses and rescaled intrinsics."""
    pb_path = Path(scene_dir) / "poses_bounds.npy"
    if not pb_path.exists():
        raise FileNotFoundError(f"poses_bounds.npy not found at {pb_path}")

    raw = np.load(str(pb_path)).astype(np.float64)
    if raw.ndim != 2 or raw.shape[1] != 17:
        raise ValueError(f"Expected poses_bounds.npy shape [N, 17], got {raw.shape}")

    poses_3x5 = raw[:, :15].reshape(-1, 3, 5)
    bounds = raw[:, 15:17]
    specs: list[LLFFCameraSpec] = []

    for i in range(poses_3x5.shape[0]):
        r_llff = poses_3x5[i, :, :3]
        t_llff = poses_3x5[i, :, 3]
        h_src, w_src, f_src = float(poses_3x5[i, 0, 4]), float(poses_3x5[i, 1, 4]), float(poses_3x5[i, 2, 4])

        # Project rotation onto nearest proper SO(3) and remap [down, right, backwards] -> [right, down, forward]
        u, _, vt = np.linalg.svd(r_llff)
        r_ortho = u @ vt
        if np.linalg.det(r_ortho) < 0.0:
            u[:, -1] *= -1.0
            r_ortho = u @ vt
        r_cv = r_ortho @ _LLFF_TO_OPENCV

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = r_cv.astype(np.float32)
        c2w[:3, 3] = t_llff.astype(np.float32)

        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = r_cv.T.astype(np.float32)
        w2c[:3, 3] = (-(r_cv.T @ t_llff)).astype(np.float32)

        sx = target_width / max(1.0, w_src)
        sy = target_height / max(1.0, h_src)
        fx = float(f_src * sx)
        fy = float(f_src * sy)
        cx = 0.5 * float(target_width)
        cy = 0.5 * float(target_height)

        near = max(0.05, float(bounds[i, 0]))
        far = max(near + 0.5, float(bounds[i, 1]))
        specs.append(
            LLFFCameraSpec(
                cam_index=i,
                c2w_cv=c2w,
                w2c_cv=w2c,
                near=near,
                far=far,
                src_height=int(round(h_src)),
                src_width=int(round(w_src)),
                src_focal=f_src,
                width=target_width,
                height=target_height,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
            )
        )

    return specs


def extract_synchronized_frames(
    video_paths: list[Path],
    start_frame: int = 0,
    num_frames: int = 60,
    target_size: tuple[int, int] = (676, 507),
) -> list[torch.Tensor]:
    """Extract synchronized [T, H, W, 3] uint8 CPU tensors across all camera videos."""
    dst_w, dst_h = target_size
    cam_tensors: list[torch.Tensor] = []

    for vpath in video_paths:
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open camera video: {vpath}")
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames_list: list[np.ndarray] = []
        for _ in range(num_frames):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if (bgr.shape[1], bgr.shape[0]) != (dst_w, dst_h):
                bgr = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames_list.append(rgb)
        cap.release()

        if not frames_list:
            raise RuntimeError(f"Decoded 0 frames from {vpath} starting at frame {start_frame}")
        stacked = np.stack(frames_list, axis=0).astype(np.uint8)
        cam_tensors.append(torch.from_numpy(stacked))

    min_len = min(int(t.shape[0]) for t in cam_tensors)
    return [t[:min_len] for t in cam_tensors]


def _predict_disparities_for_keyframes(
    images_u8: list[np.ndarray],
    device: torch.device,
) -> list[np.ndarray] | None:
    """Run FP16 Depth-Anything-V2-Small-hf on keyframe views, then release VRAM."""
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        is_cuda = device.type == "cuda"
        dtype = torch.float16 if is_cuda else torch.float32
        processor = AutoImageProcessor.from_pretrained(DEPTH_ANYTHING_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(
            DEPTH_ANYTHING_MODEL_ID, torch_dtype=dtype
        ).to(device)
        model.eval()

        h, w = images_u8[0].shape[:2]
        disp_maps: list[np.ndarray] = []
        with torch.no_grad():
            pils = [Image.fromarray(img) for img in images_u8]
            inputs = processor(images=pils, return_tensors="pt")
            inputs = {
                k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
                for k, v in inputs.items()
            }
            disp = model(**inputs).predicted_depth
            disp_full = F.interpolate(
                disp.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
            ).squeeze(1)
            for i in range(len(images_u8)):
                disp_maps.append(disp_full[i].clamp_min(1e-4).cpu().numpy().astype(np.float32))

        del model, processor, inputs, disp, disp_full
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        return disp_maps
    except Exception as exc:
        print(f"[dynerf_ingest] DepthAnythingV2 unavailable ({exc}); falling back to mid-bounds prior.")
        return None


def _compute_world_normalization(
    cams: list[LLFFCameraSpec],
    pts_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute upright rigid rotation, centroid shift, and scale normalizing scene into [-1.6, 1.6]."""
    # OpenCV +Y is down, so camera up = -c2w[:, 1]; camera forward = +c2w[:, 2]
    avg_up = np.mean([-c.c2w_cv[:3, 1] for c in cams], axis=0)
    avg_fwd = np.mean([c.c2w_cv[:3, 2] for c in cams], axis=0)
    y_axis = avg_up / max(1e-8, float(np.linalg.norm(avg_up)))
    z_axis = -avg_fwd
    z_axis = z_axis - np.dot(z_axis, y_axis) * y_axis
    z_axis = z_axis / max(1e-8, float(np.linalg.norm(z_axis)))
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / max(1e-8, float(np.linalg.norm(x_axis)))
    # Rows of R_world express world axes in the new upright (+Y up, +Z back) viewer basis
    r_world = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float32)

    pts_rot = pts_world @ r_world.T
    center = np.median(pts_rot, axis=0).astype(np.float32)
    centered = pts_rot - center
    radii = np.linalg.norm(centered, axis=-1)
    r85 = max(0.25, float(np.percentile(radii, 85)))
    scale_s = float(np.clip(1.30 / r85, 0.05, 10.0))
    return r_world, -center, scale_s


def _voxel_downsample_target(
    pts: np.ndarray,
    cols: np.ndarray,
    target_min: int = 60_000,
    target_max: int = 80_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Open3D voxel downsampling tuned to produce 60k-80k balanced 3D points."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64))

    bbox = pts.max(axis=0) - pts.min(axis=0)
    diag = max(1e-3, float(np.linalg.norm(bbox)))
    voxel = diag / 155.0

    best_pts, best_cols = pts, cols
    for _ in range(4):
        down = pcd.voxel_down_sample(voxel_size=voxel)
        n_down = len(down.points)
        if target_min <= n_down <= target_max:
            return np.asarray(down.points, dtype=np.float32), np.asarray(down.colors, dtype=np.float32)
        if n_down > target_max:
            best_pts = np.asarray(down.points, dtype=np.float32)
            best_cols = np.asarray(down.colors, dtype=np.float32)
            voxel *= (n_down / 72_000.0) ** (1.0 / 3.0)
        else:
            voxel *= max(0.55, (n_down / 72_000.0) ** (1.0 / 3.0))

    if best_pts.shape[0] > target_max:
        rng = np.random.default_rng(42)
        sel = rng.choice(best_pts.shape[0], size=72_000, replace=False)
        best_pts = best_pts[sel]
        best_cols = best_cols[sel]
    return best_pts.astype(np.float32), best_cols.astype(np.float32)


def _initialize_multiview_pointcloud(
    cam_tensors: list[torch.Tensor],
    cam_specs: list[LLFFCameraSpec],
    train_indices: list[int],
    device: torch.device,
    use_depth_anything: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[LLFFCameraSpec]]:
    """Lift calibrated 3D point cloud from 4-6 spread training views using LLFF near/far bounds."""
    n_key = min(6, len(train_indices))
    sel_pos = np.unique(np.linspace(0, len(train_indices) - 1, n_key, dtype=int))
    key_cam_ids = [train_indices[p] for p in sel_pos.tolist()]

    key_imgs_u8 = [cam_tensors[cid][0].numpy() for cid in key_cam_ids]
    disp_maps = _predict_disparities_for_keyframes(key_imgs_u8, device) if use_depth_anything else None

    rng = np.random.default_rng(42)
    pts_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    per_cam_samples = max(25_000, 180_000 // len(key_cam_ids))

    for local_i, cid in enumerate(key_cam_ids):
        spec = cam_specs[cid]
        rgb_u8 = key_imgs_u8[local_i]
        h, w = rgb_u8.shape[:2]

        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        salience = 0.25 + 0.75 * np.clip(np.hypot(gx, gy), 0.0, 1.0)
        prob = (salience / salience.sum()).ravel()
        chosen = rng.choice(h * w, size=min(per_cam_samples, h * w), replace=False, p=prob)
        ys = chosen // w
        xs = chosen % w

        far_eff = min(spec.far, spec.near * 8.0)
        inv_near = 1.0 / spec.near
        inv_far = 1.0 / far_eff

        if disp_maps is not None:
            disp_np = disp_maps[local_i]
            d98 = float(np.percentile(disp_np, 98))
            d02 = float(np.percentile(disp_np, 2))
            a = (inv_near - inv_far) / max(1e-4, d98 - d02)
            b = inv_near - a * d98
            inv_z = np.clip(a * disp_np[ys, xs] + b, inv_far, inv_near)
            z_cam = (1.0 / inv_z).astype(np.float32)
        else:
            z_cam = np.linspace(spec.near * 1.15, far_eff * 0.75, len(ys), dtype=np.float32)

        x_cam = ((xs.astype(np.float32) - spec.cx) / spec.fx) * z_cam
        y_cam = ((ys.astype(np.float32) - spec.cy) / spec.fy) * z_cam
        p_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        r_c2w = spec.c2w_cv[:3, :3]
        t_c2w = spec.c2w_cv[:3, 3]
        p_world = (p_cam @ r_c2w.T) + t_c2w

        pts_list.append(p_world.astype(np.float32))
        cols_list.append((rgb_u8[ys, xs].astype(np.float32)) / 255.0)

    pts_raw = np.concatenate(pts_list, axis=0)
    cols_raw = np.concatenate(cols_list, axis=0)
    pts_down, cols_down = _voxel_downsample_target(pts_raw, cols_raw, target_min=60_000, target_max=80_000)

    r_world, offset, scale_s = _compute_world_normalization(cam_specs, pts_down)
    pts_norm = (((pts_down @ r_world.T) + offset) * scale_s).astype(np.float32)

    norm_specs: list[LLFFCameraSpec] = []
    for spec in cam_specs:
        r_c2w_n = (r_world @ spec.c2w_cv[:3, :3]).astype(np.float32)
        pos_n = (((spec.c2w_cv[:3, 3] @ r_world.T) + offset) * scale_s).astype(np.float32)
        c2w_n = np.eye(4, dtype=np.float32)
        c2w_n[:3, :3] = r_c2w_n
        c2w_n[:3, 3] = pos_n

        w2c_n = np.eye(4, dtype=np.float32)
        w2c_n[:3, :3] = r_c2w_n.T
        w2c_n[:3, 3] = -(r_c2w_n.T @ pos_n)

        norm_specs.append(
            LLFFCameraSpec(
                cam_index=spec.cam_index,
                c2w_cv=c2w_n,
                w2c_cv=w2c_n,
                near=spec.near * scale_s,
                far=spec.far * scale_s,
                src_height=spec.src_height,
                src_width=spec.src_width,
                src_focal=spec.src_focal,
                width=spec.width,
                height=spec.height,
                fx=spec.fx,
                fy=spec.fy,
                cx=spec.cx,
                cy=spec.cy,
            )
        )

    return pts_norm, cols_down.astype(np.float32), norm_specs


def build_dynerf_dataset(
    scene_dir: str | Path,
    start_frame: int = 0,
    num_frames: int = 60,
    target_width: int = 676,
    target_height: int = 507,
    holdout_cam: int = 0,
    use_depth_anything: bool = True,
    device: torch.device | str = "cuda",
) -> tuple[DynamicSceneDataset, int, int]:
    """Load a Meta DyNeRF multi-camera scene with cam00 held out for unseen-view testing."""
    sdir = Path(scene_dir)
    specs = load_llff_poses_bounds(sdir, target_width=target_width, target_height=target_height)
    videos = discover_camera_videos(sdir, expected_count=len(specs))
    cam_tensors = extract_synchronized_frames(
        videos,
        start_frame=start_frame,
        num_frames=num_frames,
        target_size=(target_width, target_height),
    )

    n_cams = len(specs)
    n_t = int(cam_tensors[0].shape[0])
    train_indices = [i for i in range(n_cams) if i != holdout_cam]
    if not train_indices:
        raise ValueError("Need at least 2 cameras so a held-out test camera remains.")

    init_pts_np, init_cols_np, norm_specs = _initialize_multiview_pointcloud(
        cam_tensors=cam_tensors,
        cam_specs=specs,
        train_indices=train_indices,
        device=torch.device(device),
        use_depth_anything=use_depth_anything,
    )

    timestamps = [fi / max(1, n_t - 1) for fi in range(n_t)]
    train_obs: list[DynamicObservation] = []
    test_obs: list[DynamicObservation] = []

    for ci, spec in enumerate(norm_specs):
        viewmat_t = torch.from_numpy(spec.w2c_cv)
        vid_u8 = cam_tensors[ci]
        is_test = ci == holdout_cam
        for fi, t_norm in enumerate(timestamps):
            cam = Camera(
                width=spec.width,
                height=spec.height,
                fx=spec.fx,
                fy=spec.fy,
                cx=spec.cx,
                cy=spec.cy,
                viewmat=viewmat_t,
                timestamp=t_norm,
            )
            obs = DynamicObservation(camera=cam, image=vid_u8[fi], timestamp=t_norm)
            if is_test:
                test_obs.append(obs)
            else:
                train_obs.append(obs)

    dataset = DynamicSceneDataset(
        train_obs=train_obs,
        test_obs=test_obs,
        init_points=torch.from_numpy(init_pts_np),
        init_colors=torch.from_numpy(init_cols_np),
        scene_extent=2.6,
    )
    return dataset, n_cams, n_t


def ingest_dynerf_scene(
    scene_dir: str | Path,
    output_c4d: str | Path,
    config_path: str | Path | None = None,
    start_frame: int = 0,
    num_frames: int = 60,
    target_width: int = 676,
    target_height: int = 507,
    iterations: int = 3500,
    holdout_cam: int = 0,
    use_depth_anything: bool = True,
    clean_floaters: bool = True,
    verbose: bool = True,
) -> DyNeRFIngestionResult:
    """Ingest a Meta DyNeRF multi-camera scene, train full-scene 4DGS (<4.2 GB VRAM), and export .c4d."""
    cfg: EngineConfig = load_config(config_path)
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")

    dataset, n_cams, n_t = build_dynerf_dataset(
        scene_dir=scene_dir,
        start_frame=start_frame,
        num_frames=num_frames,
        target_width=target_width,
        target_height=target_height,
        holdout_cam=holdout_cam,
        use_depth_anything=use_depth_anything,
        device=device,
    )

    cfg.rasterizer.width = target_width
    cfg.rasterizer.height = target_height
    cfg.trainer.warmup_static_iters = min(300, max(40, iterations // 10))
    # Tighten max_world_scale during DyNeRF densification to suppress giant smoky floaters
    cfg.gaussian_store.max_world_scale = min(cfg.gaussian_store.max_world_scale, 0.065)
    # Synchronized 2.0s clip at 30 fps
    cfg.streaming.playback_duration_sec = max(0.5, float(n_t) / 30.0)

    if verbose:
        print(
            f"[dynerf_ingest] Loaded {n_cams} cams ({n_cams - 1} train, cam{holdout_cam:02d} test) "
            f"| {n_t} frames/cam @ {target_width}x{target_height} "
            f"| init_pts={dataset.init_points.shape[0]} | max_splats={cfg.gaussian_store.max_splats}"
        )

    store = GaussianStore(cfg.gaussian_store, device=device)
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    rasterizer = GaussianRasterizer(cfg.rasterizer, cfg.hardware)
    forecaster = TrajectoryForecaster(
        cfg.forecaster, playback_duration_sec=cfg.streaming.playback_duration_sec
    ).to(device)

    trainer = Dynamic4DTrainer(cfg, store, deform_net, rasterizer)
    metrics = trainer.train(dataset, iterations=iterations, verbose=verbose)
    assert metrics.peak_vram_gb < cfg.hardware.vram_ceiling_gb, (
        f"VRAM ceiling violated: {metrics.peak_vram_gb:.3f} GB >= {cfg.hardware.vram_ceiling_gb:.2f} GB"
    )

    out_c4d = Path(output_c4d)
    num_keyframes = min(32, max(12, n_t))
    c4d_path = export_c4d_replay(
        out_c4d,
        store,
        deform_net,
        forecaster,
        num_keyframes=num_keyframes,
        max_splats=cfg.streaming.max_stream_splats,
    )
    if clean_floaters:
        clean_c4d_archive(c4d_path, c4d_path, verbose=verbose)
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
            f"[dynerf_ingest] Exported {c4d_path} ({c4d_path.stat().st_size / (1024**2):.2f} MB) "
            f"| cam{holdout_cam:02d} unseen PSNR={metrics.test_psnr_db:.2f} dB "
            f"| SSIM={metrics.test_ssim:.4f} | splats={metrics.final_num_splats} "
            f"| peak_vram={metrics.peak_vram_gb:.3f} GB (< {cfg.hardware.vram_ceiling_gb:.2f} GB)"
        )

    return DyNeRFIngestionResult(
        c4d_path=c4d_path,
        splat_path=splat_path,
        num_cameras=n_cams,
        num_train_cameras=n_cams - 1,
        num_frames_per_cam=n_t,
        resolution=(target_width, target_height),
        init_num_points=int(dataset.init_points.shape[0]),
        metrics=metrics,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChronoSplat-4D Meta DyNeRF Multi-Camera Ingestion CLI")
    parser.add_argument("--scene_dir", type=Path, required=True, help="DyNeRF scene dir containing poses_bounds.npy & cam*.mp4")
    parser.add_argument("--output", type=Path, default=Path("outputs/dynerf_scene.c4d"), help="Output .c4d path")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path")
    parser.add_argument("--start_frame", type=int, default=0, help="Start frame offset in cam*.mp4")
    parser.add_argument("--num_frames", type=int, default=60, help="Synchronized frames per camera (60 = 2.0s @ 30fps)")
    parser.add_argument("--width", type=int, default=676, help="Rescaled training width")
    parser.add_argument("--height", type=int, default=507, help="Rescaled training height")
    parser.add_argument("--iters", type=int, default=3500, help="4D training iterations")
    parser.add_argument("--holdout_cam", type=int, default=0, help="Camera index held out for unseen evaluation")
    parser.add_argument("--no-depth-anything", action="store_true", help="Disable Depth Anything V2 initialization")
    parser.add_argument(
        "--clean-floaters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run lossless-structure .c4d floater cleanup before saving (default: True)",
    )
    args = parser.parse_args(argv)

    ingest_dynerf_scene(
        scene_dir=args.scene_dir,
        output_c4d=args.output,
        config_path=args.config,
        start_frame=args.start_frame,
        num_frames=args.num_frames,
        target_width=args.width,
        target_height=args.height,
        iterations=args.iters,
        holdout_cam=args.holdout_cam,
        use_depth_anything=not args.no_depth_anything,
        clean_floaters=bool(args.clean_floaters),
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
