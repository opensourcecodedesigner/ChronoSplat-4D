# ChronoSplat-4D

**Persistent 4D Spatial Memory for Autonomous Robotic Perception**

[![Live Interactive Demo (Vercel)](https://img.shields.io/badge/Demo-Live%20Interactive%20Demo%20(Vercel)-0ea5e9)](#live-demo)
[![40s Showcase Video / GIF](https://img.shields.io/badge/Media-40s%20Showcase%20Video%20%2F%20GIF-8b5cf6)](#showcase-media)

ChronoSplat-4D reconstructs, remembers, and tracks dynamic 3D environments under occlusion on edge-class GPUs (`< 4.20 GB` VRAM) by pairing 4D Gaussian Splatting (`gsplat`) and HexPlane temporal deformation with an explicit `VISIBLE -> OCCLUDED -> RE-ACQUIRED` spatial memory tracker and a real-time WebGL2/Three.js viewer.

<a id="live-demo"></a>
- [Live Interactive Demo (Vercel)](https://your-vercel-deployment.vercel.app) *(placeholder — replace with deployed URL)*
<a id="showcase-media"></a>
- [40s Showcase Video / GIF](https://your-media-link.example.com) *(placeholder — replace with media URL)*

---

## Core Problem & Architecture

Conventional frame-by-frame 3D vision pipelines suffer from **camera amnesia**: the moment a manipulated object or dynamic agent passes behind an obstacle or robot arm, line-of-sight observations vanish, bounding estimates freeze or drop, and downstream planners lose persistent object identity. ChronoSplat-4D layers an explicit object-centric spatial memory state machine ([`backend/memory/occlusion_tracker.py`](backend/memory/occlusion_tracker.py)) on top of 4D Gaussian Splatting (`4DGS`) so occluded targets continue rolling forward kinematically with calibrated spatial uncertainty until visual re-acquisition.

### System Pipeline

1. **Multi-View Ingestion & Camera Calibration:** [`backend/pipeline/dynerf_ingest.py`](backend/pipeline/dynerf_ingest.py) converts LLFF `poses_bounds.npy` camera rigs into OpenCV extrinsics (holding out `cam00` strictly for unseen-view evaluation), estimates metric depth via `Depth-Anything-V2-Small`, and normalizes/downsamples multi-view geometry with Open3D (complemented by Open3D RANSAC plane alignment for monocular video in [`backend/pipeline/video_ingest.py`](backend/pipeline/video_ingest.py)).
2. **Memory-Constrained 4DGS + HexPlane Training:** [`backend/pipeline/trainer_4d.py`](backend/pipeline/trainer_4d.py) and [`backend/core/gaussian_store.py`](backend/core/gaussian_store.py) jointly optimize canonical 3D Gaussians (`means`, `scales`, `quats`, `opacities`, `sh`) alongside a multi-resolution 4D HexPlane encoder ([`backend/models/hexplane.py`](backend/models/hexplane.py)) and deformation MLP ([`backend/models/deformation.py`](backend/models/deformation.py)) under a hard `< 4.20 GB` RTX 4050 VRAM budget.
3. **Occlusion-Aware Spatial Memory:** `OcclusionMemoryTracker` ([`backend/memory/occlusion_tracker.py`](backend/memory/occlusion_tracker.py)) scores Z-buffer visibility against static scene depth, transitions into `OCCLUDED` when `visibility < 0.25` (freezing corrupted visual updates, propagating constant-velocity kinematics, and linearly inflating a 3D uncertainty sphere), and transitions to `RE-ACQUIRED` when `visibility >= 0.35` within the uncertainty gate while recording recovery localization error.
4. **Compressed `C4D1` v2 Archive & Lossless Floater Denoiser:** [`backend/pipeline/exporter.py`](backend/pipeline/exporter.py) serializes FP16 per-keyframe splats, trajectory forecast anchors, and temporal ghost echoes into binary `C4D1` v2 archives; [`backend/pipeline/clean_c4d.py`](backend/pipeline/clean_c4d.py) prunes semi-transparent haze, oversized/anisotropic blobs, near-camera/outer-border frustum floaters, and Open3D Statistical Outlier Removal (SOR) outliers while remapping all `ghost_indices` and `anchor_indices` without schema changes.
5. **Real-Time WebSocket Streaming & Static Replay:** [`backend/streaming/ws_server.py`](backend/streaming/ws_server.py) serves binary `CS4D` frames and `spatial_memory` JSON telemetry over WebSocket, while the Three.js/WebGL2 frontend (`frontend/`, also runnable standalone without a backend via `?mode=static` fetching `/demo.c4d`) supports bullet-time scrubbing and four render modes: **RGB Reality**, **LiDAR Scan**, **Motion X-Ray**, and **Chrono Echo**.

---

## Hardware-Constrained Training Optimizations (RTX 4050 6 GB)

Implemented in [`backend/pipeline/trainer_4d.py`](backend/pipeline/trainer_4d.py) and [`backend/core/gaussian_store.py`](backend/core/gaussian_store.py) (configurable in [`backend/config.py`](backend/config.py) and [`configs/rtx4050_6gb.yaml`](configs/rtx4050_6gb.yaml), all enabled by default on CUDA):

- **`bfloat16` Deformation + Fused Adam:** Wraps the `HexPlane` + `DeformationNetwork` forward pass and velocity-regularization probe in `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (no `GradScaler` needed), casts deformed `(means, scales, quats)` explicitly to `float32` before `gsplat` rasterization, and uses `fused=True` on `torch.optim.Adam` on CUDA (falling back to `fused=False` on CPU).
- **Coarse-to-Fine Resolution Schedule:** Area-downsamples training RGB targets (`F.interpolate(..., mode="area")`) and scales camera `(width, height, fx, fy, cx, cy)` by `0.50x` for the first `25%` of iterations, `0.75x` for `25%–55%`, and `1.00x` for the remaining `45%`, keeping held-out validation strictly at `1.00x`.
- **Static vs. Dynamic HexPlane Masking:** Probes max displacement across 4 timestamps `t in [0.0, 0.33, 0.67, 1.0]` under `torch.no_grad()` after warmup (`iter == max(300, int(0.20 * total_iters))`, refreshed after `densify_until_iter + 1` and whenever `prune_and_densify` changes splat count) with `motion_threshold = 0.004` and a `15%` top-motion floor, running neural deformation only on `means[dynamic_mask]` and scattering updates back via `index_copy`.
- **Opacity Entropy Regularization & Scale Shrink/Clamp:** Adds binary opacity entropy loss (`lambda_opacity_entropy = 1e-4`) to push foggy mid-opacities toward `0` or `1`, paired with periodic scale shrinking (`scale_clamp_interval = 250`, `scale_shrink_factor = 0.92`) and tight `max_world_scale <= 0.065` bounds during DyNeRF densification to suppress giant overlapping floaters.

---

## Verified Benchmarks

Measured on **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, `4.20 GB` strict ceiling)**.

### Table 1 — Synthetic Tabletop Occlusion Ablation ([`backend/benchmarks/tabletop_occlusion_demo.py`](backend/benchmarks/tabletop_occlusion_demo.py))

Held-out novel-view reconstruction quality: **Unseen-View PSNR = `38.40 dB`** | **SSIM = `0.9919`**.

| Metric | Memoryless Baseline | ChronoSplat-4D Spatial Memory |
|---|---:|---:|
| Visible 3D Tracking RMSE (cm) | `9.28` | `9.28` |
| Occluded 3D Localization Error (cm) | `50.10` | `28.72` |
| Re-ID Recovery Error (cm) | `Track Lost (N/A)` | `40.03` |
| Track Continuity (%) | `53.1%` | `100.0%` |
| Query Latency (ms) | `0.01` | `0.174` |
| Peak VRAM (GB) | `0.178` | `0.178` |

### Table 2 — Real-World Multi-View Validation (Meta DyNeRF `coffee_martini`)

| Metric | Measured Result |
|---|---:|
| Held-out `cam00` Unseen PSNR | `26.87 dB` |
| Held-out `cam00` Unseen SSIM | `0.8921` |
| Trained Canonical Splats | `140,040` |
| Peak Training VRAM | `1.324 GB` (`< 4.20 GB` cap) |
| Live WebGL2 Streaming Throughput | `30.0 FPS` |
| End-to-End Frame Latency | `10.6–17.2 ms` |
| Live Playback VRAM | `0.05–0.08 GB` |

---

## Quickstart & Reproducibility (Windows PowerShell)

### 1. Run the Tabletop Occlusion Benchmark

```powershell
.venv\Scripts\python.exe -m backend.benchmarks.tabletop_occlusion_demo --output outputs\robotics_occlusion.c4d
```

### 2. Launch the Live WebSocket Server & Frontend Viewer

Terminal 1 — Start the streaming server with a `.c4d` replay (e.g. occlusion demo or cleaned DyNeRF scene):

```powershell
.venv\Scripts\python.exe -m backend.streaming.ws_server --replay outputs\robotics_occlusion.c4d
```

Terminal 2 — Start the Vite/Three.js frontend:

```powershell
npm --prefix frontend run dev
```

### 3. Run Zero-Backend Static Replay

With only the frontend running (or deployed statically), open:

```text
http://localhost:5173/?mode=static
```

### 4. Clean `.c4d` Floaters & Run Backend Tests

Remove smoky floaters and statistical outliers from an exported `.c4d` archive:

```powershell
.venv\Scripts\python.exe -m backend.pipeline.clean_c4d --input outputs\dynerf_coffee_martini.c4d --output outputs\dynerf_coffee_martini_clean.c4d
```

Run the 23-test backend verification suite:

```powershell
.venv\Scripts\python.exe -m pytest backend\tests -v
```

---

## Honest Limitations & v2 Research Roadmap

- **Offline Reconstruction vs. Online Mapping:** Current `4DGS` + HexPlane optimization runs offline for episodic 4D spatial memory and interactive replay rather than `30 FPS` live SLAM. v2 investigates incremental online Gaussian updates and feed-forward 4D reconstruction priors.
- **Occluded Kinematic Drift:** Constant-velocity rollout preserves `100.0%` track identity at `0.174 ms` query latency, but unmodeled deceleration or curved trajectories accumulate drift (`28.72 cm` occluded localization error / `40.03 cm` re-acquisition offset)—too coarse for blind precision grasping. v2 replaces constant velocity with an Extended Kalman Filter (EKF) and physics/contact-conditioned motion priors.
- **Visual Fidelity Tradeoffs:** Real-time browser `.c4d` streaming currently uses Spherical Harmonics degree `0` and monocular depth initialization for throughput and compact payloads. Integrating full COLMAP SfM camera/point initialization and higher-order SH (`sh_degree >= 2`) is planned to improve view-dependent specular highlights on glass, metal, and multi-camera scenes.
