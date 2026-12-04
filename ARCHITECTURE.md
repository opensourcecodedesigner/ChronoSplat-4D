# ChronoSplat-4D Architecture

## 1. Design Goals & Hardware Envelope
**ChronoSplat-4D ("4D Reality View")** is a real-time 4D Gaussian Splatting and continuous trajectory forecasting engine engineered specifically for **6 GB VRAM GPUs** (NVIDIA GeForce RTX 4050 Laptop GPU, SM 8.9, Windows 11).

- **Hard VRAM Ceiling:** `< 4.20 GB` active GPU allocation during both 4D optimization and live inference.
- **Emergency Pruning Guard:** Automatic opacity-ranked pruning (`emergency_vram_prune`) triggers at `3.60 GB` allocated VRAM (`configs/rtx4050_6gb.yaml`).
- **Bounded Splats & SH Degree:** `180,000` maximum canonical Gaussians at SH degree 2 (9 coeffs/channel vs. 16 for degree 3, reducing per-splat parameter + Adam state footprint by ~42%).
- **FP16 Mixed Precision:** `torch.amp.autocast("cuda", dtype=torch.float16)` wraps `gsplat` rasterization and HexPlane/MLP evaluation, while structural similarity (`compute_ssim`) and master Adam parameters remain in FP32 to prevent half-precision underflow.

## 2. System Dataflow

```
Calibrated Multi-View Frames / Uncalibrated Pair (Splatt3R optional)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Canonical GaussianStore (<= 180K splats)                 │
│  • means, scales_raw, quats_raw, opacities_raw, sh0, shN │
│  • k-NN scale init + bounded clone/split + VRAM guard    │
└──────────────────────────┬───────────────────────────────┘
                           │ (μ, s_raw, q, t)
                           ▼
┌──────────────────────────────────────────────────────────┐
│ HexPlaneEncoder (x,y,z,t) + DeformationNetwork           │
│  • 6 factorized 2D grids (XY, XZ, XT, YZ, YT, ZT)        │
│  • Multi-res spatial scales [1x, 2x, 4x]                 │
│  • Predicts bounded (Δμ, Δlog s, Δq) via Hamilton prod.  │
└──────────────┬───────────────────────────┬───────────────┘
               │                           │ causal history window
               ▼                           ▼
┌───────────────────────────┐   ┌─────────────────────────────────┐
│ gsplat CUDA Rasterizer    │   │ TrajectoryForecaster (t+1.5s)   │
│  • packed=True, FP16 AMP  │   │  • Ridge-regressed (p0, v0, a0) │
│  • 2D grad stats tracking │   │  • Exponentially damped rollout │
└──────────────┬────────────┘   └──────────┬──────────────────────┘
               │                           │
               └─────────────┬─────────────┘
                             ▼
               ┌───────────────────────────┐
               │ CS4D Binary WS Protocol   │
               │  • 48B header + FP16 data │
               │  • FastAPI + /ws/stream   │
               └─────────────┬─────────────┘
                             │ WebSocket (ArrayBuffer)
                             ▼
               ┌───────────────────────────┐
               │ WebGL 4D Reality Viewer   │
               │  • @mkkellogg/gaussian-   │
               │    splats-3d DataTextures │
               │  • Three.js Trail Overlay │
               │  • Scrubber & VRAM HUD    │
               └───────────────────────────┘
```

## 3. Core Subsystems

### 3.1 Core 3DGS & Rasterizer (`backend/core/`)
- `camera.py`: OpenCV-convention pinhole intrinsics (`K`) and `SE(3)` transforms (`look_at_w2c`, `w2c_to_c2w`, `c2w_to_w2c`, `se3_exp`, `orbit_camera`).
- `gaussian_store.py`: Manages canonical Gaussian parameters, k-NN isotropic scale initialization (`scipy.spatial.cKDTree`), Open3D point cloud ingestion, Adam optimizer state synchronization during densification/pruning, and hard `max_splats` / VRAM emergency pruning.
- `rasterizer.py`: Profiled `gsplat.rasterization` wrapper (`packed=True`) with per-call CUDA synchronization timing, FP16 autocast, analytic background alpha compositing, and strict `MemoryError` enforcement if `peak_vram_gb > vram_ceiling_gb`.

### 3.2 4D Spatiotemporal Models (`backend/models/`)
- `hexplane.py`: Modern PyTorch re-implementation inspired by `third_party/4DGaussians/scene/hexplane.py`. Factorizes 4D `(x, y, z, t)` space-time into 6 bilinearly sampled 2D planes across `[1x, 2x, 4x]` spatial resolutions, with temporal planes initialized to `1.0` and regularized via temporal L1 Total Variation (`temporal_tv_loss`).
- `deformation.py`: Combines HexPlane features with sinusoidal Fourier time encodings through a 2-layer `SiLU` MLP (`hidden_dim=64`) to predict bounded `(Δμ, Δlog s, Δq)` applied via quaternion Hamilton multiplication.
- `forecaster.py`: Evaluates the continuous deformation field across a causal history window `[t - 0.6s, t]`, fits a weighted local quadratic kinematic model `(p0, v0, a0)` via ridge-regularized normal equations, selects top moving anchor splats (`<= 2048`), and integrates exponentially damped motion out to `t + 1.5s`.

### 3.3 Training, Bootstrap & Export (`backend/pipeline/`)
- `scene_data.py`: Supports calibrated D-NeRF (`transforms_train/test.json`) datasets and a physically articulated multi-body 4D kinematic simulator (precessing torus gyroscope, harmonic pendulum, deforming elastic satellite, static checkerboard pedestal) rendered via `gsplat` for held-out PSNR/SSIM evaluation.
- `splatt3r_init.py`: Optional zero-shot feed-forward initialization hook referencing `third_party/splatt3r` for uncalibrated image pairs.
- `trainer_4d.py`: Two-stage training (canonical static warmup followed by joint 4D HexPlane + deformation optimization) using `GradScaler`, L1 + FP32 SSIM + temporal TV + finite-difference velocity smoothness, and adaptive densification.
- `exporter.py`: Exports standard 32-byte `.splat` snapshots and compact FP16 `.c4d` (`C4D1`) binary replay archives with baked future trajectory trails.

### 3.4 Streaming Protocol & WebGL Viewer (`backend/streaming/`, `frontend/`)
- `protocol.py` / `StreamClient.ts`: Fixed 48-byte little-endian `CS4D` header followed by packed FP16 centers/scales/quats, `uint8` RGBA, and FP16 anchor + future trajectory vertices. Decoded client-side using a precomputed 65,536-entry `float16 -> float32` LUT.
- `ws_server.py`: Async FastAPI + WebSocket server (`/ws/stream`, `/api/state`, `/api/control`, `/health`) supporting live GPU inference or `.c4d` replay streaming with bidirectional playback/scrubbing/horizon commands.
- `SplatScene.ts`: Wraps `@mkkellogg/gaussian-splats-3d`'s `DropInViewer` and updates `SplatBuffer` + `splatDataTextures` in place without recreating WebGL contexts.
- `TrajectoryOverlay.ts`: Pre-allocated dynamic `THREE.LineSegments` + endpoint `THREE.Points` rendering confidence-weighted cyan-to-violet `t + 1.5s` motion trails.
