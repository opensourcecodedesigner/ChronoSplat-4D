# ChronoSplat-4D

**Browser-Native 4D Splat Studio & Persistent 4D Spatial Memory for Edge GPUs**

- **Live Studio (Zero-Backend WebGL2):** [https://chrono-splat-4-d.vercel.app/](https://chrono-splat-4-d.vercel.app/)
- **Showcase Bullet-Time Clip (.webm / GIF):** [Placeholder — add clip URL](https://your-media-link.example.com) *(replace with recorded clip URL)*

ChronoSplat-4D combines two tightly integrated layers: a **standalone client-side 4D Splat Studio** (Three.js / WebGL2) for importing, cropping, denoising, and re-exporting `.c4d`, `.splat`, and `.ply` 3D/4D Gaussian Splatting scenes and rendering smooth keyframe bullet-time `.webm` clips directly in the browser, backed by an **edge-GPU 4DGS + HexPlane** reconstruction and **occlusion-aware spatial memory** pipeline (`gsplat`, PyTorch) engineered to train and stream strictly under `< 4.20 GB` VRAM on an RTX 4050 Laptop GPU.

---

## Browser-Native 4D Splat Studio (Client-Side Features)

Anyone can open [https://chrono-splat-4-d.vercel.app/](https://chrono-splat-4-d.vercel.app/) directly in the browser with zero Python or CUDA installation:

- **Open-Format Drag-and-Drop Importer ([`frontend/src/io/SplatImporter.ts`](frontend/src/io/SplatImporter.ts)):** Drag-and-drop or open single/multi-file scenes directly on the client—supporting `C4D1` v1/v2 `.c4d` archives, standard 32-byte antimatter15 `.splat` files (including alphanumerically sorted multi-frame 4D sequences), and binary 3DGS `.ply` files into the same 30 FPS timeline player.
- **Live 3D Crop Box & Non-Destructive Floater Cleaner ([`frontend/src/editor/SplatEditor.ts`](frontend/src/editor/SplatEditor.ts)):** Interactive `Min Opacity` (`0.00–0.50`) and `Max Scale` percentile (`50%–100%`) sliders, a toggleable Three.js wireframe `X/Y/Z` 3D crop volume, and live kept/removed splat counts plus cleaned file-size estimates (in MB) applied non-destructively in real time without mutating source frames.
- **Open-Format Export ([`frontend/src/io/SplatExporter.ts`](frontend/src/io/SplatExporter.ts)):** 1-click browser downloads for cleaned `.c4d` (`C4D1` v2), standard 32-byte `.splat`, and binary little-endian 3DGS `.ply` files using exact `SH0 = (rgb - 0.5) / 0.28209479`, `logit(opacity)`, and `log(scale)` inverse transforms for direct interoperability with SuperSplat, PlayCanvas, and Blender.
- **Camera Keyframe & Bullet-Time Director ([`frontend/src/editor/CameraDirector.ts`](frontend/src/editor/CameraDirector.ts)):** Capture two or more `{ cameraPos, cameraTarget, sceneTime }` keyframes, interpolate trajectories smoothly along a centripetal `CatmullRomCurve3` spline with smoothstep easing and piecewise-linear `sceneTime` (enabling fixed-`t` Matrix-style bullet-time freeze orbits as well as advancing-`t` 4D dolly shots), preview in-viewport, and export a clean HUD-free `chronosplat_director.webm` video (`MediaRecorder` at `30 FPS`).
- **4 Real-Time Render Modes:** Switch seamlessly across `1 RGB Reality`, `2 LiDAR Scan`, `3 Motion X-Ray`, and `4 Chrono Echo`.

---

## Backend: Persistent 4D Spatial Memory & RTX 4050 Optimizations

### System Pipeline

1. **Multi-View Ingestion & Camera Calibration:** [`backend/pipeline/dynerf_ingest.py`](backend/pipeline/dynerf_ingest.py) converts LLFF `poses_bounds.npy` camera rigs into OpenCV extrinsics (holding out `cam00` strictly for unseen-view evaluation), estimates metric depth priors via `Depth-Anything-V2-Small`, and normalizes/downsamples multi-view geometry with Open3D (paired with Open3D RANSAC plane alignment for monocular clips in [`backend/pipeline/video_ingest.py`](backend/pipeline/video_ingest.py)).
2. **4DGS + HexPlane Training:** [`backend/pipeline/trainer_4d.py`](backend/pipeline/trainer_4d.py) and [`backend/core/gaussian_store.py`](backend/core/gaussian_store.py) jointly optimize canonical 3D Gaussians and a multi-resolution 4D HexPlane + deformation MLP ([`backend/models/hexplane.py`](backend/models/hexplane.py), [`backend/models/deformation.py`](backend/models/deformation.py)) within the strict `< 4.20 GB` VRAM envelope.
3. **Occlusion-Aware Spatial Memory:** `OcclusionMemoryTracker` ([`backend/memory/occlusion_tracker.py`](backend/memory/occlusion_tracker.py)) tracks an explicit `VISIBLE -> OCCLUDED -> RE-ACQUIRED` state machine using Z-buffer visibility gating (`visibility < 0.25` enters `OCCLUDED`; `visibility >= 0.35` inside the uncertainty gate triggers `RE-ACQUIRED`), freezing noisy visual updates during occlusion, rolling poses forward via constant-velocity kinematics, and linearly inflating a 3D uncertainty sphere.
4. **Compressed `C4D1` v2 Archive & CLI Floater Denoiser:** [`backend/pipeline/exporter.py`](backend/pipeline/exporter.py) serializes FP16 per-keyframe splats, trajectory forecast anchors, and temporal ghost echoes into `C4D1` v2 archives; [`backend/pipeline/clean_c4d.py`](backend/pipeline/clean_c4d.py) strips semi-transparent haze, oversized/anisotropic blobs, near-camera/outer vignette floaters, and Open3D Statistical Outlier Removal (SOR) outliers while remapping all `ghost_indices` and `anchor_indices` without schema changes.
5. **Optional WebSocket Server & Static Playback:** [`backend/streaming/ws_server.py`](backend/streaming/ws_server.py) streams binary `CS4D` frames and synchronized `spatial_memory` JSON telemetry to the Three.js frontend, which automatically falls back to zero-backend `/demo.c4d` playback (`?mode=static`) when no local server is running.

### 4 CUDA/PyTorch Training Optimizations (6 GB VRAM Budget)

Configured in [`backend/config.py`](backend/config.py) and [`configs/rtx4050_6gb.yaml`](configs/rtx4050_6gb.yaml) (all enabled by default on CUDA):

- **`bfloat16` Deformation + Fused Adam:** Runs `HexPlane` + `DeformationNetwork` forward and velocity regularization under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (no `GradScaler` needed), casts deformed `(means, scales, quats)` explicitly back to `float32` prior to `gsplat` rasterization, and enables `fused=True` on `torch.optim.Adam` on CUDA (`fused=False` fallback on CPU).
- **Coarse-to-Fine Resolution Schedule:** Area-downsamples training targets (`F.interpolate(..., mode="area")`) and scales camera `(width, height, fx, fy, cx, cy)` by `0.50x` (first `25%` of iterations), `0.75x` (`25%–55%`), and `1.00x` (remaining `45%`), keeping held-out validation strictly at `1.00x`.
- **Static vs. Dynamic HexPlane Masking:** Probes per-splat displacement across `[0.0, 0.33, 0.67, 1.0]` under `torch.no_grad()` after warmup (`motion_threshold = 0.004`, `15%` top-motion safety floor), evaluating neural deformation only on `means[dynamic_mask]` and scattering deltas back onto static canonical Gaussians.
- **Opacity Entropy Regularization & Scale Shrink/Clamp:** Adds binary opacity entropy regularization (`lambda_opacity_entropy = 1e-4`) alongside periodic scale shrinking (`scale_clamp_interval = 250`, `scale_shrink_factor = 0.92`) and `max_world_scale <= 0.065` clamping in DyNeRF ingestion to prevent oversized smoky floaters.

---

## Verified Benchmarks

Measured on **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, `4.20 GB` cap)**.

### Table 1 — Synthetic Tabletop Occlusion Ablation ([`backend/benchmarks/tabletop_occlusion_demo.py`](backend/benchmarks/tabletop_occlusion_demo.py))

Held-out unseen-view reconstruction quality: **PSNR = `38.40 dB`** | **SSIM = `0.9919`**.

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
| WebGL2 Playback Throughput | `30.0 FPS` |
| End-to-End Frame Latency | `10.6–17.2 ms` |
| Live Playback VRAM | `0.05–0.08 GB` |

---

## Quickstart & Reproducibility

### 1. Instant Browser Studio

Open the deployed studio at [https://chrono-splat-4-d.vercel.app/](https://chrono-splat-4-d.vercel.app/) or run the Vite frontend locally (`http://localhost:5173/?mode=static` forces client-only `/demo.c4d` playback):

```powershell
npm --prefix frontend install
npm --prefix frontend run dev
```

### 2. Run the Tabletop Occlusion Benchmark & Stream Over WebSocket

```powershell
# Generate & benchmark outputs\robotics_occlusion.c4d + .memory.json
.venv\Scripts\python.exe -m backend.benchmarks.tabletop_occlusion_demo --output outputs\robotics_occlusion.c4d

# Start the FastAPI + WebSocket replay server
.venv\Scripts\python.exe -m backend.streaming.ws_server --replay outputs\robotics_occlusion.c4d
```

### 3. Clean `.c4d` Floaters & Run Verification Tests

```powershell
# Prune smoky floaters & Open3D SOR outliers from a .c4d archive
.venv\Scripts\python.exe -m backend.pipeline.clean_c4d --input outputs\dynerf_coffee_martini.c4d --output outputs\dynerf_coffee_martini_clean.c4d

# Run the 23-test backend verification suite
.venv\Scripts\python.exe -m pytest backend\tests -v
```

---

## Honest Limitations & v2 Research Roadmap

- **Offline Reconstruction vs. Online Mapping:** `4DGS` + HexPlane optimization runs offline for episodic 4D spatial memory and interactive studio playback rather than `30 FPS` live SLAM; v2 explores incremental online updates and feed-forward 4D priors.
- **Occluded Kinematic Drift:** Constant-velocity rollout preserves `100.0%` track continuity at `0.174 ms` query latency, but unmodeled deceleration or curved motion accumulates drift (`28.72 cm` occluded / `40.03 cm` re-acquisition error)—too coarse for blind precision grasping, motivating an Extended Kalman Filter (EKF) or physics-conditioned motion prior.
- **Visual Fidelity Tradeoffs:** Browser `.c4d` archives use SH degree `0` and monocular depth initialization for compact streaming and fast startup; COLMAP SfM camera/point initialization and higher-order Spherical Harmonics (`sh_degree >= 2`) remain on the roadmap for view-dependent specular highlights.
