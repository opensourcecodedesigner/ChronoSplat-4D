# ChronoSplat-4D ("4D Reality View")

Research-grade **Real-Time 4D Gaussian Splatting & Spatiotemporal Trajectory Forecasting Engine** designed for a strict **6 GB VRAM envelope** on an **NVIDIA GeForce RTX 4050 Laptop GPU (Windows 11)**.

## Key Capabilities
- **CUDA 3DGS Rasterizer (`gsplat`):** FP16 mixed-precision forward/backward rendering (`backend/core/rasterizer.py`) with bounded adaptive pruning (`backend/core/gaussian_store.py`) capped at `180,000` splats and a hard `< 4.20 GB` VRAM ceiling.
- **Multi-Resolution 4D HexPlane + Deformation MLP:** Clean modern PyTorch implementation (`backend/models/hexplane.py`, `backend/models/deformation.py`) inspired by `third_party/4DGaussians`, predicting bounded `(Δμ, Δs, Δr)` at continuous time `t ∈ [0, 1]`.
- **Continuous Trajectory Forecasting (`t -> t + 1.5s`):** Ridge-regularized causal kinematic fit with exponentially damped rollout (`backend/models/forecaster.py`).
- **Compact Binary Streaming & `.c4d` Replay:** Custom 48-byte `CS4D` FP16 WebSocket wire protocol (`backend/streaming/protocol.py`, `backend/streaming/ws_server.py`) and `.c4d` / `.splat` exporter (`backend/pipeline/exporter.py`).
- **WebGL 4D Reality Viewer:** TypeScript (`strict: true`), Vite, Three.js, and `@mkkellogg/gaussian-splats-3d` with in-place GPU DataTexture updates, translucent 3D future-motion trails, bullet-time scrubber, and live VRAM telemetry HUD.

## Measured RTX 4050 (6 GB) Benchmark Results
Measured on `NVIDIA GeForce RTX 4050 Laptop GPU (6.00 GB total VRAM)` via `.venv\Scripts\python.exe backend\benchmarks\profile_rtx4050.py --iters 1800`:

| Metric | Measured Value | Target / Budget |
|---|---:|---:|
| Resolution | `960x540` | `960x540` |
| Final Active Splats | `179,348` | `<= 180,000` |
| Training Peak VRAM | `1.281 GB` | `< 4.20 GB` |
| Inference Peak VRAM | `0.129 GB` | `< 4.20 GB` |
| `gsplat` Render Latency | `4.68 ms` (`213.7 FPS`) | `< 33.3 ms` (`>= 30 FPS`) |
| 4D Deform + Forecast + Encode | `29.28 ms` | `< 33.3 ms` |
| Held-out Test PSNR / SSIM | `20.33 dB` / `0.9418` | `> 0.85` SSIM |
| WS Binary Frame Size | `2.84 MB` | Compact FP16 |

## Setup (Windows 11 PowerShell)

### 1. Backend (Python 3.10 + CUDA 12.4 + Prebuilt `gsplat` Wheel)
```powershell
uv venv .venv --python 3.10
uv pip install --python .venv\Scripts\python.exe torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl" open3d jaxtyping pydantic pyyaml fastapi "uvicorn[standard]" websockets "numpy<2" scipy scikit-image rich plyfile pytest pytest-asyncio httpx
```

### 2. Reference Clones & Frontend
```powershell
git clone --depth 1 https://github.com/hustvl/4DGaussians.git third_party/4DGaussians
git clone --depth 1 https://github.com/btsmart/splatt3r.git third_party/splatt3r
npm --prefix frontend install
```

## Verification & Launch

```powershell
# Phase 0: CUDA + gsplat + VRAM smoke test
.venv\Scripts\python.exe backend\benchmarks\verify_env.py

# Phases 1-4: Full backend test suite
.venv\Scripts\python.exe -m pytest backend\tests -v

# RTX 4050 full training, export (.c4d / .splat), and latency benchmark
.venv\Scripts\python.exe backend\benchmarks\profile_rtx4050.py --iters 1800

# Frontend typecheck & production bundle
npm --prefix frontend run build
```

### Live 4D Streaming Viewer
Terminal 1 (Backend WebSocket Server, either `.c4d` replay or live GPU train):
```powershell
.venv\Scripts\python.exe -m backend.streaming.ws_server --replay outputs\benchmark\scene_replay.c4d
```

Terminal 2 (Frontend Vite Dev Server):
```powershell
npm --prefix frontend run dev
```
Open `http://localhost:5173` to scrub bullet-time `t`, inspect `t + 1.5s` motion trails, and monitor live VRAM telemetry.

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed subsystem design.
