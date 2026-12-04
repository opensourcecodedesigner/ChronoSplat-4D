"""Phase 0 Verification: PyTorch CUDA + gsplat + Open3D + VRAM Ceiling Smoke Test."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import load_config


def _gb(num_bytes: int) -> float:
    return num_bytes / (1024.0**3)


def run_gsplat_smoke_test(num_splats: int, width: int, height: int, vram_ceiling_gb: float) -> dict[str, float]:
    """Run forward + backward gsplat CUDA rasterization and measure latency & peak VRAM."""
    from gsplat import rasterization

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    gen = torch.Generator(device=device).manual_seed(42)
    means = (torch.randn(num_splats, 3, device=device, generator=gen) * 1.2).requires_grad_(True)
    quats = torch.randn(num_splats, 4, device=device, generator=gen)
    quats = (quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-6)).detach().requires_grad_(True)
    scales = (torch.rand(num_splats, 3, device=device, generator=gen) * 0.04 + 0.005).requires_grad_(True)
    opacities = (torch.rand(num_splats, device=device, generator=gen) * 0.6 + 0.2).requires_grad_(True)
    # SH degree 2 => 9 coefficients per channel
    colors = torch.randn(num_splats, 9, 3, device=device, generator=gen).mul(0.25).requires_grad_(True)

    viewmat = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0)
    viewmat[0, 2, 3] = 4.0
    K = torch.tensor(
        [[[600.0, 0.0, width / 2.0], [0.0, 600.0, height / 2.0], [0.0, 0.0, 1.0]]],
        device=device,
        dtype=torch.float32,
    )

    # Warmup call
    with torch.amp.autocast("cuda", dtype=torch.float16):
        img, alpha, meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=width,
            height=height,
            sh_degree=2,
            packed=True,
        )
        loss = img.mean() + 0.01 * alpha.mean()
    loss.backward()
    for p in (means, quats, scales, opacities, colors):
        p.grad = None
    torch.cuda.synchronize(device)

    # Timed benchmark
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        img, alpha, meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=width,
            height=height,
            sh_degree=2,
            packed=True,
        )
        loss = img.mean()
    loss.backward()
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    peak_gb = _gb(torch.cuda.max_memory_allocated(device))
    assert means.grad is not None and torch.isfinite(means.grad).all(), "Non-finite mean gradients!"
    assert img.shape == (1, height, width, 3), f"Unexpected rendered shape: {img.shape}"
    assert peak_gb < vram_ceiling_gb, f"Peak VRAM {peak_gb:.3f} GB exceeded ceiling {vram_ceiling_gb:.2f} GB!"

    return {
        "num_splats": float(num_splats),
        "step_ms": elapsed_ms,
        "peak_vram_gb": peak_gb,
        "img_mean": float(img.mean().item()),
    }


def main() -> int:
    cfg = load_config()
    print("=== ChronoSplat-4D Phase 0 Environment Verification ===")
    print(f"Python:  {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__} (CUDA built: {torch.version.cuda})")

    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available.")
        return 1

    props = torch.cuda.get_device_properties(0)
    total_gb = _gb(props.total_memory)
    print(f"GPU:     {props.name} ({total_gb:.2f} GB VRAM, SM {props.major}.{props.minor})")

    # Verify core imports
    import fastapi  # noqa: F401
    import gsplat  # noqa: F401
    import jaxtyping  # noqa: F401
    import open3d as o3d
    import websockets  # noqa: F401

    print(f"gsplat:  {getattr(gsplat, '__version__', 'installed')}")
    print(f"Open3D:  {o3d.__version__}")

    # Verify third_party reference clones exist
    for rel in ("third_party/4DGaussians", "third_party/splatt3r"):
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL: Missing reference repo at {p}")
            return 1
    print("Refs:    third_party/4DGaussians and third_party/splatt3r present")

    # Smoke tests: 50K and 180K (max_splats budget)
    for count in (50_000, cfg.gaussian_store.max_splats):
        res = run_gsplat_smoke_test(
            num_splats=count,
            width=cfg.rasterizer.width,
            height=cfg.rasterizer.height,
            vram_ceiling_gb=cfg.hardware.vram_ceiling_gb,
        )
        print(
            f"[gsplat CUDA] N={int(res['num_splats']):>6d} | "
            f"fwd+bwd={res['step_ms']:.2f} ms | "
            f"peak_vram={res['peak_vram_gb']:.3f} GB (< {cfg.hardware.vram_ceiling_gb:.2f} GB)"
        )

    print("PASS: Phase 0 environment & gsplat CUDA smoke test succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
