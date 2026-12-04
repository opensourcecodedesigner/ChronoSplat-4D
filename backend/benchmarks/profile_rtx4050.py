"""RTX 4050 (6GB VRAM) Benchmark Suite: Latency (ms), FPS, PSNR/SSIM, Forecast ADE, Peak VRAM."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import load_config
from backend.core.gaussian_store import GaussianStore
from backend.core.rasterizer import GaussianRasterizer
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import TrajectoryForecaster
from backend.pipeline.exporter import export_c4d_replay, export_splat_file
from backend.pipeline.scene_data import build_kinematic_4d_dataset
from backend.pipeline.trainer_4d import Dynamic4DTrainer
from backend.streaming.protocol import TelemetryPacket, encode_stream_frame


def main() -> int:
    parser = argparse.ArgumentParser(description="ChronoSplat-4D RTX 4050 Benchmark Profiler")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--iters", type=int, default=800, help="Training iterations for benchmark")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "benchmark")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    console = Console()

    console.print("[bold cyan]ChronoSplat-4D RTX 4050 Profiler[/bold cyan]")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        console.print(f"Device: {props.name} ({props.total_memory / (1024**3):.2f} GB total VRAM)")

    dataset = build_kinematic_4d_dataset(
        width=cfg.rasterizer.width,
        height=cfg.rasterizer.height,
        num_train_views=24,
        num_test_views=6,
        num_timestamps=16,
        init_num_points=16_000,
        background=cfg.rasterizer.background,
        device=device,
    )

    store = GaussianStore(cfg.gaussian_store, device=device)
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    rasterizer = GaussianRasterizer(cfg.rasterizer, cfg.hardware)
    forecaster = TrajectoryForecaster(
        cfg.forecaster, playback_duration_sec=cfg.streaming.playback_duration_sec
    ).to(device)

    trainer = Dynamic4DTrainer(cfg, store, deform_net, rasterizer)
    metrics = trainer.train(dataset, iterations=args.iters, verbose=True)

    # Preselect streaming splat subset once instead of running topk per frame
    with torch.no_grad():
        if store.num_splats > cfg.streaming.max_stream_splats:
            stream_idx = torch.topk(store.opacities, cfg.streaming.max_stream_splats).indices
        else:
            stream_idx = torch.arange(store.num_splats, device=device)
        s_means = store.means[stream_idx]
        s_scales_raw = store.scales_raw[stream_idx]
        s_quats = store.quats[stream_idx]
        s_opa_u8 = (store.opacities[stream_idx].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        from backend.core.gaussian_store import sh0_to_rgb

        s_rgb_u8 = (sh0_to_rgb(store.sh0[stream_idx].squeeze(1)).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

    # Warmup live 4D deformation + trajectory forecast + CS4D packet serialization
    with torch.no_grad(), torch.amp.autocast(
        device_type="cuda" if device.type == "cuda" else "cpu",
        dtype=cfg.hardware.torch_dtype,
        enabled=device.type == "cuda" and cfg.hardware.mixed_precision,
    ):
        _ = deform_net(s_means, s_scales_raw, s_quats, 0.0)
        _ = forecaster.forecast(deform_net, s_means, 0.0, stride=cfg.streaming.trajectory_stride)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_inf_start = time.perf_counter()
    num_inf_runs = 20
    packet_bytes = 0
    with torch.no_grad(), torch.amp.autocast(
        device_type="cuda" if device.type == "cuda" else "cpu",
        dtype=cfg.hardware.torch_dtype,
        enabled=device.type == "cuda" and cfg.hardware.mixed_precision,
    ):
        for i in range(num_inf_runs):
            t_norm = i / max(1, num_inf_runs - 1)
            state = deform_net(
                s_means,
                s_scales_raw,
                s_quats,
                t_norm,
                min_scale=cfg.gaussian_store.min_world_scale,
                max_scale=cfg.gaussian_store.max_world_scale,
            )
            fc = forecaster.forecast(
                deform_net, s_means, t_norm, stride=cfg.streaming.trajectory_stride
            )
            pkt = encode_stream_frame(
                telemetry=TelemetryPacket(
                    frame_id=i,
                    timestamp_norm=t_norm,
                    horizon_sec=cfg.forecaster.horizon_sec,
                    fps=metrics.render_fps,
                    latency_ms=metrics.avg_render_ms,
                    vram_used_gb=metrics.peak_vram_gb,
                    vram_ceiling_gb=cfg.hardware.vram_ceiling_gb,
                ),
                means=state.means,
                scales=state.scales,
                quats=state.quats,
                rgb_u8=s_rgb_u8,
                opacities_u8=s_opa_u8,
                anchor_positions=fc.current_positions,
                future_positions=fc.future_positions,
                confidences=fc.confidences,
            )
            packet_bytes = len(pkt)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inf_step_ms = ((time.perf_counter() - t_inf_start) * 1000.0) / num_inf_runs
    inf_peak_vram = (
        torch.cuda.max_memory_allocated(device) / (1024.0**3) if device.type == "cuda" else 0.0
    )

    # Export artifacts (.splat + .c4d)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        s0 = deform_net(store.means, store.scales_raw, store.quats, 0.0)
    splat_path = export_splat_file(
        args.out_dir / "scene_t0.splat", s0.means, s0.scales, s0.quats, store.opacities, store.sh0
    )
    c4d_path = export_c4d_replay(
        args.out_dir / "scene_replay.c4d", store, deform_net, forecaster, num_keyframes=24
    )

    table = Table(title="ChronoSplat-4D RTX 4050 (6GB) Benchmark Results")
    table.add_column("Metric", style="bold white")
    table.add_column("Measured Value", style="green")
    table.add_column("Target / Budget", style="cyan")

    table.add_row("Resolution", f"{cfg.rasterizer.width}x{cfg.rasterizer.height}", "960x540")
    table.add_row("Final Active Splats", f"{metrics.final_num_splats:,}", f"<= {cfg.gaussian_store.max_splats:,}")
    table.add_row("Training Peak VRAM", f"{metrics.peak_vram_gb:.3f} GB", f"< {cfg.hardware.vram_ceiling_gb:.2f} GB")
    table.add_row("Inference Peak VRAM", f"{inf_peak_vram:.3f} GB", f"< {cfg.hardware.vram_ceiling_gb:.2f} GB")
    table.add_row("gsplat Render Latency", f"{metrics.avg_render_ms:.2f} ms", "< 33.3 ms (30+ FPS)")
    table.add_row("gsplat Render FPS", f"{metrics.render_fps:.1f} FPS", ">= 30 FPS")
    table.add_row("4D Deform + Forecast + Encode", f"{inf_step_ms:.2f} ms", "< 33.3 ms")
    table.add_row("Held-out Test PSNR", f"{metrics.test_psnr_db:.2f} dB", "> 22.0 dB")
    table.add_row("Held-out Test SSIM", f"{metrics.test_ssim:.4f}", "> 0.85")
    table.add_row("WS Binary Frame Size", f"{packet_bytes / (1024**2):.2f} MB", "Compact FP16")
    table.add_row("Exported .c4d Archive", f"{c4d_path.stat().st_size / (1024**2):.2f} MB", str(c4d_path.name))
    table.add_row("Exported .splat Snapshot", f"{splat_path.stat().st_size / (1024**2):.2f} MB", str(splat_path.name))
    console.print(table)

    assert metrics.peak_vram_gb < cfg.hardware.vram_ceiling_gb, "Training VRAM ceiling exceeded!"
    assert inf_peak_vram < cfg.hardware.vram_ceiling_gb, "Inference VRAM ceiling exceeded!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
