"""Async FastAPI + WebSocket server streaming live 4D splats, trajectories, and HUD telemetry."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import EngineConfig, load_config
from backend.core.gaussian_store import GaussianStore, sh0_to_rgb
from backend.core.rasterizer import GaussianRasterizer
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import DEFAULT_GHOST_OFFSETS_SEC, TrajectoryForecaster
from backend.pipeline.exporter import C4DReplayFrame, load_c4d_replay, select_ghost_splat_indices
from backend.pipeline.scene_data import build_kinematic_4d_dataset
from backend.pipeline.trainer_4d import Dynamic4DTrainer
from backend.pipeline.video_ingest import ingest_video
from backend.streaming.protocol import TelemetryPacket, encode_stream_frame
from backend.streaming.webcam_4d import LiveWebcam4DEngine


@dataclass
class PlaybackState:
    """Mutable interactive playback controller shared across WebSocket clients."""

    playing: bool = True
    t_norm: float = 0.0
    speed: float = 1.0
    horizon_sec: float = 1.5
    frame_id: int = 0


class ControlCommand(BaseModel):
    """HTTP/WS control message schema supporting playback, forecast, and source switching."""

    cmd: str | None = None
    action: str | None = None
    source: Literal["replay", "webcam"] | None = None
    t: float | None = None
    speed: float | None = None
    horizon_sec: float | None = None
    forecast_sec: float | None = None


class EngineRuntime:
    """Holds either a live GPU 4D model or a loaded .c4d replay for zero-copy streaming."""

    def __init__(
        self,
        cfg: EngineConfig,
        replay_path: Path | None = None,
        train_iters: int = 450,
        ingest_iters: int = 1200,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
        self.playback = PlaybackState(horizon_sec=cfg.forecaster.horizon_sec)
        self.source: Literal["replay", "webcam"] = "replay"
        self._state_lock = threading.RLock()
        self._ingest_iters = ingest_iters

        self.replay_frames: list[C4DReplayFrame] | None = None
        self.replay_opacities_u8: torch.Tensor | None = None
        self.replay_rgb_u8: torch.Tensor | None = None
        self.replay_ghost_offsets: torch.Tensor | None = None
        self.replay_ghost_indices: torch.Tensor | None = None
        self.replay_horizon_sec: float = cfg.forecaster.horizon_sec
        self.replay_memory_frames: list[dict[str, Any]] | None = None
        self._replay_gpu_frames: list[dict[str, torch.Tensor | None]] | None = None

        self.store: GaussianStore | None = None
        self.deform_net: DeformationNetwork | None = None
        self.forecaster: TrajectoryForecaster | None = None
        self._stream_idx: torch.Tensor | None = None
        self._stream_rgb_u8: torch.Tensor | None = None
        self._stream_opa_u8: torch.Tensor | None = None
        self._ghost_idx: torch.Tensor | None = None
        self._ghost_offsets: torch.Tensor | None = None

        self._webcam_engine = LiveWebcam4DEngine(
            device=self.device,
            max_splats=38_000,
            max_ghost_splats=8_192,
            max_world_scale=0.022,
        )
        self._webcam_splats = 0
        self._last_error: str | None = None
        self._status_seq = 0
        self._ingest_status: dict[str, Any] = {
            "type": "ingest_status",
            "status": "idle",
            "progress": 0,
            "message": "",
        }
        self._ingest_thread: threading.Thread | None = None

        if replay_path is not None and replay_path.exists():
            self._load_replay(replay_path)
        else:
            self._initialize_live_model(train_iters=train_iters)

    def _load_replay(self, replay_path: Path) -> None:
        meta, opa_u8, rgb_u8, frames = load_c4d_replay(replay_path)
        self.replay_frames = frames
        self.replay_opacities_u8 = torch.from_numpy(opa_u8).to(self.device)
        self.replay_rgb_u8 = torch.from_numpy(rgb_u8).to(self.device)

        g_off_np = meta.get("ghost_offsets_sec")
        g_idx_np = meta.get("ghost_indices")
        has_ghost = (
            g_off_np is not None
            and g_idx_np is not None
            and len(g_off_np) > 0
            and len(g_idx_np) > 0
        )
        if has_ghost:
            self.replay_ghost_offsets = torch.from_numpy(g_off_np).to(dtype=torch.float32, device=self.device)
            self.replay_ghost_indices = torch.from_numpy(g_idx_np.astype("int64")).to(self.device)
        else:
            self.replay_ghost_offsets = None
            self.replay_ghost_indices = None

        # Stage replay frame geometry on GPU when CUDA is active so telemetry reflects real GPU VRAM
        if self.device.type == "cuda":
            self._replay_gpu_frames: list[dict[str, torch.Tensor | None]] | None = [
                {
                    "means": torch.from_numpy(fr.means_f16).to(self.device),
                    "scales": torch.from_numpy(fr.scales_f16).to(self.device),
                    "quats": torch.from_numpy(fr.quats_f16).to(self.device),
                    "anc_idx": torch.from_numpy(fr.anchor_indices.astype("int64")).to(self.device),
                    "fut_pos": torch.from_numpy(fr.future_positions_f16).to(self.device),
                    "ghost_pos": (
                        torch.from_numpy(fr.ghost_positions_f16).to(self.device)
                        if fr.ghost_positions_f16 is not None
                        else None
                    ),
                }
                for fr in frames
            ]
        else:
            self._replay_gpu_frames = None
        self.replay_horizon_sec = float(meta["horizon_sec"])
        self.playback.horizon_sec = float(meta["horizon_sec"])

        mem_path = replay_path.with_suffix(".memory.json")
        if mem_path.exists():
            try:
                mem_data = json.loads(mem_path.read_text(encoding="utf-8"))
                frames_list = mem_data.get("frames")
                self.replay_memory_frames = frames_list if isinstance(frames_list, list) and frames_list else None
            except Exception:
                self.replay_memory_frames = None
        else:
            self.replay_memory_frames = None

    def _initialize_live_model(self, train_iters: int) -> None:
        self.store = GaussianStore(self.cfg.gaussian_store, device=self.device)
        self.deform_net = DeformationNetwork(self.cfg.hexplane, self.cfg.deformation).to(self.device)
        self.forecaster = TrajectoryForecaster(
            self.cfg.forecaster,
            playback_duration_sec=self.cfg.streaming.playback_duration_sec,
        ).to(self.device)
        rasterizer = GaussianRasterizer(self.cfg.rasterizer, self.cfg.hardware)
        dataset = build_kinematic_4d_dataset(
            width=480,
            height=270,
            num_train_views=16,
            num_test_views=4,
            num_timestamps=12,
            init_num_points=12_000,
            background=self.cfg.rasterizer.background,
            device=self.device,
        )
        trainer = Dynamic4DTrainer(self.cfg, self.store, self.deform_net, rasterizer)
        trainer.train(dataset, iterations=train_iters, verbose=True)
        with torch.no_grad():
            max_s = self.cfg.streaming.max_stream_splats
            if self.store.num_splats > max_s:
                self._stream_idx = torch.topk(self.store.opacities, max_s).indices
            else:
                self._stream_idx = torch.arange(self.store.num_splats, device=self.device)
            self._stream_rgb_u8 = (
                (sh0_to_rgb(self.store.sh0[self._stream_idx].squeeze(1)).clamp(0.0, 1.0) * 255.0)
                .round()
                .to(torch.uint8)
            )
            self._stream_opa_u8 = (
                (self.store.opacities[self._stream_idx].clamp(0.0, 1.0) * 255.0)
                .round()
                .to(torch.uint8)
            )
            self._ghost_idx = select_ghost_splat_indices(
                self.store.means[self._stream_idx],
                self.store.opacities[self._stream_idx],
                self.deform_net,
                max_ghost_splats=8192,
            )
            self._ghost_offsets = torch.tensor(
                DEFAULT_GHOST_OFFSETS_SEC, dtype=torch.float32, device=self.device
            )

    @property
    def active_splats(self) -> int:
        if self.source == "webcam" and self._webcam_splats > 0:
            return self._webcam_splats
        if self.replay_opacities_u8 is not None:
            return int(self.replay_opacities_u8.shape[0])
        if self.store is not None:
            return self.store.num_splats
        return 0

    def _set_ingest_status(self, status: str, progress: int, message: str) -> None:
        with self._state_lock:
            self._status_seq += 1
            self._ingest_status = {
                "type": "ingest_status",
                "status": status,
                "progress": int(min(100, max(0, progress))),
                "message": message,
            }

    def get_ingest_status(self) -> tuple[int, dict[str, Any]]:
        with self._state_lock:
            return self._status_seq, dict(self._ingest_status)

    def get_spatial_memory_packet(self) -> dict[str, Any] | None:
        """Return synced spatial_memory telemetry for the current replay frame if present."""
        with self._state_lock:
            if self.source != "replay" or not self.replay_memory_frames:
                return None
            idx = min(
                len(self.replay_memory_frames) - 1,
                int(round(self.playback.t_norm * max(0, len(self.replay_memory_frames) - 1))),
            )
            fr = self.replay_memory_frames[idx]
            return {
                "type": "spatial_memory",
                "t": round(self.playback.t_norm, 6),
                "objects": fr.get("objects", []),
            }

    def hot_swap_replay(self, replay_path: Path) -> None:
        """Load a newly ingested .c4d archive on the fly without restarting the server."""
        with self._state_lock:
            if self._webcam_engine.is_open:
                self._webcam_engine.close()
            self._load_replay(replay_path)
            self.source = "replay"
            self.playback.playing = True
            self.playback.t_norm = 0.0
            self._last_error = None

    def start_background_ingest(self, video_path: Path, output_c4d: Path) -> dict[str, Any]:
        """Spawn a background thread to run video_ingest(..., fg_only=True) and hot-swap on completion."""
        with self._state_lock:
            if self._ingest_status.get("status") == "processing":
                raise RuntimeError("An upload ingestion job is already in progress.")
            if self._webcam_engine.is_open:
                self._webcam_engine.close()
                self.source = "replay"
            self._set_ingest_status("processing", 2, f"Queued {video_path.name}...")

        def _worker() -> None:
            try:
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

                def _on_progress(pct: int, msg: str) -> None:
                    self._set_ingest_status("processing", pct, msg)

                ingest_video(
                    video_path=video_path,
                    output_c4d=output_c4d,
                    iterations=self._ingest_iters,
                    use_depth_anything=True,
                    fg_only=True,
                    verbose=True,
                    progress_callback=_on_progress,
                )
                self._set_ingest_status("processing", 97, "Hot-swapping 4D stream replay...")
                self.hot_swap_replay(output_c4d)
                gc.collect()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._set_ingest_status("ready", 100, f"Ready: {output_c4d.name}")
            except Exception as exc:
                self._set_ingest_status("error", 0, f"Ingestion failed: {exc}")

        self._ingest_thread = threading.Thread(target=_worker, daemon=True, name="video_ingest_worker")
        self._ingest_thread.start()
        _, snap = self.get_ingest_status()
        return snap

    @torch.no_grad()
    def step_and_encode(self, dt_wall: float) -> bytes:
        """Advance playback or webcam depth inference and encode CS4D packet."""
        with self._state_lock:
            self.playback.frame_id += 1
            t0 = time.perf_counter()

            ghost_offsets: torch.Tensor | None = None
            ghost_indices: torch.Tensor | None = None
            ghost_positions: torch.Tensor | None = None

            if self.source == "webcam" and self._webcam_engine.is_open:
                try:
                    w_pkt = self._webcam_engine.step(
                        dt_wall,
                        horizon_sec=self.playback.horizon_sec,
                        num_future_steps=self.cfg.forecaster.num_future_steps,
                    )
                    means = w_pkt.means
                    scales = w_pkt.scales
                    quats = w_pkt.quats
                    rgb_u8 = w_pkt.rgb_u8
                    opa_u8 = w_pkt.opa_u8
                    anc_pos = w_pkt.anc_pos
                    fut_pos = w_pkt.fut_pos
                    conf = w_pkt.conf
                    ghost_offsets = w_pkt.ghost_offsets
                    ghost_indices = w_pkt.ghost_indices
                    ghost_positions = w_pkt.ghost_positions
                    self._webcam_splats = int(means.shape[0])
                    if self.playback.playing:
                        self.playback.t_norm = (
                            self.playback.t_norm + min(max(dt_wall, 0.005), 0.1) * 0.25
                        ) % 1.0
                except Exception as exc:
                    self._last_error = f"Webcam stream error: {exc}"
                    self._webcam_engine.close()
                    self.source = "replay"

            if self.source != "webcam":
                if self.playback.playing:
                    dt_clamped = min(max(dt_wall, 0.001), 0.1)
                    dt_norm = (dt_clamped * self.playback.speed) / max(0.1, self.cfg.streaming.playback_duration_sec)
                    self.playback.t_norm = (self.playback.t_norm + dt_norm) % 1.0

                if self.replay_frames is not None:
                    assert self.replay_opacities_u8 is not None and self.replay_rgb_u8 is not None
                    idx = min(
                        len(self.replay_frames) - 1,
                        int(round(self.playback.t_norm * (len(self.replay_frames) - 1))),
                    )
                    if self._replay_gpu_frames is not None:
                        gfr = self._replay_gpu_frames[idx]
                        means = gfr["means"]
                        scales = gfr["scales"]
                        quats = gfr["quats"]
                        anc_idx = gfr["anc_idx"]
                        assert means is not None and scales is not None and quats is not None and anc_idx is not None
                        anc_pos = (
                            means[anc_idx]
                            if anc_idx.numel() > 0
                            else torch.empty((0, 3), dtype=torch.float16, device=self.device)
                        )
                        fut_pos = gfr["fut_pos"]
                        assert fut_pos is not None
                        conf = torch.ones((anc_pos.shape[0],), dtype=torch.float32, device=self.device)
                        if (
                            self.replay_ghost_offsets is not None
                            and self.replay_ghost_indices is not None
                            and gfr["ghost_pos"] is not None
                        ):
                            ghost_offsets = self.replay_ghost_offsets
                            ghost_indices = self.replay_ghost_indices
                            ghost_positions = gfr["ghost_pos"]
                    else:
                        fr = self.replay_frames[idx]
                        means = torch.from_numpy(fr.means_f16)
                        scales = torch.from_numpy(fr.scales_f16)
                        quats = torch.from_numpy(fr.quats_f16)
                        anc_idx = torch.from_numpy(fr.anchor_indices.astype("int64"))
                        anc_pos = means[anc_idx] if anc_idx.numel() > 0 else torch.empty((0, 3), dtype=torch.float16)
                        fut_pos = torch.from_numpy(fr.future_positions_f16)
                        conf = torch.ones((anc_pos.shape[0],), dtype=torch.float32)
                        if (
                            self.replay_ghost_offsets is not None
                            and self.replay_ghost_indices is not None
                            and fr.ghost_positions_f16 is not None
                        ):
                            ghost_offsets = self.replay_ghost_offsets
                            ghost_indices = self.replay_ghost_indices
                            ghost_positions = torch.from_numpy(fr.ghost_positions_f16)
                    rgb_u8 = self.replay_rgb_u8
                    opa_u8 = self.replay_opacities_u8
                else:
                    assert self.store is not None and self.deform_net is not None and self.forecaster is not None
                    assert self._stream_idx is not None and self._stream_rgb_u8 is not None and self._stream_opa_u8 is not None
                    self.forecaster.cfg.horizon_sec = max(0.15, self.playback.horizon_sec)
                    c_means = self.store.means[self._stream_idx]
                    c_scales_raw = self.store.scales_raw[self._stream_idx]
                    c_quats = self.store.quats[self._stream_idx]

                    with torch.amp.autocast(
                        device_type="cuda" if self.device.type == "cuda" else "cpu",
                        dtype=self.cfg.hardware.torch_dtype,
                        enabled=self.device.type == "cuda" and self.cfg.hardware.mixed_precision,
                    ):
                        state = self.deform_net(
                            c_means,
                            c_scales_raw,
                            c_quats,
                            self.playback.t_norm,
                            min_scale=self.cfg.gaussian_store.min_world_scale,
                            max_scale=self.cfg.gaussian_store.max_world_scale,
                        )
                        forecast = self.forecaster.forecast(
                            self.deform_net,
                            c_means,
                            self.playback.t_norm,
                            stride=self.cfg.streaming.trajectory_stride,
                        )
                        if self._ghost_idx is not None and self._ghost_offsets is not None and self._ghost_idx.numel() > 0:
                            ghost_offsets = self._ghost_offsets
                            ghost_indices = self._ghost_idx
                            ghost_positions = self.forecaster.predict_ghost_echoes(
                                self.deform_net,
                                c_means[self._ghost_idx],
                                self.playback.t_norm,
                                offsets_sec=DEFAULT_GHOST_OFFSETS_SEC,
                            )
                    means = state.means
                    scales = state.scales
                    quats = state.quats
                    rgb_u8 = self._stream_rgb_u8
                    opa_u8 = self._stream_opa_u8
                    anc_pos = forecast.current_positions
                    fut_pos = forecast.future_positions
                    conf = forecast.confidences

            latency_ms = (time.perf_counter() - t0) * 1000.0
            vram_gb = (
                torch.cuda.memory_allocated(self.device) / (1024.0**3)
                if self.device.type == "cuda" and torch.cuda.is_available()
                else 0.0
            )
            fps = min(float(self.cfg.streaming.target_fps), 1000.0 / max(latency_ms, 1.0))

            telemetry = TelemetryPacket(
                frame_id=self.playback.frame_id,
                timestamp_norm=self.playback.t_norm,
                horizon_sec=(
                    self.replay_horizon_sec if self.replay_frames is not None else self.playback.horizon_sec
                ),
                fps=fps,
                latency_ms=latency_ms,
                vram_used_gb=vram_gb,
                vram_ceiling_gb=self.cfg.hardware.vram_ceiling_gb,
            )
            return encode_stream_frame(
                telemetry=telemetry,
                means=means,
                scales=scales,
                quats=quats,
                rgb_u8=rgb_u8,
                opacities_u8=opa_u8,
                anchor_positions=anc_pos,
                future_positions=fut_pos,
                confidences=conf,
                ghost_offsets=ghost_offsets,
                ghost_indices=ghost_indices,
                ghost_positions=ghost_positions,
            )

    def apply_control(self, cmd: ControlCommand) -> dict[str, Any]:
        with self._state_lock:
            op = cmd.action or cmd.cmd or ""
            ok = True
            error_msg: str | None = None

            if op == "set_source" and cmd.source is not None:
                if cmd.source == "webcam":
                    try:
                        self._webcam_engine.open(0)
                        self.source = "webcam"
                        self._last_error = None
                    except Exception as exc:
                        ok = False
                        error_msg = str(exc)
                        self._last_error = error_msg
                        self.source = "replay"
                else:
                    self._webcam_engine.close()
                    self.source = "replay"
                    self._webcam_splats = 0
                    self._last_error = None
            elif op == "play":
                self.playback.playing = True
            elif op == "pause":
                self.playback.playing = False
            elif op == "set_time" and cmd.t is not None:
                self.playback.t_norm = float(min(1.0, max(0.0, cmd.t)))
            elif op == "set_speed" and cmd.speed is not None:
                self.playback.speed = float(min(4.0, max(0.05, cmd.speed)))
            elif op in ("set_horizon", "set_forecast") or cmd.forecast_sec is not None or cmd.horizon_sec is not None:
                raw_h = cmd.forecast_sec if cmd.forecast_sec is not None else cmd.horizon_sec
                if raw_h is not None:
                    self.playback.horizon_sec = float(min(3.0, max(0.0, raw_h)))

            return {
                "ok": ok,
                "source": self.source,
                "error": error_msg,
                "playing": self.playback.playing,
                "t_norm": self.playback.t_norm,
                "speed": self.playback.speed,
                "horizon_sec": self.playback.horizon_sec,
            }


def create_app(
    cfg: EngineConfig | None = None,
    replay_path: Path | None = None,
    train_iters: int = 450,
    runtime: EngineRuntime | None = None,
) -> FastAPI:
    """Create the FastAPI + WebSocket streaming application."""
    engine_cfg = cfg or load_config()
    state_holder: dict[str, EngineRuntime] = {}
    if runtime is not None:
        state_holder["rt"] = runtime

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if "rt" not in state_holder:
            state_holder["rt"] = EngineRuntime(engine_cfg, replay_path=replay_path, train_iters=train_iters)
        yield
        rt = state_holder.get("rt")
        if rt is not None and rt._webcam_engine.is_open:
            rt._webcam_engine.close()

    app = FastAPI(title="ChronoSplat-4D Streaming Server", version="0.2.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        rt = state_holder["rt"]
        return {
            "status": "ok",
            "device": str(rt.device),
            "source": rt.source,
            "active_splats": rt.active_splats,
            "vram_ceiling_gb": rt.cfg.hardware.vram_ceiling_gb,
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        rt = state_holder["rt"]
        _, ingest = rt.get_ingest_status()
        return {
            "playing": rt.playback.playing,
            "t_norm": rt.playback.t_norm,
            "speed": rt.playback.speed,
            "horizon_sec": rt.playback.horizon_sec,
            "active_splats": rt.active_splats,
            "source": rt.source,
            "error": rt._last_error,
            "ingest_status": ingest,
        }

    @app.post("/api/control")
    async def post_control(cmd: ControlCommand) -> dict[str, Any]:
        return state_holder["rt"].apply_control(cmd)

    @app.post("/api/upload")
    async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
        rt = state_holder["rt"]
        raw_name = Path(file.filename or "upload.mp4").name
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".webm"}:
            raise HTTPException(status_code=400, detail=f"Unsupported video format '{suffix}'. Use .mp4, .mov, or .webm.")

        uploads_dir = Path("uploads")
        uploads_dir.mkdir(parents=True, exist_ok=True)
        saved_path = uploads_dir / safe_name
        out_c4d = uploads_dir / f"{saved_path.stem}.c4d"

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        saved_path.write_bytes(content)

        try:
            status_snap = rt.start_background_ingest(saved_path, out_c4d)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            **status_snap,
            "filename": safe_name,
            "output_c4d": str(out_c4d),
        }

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        rt = state_holder["rt"]
        interval = 1.0 / max(1, rt.cfg.streaming.target_fps)

        async def _recv_controls() -> None:
            try:
                while True:
                    msg = await websocket.receive_text()
                    data = json.loads(msg)
                    rt.apply_control(ControlCommand.model_validate(data))
            except WebSocketDisconnect:
                pass
            except Exception:
                pass

        recv_task = asyncio.create_task(_recv_controls())
        last_t = time.perf_counter()
        init_seq, init_snap = rt.get_ingest_status()
        last_sent_seq = init_seq if init_snap.get("status") == "idle" else -1
        was_sending_memory = False
        try:
            while True:
                now = time.perf_counter()
                dt = now - last_t
                last_t = now

                seq, ingest_snap = rt.get_ingest_status()
                if seq != last_sent_seq:
                    last_sent_seq = seq
                    await websocket.send_text(json.dumps(ingest_snap))

                # Yield briefly so any pending WebSocket control messages (pause/scrub) apply first
                await asyncio.sleep(0)
                packet = await asyncio.to_thread(rt.step_and_encode, dt)

                mem_pkt = rt.get_spatial_memory_packet()
                if mem_pkt is not None:
                    await websocket.send_text(json.dumps(mem_pkt))
                    was_sending_memory = True
                elif was_sending_memory:
                    await websocket.send_text(json.dumps({"type": "spatial_memory", "t": 0.0, "objects": []}))
                    was_sending_memory = False

                await websocket.send_bytes(packet)
                elapsed = time.perf_counter() - now
                await asyncio.sleep(max(0.001, interval - elapsed))
        except WebSocketDisconnect:
            pass
        finally:
            recv_task.cancel()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoSplat-4D WebSocket Streaming Server")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--replay", type=Path, default=None, help="Optional .c4d replay archive")
    parser.add_argument("--train-iters", type=int, default=450)
    args = parser.parse_args()

    cfg = load_config(args.config)
    app = create_app(cfg=cfg, replay_path=args.replay, train_iters=args.train_iters)
    uvicorn.run(app, host=cfg.streaming.host, port=cfg.streaming.port, log_level="info")


if __name__ == "__main__":
    main()
