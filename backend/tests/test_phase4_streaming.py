"""Phase 4 Verification Tests: Binary CS4D protocol round-trip and FastAPI WebSocket server."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.config import load_config
from backend.core.gaussian_store import GaussianStore
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import TrajectoryForecaster
from backend.pipeline.exporter import export_c4d_replay
from backend.streaming.protocol import TelemetryPacket, decode_stream_frame, encode_stream_frame
from backend.streaming.ws_server import EngineRuntime, create_app


def test_binary_cs4d_protocol_roundtrip() -> None:
    n, m, s = 256, 32, 15
    telemetry = TelemetryPacket(
        frame_id=7,
        timestamp_norm=0.42,
        horizon_sec=1.5,
        fps=58.5,
        latency_ms=11.2,
        vram_used_gb=1.24,
        vram_ceiling_gb=4.20,
    )
    means = torch.randn(n, 3)
    scales = torch.rand(n, 3) * 0.05 + 0.01
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
    rgb_u8 = torch.randint(0, 255, (n, 3), dtype=torch.uint8)
    opa_u8 = torch.randint(10, 255, (n,), dtype=torch.uint8)
    anc_pos = torch.randn(m, 3)
    fut_pos = torch.randn(m, s, 3)
    conf = torch.rand(m)

    pkt = encode_stream_frame(telemetry, means, scales, quats, rgb_u8, opa_u8, anc_pos, fut_pos, conf)
    dec = decode_stream_frame(pkt)

    assert dec.telemetry.frame_id == 7
    assert abs(dec.telemetry.timestamp_norm - 0.42) < 1e-5
    assert dec.means_f16.shape == (n, 3)
    assert dec.rgba_u8.shape == (n, 4)
    assert dec.future_positions_f16.shape == (m, s, 3)
    assert np.allclose(dec.means_f16.astype(np.float32), means.numpy(), atol=1e-2)


def test_fastapi_websocket_streaming(tmp_path: Path) -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = GaussianStore(cfg.gaussian_store, device=device)
    store.initialize_from_points(torch.randn(500, 3, device=device), torch.rand(500, 3, device=device))
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=4.0).to(device)

    c4d_path = export_c4d_replay(tmp_path / "ws_replay.c4d", store, deform_net, forecaster, num_keyframes=6)
    rt = EngineRuntime(cfg, replay_path=c4d_path)
    app = create_app(cfg=cfg, runtime=rt)

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["active_splats"] == 500

        r_ctrl = client.post("/api/control", json={"cmd": "set_time", "t": 0.5})
        assert r_ctrl.status_code == 200
        assert abs(r_ctrl.json()["t_norm"] - 0.5) < 1e-5

        with client.websocket_connect("/ws/stream") as ws:
            ws.send_text('{"cmd": "pause"}')
            ws.send_text('{"cmd": "set_time", "t": 0.25}')
            raw = ws.receive_bytes()
            dec = decode_stream_frame(raw)
            assert dec.means_f16.shape == (500, 3)
            assert dec.ghost_positions_f16.shape[0] == 6
            assert dec.ghost_indices_u32.shape[0] == 500
            assert abs(dec.telemetry.vram_ceiling_gb - cfg.hardware.vram_ceiling_gb) < 1e-5


def test_binary_cs4d_v2_ghost_roundtrip() -> None:
    n, m, s, g, k = 128, 16, 15, 6, 64
    telemetry = TelemetryPacket(
        frame_id=3,
        timestamp_norm=0.5,
        horizon_sec=1.5,
        fps=60.0,
        latency_ms=4.5,
        vram_used_gb=0.95,
        vram_ceiling_gb=4.20,
    )
    means = torch.randn(n, 3)
    scales = torch.rand(n, 3) * 0.015 + 0.002
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
    rgb_u8 = torch.randint(0, 255, (n, 3), dtype=torch.uint8)
    opa_u8 = torch.randint(40, 255, (n,), dtype=torch.uint8)
    anc_pos = torch.randn(m, 3)
    fut_pos = torch.randn(m, s, 3)
    conf = torch.rand(m)
    ghost_offsets = torch.linspace(-0.30, 0.45, g, dtype=torch.float32)
    ghost_indices = torch.arange(0, n, 2, dtype=torch.int64)[:k]
    ghost_pos = torch.randn(g, k, 3)

    pkt = encode_stream_frame(
        telemetry, means, scales, quats, rgb_u8, opa_u8, anc_pos, fut_pos, conf,
        ghost_offsets=ghost_offsets, ghost_indices=ghost_indices, ghost_positions=ghost_pos,
    )
    dec = decode_stream_frame(pkt)
    assert dec.ghost_offsets_f32.shape == (g,)
    assert dec.ghost_indices_u32.shape == (k,)
    assert dec.ghost_positions_f16.shape == (g, k, 3)
    assert np.allclose(dec.ghost_offsets_f32, ghost_offsets.numpy(), atol=1e-5)
    assert np.array_equal(dec.ghost_indices_u32, ghost_indices.numpy().astype(np.uint32))


def test_source_switch_and_upload_ingest_endpoints(tmp_path: Path) -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = GaussianStore(cfg.gaussian_store, device=device)
    store.initialize_from_points(torch.randn(200, 3, device=device), torch.rand(200, 3, device=device))
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=4.0).to(device)

    c4d_path = export_c4d_replay(tmp_path / "base_replay.c4d", store, deform_net, forecaster, num_keyframes=4)
    rt = EngineRuntime(cfg, replay_path=c4d_path, ingest_iters=45)
    app = create_app(cfg=cfg, runtime=rt)

    clip_path = tmp_path / "tiny_upload.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(clip_path), fourcc, 12.0, (160, 120))
    assert writer.isOpened()
    for i in range(12):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.circle(img, (40 + i * 6, 60), 22, (60, 210, 250), -1)
        writer.write(img)
    writer.release()

    uploaded_files = [Path("uploads/test_api_upload.mp4"), Path("uploads/test_api_upload.c4d"), Path("uploads/test_api_upload.splat")]
    try:
        with TestClient(app) as client:
            # 1. Source switch control endpoint (handles absent or present webcam gracefully + returns to replay)
            r_cam = client.post("/api/control", json={"action": "set_source", "source": "webcam"})
            assert r_cam.status_code == 200
            cam_body = r_cam.json()
            assert cam_body["source"] in ("webcam", "replay")
            if cam_body["ok"] is False:
                assert cam_body["error"] is not None

            r_rep = client.post("/api/control", json={"action": "set_source", "source": "replay"})
            assert r_rep.status_code == 200
            assert r_rep.json()["ok"] is True
            assert r_rep.json()["source"] == "replay"

            # 2. Invalid file extension rejected cleanly
            r_bad = client.post("/api/upload", files={"file": ("bad.txt", b"hello", "text/plain")})
            assert r_bad.status_code == 400

            # 3. Valid MP4 upload triggers background fg_only ingest and hot-swaps EngineRuntime
            r_up = client.post(
                "/api/upload",
                files={"file": ("test_api_upload.mp4", clip_path.read_bytes(), "video/mp4")},
            )
            assert r_up.status_code == 200
            assert r_up.json()["status"] == "processing"

            deadline = time.time() + 90.0
            final_state = {}
            while time.time() < deadline:
                st = client.get("/api/state").json()
                ingest = st["ingest_status"]
                if ingest["status"] in ("ready", "error"):
                    final_state = st
                    break
                time.sleep(0.25)

            assert final_state["ingest_status"]["status"] == "ready", f"Ingest failed: {final_state}"
            assert final_state["ingest_status"]["progress"] == 100
            assert final_state["source"] == "replay"
            assert final_state["active_splats"] > 0

            with client.websocket_connect("/ws/stream") as ws:
                msg = ws.receive()
                if "text" in msg:
                    status_json = msg["text"]
                    assert '"ingest_status"' in status_json
                    raw = ws.receive_bytes()
                else:
                    raw = msg["bytes"]
                dec = decode_stream_frame(raw)
                assert dec.means_f16.shape[0] == final_state["active_splats"]
                assert dec.ghost_positions_f16.shape[0] == 6
    finally:
        for p in uploaded_files:
            if p.exists():
                p.unlink()


def test_pause_freezes_t_norm_and_forecast_range(tmp_path: Path) -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = GaussianStore(cfg.gaussian_store, device=device)
    store.initialize_from_points(torch.randn(128, 3, device=device), torch.rand(128, 3, device=device))
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=4.0).to(device)

    c4d_path = export_c4d_replay(tmp_path / "pause_check.c4d", store, deform_net, forecaster, num_keyframes=8)
    rt = EngineRuntime(cfg, replay_path=c4d_path)
    app = create_app(cfg=cfg, runtime=rt)

    with TestClient(app) as client:
        # Pause freezes t_norm across consecutive streamed packets
        res_pause = client.post("/api/control", json={"cmd": "pause"})
        assert res_pause.status_code == 200
        assert res_pause.json()["playing"] is False

        res_time = client.post("/api/control", json={"cmd": "set_time", "t": 0.42})
        assert res_time.status_code == 200
        assert abs(res_time.json()["t_norm"] - 0.42) < 1e-5

        res_fore0 = client.post("/api/control", json={"cmd": "set_horizon", "forecast_sec": 0.0})
        assert res_fore0.status_code == 200
        assert abs(res_fore0.json()["horizon_sec"] - 0.0) < 1e-5

        with client.websocket_connect("/ws/stream") as ws:
            f1 = decode_stream_frame(ws.receive_bytes())
            f2 = decode_stream_frame(ws.receive_bytes())
            f3 = decode_stream_frame(ws.receive_bytes())
            assert abs(f1.telemetry.timestamp_norm - 0.42) < 1e-5
            assert abs(f2.telemetry.timestamp_norm - 0.42) < 1e-5
            assert abs(f3.telemetry.timestamp_norm - 0.42) < 1e-5

            ws.send_text('{"cmd": "play"}')
            # Drain until play takes effect across consecutive frames
            ts = []
            for _ in range(8):
                ts.append(decode_stream_frame(ws.receive_bytes()).telemetry.timestamp_norm)
            assert ts[-1] > 0.42, f"Expected t_norm to advance after play, got {ts}"
