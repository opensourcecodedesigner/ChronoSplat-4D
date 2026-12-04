"""Unit tests for OcclusionMemoryTracker and spatial_memory WebSocket emission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.config import load_config
from backend.core.gaussian_store import GaussianStore
from backend.memory.occlusion_tracker import ObjectObservation, OcclusionMemoryTracker
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import TrajectoryForecaster
from backend.pipeline.exporter import export_c4d_replay
from backend.streaming.protocol import decode_stream_frame
from backend.streaming.ws_server import EngineRuntime, create_app


def test_occlusion_tracker_state_transitions_and_error() -> None:
    tracker = OcclusionMemoryTracker(
        occlusion_enter_thresh=0.25,
        reacquire_exit_thresh=0.35,
        uncertainty_growth_rate=0.40,
        reacquire_pulse_frames=2,
    )
    extents = (0.26, 0.26, 0.26)
    vx = 0.50

    # Phase 1: VISIBLE (t = 0.0 -> 0.4s)
    snaps = []
    for i in range(5):
        t = i * 0.1
        gt = ( -0.6 + vx * t, -0.2, -0.2 )
        out = tracker.update(t, [ObjectObservation("OBJ-01", gt, extents, visibility=0.95, gt_position=gt)])
        snaps.append(out[0])
    assert all(s.state == "VISIBLE" for s in snaps)
    assert abs(snaps[-1].velocity[0] - vx) < 0.08
    base_uncert = snaps[-1].uncertainty_radius

    # Phase 2: OCCLUDED (t = 0.5 -> 1.0s), pass corrupted noisy measurement [99,99,99] to verify freeze!
    occ_snaps = []
    for i in range(5, 11):
        t = i * 0.1
        gt = ( -0.6 + vx * t, -0.2, -0.2 )
        vis = 0.10 if i < 10 else 0.30  # 0.30 stays OCCLUDED due to >= 0.35 hysteresis
        out = tracker.update(
            t,
            [ObjectObservation("OBJ-01", (99.0, 99.0, 99.0), extents, visibility=vis, gt_position=gt)],
        )
        occ_snaps.append(out[0])
    assert all(s.state == "OCCLUDED" for s in occ_snaps)
    # Uncertainty inflates monotonically during occlusion
    assert occ_snaps[-1].uncertainty_radius > occ_snaps[0].uncertainty_radius > base_uncert
    # Kinematic rollout keeps pose close to ground truth despite corrupted visual input
    assert (occ_snaps[-1].localization_error_cm or 999.0) < 6.0

    # Phase 3: RE-ACQUIRED (t = 1.1s, visibility >= 0.35)
    t_re = 1.1
    gt_re = np.array([-0.6 + vx * t_re, -0.2, -0.2])
    meas_re = gt_re + np.array([0.02, 0.0, 0.0])  # 2 cm slight re-emergence offset
    out_re = tracker.update(
        t_re,
        [ObjectObservation("OBJ-01", meas_re, extents, visibility=0.82, gt_position=gt_re)],
    )[0]
    assert out_re.state == "RE-ACQUIRED"
    assert out_re.recovery_error_cm is not None and out_re.recovery_error_cm < 10.0
    assert out_re.uncertainty_radius <= base_uncert + 1e-5

    # Two frames later returns cleanly to VISIBLE
    _ = tracker.update(1.2, [ObjectObservation("OBJ-01", gt_re + [0.05, 0, 0], extents, visibility=0.95)])
    back_vis = tracker.update(1.3, [ObjectObservation("OBJ-01", gt_re + [0.10, 0, 0], extents, visibility=0.95)])[0]
    assert back_vis.state == "VISIBLE"


def test_ws_server_emits_spatial_memory_json(tmp_path: Path) -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = GaussianStore(cfg.gaussian_store, device=device)
    store.initialize_from_points(torch.randn(100, 3, device=device), torch.rand(100, 3, device=device))
    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=4.0).to(device)

    c4d_path = export_c4d_replay(tmp_path / "mem_scene.c4d", store, deform_net, forecaster, num_keyframes=4)
    mem_path = c4d_path.with_suffix(".memory.json")
    mem_payload = {
        "playback_duration_sec": 4.0,
        "frames": [
            {
                "t_norm": i / 3.0,
                "objects": [
                    {
                        "id": "OBJ-01",
                        "state": "OCCLUDED" if i == 1 else "VISIBLE",
                        "position": [0.1 * i, -0.2, -0.2],
                        "velocity": [0.45, 0.0, 0.0],
                        "bbox_extents": [0.26, 0.26, 0.26],
                        "visibility": 0.05 if i == 1 else 0.95,
                        "uncertainty_radius": 0.25 if i == 1 else 0.14,
                        "predicted_path": [[0.2, -0.2, -0.2], [0.4, -0.2, -0.2]],
                    }
                ],
            }
            for i in range(4)
        ],
    }
    mem_path.write_text(json.dumps(mem_payload), encoding="utf-8")

    rt = EngineRuntime(cfg, replay_path=c4d_path)
    app = create_app(cfg=cfg, runtime=rt)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream") as ws:
            msg_text = ws.receive_text()
            parsed = json.loads(msg_text)
            assert parsed["type"] == "spatial_memory"
            assert parsed["objects"][0]["id"] == "OBJ-01"
            raw_bin = ws.receive_bytes()
            dec = decode_stream_frame(raw_bin)
            assert dec.means_f16.shape == (100, 3)
