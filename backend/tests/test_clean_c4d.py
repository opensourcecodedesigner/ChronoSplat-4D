"""Unit tests for lossless-structure .c4d floater cleaning & index remapping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from backend.config import load_config
from backend.core.gaussian_store import GaussianStore
from backend.models.deformation import DeformationNetwork
from backend.models.forecaster import TrajectoryForecaster
from backend.pipeline.clean_c4d import clean_c4d_archive
from backend.pipeline.exporter import export_c4d_replay, load_c4d_replay


def test_clean_c4d_filters_floaters_and_remaps_v2_indices(tmp_path: Path) -> None:
    cfg = load_config()
    device = torch.device("cpu")
    store = GaussianStore(cfg.gaussian_store, device=device)

    # Dense clean core cluster of 400 splats near origin + injected floaters
    rng = np.random.default_rng(7)
    core_pts = rng.uniform(-0.35, 0.35, size=(400, 3)).astype(np.float32)
    # Add 20 distant SOR outlier floaters + near-camera floaters
    outliers = rng.uniform(3.5, 5.5, size=(20, 3)).astype(np.float32)
    pts = np.concatenate([core_pts, outliers], axis=0)
    cols = rng.uniform(0.2, 0.9, size=pts.shape).astype(np.float32)

    store.initialize_from_points(torch.from_numpy(pts), torch.from_numpy(cols), init_opacity=0.65)
    with torch.no_grad():
        store.scales_raw.data[:] = np.log(0.025)
        # Inject low-opacity haze splats (indices 0..49)
        store.opacities_raw.data[:50] = -4.0  # sigmoid ~ 0.018 < 0.18
        # Inject giant smoky splats (indices 50..79)
        store.scales_raw.data[50:80] = np.log(0.25)
        # Inject needle-stretched anisotropic splats (indices 80..99)
        store.scales_raw.data[80:100, 0] = np.log(0.06)
        store.scales_raw.data[80:100, 1:] = np.log(0.002)

    deform_net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)
    forecaster = TrajectoryForecaster(cfg.forecaster, playback_duration_sec=2.0).to(device)

    raw_c4d = tmp_path / "raw_scene.c4d"
    clean_c4d = tmp_path / "clean_scene.c4d"
    export_c4d_replay(raw_c4d, store, deform_net, forecaster, num_keyframes=4, max_splats=1000)

    res = clean_c4d_archive(
        raw_c4d,
        clean_c4d,
        min_opacity=0.18,
        max_scale_pct=94.0,
        max_scale_abs=0.065,
        max_aspect=8.0,
        z_clip_pct=6.0,
        xy_clip_pct=3.0,
        sor_neighbors=20,
        sor_std=1.5,
        verbose=False,
    )

    assert res.splats_before == 420
    assert 200 <= res.splats_after < 320
    assert res.size_after_mb < res.size_before_mb

    meta, opacities_u8, rgb_u8, frames = load_c4d_replay(clean_c4d)
    assert meta["version"] == 2
    assert meta["num_splats"] == res.splats_after
    assert len(frames) == 4
    assert opacities_u8.shape == (res.splats_after,)
    assert rgb_u8.shape == (res.splats_after, 3)

    # Opacity, scale, aspect bounds strictly respected on survivors
    assert float(opacities_u8.min()) / 255.0 >= 0.179
    scales0 = frames[0].scales_f16.astype(np.float32)
    assert float(scales0.max()) <= 0.066

    # Remapped ghost_indices and per-frame anchor_indices must be strictly within [0, n_kept)
    ghost_idx = meta["ghost_indices"]
    assert int(meta["num_ghost_splats"]) == len(ghost_idx)
    if len(ghost_idx) > 0:
        assert int(ghost_idx.max()) < res.splats_after
    for fr in frames:
        assert fr.means_f16.shape == (res.splats_after, 3)
        if fr.anchor_indices.size > 0:
            assert int(fr.anchor_indices.max()) < res.splats_after
        assert fr.future_positions_f16.shape[0] == fr.anchor_indices.shape[0]
        if fr.ghost_positions_f16 is not None:
            assert fr.ghost_positions_f16.shape[1] == len(ghost_idx)
