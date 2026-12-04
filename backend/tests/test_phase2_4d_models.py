"""Phase 2 Verification Tests: HexPlaneEncoder + DeformationNetwork under FP16 AMP."""

from __future__ import annotations

import torch

from backend.config import load_config
from backend.models.deformation import DeformationNetwork
from backend.models.hexplane import HexPlaneEncoder


def test_hexplane_fp16_autocast_and_tv_loss() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = HexPlaneEncoder(cfg.hexplane).to(device)
    xyz = torch.randn(4096, 3, device=device) * 0.9

    with torch.amp.autocast(
        device_type="cuda" if device.type == "cuda" else "cpu",
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        feat = enc(xyz, 0.35)
        tv = enc.temporal_tv_loss()

    assert feat.shape == (4096, enc.output_dim)
    assert torch.isfinite(feat).all()
    assert torch.isclose(tv, torch.tensor(0.0, device=device), atol=1e-6)


def test_deformation_network_identity_init_and_gradients() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DeformationNetwork(cfg.hexplane, cfg.deformation).to(device)

    n = 2048
    means = torch.randn(n, 3, device=device, requires_grad=True)
    scales_raw = torch.full((n, 3), -3.5, device=device)
    quats = torch.zeros((n, 4), device=device)
    quats[:, 0] = 1.0

    state = net(means, scales_raw, quats, t=0.5)
    # Near-zero initialized output heads start close to canonical identity while passing gradients
    assert torch.allclose(state.means, means, atol=5e-3)
    assert torch.allclose(state.quats.norm(dim=-1), torch.ones(n, device=device), atol=1e-5)

    loss = (state.means.sum() + state.scales.sum() + state.quats.sum())
    loss.backward()
    assert means.grad is not None and torch.isfinite(means.grad).all()
    # Output heads receive non-zero gradients
    assert net.head_pos.weight.grad is not None and net.head_pos.weight.grad.abs().sum() > 0
