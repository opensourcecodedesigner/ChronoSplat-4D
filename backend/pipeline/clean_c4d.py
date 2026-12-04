"""Fast, lossless-structure floater & outlier cleaner for C4D1 (.c4d) 4DGS replay archives."""

from __future__ import annotations

import argparse
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d

from backend.pipeline.exporter import C4D_MAGIC, C4DReplayFrame, load_c4d_replay


@dataclass(frozen=True)
class CleanC4DResult:
    """Summary metrics from cleaning a .c4d archive."""

    input_path: Path
    output_path: Path
    splats_before: int
    splats_after: int
    removed_count: int
    removed_pct: float
    size_before_mb: float
    size_after_mb: float
    stage_kept: dict[str, int]


def compute_floater_keep_mask(
    opacities_u8: np.ndarray,
    frames: list[C4DReplayFrame],
    min_opacity: float = 0.18,
    max_scale_pct: float = 94.0,
    max_scale_abs: float = 0.065,
    max_aspect: float = 8.0,
    z_clip_pct: float = 6.0,
    xy_clip_pct: float = 3.0,
    sor_neighbors: int = 20,
    sor_std: float = 1.5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute boolean keep_mask rejecting haze, oversized/stretched blobs, edge halos & SOR outliers."""
    if not frames:
        raise ValueError("Cannot clean a .c4d replay with 0 keyframes.")

    m0 = frames[0].means_f16.astype(np.float32)
    n_splats = int(m0.shape[0])
    if n_splats == 0:
        return np.zeros((0,), dtype=bool), {"opacity": 0, "scale": 0, "frustum": 0, "sor": 0}

    sample_stride = max(1, len(frames) // 8)
    sampled_frames = frames[::sample_stride]
    scales_stack = np.stack([fr.scales_f16.astype(np.float32) for fr in sampled_frames], axis=0)
    scales_med = np.median(scales_stack, axis=0)

    finite_mask = np.isfinite(m0).all(axis=-1) & np.isfinite(scales_med).all(axis=-1)

    # 1. Opacity Prune: drop semi-transparent smoky haze
    opa_f = opacities_u8.astype(np.float32) / 255.0
    keep_opacity = finite_mask & (opa_f >= float(min_opacity))

    # 2. Scale & Anisotropy Prune: drop giant or needle-stretched Gaussians
    max_axis = scales_med.max(axis=-1)
    min_axis = np.maximum(scales_med.min(axis=-1), 1e-6)
    finite_scales = max_axis[finite_mask] if finite_mask.any() else max_axis
    pct_limit = float(np.percentile(finite_scales, float(max_scale_pct))) if finite_scales.size > 0 else max_scale_abs
    scale_limit = min(pct_limit, float(max_scale_abs))
    aspect = max_axis / min_axis
    keep_scale = finite_mask & (max_axis <= scale_limit) & (aspect <= float(max_aspect))

    # 3. Near-Camera / Boundary Frustum Clip: drop closest +Z lens floaters and outer [x, y] vignette
    keep_frustum = finite_mask.copy()
    if finite_mask.any():
        m0_valid = m0[finite_mask]
        if z_clip_pct > 0.0:
            z_limit = float(np.percentile(m0_valid[:, 2], 100.0 - float(z_clip_pct)))
            keep_frustum &= m0[:, 2] <= z_limit
        if xy_clip_pct > 0.0:
            x_lo, x_hi = np.percentile(m0_valid[:, 0], [float(xy_clip_pct), 100.0 - float(xy_clip_pct)])
            y_lo, y_hi = np.percentile(m0_valid[:, 1], [float(xy_clip_pct), 100.0 - float(xy_clip_pct)])
            keep_frustum &= (
                (m0[:, 0] >= float(x_lo))
                & (m0[:, 0] <= float(x_hi))
                & (m0[:, 1] >= float(y_lo))
                & (m0[:, 1] <= float(y_hi))
            )

    # 4. Open3D Statistical Outlier Removal (SOR) on frame-0 positions
    keep_sor = np.zeros((n_splats,), dtype=bool)
    valid_idx = np.nonzero(finite_mask)[0]
    if valid_idx.size > max(4, sor_neighbors) and sor_neighbors > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(m0[valid_idx].astype(np.float64))
        _, inlier_rel = pcd.remove_statistical_outlier(
            nb_neighbors=int(sor_neighbors),
            std_ratio=float(sor_std),
        )
        keep_sor[valid_idx[np.asarray(inlier_rel, dtype=np.int64)]] = True
    else:
        keep_sor = finite_mask.copy()

    keep_mask = keep_opacity & keep_scale & keep_frustum & keep_sor

    # Guard against wiping out tiny synthetic test scenes with strict thresholds
    min_floor = min(n_splats, 128)
    if int(keep_mask.sum()) < min_floor and n_splats > 0:
        relaxed = keep_opacity & keep_frustum
        if int(relaxed.sum()) >= min_floor:
            keep_mask = relaxed
        else:
            top_idx = np.argsort(opa_f)[-min_floor:]
            keep_mask = np.zeros((n_splats,), dtype=bool)
            keep_mask[top_idx] = True

    stage_kept = {
        "opacity": int(keep_opacity.sum()),
        "scale": int(keep_scale.sum()),
        "frustum": int(keep_frustum.sum()),
        "sor": int(keep_sor.sum()),
    }
    return keep_mask, stage_kept


def clean_c4d_archive(
    input_path: str | Path,
    output_path: str | Path,
    min_opacity: float = 0.18,
    max_scale_pct: float = 94.0,
    max_scale_abs: float = 0.065,
    max_aspect: float = 8.0,
    z_clip_pct: float = 6.0,
    xy_clip_pct: float = 3.0,
    sor_neighbors: int = 20,
    sor_std: float = 1.5,
    verbose: bool = True,
) -> CleanC4DResult:
    """Filter smoky floaters & outliers from a C4D1 v1/v2 archive while preserving schema compatibility."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    size_before_mb = in_path.stat().st_size / (1024.0**2)

    meta, opacities_u8, rgb_u8, frames = load_c4d_replay(in_path)
    version = int(meta["version"])
    n_orig = int(meta["num_splats"])
    num_frames = int(meta["num_frames"])
    num_steps = int(meta["num_future_steps"])
    horizon = float(meta["horizon_sec"])

    keep_mask, stage_kept = compute_floater_keep_mask(
        opacities_u8=opacities_u8,
        frames=frames,
        min_opacity=min_opacity,
        max_scale_pct=max_scale_pct,
        max_scale_abs=max_scale_abs,
        max_aspect=max_aspect,
        z_clip_pct=z_clip_pct,
        xy_clip_pct=xy_clip_pct,
        sor_neighbors=sor_neighbors,
        sor_std=sor_std,
    )

    kept_idx = np.nonzero(keep_mask)[0]
    n_kept = int(kept_idx.shape[0])
    old_to_new = np.full((n_orig,), -1, dtype=np.int64)
    old_to_new[kept_idx] = np.arange(n_kept, dtype=np.int64)

    g_count = 0
    k_count_new = 0
    g_valid = np.zeros((0,), dtype=bool)
    ghost_offsets_f32 = np.empty((0,), dtype=np.float32)
    ghost_idx_new = np.empty((0,), dtype=np.uint32)

    if version >= 2:
        ghost_offsets_f32 = np.asarray(meta["ghost_offsets_sec"], dtype=np.float32)
        ghost_idx_orig = np.asarray(meta["ghost_indices"], dtype=np.uint32)
        g_count = int(ghost_offsets_f32.shape[0])
        in_range = ghost_idx_orig < n_orig
        g_valid = np.zeros_like(in_range, dtype=bool)
        if in_range.any():
            g_valid[in_range] = old_to_new[ghost_idx_orig[in_range]] >= 0
        ghost_idx_new = old_to_new[ghost_idx_orig[g_valid]].astype(np.uint32)
        k_count_new = int(ghost_idx_new.shape[0])

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        fh.write(struct.pack("<4sIIIIf", C4D_MAGIC, version, n_kept, num_frames, num_steps, horizon))
        if version >= 2:
            fh.write(struct.pack("<II", g_count, k_count_new))
            fh.write(ghost_offsets_f32.tobytes())
            fh.write(ghost_idx_new.tobytes())

        fh.write(opacities_u8[keep_mask].astype(np.uint8).tobytes())
        fh.write(rgb_u8[keep_mask].astype(np.uint8).tobytes())

        for fr in frames:
            a_orig = fr.anchor_indices
            a_in_range = a_orig < n_orig
            a_valid = np.zeros_like(a_in_range, dtype=bool)
            if a_in_range.any():
                a_valid[a_in_range] = old_to_new[a_orig[a_in_range]] >= 0
            anc_new = old_to_new[a_orig[a_valid]].astype(np.uint32)
            fut_new = fr.future_positions_f16[a_valid].astype(np.float16)

            fh.write(struct.pack("<fI", float(fr.timestamp_norm), int(anc_new.shape[0])))
            fh.write(fr.means_f16[keep_mask].astype(np.float16).tobytes())
            fh.write(fr.scales_f16[keep_mask].astype(np.float16).tobytes())
            fh.write(fr.quats_f16[keep_mask].astype(np.float16).tobytes())
            fh.write(anc_new.tobytes())
            fh.write(fut_new.tobytes())

            if version >= 2 and g_count > 0 and k_count_new > 0 and fr.ghost_positions_f16 is not None:
                fh.write(fr.ghost_positions_f16[:, g_valid, :].astype(np.float16).tobytes())

    os.replace(tmp_path, out_path)
    size_after_mb = out_path.stat().st_size / (1024.0**2)
    removed = n_orig - n_kept
    removed_pct = (100.0 * removed / n_orig) if n_orig > 0 else 0.0

    if verbose:
        print(
            f"[clean_c4d] {in_path} -> {out_path}\n"
            f"  splats kept: {n_kept:,} / {n_orig:,} | floaters removed: {removed:,} ({removed_pct:.1f}%)\n"
            f"  stage counts (pass individually): opa={stage_kept['opacity']:,}, "
            f"scale/aniso={stage_kept['scale']:,}, frustum={stage_kept['frustum']:,}, sor={stage_kept['sor']:,}\n"
            f"  file size: {size_before_mb:.2f} MB -> {size_after_mb:.2f} MB"
        )

    return CleanC4DResult(
        input_path=in_path,
        output_path=out_path,
        splats_before=n_orig,
        splats_after=n_kept,
        removed_count=removed,
        removed_pct=removed_pct,
        size_before_mb=size_before_mb,
        size_after_mb=size_after_mb,
        stage_kept=stage_kept,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChronoSplat-4D lossless-structure .c4d floater cleaner")
    parser.add_argument("--input", type=Path, required=True, help="Input .c4d v1/v2 replay archive")
    parser.add_argument("--output", type=Path, required=True, help="Output cleaned .c4d path")
    parser.add_argument("--min-opacity", type=float, default=0.18, help="Drop haze splats below this opacity [0..1]")
    parser.add_argument("--max-scale-pct", type=float, default=94.0, help="Drop giant blobs above this scale percentile")
    parser.add_argument("--max-scale-abs", type=float, default=0.065, help="Absolute max axis scale ceiling")
    parser.add_argument("--max-aspect", type=float, default=8.0, help="Drop stretched splats above max_scale/min_scale")
    parser.add_argument("--z-clip-pct", type=float, default=6.0, help="Clip closest N%% near-camera lens floaters")
    parser.add_argument("--xy-clip-pct", type=float, default=3.0, help="Clip outer N%% X/Y border halo splats")
    parser.add_argument("--sor-neighbors", type=int, default=20, help="Open3D SOR k-nearest neighbors")
    parser.add_argument("--sor-std", type=float, default=1.5, help="Open3D SOR std_ratio threshold")
    args = parser.parse_args(argv)

    clean_c4d_archive(
        input_path=args.input,
        output_path=args.output,
        min_opacity=args.min_opacity,
        max_scale_pct=args.max_scale_pct,
        max_scale_abs=args.max_scale_abs,
        max_aspect=args.max_aspect,
        z_clip_pct=args.z_clip_pct,
        xy_clip_pct=args.xy_clip_pct,
        sor_neighbors=args.sor_neighbors,
        sor_std=args.sor_std,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
