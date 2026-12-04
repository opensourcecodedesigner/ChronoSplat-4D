"""Optional zero-shot 3D Gaussian initialization adapter referencing third_party/splatt3r."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from jaxtyping import Float
from torch import Tensor

from backend.core.gaussian_store import sh0_to_rgb

SPLATT3R_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "splatt3r"


def is_splatt3r_available() -> bool:
    """Return True if the third_party/splatt3r reference codebase is present."""
    return (SPLATT3R_ROOT / "src" / "mast3r_src").exists() and (SPLATT3R_ROOT / "main.py").exists()


def bootstrap_from_image_pair(
    image_pair_paths: tuple[Path, Path],
    checkpoint_path: str | Path | None = None,
    device: torch.device | str = "cuda",
) -> tuple[Float[Tensor, "N 3"], Float[Tensor, "N 3"]]:
    """Extract initial 3D Gaussian centers & colors from an uncalibrated image pair via Splatt3R.

    Follows third_party/splatt3r/demo.py (`MAST3RGaussians` + `dust3r.utils.image.load_images`).
    Raises RuntimeError with clear instructions if optional Splatt3R runtime dependencies
    or pretrained weights are not installed.
    """
    if not is_splatt3r_available():
        raise RuntimeError(f"third_party/splatt3r not found at {SPLATT3R_ROOT}")

    for sub in (
        SPLATT3R_ROOT,
        SPLATT3R_ROOT / "src" / "mast3r_src",
        SPLATT3R_ROOT / "src" / "mast3r_src" / "dust3r",
        SPLATT3R_ROOT / "src" / "pixelsplat_src",
    ):
        s_str = str(sub)
        if s_str not in sys.path:
            sys.path.insert(0, s_str)

    try:
        from dust3r.utils.image import load_images  # type: ignore[import-not-found]
        import main as splatt3r_main  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(
            "Splatt3R optional dependencies/weights are not installed in this environment. "
            "See third_party/splatt3r/README.md for checkpoint setup, or use the optical-flow "
            "SfM fallback in backend.pipeline.video_ingest."
        ) from exc

    if checkpoint_path is None or not Path(checkpoint_path).exists():
        raise RuntimeError(f"Splatt3R checkpoint missing: {checkpoint_path}")

    dev = torch.device(device)
    model = splatt3r_main.MAST3RGaussians.load_from_checkpoint(str(checkpoint_path), dev).eval()
    imgs = load_images([str(image_pair_paths[0]), str(image_pair_paths[1])], size=512, verbose=False)
    for img in imgs:
        img["img"] = img["img"].to(dev)
        img["original_img"] = img["original_img"].to(dev)
        img["true_shape"] = torch.from_numpy(img["true_shape"])

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        pred1, pred2 = model(imgs[0], imgs[1])
        means = torch.cat(
            [pred1["means"][0].reshape(-1, 3), pred2["means_in_other_view"][0].reshape(-1, 3)],
            dim=0,
        )
        sh0 = torch.cat(
            [pred1["sh"][0, ..., 0].reshape(-1, 3), pred2["sh"][0, ..., 0].reshape(-1, 3)],
            dim=0,
        )
        pts = means.float().cpu()
        cols = sh0_to_rgb(sh0.float()).cpu()
    return pts, cols
