"""Grayscale / predicted RGB / reference RGB visualization for colorization.

All tensors use [B, C, H, W] format, RGB is [0, 1].
The grayscale display is computed from the *same* L input as the prediction.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def save_colorization_grid(
    L: torch.Tensor,
    pred_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    output: str | Path,
    max_images: int = 6,
    title: str = "Colorization evaluation",
) -> Path:
    from src.data.colorization_dataset import lab_norm_to_rgb

    if L.ndim != 4 or L.shape[1] != 1:
        raise ValueError("L must have shape [B, 1, H, W]")
    if pred_rgb.shape != target_rgb.shape or pred_rgb.shape[0] != L.shape[0]:
        raise ValueError("Input batch sizes / RGB dimensions do not match")
    if pred_rgb.ndim != 4 or pred_rgb.shape[1] != 3:
        raise ValueError("RGB images must have shape [B, 3, H, W]")
    n = min(max_images, L.shape[0])
    if n < 1:
        raise ValueError("At least one image is required")
    # Set neutral ab=0 to show grayscale input in the same color space as predictions.
    gray = lab_norm_to_rgb(L.float(), torch.zeros_like(L).expand(-1, 2, -1, -1))
    # constrained layout reserves space for the suptitle; tight_layout() ignores it,
    # so the figure title would be drawn over the column titles.
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.5 * n), squeeze=False, layout="constrained")
    for i in range(n):
        images = (gray[i], pred_rgb[i], target_rgb[i])
        for j, (im, label) in enumerate(zip(images, ("Grayscale input", "Predicted RGB", "Ground truth"))):
            arr = im.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            axes[i, j].imshow(arr)
            if i == 0:
                axes[i, j].set_title(label)
            axes[i, j].axis("off")
    fig.suptitle(title, fontsize=14)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=140)
    plt.close(fig)
    return path
