"""Colorization fidelity metrics in RGB [0, 1].

Inputs: predicted and reference RGB image batches [B, 3, H, W].
Outputs: per-image MAE, PSNR in dB and SSIM scores.

Aggregates are *means of per-image metrics*, not metrics of a stitched batch.
MSE is floored at MSE_EPS, so PSNR is capped at 100 dB for identical images
(instead of +inf, which would make the whole mean infinite).
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from skimage.metrics import structural_similarity

MSE_EPS = 1e-10   # PSNR cap: -10 * log10(1e-10) = 100 dB

METRIC_DESCRIPTIONS = {
    "mae": "Mean absolute RGB error on [0, 1] (lower is better)",
    "psnr": "Mean per-image peak signal-to-noise ratio in dB, capped at 100 (higher is better)",
    "ssim": "Mean per-image structural similarity (higher is better)",
}


def _validate(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if pred_rgb.shape != target_rgb.shape:
        raise ValueError(f"Mismatched shapes: {pred_rgb.shape} vs {target_rgb.shape}")
    if pred_rgb.ndim != 4 or pred_rgb.shape[1] != 3:
        raise ValueError("Expected [B, 3, H, W] RGB image batches")
    pred, target = pred_rgb.detach().float(), target_rgb.detach().float()
    if not bool(torch.isfinite(pred).all() and torch.isfinite(target).all()):
        raise ValueError("RGB images contain non-finite values")
    if not bool(((pred >= 0) & (pred <= 1)).all() and ((target >= 0) & (target <= 1)).all()):
        raise ValueError("RGB tensors must be normalized to [0, 1]")
    return pred, target


def per_image_metrics(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> dict[str, list[float]]:
    """Calculate metrics per image. SSIM uses scikit-image channel_axis=-1."""
    pred, target = _validate(pred_rgb, target_rgb)
    if pred.shape[0] == 0:
        raise ValueError("Cannot evaluate an empty batch")
    absolute = (pred - target).abs().flatten(1)
    squared = (pred - target).square().flatten(1)
    mae = absolute.mean(1).cpu().tolist()
    mse = squared.mean(1).cpu().tolist()
    psnr = [-10.0 * math.log10(max(x, MSE_EPS)) for x in mse]

    p_np = pred.permute(0, 2, 3, 1).cpu().numpy()
    t_np = target.permute(0, 2, 3, 1).cpu().numpy()
    side = min(pred.shape[-2:])
    if side < 3:
        raise ValueError("SSIM requires images at least 3x3")
    win_size = min(7, side)
    if win_size % 2 == 0:
        win_size -= 1
    ssim = [
        float(structural_similarity(t, p, channel_axis=-1, data_range=1.0, win_size=win_size))
        for p, t in zip(p_np, t_np)
    ]
    return {"mae": mae, "psnr": psnr, "ssim": ssim}


def summarize_metrics(per_image: Mapping[str, list[float]]) -> dict[str, float]:
    """Unweighted image-wise mean."""
    out = {}
    for name in METRIC_DESCRIPTIONS:
        values = per_image[name]
        if not values:
            raise ValueError("Cannot summarize an empty evaluation")
        out[name] = float(sum(values) / len(values))
    return out


def compute_color_metrics(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> dict[str, float]:
    return summarize_metrics(per_image_metrics(pred_rgb, target_rgb))
