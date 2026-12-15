from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SPECIAL_TOKENS = frozenset({"<pad>", "<sos>", "<eos>", "<unk>"})


def prepare_image(
    image: np.ndarray | torch.Tensor, denormalize: bool = False
) -> np.ndarray:
    """Convert CHW tensor or HWC array into float32 HWC image in [0, 1]."""
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().float().numpy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
    else:
        arr = np.asarray(image, dtype=np.float32)

    if denormalize:
        arr = arr * IMAGENET_STD + IMAGENET_MEAN
    elif arr.max() > 1.0:
        arr = arr / 255.0

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def reshape_attention(
    attn: np.ndarray | torch.Tensor, grid: tuple[int, int] | None = None
) -> np.ndarray:
    """Normalize attention weights to shape (T, H_feat, W_feat)."""
    arr = (
        attn.detach().cpu().float().numpy()
        if isinstance(attn, torch.Tensor)
        else np.asarray(attn, dtype=np.float32)
    )
    if arr.ndim == 3:
        return arr
    if arr.ndim == 2:
        steps, spatial = arr.shape
        if grid is not None:
            h, w = grid
            if h * w != spatial:
                raise ValueError(
                    f"grid {grid} does not match flattened attention of length {spatial}"
                )
            return arr.reshape(steps, h, w)
        side = math.isqrt(spatial)
        if side * side != spatial:
            raise ValueError(
                f"Flattened attention of length {spatial} is not square; pass grid=(H, W)"
            )
        return arr.reshape(steps, side, side)
    raise ValueError(
        f"Expected 2D (T, H*W) or 3D (T, H, W) attention, got shape {arr.shape}"
    )


def upsample_attention(attn_hw: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Bilinearly upsample a single (H_feat, W_feat) map to (H_img, W_img) in [0, 1]."""
    tensor = torch.from_numpy(attn_hw).float()[None, None, :, :]
    up = F.interpolate(tensor, size=target_size, mode="bilinear", align_corners=False)[
        0, 0
    ].numpy()
    up = up - up.min()
    peak = up.max()
    return up / peak if peak > 1e-8 else up


def overlay_attention(
    img_hwc: np.ndarray, attn_map: np.ndarray, alpha: float = 0.5, cmap: str = "jet"
) -> np.ndarray:
    """Blend an upsampled [0, 1] attention heatmap over an RGB [0, 1] image."""
    heat = plt.get_cmap(cmap)(attn_map)[..., :3]
    return np.clip((1.0 - alpha) * img_hwc + alpha * heat, 0.0, 1.0)


def visualize_caption_attention(
    image: np.ndarray | torch.Tensor,
    words: Sequence[str],
    attention_weights: np.ndarray | torch.Tensor,
    save_path: str | Path | None = None,
    denormalize: bool = False,
    alpha: float = 0.5,
    cmap: str = "jet",
    max_cols: int = 6,
    suptitle: str | None = None,
    show: bool = False,
    grid: tuple[int, int] | None = None,
) -> plt.Figure:
    """Plot original image followed by per-word attention heatmaps."""
    img = prepare_image(image, denormalize=denormalize)
    attn = reshape_attention(attention_weights, grid)

    n_words = min(len(words), attn.shape[0])
    keep = [i for i in range(n_words) if words[i] not in SPECIAL_TOKENS]
    words = [words[i] for i in keep]
    attn = attn[keep]
    n_words = len(words)

    total_panels = n_words + 1
    ncols = min(max_cols, total_panels)
    nrows = math.ceil(total_panels / ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.6 * ncols, 2.8 * nrows), squeeze=False
    )
    flat_axes = axes.ravel()

    flat_axes[0].imshow(img)
    flat_axes[0].set_title("<image>", fontsize=9, fontweight="bold")
    flat_axes[0].axis("off")

    h_img, w_img = img.shape[:2]
    for idx, word in enumerate(words, start=1):
        up = upsample_attention(attn[idx - 1], (h_img, w_img))
        blended = overlay_attention(img, up, alpha=alpha, cmap=cmap)
        flat_axes[idx].imshow(blended)
        flat_axes[idx].set_title(str(word), fontsize=9)
        flat_axes[idx].axis("off")

    for ax in flat_axes[total_panels:]:
        ax.axis("off")

    title = suptitle if suptitle is not None else " ".join(words)
    if title:
        fig.suptitle(title, fontsize=10, y=0.99)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


if __name__ == "__main__":
    # python -m src.visualization.attention_visualize
    rng = np.random.default_rng(0)
    dummy_img = rng.uniform(0.2, 0.8, size=(224, 224, 3)).astype(np.float32)
    dummy_words = ["a", "yellow", "bird", "with", "black", "wings"]
    dummy_attn = rng.dirichlet(np.ones(49), size=len(dummy_words)).astype(np.float32)

    out_file = Path("outputs/smoke_attention.png")
    visualize_caption_attention(dummy_img, dummy_words, dummy_attn, save_path=out_file)
    print(f"saved smoke attention plot to {out_file}")
    out_file.unlink(missing_ok=True)

    # non-square grid + special token is skipped
    rect = rng.dirichlet(np.ones(6 * 8), size=len(dummy_words) + 1).astype(np.float32)
    fig = visualize_caption_attention(
        dummy_img, dummy_words + ["<eos>"], rect, grid=(6, 8)
    )
    assert len([ax for ax in fig.axes if ax.get_title()]) == len(dummy_words) + 1
    print("ok")
