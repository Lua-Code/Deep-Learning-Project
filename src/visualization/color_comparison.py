"""Side-by-side colorization figure: our model vs the open-source benchmarks.

CLI: python -m src.visualization.color_comparison [--n 5] [--seed 42]
     [--checkpoint checkpoints/colorization/best.pt] [--out results/figures/benchmark_color_comparison.jpg]

Rows are test images drawn at random with a fixed seed, not picked by hand.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", default="checkpoints/colorization/best.pt")
    p.add_argument("--out", default="results/figures/benchmark_color_comparison.jpg")
    args = p.parse_args()

    from src.config import load_config
    from src.data.colorization_dataset import build_color_datasets, lab_norm_to_rgb
    from src.data.cub_dataset import load_cub
    from src.models.colorizer import load_colorizer
    from src.models.zhang_colorizers import build_benchmark_colorizer

    cfg = load_config(Path(args.checkpoint).parent / "config.yaml")
    data = load_cub(cfg.data.cache_dir, cfg.data.val_fraction, cfg.seed)
    test = build_color_datasets(data, cfg.data)["test"]
    picks = np.sort(np.random.default_rng(args.seed).choice(len(test), args.n, replace=False))
    items = [test[int(i)] for i in picks]
    L, ab = (torch.stack([it[k] for it in items]) for k in ("L", "ab"))
    columns = {
        "Grayscale input": torch.zeros_like(ab),
        "Ours": load_colorizer(cfg, args.checkpoint).eval()(L).float(),
        "Zhang 2016": build_benchmark_colorizer("eccv16")(L),
        "Zhang 2017": build_benchmark_colorizer("siggraph17")(L),
        "Ground truth": ab,
    }
    fig, axes = plt.subplots(args.n, len(columns), figsize=(2 * len(columns), 2 * args.n), squeeze=False)
    for c, (name, pred) in enumerate(columns.items()):
        rgb = lab_norm_to_rgb(L, pred).permute(0, 2, 3, 1).numpy()
        for r in range(args.n):
            axes[r, c].imshow(rgb[r])
            axes[r, c].axis("off")
        axes[0, c].set_title(name)
    fig.tight_layout(pad=0.4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"test images {picks.tolist()} -> {args.out}")


if __name__ == "__main__":
    main()
