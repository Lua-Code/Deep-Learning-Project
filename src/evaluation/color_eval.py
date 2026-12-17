"""Checkpoint-based colorization evaluation with CLI/MLflow integration.

CLI: python -m src.cli eval --task colorization --config configs/colorization.yaml \\
    --checkpoint checkpoints/colorization/best.pt --split test [--out-dir results/frozen]

Writes <out-dir>/colorization.json and <out-dir>/colorization_per_image.json
(out-dir defaults to results/), plus two figures: the first batch and the
worst images by MAE. Figures go to <out-dir>/figures/ when --out-dir is given,
else outputs/colorization/. Test metrics are never used for tuning.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from src.evaluation.color_metrics import METRIC_DESCRIPTIONS, per_image_metrics, summarize_metrics

N_WORST = 6


def _json_float(value: float) -> float | None:
    """Guard for strict JSON: non-finite values are stored as null."""
    return float(value) if math.isfinite(value) else None


def _chroma(ab: torch.Tensor) -> list[float]:
    """Mean ab magnitude per image (normalized units): low = washed out / grey."""
    return ab.float().square().sum(1).sqrt().flatten(1).mean(1).cpu().tolist()


@torch.inference_mode()
def evaluate_color_loader(
    model,
    loader,
    device: str,
    figure_path: str | Path | None = None,
    worst_figure_path: str | Path | None = None,
    n_worst: int = N_WORST,
) -> tuple[dict, list[dict]]:
    """Evaluate loader yielding {L, ab, index}. Return metrics and per-image rows.

    figure_path: grid of the first batch. worst_figure_path: grid of the
    n_worst images with the highest MAE (failure-case candidates).
    """
    from src.data.colorization_dataset import lab_norm_to_rgb
    from src.visualization.color_visualize import save_colorization_grid

    model.eval()
    all_metrics: dict[str, list[float]] = {k: [] for k in METRIC_DESCRIPTIONS}
    rows: list[dict] = []
    figure_saved = False
    worst: list[tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]] = []  # (mae, L, pred, true)
    for batch in loader:
        L = batch["L"].to(device)
        ab = batch["ab"].to(device)
        predicted_ab = model(L).float()
        if predicted_ab.shape != ab.shape:
            raise ValueError(f"Incorrect colorizer output shape {predicted_ab.shape}, expected {ab.shape}")
        pred_rgb = lab_norm_to_rgb(L.float(), predicted_ab)
        true_rgb = lab_norm_to_rgb(L.float(), ab.float())
        scores = per_image_metrics(pred_rgb, true_rgb)
        for metric, values in scores.items():
            all_metrics[metric].extend(values)
        pred_chroma, true_chroma = _chroma(predicted_ab), _chroma(ab)
        indices = batch["index"]
        for i in range(L.shape[0]):
            rows.append({
                "index": int(indices[i]),
                **{k: _json_float(scores[k][i]) for k in METRIC_DESCRIPTIONS},
                "pred_chroma": pred_chroma[i],
                "true_chroma": true_chroma[i],
            })
        if worst_figure_path is not None and n_worst > 0:
            for i in range(L.shape[0]):
                worst.append((scores["mae"][i], L[i].cpu(), pred_rgb[i].cpu(), true_rgb[i].cpu()))
            worst = sorted(worst, key=lambda t: t[0], reverse=True)[:n_worst]
        if figure_path is not None and not figure_saved:
            save_colorization_grid(L, pred_rgb, true_rgb, figure_path)
            figure_saved = True
    if not rows:
        raise ValueError("No evaluation samples were loaded")
    if worst:
        save_colorization_grid(
            torch.stack([w[1] for w in worst]),
            torch.stack([w[2] for w in worst]),
            torch.stack([w[3] for w in worst]),
            worst_figure_path,
            max_images=n_worst,
            title=f"Worst {len(worst)} by MAE",
        )
    return summarize_metrics(all_metrics), rows


def run_color_eval(args) -> dict:
    """CLI handler: load config, official test/val split, checkpoint, metrics, outputs."""
    from src.cli import _cfg_for_checkpoint, _device
    from src.data.colorization_dataset import load_color_data, build_color_datasets, make_color_loader
    from src.models.colorizer import load_colorizer
    from src.utils.logging import make_tracker

    cfg, device = _cfg_for_checkpoint(args), _device()
    d = cfg.data
    data = load_color_data(d.cache_dir, d.val_fraction, cfg.seed,
                           d.get("processed_dir", "data/processed"), with_test=(args.split == "test"))
    dataset = build_color_datasets(data, d)[args.split]
    loader = make_color_loader(dataset, d.batch_size, shuffle=False, num_workers=d.num_workers)
    model = load_colorizer(cfg, args.checkpoint, device=device)
    results_dir = Path(args.out_dir or "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = results_dir / "figures" if args.out_dir else Path("outputs/colorization")
    fig_path = fig_dir / f"{cfg.experiment}_{args.split}_grid.png"
    worst_path = fig_dir / f"{cfg.experiment}_{args.split}_worst_grid.png"
    summary_scores, rows = evaluate_color_loader(
        model, loader, device, figure_path=fig_path, worst_figure_path=worst_path
    )
    summary = {
        "experiment": cfg.experiment,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "n_images": len(rows),
        "metrics": {k: _json_float(v) for k, v in summary_scores.items()},
        "metric_descriptions": METRIC_DESCRIPTIONS,
        "figures": {"first_batch": str(fig_path), "worst": str(worst_path)},
        "note": "Metric averages are image-wise in RGB [0,1]; PSNR is capped at 100 dB (MSE floored at 1e-10).",
    }
    summary_path = results_dir / "colorization.json"
    rows_path = results_dir / "colorization_per_image.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    rows_path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    tr = cfg.get("tracking")
    with make_tracker(
        tr.backend if tr else "none",
        tr.project if tr else "pixels-to-language",
        f"{cfg.experiment}_eval_{args.split}",
        {"checkpoint": str(args.checkpoint), "split": args.split},
        tr.get("tracking_uri") if tr else None,
    ) as tracker:
        tracker.log_metrics({f"{args.split}_{k}": v for k, v in summary_scores.items() if math.isfinite(v)}, step=0)
        for path in (summary_path, rows_path, fig_path, worst_path):
            tracker.log_artifact(path)
    print(f"Evaluated {len(rows)} colorization images on {args.split}")
    for k, v in summary_scores.items():
        print(f"  {k}: {v:.5f}")
    print(f"Saved {summary_path}, {rows_path}, {fig_path}, {worst_path}")
    return summary
