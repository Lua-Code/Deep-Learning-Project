"""
Report figures built only from files that training, eval and tune already saved,
so this needs no dataset, GPU or model weights:

  checkpoints/*/history.json         -> training_curves_<task>.png
  outputs/eval/*/confusion.npy       -> confusion_<run>.png
  outputs/eval/*/metrics.json
    + results/benchmark_cls_*.json   -> cls_test_metrics.png
  outputs/tuning/<model>/<method>/results.json -> tuning_<model>.png

python -m src.cli figures [--checkpoints checkpoints] [--eval-dir outputs/eval]
                          [--tuning-dir outputs/tuning] [--results-dir results]
                          [--out-dir outputs/figures]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.visualization.plots import (
    plot_confusion_matrix,
    plot_metric_bars,
    plot_training_curves,
    plot_tuning_comparison,
)

# task -> (metric in history.json, axis label); the task is told apart by its columns
CURVE_METRIC = {
    "classification": ("acc", "accuracy"),
    "colorization": ("mae_ab", "MAE on normalized ab (lower is better)"),
    "caption": ("acc", "next-word accuracy"),
}
CLS_KEYS = ("accuracy", "top5_accuracy", "precision_macro", "recall_macro", "f1_macro")


def _task_of(history: list[dict]) -> str:
    cols = history[0]
    if "val_psnr" in cols:
        return "colorization"
    if "val_ce" in cols:
        return "caption"
    return "classification"


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_curves(ckpt_root: Path, out: Path) -> list[Path]:
    by_task: dict[str, dict[str, list]] = {}
    for f in sorted(ckpt_root.glob("*/history.json")):
        h = _read_json(f)
        if h:
            by_task.setdefault(_task_of(h), {})[f.parent.name] = h
    saved = []
    for task, runs in by_task.items():
        metric, label = CURVE_METRIC[task]
        path = out / f"training_curves_{task}.png"
        plot_training_curves(runs, path, metric=metric, metric_label=label)
        saved.append(path)
    return saved


def confusion_matrices(eval_root: Path, out: Path) -> list[Path]:
    saved = []
    for f in sorted(eval_root.glob("*/confusion.npy")):
        cm = np.load(f)
        acc = np.trace(cm) / max(cm.sum(), 1)
        path = out / f"confusion_{f.parent.name}.png"
        plot_confusion_matrix(cm, f"{f.parent.name}: top-1 {acc:.3f}", path)
        saved.append(path)
    return saved


def cls_metric_bars(eval_root: Path, results_root: Path, out: Path) -> list[Path]:
    models = {
        f.parent.name: _read_json(f) for f in sorted(eval_root.glob("*/metrics.json"))
    }
    for f in sorted(results_root.glob("benchmark_cls_*.json")):
        b = _read_json(f)
        models[f"{b['model'].split('/')[-1]} (zero-shot)"] = b["metrics"]
    if not models:
        return []
    path = out / "cls_test_metrics.png"
    plot_metric_bars(models, CLS_KEYS, "Classification, test set", path)
    return [path]


def tuning_comparisons(tuning_root: Path, out: Path) -> list[Path]:
    saved = []
    for model_dir in sorted(p for p in tuning_root.iterdir() if p.is_dir()):
        results = {
            m.name: sorted(_read_json(m / "results.json"), key=lambda r: r["trial"])
            for m in sorted(model_dir.iterdir())
            if (m / "results.json").exists()
        }
        if results:
            path = out / f"tuning_{model_dir.name}.png"
            plot_tuning_comparison(results, path)
            saved.append(path)
    return saved


def make_report_figures(
    ckpt_root="checkpoints",
    eval_root="outputs/eval",
    tuning_root="outputs/tuning",
    results_root="results",
    out_dir="outputs/figures",
) -> list[Path]:
    out = Path(out_dir)
    saved: list[Path] = []
    if Path(ckpt_root).is_dir():
        saved += training_curves(Path(ckpt_root), out)
    if Path(eval_root).is_dir():
        saved += confusion_matrices(Path(eval_root), out)
        saved += cls_metric_bars(Path(eval_root), Path(results_root), out)
    if Path(tuning_root).is_dir():
        saved += tuning_comparisons(Path(tuning_root), out)
    return saved
