"""Caption evaluation: generate captions for a split, score them, save results.

Command:
    python -m src.cli eval --task caption --checkpoint checkpoints/caption/best.pt [--split test] [--beam-size 3]

Inputs:
    - checkpoint + config.yaml beside it (decoder, frozen encoder settings)
    - reference captions: data/processed/captions_{test,train}.json from `prepare-data`,
      or extracted from the HF split if that file is missing
    - the model must expose `generate(images, beam_size, return_attention=True)`
      -> (captions: list[str], attn: list[Tensor (num_words, H, W)])

Outputs:
    - results/caption.json              metrics + descriptions + run info
    - results/caption_predictions.json  per image: index, label, prediction, sentence scores
    - outputs/attention/<experiment>_<split>/  attention figures, 4 best and 4 worst by BLEU-4
    - the run (params, metrics, both JSONs) logged to the tracker in the config (MLflow)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch

from src.evaluation.caption_metrics import (
    METRIC_DESCRIPTIONS,
    compute_caption_metrics,
    sentence_scores,
)

N_FIGURES = 4


@torch.no_grad()
def generate_captions(model, loader, device: str, beam_size: int) -> list[dict]:
    """Run `model.generate` over a loader of CUBDataset batches.

    Returns one record per image: {position, index, label, prediction, attn},
    where `position` is the dataset position and `index` the HF row.
    """
    model.eval()
    records: list[dict] = []
    for batch in loader:
        captions, attn = model.generate(
            batch["image"].to(device), beam_size=beam_size, return_attention=True
        )
        for caption, a, label, index in zip(
            captions, attn, batch["label"].tolist(), batch["index"].tolist()
        ):
            records.append(
                {
                    "position": len(records),
                    "index": int(index),
                    "label": int(label),
                    "prediction": caption,
                    "attn": a.detach().cpu(),
                }
            )
    return records


def evaluate(
    records: Sequence[dict], references: Sequence[Sequence[str]]
) -> tuple[dict, list[dict]]:
    """Corpus metrics over all records, plus per-image sentence scores.

    `references[i]` holds the reference captions of HF row i, so records are matched by `index`.
    """
    preds = [r["prediction"] for r in records]
    refs = [references[r["index"]] for r in records]
    metrics = compute_caption_metrics(preds, refs)
    per_image = [
        {
            "index": r["index"],
            "label": r["label"],
            "prediction": r["prediction"],
            **sentence_scores(p, rf),
        }
        for r, p, rf in zip(records, preds, refs)
    ]
    return metrics, per_image


def _load_references(data, split: str) -> list[list[str]]:
    from src.data.caption_utils import extract_captions, load_captions

    name, hf = ("test", data.test_hf) if split == "test" else ("train", data.train_hf)
    cached = Path(f"data/processed/captions_{name}.json")
    return load_captions(cached) if cached.exists() else extract_captions(hf)


def _beam_size(args, cfg) -> int:
    if getattr(args, "beam_size", None):
        return int(args.beam_size)
    decode = cfg.get("decode")
    return int(decode.get("beam_width", 3)) if decode else 3


def _save_figures(
    records: Sequence[dict], per_image: Sequence[dict], ds, out_dir: Path
) -> None:
    from src.visualization.attention_visualize import visualize_caption_attention

    order = sorted(range(len(per_image)), key=lambda i: per_image[i]["bleu4"])
    picks = [("worst", i) for i in order[:N_FIGURES]] + [
        ("best", i) for i in order[::-1][:N_FIGURES]
    ]
    for kind, i in picks:
        rec = records[i]
        visualize_caption_attention(
            ds[rec["position"]]["image"],
            rec["prediction"].split(),
            rec["attn"],
            save_path=out_dir / f"{kind}_{rec['index']}.png",
            denormalize=True,
            suptitle=f"{rec['prediction']}  (BLEU-4 {per_image[i]['bleu4']:.2f})",
        )


def run_caption_eval(args) -> dict:
    from src.cli import _cfg_for_checkpoint, _device, _split_dataset
    from src.data.cub_dataset import load_cub, make_loader
    from src.data.transforms import build_eval_transform
    from src.models.caption_decoder import load_captioner
    from src.utils.logging import make_tracker

    cfg, device = _cfg_for_checkpoint(args), _device()
    experiment = cfg.get("experiment", "caption")
    beam_size = _beam_size(args, cfg)

    data = load_cub(cfg.data.cache_dir, cfg.data.val_fraction, cfg.seed)
    ds = _split_dataset(data, args.split, build_eval_transform(cfg.data.image_size))
    loader = make_loader(
        ds, cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers
    )
    model = load_captioner(cfg, args.checkpoint, device)

    records = generate_captions(model, loader, device, beam_size)
    metrics, per_image = evaluate(records, _load_references(data, args.split))

    results_dir = Path(args.out_dir or "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": experiment,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "beam_size": beam_size,
        "n_images": len(records),
        "metrics": metrics,
        "metric_descriptions": METRIC_DESCRIPTIONS,
    }
    summary_path, preds_path = (
        results_dir / "caption.json",
        results_dir / "caption_predictions.json",
    )
    summary_path.write_text(json.dumps(summary, indent=2))
    preds_path.write_text(json.dumps(per_image, indent=2))

    fig_dir = Path(f"outputs/attention/{experiment}_{args.split}")
    _save_figures(records, per_image, ds, fig_dir)

    tr = cfg.get("tracking")
    with make_tracker(
        tr.backend if tr else "none",
        tr.project if tr else "p2l",
        f"{experiment}_eval_{args.split}",
        {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "beam_size": beam_size,
        },
        tr.get("tracking_uri") if tr else None,
    ) as tracker:
        tracker.log_metrics(
            {f"{args.split}_{k}": v for k, v in metrics.items()}, step=0
        )
        tracker.log_artifact(summary_path)
        tracker.log_artifact(preds_path)

    print(f"\n{experiment} on {args.split} ({len(records)} images, beam {beam_size})")
    for k, v in metrics.items():
        print(f"  {k:8s} {v:.4f}   {METRIC_DESCRIPTIONS[k][:70]}")
    print(f"\nsaved {summary_path}, {preds_path}, figures in {fig_dir}/")
    return summary
