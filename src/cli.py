"""
python -m src.cli prepare-data
python -m src.cli train   --task classification --config configs/cls_scratch.yaml [--set train.lr=0.0003 ...]
python -m src.cli train   --task colorization   --config configs/colorization.yaml [--set train.freeze_backbone_epochs=-1 ...]
python -m src.cli train   --task caption --config configs/caption.yaml [--set model.decoder.hidden_size=1024 ...]
python -m src.cli eval    --task classification --checkpoint checkpoints/X/best.pt [--split test]
python -m src.cli eval    --task caption --checkpoint checkpoints/caption/best.pt [--split test] [--beam-size 3]
python -m src.cli predict --task classification --checkpoint checkpoints/X/best.pt --image bird.jpg [--cam out.png]
python -m src.cli predict --task colorization --checkpoint checkpoints/colorization/best.pt --image bird.jpg [--out color.png]
python -m src.cli predict --task caption --checkpoint checkpoints/caption/best.pt --image bird.jpg [--beam-size 3]
python -m src.cli predict --task all --image bird.jpg [--cls-checkpoint ...] [--color-checkpoint ...] [--caption-checkpoint ...]
python -m src.cli gradcam --task classification --checkpoint checkpoints/X/best.pt [--n 8]
python -m src.cli tune    --task classification [--model scratch|transfer] [--search configs/tuning/X.yaml] [--methods grid random]
python -m src.cli benchmark --task caption [--model Salesforce/blip-image-captioning-base] [--prompt "this bird has"]
python -m src.cli benchmark --task classification [--model openai/clip-vit-base-patch32]
python -m src.cli benchmark --task colorization [--model eccv16|siggraph17|gray]
python -m src.cli figures [--out-dir outputs/figures]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

TASKS = ("classification", "colorization", "caption")
HANDLERS: dict[str, dict[str, Callable]] = {
    c: {} for c in ("train", "eval", "predict", "gradcam", "tune", "benchmark")
}
TUNE_SEARCH = {
    "scratch": "configs/tuning/cls_search.yaml",
    "transfer": "configs/tuning/cls_transfer_search.yaml",
}


def handler(command: str, task: str):
    def deco(fn: Callable):
        HANDLERS[command][task] = fn
        return fn

    return deco


def _cfg_for_checkpoint(args):
    from src.config import load_config

    path = args.config or Path(args.checkpoint).parent / "config.yaml"
    return load_config(path)


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _split_dataset(data, split: str, transform):
    from src.data.cub_dataset import CUBDataset

    if split == "test":
        return CUBDataset(data.test_hf, data.test_labels, None, transform)
    if split == "val":
        return CUBDataset(data.train_hf, data.train_labels, data.val_idx, transform)
    raise ValueError("split must be 'val' or 'test'")


def _eval_setup(args):
    from src.data.cub_dataset import load_cub, make_loader
    from src.data.transforms import build_eval_transform
    from src.evaluation.cls_metrics import predict_loader
    from src.models.classifier import load_classifier

    cfg, device = _cfg_for_checkpoint(args), _device()
    data = load_cub(cfg.data.cache_dir, cfg.data.val_fraction, cfg.seed)
    model = load_classifier(cfg, args.checkpoint, data.num_classes, device)
    ds = _split_dataset(data, args.split, build_eval_transform(cfg.data.image_size))
    loader = make_loader(
        ds, cfg.data.batch_size, shuffle=False, num_workers=cfg.data.num_workers
    )
    return cfg, data, model, ds, predict_loader(model, loader, device)


def prepare_data(args) -> None:
    from src.data.caption_utils import extract_captions, save_captions
    from src.data.cub_dataset import load_cub

    data = load_cub(args.cache_dir, args.val_fraction, args.seed)
    out = Path(args.out_dir)
    save_captions(extract_captions(data.train_hf), out / "captions_train.json")
    save_captions(extract_captions(data.test_hf), out / "captions_test.json")
    (out / "splits.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "val_fraction": args.val_fraction,
                "train_idx": data.train_idx.tolist(),
                "val_idx": data.val_idx.tolist(),
                "class_names": data.class_names,
            }
        )
    )
    print(f"saved captions_train.json, captions_test.json, splits.json to {out}/")


def figures(args) -> None:
    from src.visualization.report_figures import make_report_figures

    saved = make_report_figures(
        args.checkpoints, args.eval_dir, args.tuning_dir, args.results_dir, args.out_dir
    )
    for p in saved:
        print(f"  {p}")
    print(f"{len(saved)} figures saved to {args.out_dir}/")


@handler("train", "classification")
def train_cls(args) -> None:
    from src.config import load_config
    from src.training.cls_trainer import run_classification

    result = run_classification(load_config(args.config, args.set))
    print({k: v for k, v in result.items() if k != "history"})


@handler("train", "colorization")
def train_color(args) -> None:
    from src.config import load_config
    from src.training.color_trainer import run_colorization

    result = run_colorization(load_config(args.config, args.set))
    print({k: v for k, v in result.items() if k != "history"})


@handler("eval", "colorization")
def eval_color(args) -> None:
    from src.evaluation.color_eval import run_color_eval
    run_color_eval(args)


@handler("train", "caption")
def train_caption(args) -> None:
    from src.config import load_config
    from src.training.caption_trainer import run_captioning

    result = run_captioning(load_config(args.config, args.set))
    print({k: v for k, v in result.items() if k != "history"})


@handler("eval", "classification")
def eval_cls(args) -> None:
    import numpy as np

    from src.evaluation.cls_metrics import (
        METRIC_DESCRIPTIONS,
        compute_metrics,
        confusion,
        most_confused,
        per_class_report,
    )

    cfg, data, _, _, preds = _eval_setup(args)
    metrics = compute_metrics(preds["y_true"], preds["y_pred"], preds["top5"])
    cm = confusion(preds["y_true"], preds["y_pred"], data.num_classes)
    report = per_class_report(preds["y_true"], preds["y_pred"], data.class_names)

    out = Path(args.out_dir or f"outputs/eval/{cfg.experiment}_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report.to_csv(out / "per_class.csv", index=False)
    np.save(out / "confusion.npy", cm)
    np.savez(out / "predictions.npz", **preds)

    print(f"\n{cfg.experiment} on {args.split} ({len(preds['y_true'])} images)")
    for k, v in metrics.items():
        print(f"  {k:16s} {v:.4f}   {METRIC_DESCRIPTIONS.get(k, '')[:70]}")
    print("\nworst classes by F1:")
    print(report.head(5).to_string(index=False))
    print("\nmost confused (true -> predicted, count):")
    for t, p, c in most_confused(cm, data.class_names, 8):
        print(f"  {t} -> {p}: {c}")
    print(f"\nsaved to {out}/")


@handler("eval", "caption")
def eval_caption(args) -> None:
    from src.evaluation.caption_eval import run_caption_eval

    run_caption_eval(args)


@handler("gradcam", "classification")
def gradcam_cls(args) -> None:
    from src.visualization.gradcam import gradcam_figure, select_positions

    cfg, data, model, ds, preds = _eval_setup(args)
    out = Path(args.out_dir or f"outputs/gradcam/{cfg.experiment}_{args.split}")
    for kind in ("correct", "wrong"):
        pos = select_positions(preds, kind, args.n, args.seed)
        gradcam_figure(
            model,
            ds,
            preds,
            data.class_names,
            pos,
            out / f"gradcam_{kind}.png",
            suptitle=f"{cfg.experiment}: {kind} predictions ({args.split})",
        )
    print(f"saved gradcam_correct.png and gradcam_wrong.png to {out}/")


PREDICT_DEFAULTS = {
    "classification": "checkpoints/cls_transfer_tuned/best.pt",
    "colorization": "checkpoints/colorization/best.pt",
    "caption": "checkpoints/caption/best.pt",
}


def _load_image(path):
    from PIL import Image

    return Image.open(path).convert("RGB")


def _predict_cls(cfg, checkpoint, img, device: str, topk: int):
    """-> ([(class name, prob), ...] best first, top class index, model, input tensor)"""
    import torch

    from src.data.cub_dataset import load_cub
    from src.data.transforms import build_eval_transform
    from src.models.classifier import load_classifier

    data = load_cub(cfg.data.cache_dir, cfg.data.val_fraction, cfg.seed)
    model = load_classifier(cfg, checkpoint, data.num_classes, device)
    x = build_eval_transform(cfg.data.image_size)(img).unsqueeze(0)
    with torch.no_grad():
        probs = model(x.to(device)).softmax(1)[0].cpu()
    conf, idx = probs.topk(min(topk, len(probs)))
    top = [(data.class_names[int(i)], float(c)) for c, i in zip(conf, idx)]
    return top, int(idx[0]), model, x


def _predict_color(cfg, checkpoint, img, device: str):
    """-> (grayscale, colorized), both (H, W, 3) numpy arrays in [0, 1]"""
    from src.data.colorization_dataset import (
        build_color_eval_transform,
        normalize_lab,
        rgb_to_lab,
    )
    from src.models.colorizer import load_colorizer

    model = load_colorizer(cfg, checkpoint, device)
    rgb = build_color_eval_transform(cfg.data.image_size)(img)
    L, _ = normalize_lab(rgb_to_lab(rgb))
    L = L.unsqueeze(0).to(device)
    pred = model.colorize(L)[0].cpu().permute(1, 2, 0).numpy()
    gray = L[0].cpu().expand(3, -1, -1).permute(1, 2, 0).numpy()
    return gray, pred


def _predict_caption(cfg, checkpoint, img, device: str, beam_size: int) -> str:
    from src.data.transforms import build_eval_transform
    from src.models.caption_decoder import load_captioner

    model = load_captioner(cfg, checkpoint, device)
    x = build_eval_transform(cfg.data.image_size)(img).unsqueeze(0).to(device)
    captions, _ = model.generate(x, beam_size=beam_size)
    return captions[0]


def _save_color(gray, pred, path) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.concatenate([gray, pred], axis=1).clip(0, 1))  # grayscale | colorized
    return path


def _color_out(args) -> Path:
    return Path(args.out or f"outputs/predict/{Path(args.image).stem}_color.png")


def _require_checkpoint(args) -> None:
    if not args.checkpoint:
        raise SystemExit(f"predict --task {args.task} needs --checkpoint")


@handler("predict", "classification")
def predict_cls(args) -> None:
    import matplotlib.pyplot as plt

    from src.data.transforms import denormalize
    from src.visualization.gradcam import GradCAM, overlay

    _require_checkpoint(args)
    cfg = _cfg_for_checkpoint(args)
    top, best, model, x = _predict_cls(
        cfg, args.checkpoint, _load_image(args.image), _device(), args.topk
    )
    for name, p in top:
        print(f"{p:6.1%}  {name}")
    if args.cam:
        cam, _ = GradCAM(model)(x, [best])
        plt.imsave(
            args.cam, overlay(denormalize(x[0]).permute(1, 2, 0).numpy(), cam[0])
        )
        print(f"Grad-CAM saved to {args.cam}")


@handler("predict", "colorization")
def predict_color(args) -> None:
    _require_checkpoint(args)
    cfg = _cfg_for_checkpoint(args)
    gray, pred = _predict_color(cfg, args.checkpoint, _load_image(args.image), _device())
    print(f"grayscale | colorized saved to {_save_color(gray, pred, _color_out(args))}")


@handler("predict", "caption")
def predict_caption(args) -> None:
    from src.evaluation.caption_eval import _beam_size

    _require_checkpoint(args)
    cfg = _cfg_for_checkpoint(args)
    print(
        _predict_caption(
            cfg, args.checkpoint, _load_image(args.image), _device(), _beam_size(args, cfg)
        )
    )


@handler("predict", "all")
def predict_all(args) -> None:
    from src.config import load_config
    from src.evaluation.caption_eval import _beam_size

    ckpts = {
        "classification": Path(args.cls_checkpoint),
        "colorization": Path(args.color_checkpoint),
        "caption": Path(args.caption_checkpoint),
    }
    missing = [f"{t}: {p}" for t, p in ckpts.items() if not p.exists()]
    if missing:
        raise SystemExit(
            "predict --task all: missing checkpoint(s)\n  " + "\n  ".join(missing)
        )
    cfgs = {t: load_config(p.parent / "config.yaml") for t, p in ckpts.items()}
    img, device = _load_image(args.image), _device()

    top, _, _, _ = _predict_cls(
        cfgs["classification"], ckpts["classification"], img, device, args.topk
    )
    gray, pred = _predict_color(cfgs["colorization"], ckpts["colorization"], img, device)
    color_path = _save_color(gray, pred, _color_out(args))
    beam = _beam_size(args, cfgs["caption"])
    caption = _predict_caption(cfgs["caption"], ckpts["caption"], img, device, beam)

    print("class:")
    for name, p in top:
        print(f"  {p:6.1%}  {name}")
    print(f"caption:   {caption}")
    print(f"colorized: {color_path}")

    result = {
        "image": str(args.image),
        "classification": [{"class": n, "prob": p} for n, p in top],
        "caption": caption,
        "colorized": str(color_path),
        "checkpoints": {t: str(p) for t, p in ckpts.items()},
    }
    json_path = color_path.parent / f"{Path(args.image).stem}.json"
    json_path.write_text(json.dumps(result, indent=2))
    print(f"saved {json_path}")


BENCHMARK_MODELS = {
    "caption": "Salesforce/blip-image-captioning-base",
    "classification": "openai/clip-vit-base-patch32",
    "colorization": "siggraph17",
}


@handler("benchmark", "caption")
def benchmark_caption(args) -> None:
    from src.evaluation.benchmark import run_caption_benchmark

    args.model = args.model or BENCHMARK_MODELS["caption"]
    run_caption_benchmark(args)


@handler("benchmark", "classification")
def benchmark_cls(args) -> None:
    from src.evaluation.benchmark import run_cls_benchmark

    args.model = args.model or BENCHMARK_MODELS["classification"]
    run_cls_benchmark(args)


@handler("benchmark", "colorization")
def benchmark_color(args) -> None:
    from src.evaluation.benchmark import run_color_benchmark

    args.model = args.model or BENCHMARK_MODELS["colorization"]
    run_color_benchmark(args)


@handler("tune", "classification")
def tune_cls(args) -> None:
    from src.config import load_config
    from src.training.tuning import load_search, run_tuning

    search = load_search(args.search or TUNE_SEARCH[args.model])
    base_cfg = load_config(search["base_config"], args.set)
    out_dir = args.out_dir or f"outputs/tuning/{args.model}"
    out = run_tuning(search, base_cfg, args.methods, out_dir, tag=args.model)
    print("\n" + out["summary"].drop(columns="best_params").to_string(index=False))
    sets = " ".join(f"'{k}={json.dumps(v)}'" for k, v in out["best_params"].items())
    print(
        f"\nbest: {out['best_method']} search -> retrain for the full schedule with:\n"
        f"python -m src.cli train --task classification "
        f"--config {search['base_config']} --set {sets}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.cli", description="train / eval / predict"
    )
    sub = p.add_subparsers(dest="command", required=True)

    def with_task(sp, extra: tuple[str, ...] = ()):
        sp.add_argument("--task", required=True, choices=TASKS + extra)
        return sp

    sp = sub.add_parser("prepare-data", help="cache cleaned captions and split indices")
    sp.add_argument("--cache-dir", default=None)
    sp.add_argument("--out-dir", default="data/processed")
    sp.add_argument("--val-fraction", type=float, default=0.15)
    sp.add_argument("--seed", type=int, default=42)

    sp = sub.add_parser(
        "figures",
        help="training curves, confusion matrices, metric and tuning plots from saved runs",
    )
    sp.add_argument("--checkpoints", default="checkpoints", help="reads */history.json")
    sp.add_argument("--eval-dir", default="outputs/eval", help="classification eval outputs")
    sp.add_argument("--tuning-dir", default="outputs/tuning")
    sp.add_argument("--results-dir", default="results", help="reads benchmark_cls_*.json")
    sp.add_argument("--out-dir", default="outputs/figures")

    sp = with_task(sub.add_parser("train", help="train a model from a config"))
    sp.add_argument("--config", required=True)
    sp.add_argument(
        "--set",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="config overrides, e.g. train.lr=0.0003",
    )

    sp = with_task(sub.add_parser("eval", help="metrics on val or test"))
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument(
        "--config", default=None, help="default: config.yaml next to the checkpoint"
    )
    sp.add_argument("--split", choices=("val", "test"), default="test")
    sp.add_argument("--out-dir", default=None)
    sp.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="caption only; default: decode.beam_width in the config, else 3",
    )

    sp = with_task(sub.add_parser("predict", help="predict one image"), ("all",))
    sp.add_argument(
        "--checkpoint", default=None, help="single task; --task all uses the flags below"
    )
    sp.add_argument("--config", default=None)
    sp.add_argument("--image", required=True)
    sp.add_argument("--topk", type=int, default=5)
    sp.add_argument(
        "--cam", default=None, help="classification: also save a Grad-CAM overlay to this PNG"
    )
    sp.add_argument(
        "--out",
        default=None,
        help="colorization/all: grayscale|colorized PNG (default outputs/predict/<image>_color.png)",
    )
    sp.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="caption/all; default: decode.beam_width in the config, else 3",
    )
    sp.add_argument("--cls-checkpoint", default=PREDICT_DEFAULTS["classification"])
    sp.add_argument("--color-checkpoint", default=PREDICT_DEFAULTS["colorization"])
    sp.add_argument("--caption-checkpoint", default=PREDICT_DEFAULTS["caption"])

    sp = with_task(
        sub.add_parser("gradcam", help="Grad-CAM on correct and wrong predictions")
    )
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--config", default=None)
    sp.add_argument("--split", choices=("val", "test"), default="test")
    sp.add_argument("--n", type=int, default=8)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out-dir", default=None)

    sp = with_task(
        sub.add_parser("benchmark", help="zero-shot open-source baselines (BLIP / CLIP / Zhang et al. colorizers) on our test split")
    )
    sp.add_argument("--model", default=None, help="Hugging Face model id; colorization: eccv16, siggraph17 or gray (default per task)")
    sp.add_argument("--prompt", default=None, help="caption only: BLIP conditional prompt")
    sp.add_argument("--beam-size", type=int, default=None, help="caption only; default 3")
    sp.add_argument("--batch-size", type=int, default=32)
    sp.add_argument("--out-dir", default=None, help="default: results")

    sp = with_task(sub.add_parser("tune", help="grid + random search, compared"))
    sp.add_argument(
        "--model",
        choices=tuple(TUNE_SEARCH),
        default="scratch",
        help="which classifier to tune (picks the default search file)",
    )
    sp.add_argument(
        "--search", default=None, help="search yaml; default: the one for --model"
    )
    sp.add_argument(
        "--methods", nargs="+", choices=("grid", "random"), default=["grid", "random"]
    )
    sp.add_argument(
        "--out-dir", default=None, help="default: outputs/tuning/<model>"
    )
    sp.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    return p


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare-data":
        return prepare_data(args)
    if args.command == "figures":
        return figures(args)
    fn = HANDLERS[args.command].get(args.task)
    if fn is None:
        parser.error(f"'{args.command}' for task '{args.task}' is not implemented yet")
    fn(args)


if __name__ == "__main__":
    # python -m src.cli
    main()
