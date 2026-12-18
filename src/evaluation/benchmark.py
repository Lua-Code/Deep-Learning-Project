"""Benchmarks against open-source models on our exact test split and metrics.

CLI:
    python -m src.cli benchmark --task caption [--model Salesforce/blip-image-captioning-base]
        [--prompt "this bird has"] [--beam-size 3] [--batch-size 32] [--out-dir results]
    python -m src.cli benchmark --task classification [--model openai/clip-vit-base-patch32]
    python -m src.cli benchmark --task colorization [--model eccv16|siggraph17|gray]

caption:        zero-shot BLIP captions for every test image, scored with the same cleaning,
                references (all 10 per image) and corpus BLEU / ROUGE-L as `eval --task caption`.
classification: zero-shot CLIP over the 200 species names, scored with the same
                top-1 / top-5 / macro-F1 as `eval --task classification`.
colorization:   pretrained colorizers of Zhang et al. (and an all-gray floor), scored with the same
                images, crops and PSNR / MAE / SSIM as `eval --task colorization`.

Writes results/benchmark_<task>_<tag>.json (+ per-image predictions). Nothing is trained
or tuned on CUB, so these are zero-shot baselines.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

CLIP_TEMPLATE = "a photo of a {}, a type of bird."
MIN_TRUE_CHROMA = 0.05      # images below this are nearly gray, so their chroma ratio means little
WASHED_OUT_RATIO = 0.5


def _iter_batches(hf, batch_size: int):
    """Yield (row indices, RGB PIL images) over a Hugging Face split, in row order."""
    for start in range(0, len(hf), batch_size):
        stop = min(start + batch_size, len(hf))
        images = hf[start:stop]["image"]
        yield list(range(start, stop)), [im.convert("RGB") for im in images]


def _progress(done: int, total: int, every: int) -> None:
    if done == total or done % every == 0:   # `every` is a multiple of the batch size
        print(f"  {done}/{total}", flush=True)


def caption_records(
    generate: Callable[[list], list[str]], hf, labels: Sequence[int], batch_size: int = 32
) -> list[dict]:
    """Run `generate(images) -> captions` over the split; records match caption_eval's format."""
    records = []
    for rows, images in _iter_batches(hf, batch_size):
        for i, text in zip(rows, generate(images)):
            records.append({"index": i, "label": int(labels[i]), "prediction": text.strip()})
        _progress(len(records), len(hf), 20 * batch_size)
    return records


def clip_predictions(
    image_features: Callable[[list], torch.Tensor],
    text_features: torch.Tensor,
    hf,
    batch_size: int = 64,
) -> np.ndarray:
    """Top-5 class ids per row by cosine similarity to the class text embeddings."""
    text = torch.nn.functional.normalize(text_features.float(), dim=-1)
    tops = []
    for rows, images in _iter_batches(hf, batch_size):
        img = torch.nn.functional.normalize(image_features(images).float(), dim=-1)
        tops.append((img @ text.T.to(img.device)).topk(5, dim=1).indices.cpu())
        _progress(rows[-1] + 1, len(hf), 20 * batch_size)
    return torch.cat(tops).numpy()


def _setup(args):
    from src.cli import _device
    from src.config import load_config
    from src.data.cub_dataset import load_cub

    cfg = load_config("configs/base.yaml")
    d = cfg.data
    data = load_cub(d.cache_dir, d.val_fraction, cfg.seed)
    out = Path(args.out_dir or "results")
    out.mkdir(parents=True, exist_ok=True)
    return data, _device(), out


def _tag(args) -> str:
    tag = args.model.split("/")[-1]
    return tag + ("_prompted" if getattr(args, "prompt", None) else "")


def run_caption_benchmark(args) -> dict:
    from transformers import BlipForConditionalGeneration, BlipProcessor

    from src.evaluation.caption_eval import _load_references, evaluate

    data, device, out = _setup(args)
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = BlipProcessor.from_pretrained(args.model)
    model = BlipForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    beam = args.beam_size or 3

    @torch.inference_mode()
    def generate(images):
        kwargs = {"text": [args.prompt] * len(images)} if args.prompt else {}
        inputs = processor(images=images, return_tensors="pt", **kwargs).to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        ids = model.generate(**inputs, num_beams=beam, max_new_tokens=30)
        return processor.batch_decode(ids, skip_special_tokens=True)

    print(f"Captioning {len(data.test_hf)} test images with {args.model} (beam {beam})")
    records = caption_records(generate, data.test_hf, data.test_labels, args.batch_size)
    metrics, per_image = evaluate(records, _load_references(data, "test"))
    counts = Counter(r["prediction"] for r in records)
    summary = {
        "model": args.model,
        "split": "test",
        "n_images": len(records),
        "beam_size": beam,
        "prompt": args.prompt,
        "zero_shot": True,
        "metrics": metrics,
        "distinct_captions": len(counts),
        "most_common": counts.most_common(5),
    }
    tag = _tag(args)
    summary_path = out / f"benchmark_caption_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / f"benchmark_caption_{tag}_predictions.json").write_text(json.dumps(per_image, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("metrics", "distinct_captions")}, indent=2))
    print(f"saved {summary_path}")
    return summary


def run_cls_benchmark(args) -> dict:
    from transformers import CLIPModel, CLIPProcessor

    from src.evaluation.cls_metrics import compute_metrics

    data, device, out = _setup(args)
    processor = CLIPProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).to(device).eval()

    def _emb(o):
        # transformers 5 may return a model output instead of a tensor
        return o if isinstance(o, torch.Tensor) else o.pooler_output

    with torch.inference_mode():
        prompts = [CLIP_TEMPLATE.format(n) for n in data.class_names]
        tok = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        text_features = _emb(model.get_text_features(**tok))

    @torch.inference_mode()
    def image_features(images):
        px = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        return _emb(model.get_image_features(pixel_values=px))

    print(f"Zero-shot classifying {len(data.test_hf)} test images with {args.model}")
    top5 = clip_predictions(image_features, text_features, data.test_hf, args.batch_size)
    y_true = np.asarray(data.test_labels)
    metrics = compute_metrics(y_true, top5[:, 0], top5)
    summary = {
        "model": args.model,
        "split": "test",
        "n_images": int(len(y_true)),
        "prompt_template": CLIP_TEMPLATE,
        "zero_shot": True,
        "metrics": metrics,
    }
    tag = _tag(args)
    summary_path = out / f"benchmark_cls_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez(out / f"benchmark_cls_{tag}_predictions.npz", y_true=y_true, top5=top5)
    print(json.dumps(metrics, indent=2))
    print(f"saved {summary_path}")
    return summary


def chroma_summary(rows: Sequence[dict]) -> dict[str, float]:
    """Median predicted / true saturation and share of washed-out images (near-gray images excluded)."""
    ratios = np.array([r["pred_chroma"] / r["true_chroma"] for r in rows if r["true_chroma"] >= MIN_TRUE_CHROMA])
    if not len(ratios):
        raise ValueError("no image is colorful enough to compute a chroma ratio")
    return {
        "chroma_ratio_median": float(np.median(ratios)),
        "washed_out_share": float((ratios < WASHED_OUT_RATIO).mean()),
        "n_colorful": int(len(ratios)),
    }


def run_color_benchmark(args) -> dict:
    from src.config import load_config
    from src.data.colorization_dataset import build_color_datasets
    from src.data.cub_dataset import make_loader
    from src.evaluation.color_eval import evaluate_color_loader
    from src.models.zhang_colorizers import build_benchmark_colorizer

    model = build_benchmark_colorizer(args.model)
    data, device, out = _setup(args)
    d = load_config("configs/colorization.yaml").data
    dataset = build_color_datasets(data, d)["test"]
    loader = make_loader(dataset, args.batch_size, shuffle=False, num_workers=d.num_workers)
    tag = _tag(args)
    fig_dir = out / "figures"
    print(f"Colorizing {len(dataset)} test images with {args.model}")
    metrics, rows = evaluate_color_loader(
        model.to(device),
        loader,
        device,
        figure_path=fig_dir / f"benchmark_color_{tag}_grid.png",
        worst_figure_path=fig_dir / f"benchmark_color_{tag}_worst_grid.png",
    )
    summary = {
        "model": args.model,
        "split": "test",
        "n_images": len(rows),
        "zero_shot": True,
        "metrics": metrics,
        "chroma": chroma_summary(rows),
    }
    summary_path = out / f"benchmark_color_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / f"benchmark_color_{tag}_per_image.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("metrics", "chroma")}, indent=2))
    print(f"saved {summary_path}")
    return summary
