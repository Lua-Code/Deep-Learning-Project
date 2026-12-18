"""Benchmark plumbing with stub models (no downloads, no GPU)."""
import numpy as np
import torch
from PIL import Image

from src.evaluation.benchmark import caption_records, clip_predictions
from src.evaluation.caption_eval import evaluate


class FakeSplit:
    """Mimics a Hugging Face split: len() and column slicing."""
    def __init__(self, n):
        self.images = [Image.new("RGB", (8, 8), (i * 20, 0, 0)) for i in range(n)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, s):
        return {"image": self.images[s]}


def test_caption_records_and_scoring():
    hf, labels = FakeSplit(5), [3, 1, 4, 1, 5]
    records = caption_records(lambda ims: ["this bird is red"] * len(ims), hf, labels, batch_size=2)
    assert [r["index"] for r in records] == [0, 1, 2, 3, 4]
    assert [r["label"] for r in records] == labels
    refs = [["this bird is red", "a red bird"]] * 5
    metrics, per_image = evaluate(records, refs)
    assert abs(metrics["bleu1"] - 1.0) < 1e-6
    assert len(per_image) == 5


def test_clip_predictions_pick_matching_class():
    hf = FakeSplit(6)
    text = torch.eye(8)                         # class k embeds to axis k
    # image i embeds to axis (i % 8): the top-1 class must be i
    feats = lambda ims: torch.stack([torch.eye(8)[int(np.asarray(im)[0, 0, 0]) // 20] for im in ims])
    top5 = clip_predictions(feats, text, hf, batch_size=4)
    assert top5.shape == (6, 5)
    assert top5[:, 0].tolist() == list(range(6))


def test_color_benchmark_models_match_our_interface():
    from src.models.zhang_colorizers import build_benchmark_colorizer

    L = torch.rand(1, 1, 64, 64)
    with torch.inference_mode():
        for name in ("eccv16", "siggraph17"):
            ab = build_benchmark_colorizer(name, pretrained=False)(L)
            assert ab.shape == (1, 2, 64, 64)
        assert ab.abs().max() <= 1   # siggraph17 ends in tanh, so normalized ab stays in [-1, 1]
        assert build_benchmark_colorizer("gray")(L).abs().sum() == 0


def test_chroma_summary_ignores_near_gray_images():
    from src.evaluation.benchmark import chroma_summary

    rows = [
        {"pred_chroma": 0.04, "true_chroma": 0.10},
        {"pred_chroma": 0.08, "true_chroma": 0.10},
        {"pred_chroma": 0.10, "true_chroma": 0.10},
        {"pred_chroma": 0.10, "true_chroma": 0.01},   # nearly gray photo
    ]
    s = chroma_summary(rows)
    assert s["n_colorful"] == 3
    assert abs(s["chroma_ratio_median"] - 0.8) < 1e-9
    assert abs(s["washed_out_share"] - 1 / 3) < 1e-9
