import numpy as np
from PIL import Image
import torch

from src.data.colorization_dataset import (
    ColorizationDataset, build_color_eval_transform, lab_norm_to_rgb, rgb_to_lab,
    normalize_lab, l_to_encoder_input,
)


def test_colorization_dataset_shapes_without_download():
    images = [Image.new("RGB", (100, 80), (200, 50, 90)) for _ in range(3)]
    ds = ColorizationDataset(images, [0, 2], build_color_eval_transform(64))
    assert len(ds) == 2
    item = ds[0]
    assert item["L"].shape == (1, 64, 64)
    assert item["ab"].shape == (2, 64, 64)
    assert l_to_encoder_input(item["L"].unsqueeze(0)).shape == (1, 3, 64, 64)
    assert torch.isfinite(item["ab"]).all()


def test_lab_roundtrip_is_accurate():
    rgb = torch.rand(2, 3, 16, 16)
    L, ab = normalize_lab(rgb_to_lab(rgb))
    out = lab_norm_to_rgb(L, ab)
    assert out.shape == rgb.shape
    assert torch.max(torch.abs(out - rgb)) < 0.005
