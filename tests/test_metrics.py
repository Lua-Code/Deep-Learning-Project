import math
import pytest
import torch

from src.evaluation.color_metrics import compute_color_metrics, per_image_metrics


def test_identical_images():
    x = torch.full((2, 3, 16, 16), 0.5)
    m = compute_color_metrics(x, x)
    assert m["mae"] == 0
    assert m["psnr"] == pytest.approx(100.0)  # capped, not inf
    assert m["ssim"] == pytest.approx(1.0, abs=1e-6)


def test_known_black_and_white_values():
    a, b = torch.zeros((1, 3, 16, 16)), torch.ones((1, 3, 16, 16))
    m = compute_color_metrics(a, b)
    assert m["mae"] == pytest.approx(1.0)
    assert m["psnr"] == pytest.approx(0.0)
    assert m["ssim"] < 0.01


def test_batch_is_imagewise_not_averaged_mse():
    truth = torch.zeros(2, 3, 16, 16)
    pred = torch.stack([torch.full((3, 16, 16), 0.1), torch.full((3, 16, 16), 0.5)])
    m = compute_color_metrics(pred, truth)
    assert m["mae"] == pytest.approx(0.3, abs=1e-6)
    assert m["psnr"] == pytest.approx((20 + 6.0206) / 2, abs=1e-3)


def test_rejects_invalid_shape_and_values():
    x = torch.zeros(1, 3, 16, 16)
    with pytest.raises(ValueError):
        per_image_metrics(x, torch.zeros(1, 3, 8, 8))
    with pytest.raises(ValueError):
        per_image_metrics(x, torch.full_like(x, 2.0))
