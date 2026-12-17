"""Offline evaluation smoke test (uses no HF dataset, weights, or GPU)."""
import math
from pathlib import Path
import torch
from src.evaluation.color_eval import evaluate_color_loader


class ZeroABModel(torch.nn.Module):
    def forward(self, L):
        return torch.zeros(L.shape[0], 2, *L.shape[-2:], device=L.device)


def test_evaluate_color_loader_perfect_gray(tmp_path: Path):
    batch = {
        "L": torch.full((2, 1, 16, 16), 0.5),
        "ab": torch.zeros((2, 2, 16, 16)),
        "index": torch.tensor([4, 7]),
    }
    fig = tmp_path / "comparison.png"
    summary, rows = evaluate_color_loader(ZeroABModel(), [batch], "cpu", fig)
    assert summary["mae"] == 0
    assert math.isinf(summary["psnr"])
    assert abs(summary["ssim"] - 1.0) < 1e-6
    assert [r["index"] for r in rows] == [4, 7]
    assert fig.exists() and fig.stat().st_size > 0
