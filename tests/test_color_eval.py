"""Offline evaluation smoke test (uses no HF dataset, weights, or GPU)."""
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
    assert abs(summary["psnr"] - 100.0) < 1e-6  # capped, not inf
    assert abs(summary["ssim"] - 1.0) < 1e-6
    assert [r["index"] for r in rows] == [4, 7]
    assert fig.exists() and fig.stat().st_size > 0


class HalfABModel(torch.nn.Module):
    """Predicts a desaturated copy of a fixed target: a 'washed-out' colorizer."""
    def forward(self, L):
        return torch.full((L.shape[0], 2, *L.shape[-2:]), 0.1, device=L.device)


def test_worst_grid_and_chroma_columns(tmp_path: Path):
    L = torch.full((3, 1, 16, 16), 0.6)
    ab = torch.full((3, 2, 16, 16), 0.2)
    ab[1] = 0.4                                   # image 1 is the worst prediction
    batch = {"L": L, "ab": ab, "index": torch.tensor([0, 1, 2])}
    worst = tmp_path / "worst.png"
    _, rows = evaluate_color_loader(HalfABModel(), [batch], "cpu", worst_figure_path=worst, n_worst=2)
    assert worst.exists() and worst.stat().st_size > 0
    assert max(rows, key=lambda r: r["mae"])["index"] == 1
    for r in rows:
        assert r["pred_chroma"] < r["true_chroma"]   # washed out
