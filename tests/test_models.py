import torch
from src.models.colorizer import Colorizer


class DummyEncoder(torch.nn.Module):
    """Fast interface-level substitute; does not need the CUB dataset or GPU."""
    out_channels = (4, 8, 16, 32)

    def forward(self, x):
        import torch.nn.functional as F
        return (
            F.adaptive_avg_pool2d(x, (16, 16)).repeat(1, 2, 1, 1)[:, :4],
            F.adaptive_avg_pool2d(x, (8, 8)).repeat(1, 3, 1, 1)[:, :8],
            F.adaptive_avg_pool2d(x, (4, 4)).repeat(1, 6, 1, 1)[:, :16],
            F.adaptive_avg_pool2d(x, (2, 2)).repeat(1, 11, 1, 1)[:, :32],
        )


def test_colorizer_forward_shape_and_range():
    model = Colorizer(DummyEncoder(), decoder_channels=(16, 16, 8, 8, 4)).eval()
    L = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        ab = model(L)
        rgb = model.colorize(L)
    assert ab.shape == (2, 2, 64, 64)
    assert float(ab.abs().max()) <= 1
    assert rgb.shape == (2, 3, 64, 64)
    assert float(rgb.min()) >= 0 and float(rgb.max()) <= 1
