from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from src.data.colorization_dataset import l_to_encoder_input, lab_norm_to_rgb
from src.models.encoders.base import BaseEncoder
from src.models.encoders.registry import build_encoder


def conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.body = nn.Sequential(conv_bn_relu(cin + cskip, cout), conv_bn_relu(cout, cout))

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        size = skip.shape[-2:] if skip is not None else (x.shape[-2] * 2, x.shape[-1] * 2)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.body(x)


class Colorizer(nn.Module):
    def __init__(self, encoder: BaseEncoder, decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
                 dropout: float = 0.0, skips: bool = True):
        super().__init__()
        assert len(decoder_channels) == 5, "one width per up-step: /16, /8, /4, /2, /1"
        self.encoder = encoder
        self.skips = skips
        c1, c2, c3, c4 = encoder.out_channels
        d16, d8, d4, d2, d1 = decoder_channels
        s = (lambda c: c) if skips else (lambda c: 0)
        self.bottleneck = nn.Sequential(nn.Conv2d(c4, d16, 1, bias=False), nn.BatchNorm2d(d16),
                                        nn.ReLU(inplace=True), nn.Dropout2d(dropout))
        self.up16 = UpBlock(d16, s(c3), d16)
        self.up8 = UpBlock(d16, s(c2), d8)
        self.up4 = UpBlock(d8, s(c1), d4)
        self.up2 = UpBlock(d4, 0, d2)
        self.up1 = UpBlock(d2, 1, d1)             
        self.head = nn.Conv2d(d1, 2, 1)

    @property
    def decoder_modules(self) -> list[nn.Module]:
        return [self.bottleneck, self.up16, self.up8, self.up4, self.up2, self.up1, self.head]

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        f1, f2, f3, f4 = self.encoder(l_to_encoder_input(L))
        if not self.skips:
            f1 = f2 = f3 = None
        x = self.bottleneck(f4)
        x = self.up16(x, f3)
        x = self.up8(x, f2)
        x = self.up4(x, f1)
        x = self.up2(x)
        x = self.up1(x, L.to(x.dtype))
        return torch.tanh(self.head(x))

    @torch.no_grad()
    def colorize(self, L: torch.Tensor) -> torch.Tensor:
        """L (B, 1, H, W) in [0, 1] -> RGB (B, 3, H, W) in [0, 1]"""
        return lab_norm_to_rgb(L, self.forward(L).float())


def build_colorizer(model_cfg) -> Colorizer:
    """model_cfg: the `model` section of configs/colorization.yaml"""
    from src.utils.checkpoint import load_backbone
    enc_cfg, dec = model_cfg.encoder, model_cfg.decoder
    encoder = build_encoder(enc_cfg.name, bool(enc_cfg.get("pretrained", False)))
    ckpt = enc_cfg.get("backbone_checkpoint")
    if ckpt:                                   # e.g. the classification-tuned backbone
        load_backbone(ckpt, encoder)
    return Colorizer(encoder, tuple(dec.channels), float(dec.get("dropout", 0.0)),
                     bool(dec.get("skips", True)))


def load_colorizer(cfg, checkpoint, device: str = "cpu") -> Colorizer:
    enc = cfg.model.encoder
    encoder = build_encoder(enc.name, pretrained=False)
    dec = cfg.model.decoder
    model = Colorizer(encoder, tuple(dec.channels), float(dec.get("dropout", 0.0)),
                      bool(dec.get("skips", True)))
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


if __name__ == "__main__":
    # python -m src.models.colorizer
    from src.models.encoders.base import count_parameters
    for skips in (True, False):
        m = Colorizer(build_encoder("scratch_resnet"), skips=skips)
        L = torch.rand(2, 1, 224, 224)
        ab = m(L)
        assert ab.shape == (2, 2, 224, 224) and ab.abs().max() <= 1
        rgb = m.eval().colorize(L)
        assert rgb.shape == (2, 3, 224, 224) and 0 <= rgb.min() and rgb.max() <= 1
        dec = sum(count_parameters(d) for d in m.decoder_modules)
        print(f"skips={skips} decoder params={dec / 1e6:.2f}M total={count_parameters(m) / 1e6:.1f}M")
    print("ok")
