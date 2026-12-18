"""Pretrained open-source colorizers, used only as a zero-shot benchmark (never trained here).

eccv16:     Zhang, Isola, Efros. Colorful Image Colorization. ECCV 2016.
siggraph17: Zhang et al. Real-Time User-Guided Image Colorization with Learned Deep Priors.
            SIGGRAPH 2017, run in automatic mode (no user color hints).

The two architectures are condensed from https://github.com/richzhang/colorization. Layer order
and names are unchanged, so the authors' weights load with strict=True. Original licence:

Copyright (c) 2016, Richard Zhang, Phillip Isola, Alexei A. Efros
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.data.colorization_dataset import AB_SCALE, L_SCALE

WEIGHTS = {
    "eccv16": "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth",
    "siggraph17": "https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth",
}
MODELS = (*WEIGHTS, "gray")
INPUT_SIZE = 256        # input size in the authors' demo
L_CENT, L_NORM, AB_NORM = 50.0, 100.0, 110.0


def _conv(c_in: int, c_out: int, stride: int = 1, dilation: int = 1) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 3, stride=stride, padding=dilation, dilation=dilation)


def _up(c_in: int, c_out: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1)


def _block(c_in: int, c_out: int, n: int, last_stride: int = 1, dilation: int = 1) -> nn.Sequential:
    """n x (conv, ReLU), then BatchNorm."""
    layers: list[nn.Module] = []
    for i in range(n):
        stride = last_stride if i == n - 1 else 1
        layers += [_conv(c_in if i == 0 else c_out, c_out, stride, dilation), nn.ReLU(True)]
    return nn.Sequential(*layers, nn.BatchNorm2d(c_out))


class ECCVGenerator(nn.Module):
    """L in [0, 100] -> ab, through a distribution over 313 color bins."""

    def __init__(self):
        super().__init__()
        self.model1 = _block(1, 64, 2, last_stride=2)
        self.model2 = _block(64, 128, 2, last_stride=2)
        self.model3 = _block(128, 256, 3, last_stride=2)
        self.model4 = _block(256, 512, 3)
        self.model5 = _block(512, 512, 3, dilation=2)
        self.model6 = _block(512, 512, 3, dilation=2)
        self.model7 = _block(512, 512, 3)
        self.model8 = nn.Sequential(
            _up(512, 256), nn.ReLU(True), _conv(256, 256), nn.ReLU(True),
            _conv(256, 256), nn.ReLU(True), nn.Conv2d(256, 313, 1),
        )
        self.model_out = nn.Conv2d(313, 2, 1, bias=False)

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        x = (L - L_CENT) / L_NORM
        for i in range(1, 9):
            x = getattr(self, f"model{i}")(x)
        ab = self.model_out(x.softmax(dim=1))
        return F.interpolate(ab, scale_factor=4, mode="bilinear", align_corners=False) * AB_NORM


class SIGGRAPHGenerator(nn.Module):
    """L in [0, 100] -> ab by regression. The user-hint channels are all zero here."""

    def __init__(self):
        super().__init__()
        self.model1 = _block(4, 64, 2)
        self.model2 = _block(64, 128, 2)
        self.model3 = _block(128, 256, 3)
        self.model4 = _block(256, 512, 3)
        self.model5 = _block(512, 512, 3, dilation=2)
        self.model6 = _block(512, 512, 3, dilation=2)
        self.model7 = _block(512, 512, 3)
        self.model8up = nn.Sequential(_up(512, 256))
        self.model3short8 = nn.Sequential(_conv(256, 256))
        self.model8 = nn.Sequential(nn.ReLU(True), *_block(256, 256, 2))
        self.model9up = nn.Sequential(_up(256, 128))
        self.model2short9 = nn.Sequential(_conv(128, 128))
        self.model9 = nn.Sequential(nn.ReLU(True), *_block(128, 128, 1))
        self.model10up = nn.Sequential(_up(128, 128))
        self.model1short10 = nn.Sequential(_conv(64, 128))
        self.model10 = nn.Sequential(nn.ReLU(True), _conv(128, 128), nn.LeakyReLU(0.2))
        self.model_class = nn.Sequential(nn.Conv2d(256, 529, 1))   # training-only head, kept for strict loading
        self.model_out = nn.Sequential(nn.Conv2d(128, 2, 1), nn.Tanh())

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        no_hints = torch.zeros(L.shape[0], 3, *L.shape[-2:], device=L.device, dtype=L.dtype)
        c1 = self.model1(torch.cat([(L - L_CENT) / L_NORM, no_hints], dim=1))
        c2 = self.model2(c1[:, :, ::2, ::2])
        c3 = self.model3(c2[:, :, ::2, ::2])
        x = self.model4(c3[:, :, ::2, ::2])
        x = self.model7(self.model6(self.model5(x)))
        x = self.model8(self.model8up(x) + self.model3short8(c3))
        x = self.model9(self.model9up(x) + self.model2short9(c2))
        x = self.model10(self.model10up(x) + self.model1short10(c1))
        return self.model_out(x) * AB_NORM


class PretrainedColorizer(nn.Module):
    """Same interface as our Colorizer: normalized L (B, 1, H, W) -> normalized ab (B, 2, H, W)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(L * L_SCALE, size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic", align_corners=False)
        ab = self.net(x.clamp(0, L_SCALE))
        return F.interpolate(ab, size=L.shape[-2:], mode="bilinear", align_corners=False) / AB_SCALE


class GrayColorizer(nn.Module):
    """Predicts no color at all: the floor for PSNR, MAE and SSIM."""

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return torch.zeros(L.shape[0], 2, *L.shape[-2:], device=L.device, dtype=L.dtype)


def build_benchmark_colorizer(name: str, pretrained: bool = True) -> nn.Module:
    if name == "gray":
        return GrayColorizer().eval()
    if name not in WEIGHTS:
        raise ValueError(f"unknown colorization benchmark {name!r}; choose from {MODELS}")
    net = ECCVGenerator() if name == "eccv16" else SIGGRAPHGenerator()
    if pretrained:
        state = torch.hub.load_state_dict_from_url(
            WEIGHTS[name], map_location="cpu", check_hash=True, weights_only=True
        )
        net.load_state_dict(state)
    return PretrainedColorizer(net).eval()
