"""
Colorization loss on the normalized ab channels.

    python -m src.losses.color_loss        # self-test

kind: "l1" | "smooth_l1" (Huber, `beta` in normalized ab units; 0.1 ~ 11 Lab units)
L1-type losses are used instead of MSE because MSE averages plausible colors
into gray/sepia; L1 picks the median and keeps outputs more saturated.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ColorLoss(nn.Module):
    def __init__(self, kind: str = "smooth_l1", beta: float = 0.1):
        super().__init__()
        kind = kind.lower()
        if kind not in ("l1", "smooth_l1"):
            raise ValueError(f"unknown color loss '{kind}' (l1 | smooth_l1)")
        self.kind, self.beta = kind, float(beta)

    def forward(self, pred_ab: torch.Tensor, target_ab: torch.Tensor) -> torch.Tensor:
        pred_ab, target_ab = pred_ab.float(), target_ab.float()
        if self.kind == "l1":
            return F.l1_loss(pred_ab, target_ab)
        return F.smooth_l1_loss(pred_ab, target_ab, beta=self.beta)


def build_color_loss(loss_cfg) -> ColorLoss:
    return ColorLoss(str(loss_cfg.get("kind", "smooth_l1")), float(loss_cfg.get("beta", 0.1)))


if __name__ == "__main__":
    # python -m src.losses.color_loss
    t = torch.zeros(2, 2, 8, 8)
    p = torch.full_like(t, 0.5)
    assert abs(ColorLoss("l1")(p, t).item() - 0.5) < 1e-6
    assert abs(ColorLoss("smooth_l1", 0.1)(p, t).item() - 0.45) < 1e-6
    assert ColorLoss()(t, t).item() == 0
    print("ok")
