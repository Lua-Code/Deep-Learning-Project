"""
Additive (Bahdanau) soft attention over a grid of spatial encoder features,
as used in Show, Attend and Tell (Xu et al., 2015).

    score_i = v^T tanh(W_f f_i + W_h h)        i = 1..N  (N = H*W grid cells)
    alpha   = softmax(score)                   (B, N), sums to 1 per image
    context = sum_i alpha_i f_i                (B, E)

The feature projection W_f f does not depend on the decoder state, so it is
computed once per image (`project`) and reused at every decoding step.
"""

from __future__ import annotations

import torch
from torch import nn


class AdditiveAttention(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, attention_dim: int = 512):
        super().__init__()
        self.feat_proj = nn.Linear(feature_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def project(self, feats: torch.Tensor) -> torch.Tensor:
        """(B, N, E) -> (B, N, A). Cache this once per image."""
        return self.feat_proj(feats)

    def forward(
        self,
        feats: torch.Tensor,
        hidden: torch.Tensor,
        feats_proj: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        feats:      (B, N, E) spatial features
        hidden:     (B, H) decoder hidden state
        feats_proj: (B, N, A) optional output of `project(feats)`
        mask:       (B, N) optional, True = valid position
        returns context (B, E) and alpha (B, N)
        """
        if feats_proj is None:
            feats_proj = self.project(feats)
        e = self.score(
            torch.tanh(feats_proj + self.hidden_proj(hidden).unsqueeze(1))
        ).squeeze(2)
        if mask is not None:
            e = e.masked_fill(~mask, torch.finfo(e.dtype).min)
        alpha = e.float().softmax(dim=1).to(feats.dtype)
        context = torch.bmm(alpha.unsqueeze(1), feats).squeeze(1)
        return context, alpha


if __name__ == "__main__":
    # python -m src.models.attention
    att = AdditiveAttention(feature_dim=64, hidden_dim=32, attention_dim=16)
    f, h = torch.randn(3, 49, 64), torch.randn(3, 32)
    ctx, a = att(f, h)
    assert ctx.shape == (3, 64) and a.shape == (3, 49)
    assert torch.allclose(a.sum(1), torch.ones(3), atol=1e-5)
    ctx2, _ = att(f, h, feats_proj=att.project(f))
    assert torch.allclose(ctx, ctx2, atol=1e-6)
    mask = torch.ones(3, 49, dtype=torch.bool)
    mask[:, 10:] = False
    _, a = att(f, h, mask=mask)
    assert a[:, 10:].abs().max() < 1e-6
    print("ok")
