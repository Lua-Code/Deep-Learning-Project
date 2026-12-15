"""
Captioning model: frozen shared encoder + LSTM decoder with soft attention
(Show, Attend and Tell, Xu et al., 2015).

The encoder's last feature map (B, C, h, w) is flattened into N = h*w spatial
vectors (7x7 = 49 for a 224 input). At every step the decoder attends over them:

    alpha_t, z_t  = attention(feats, h_{t-1})
    z_t          *= sigmoid(f_beta(h_{t-1}))            (gating scalar)
    h_t, c_t      = LSTMCell([embed(y_{t-1}); z_t], (h_{t-1}, c_{t-1}))
    logits_t      = fc(dropout(h_t))

h_0 and c_0 are predicted from the mean feature vector.
Attention weights come back as (B, T, N); a single image's (T, N) slice is
what src/visualization/attention_visualize.py expects.
"""
from __future__ import annotations
from typing import Optional
import torch
from torch import nn

from src.models.attention import AdditiveAttention
from src.models.encoders.base import BaseEncoder


def flatten_features(fmap: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w) -> (B, h*w, C)"""
    return fmap.flatten(2).transpose(1, 2)


class AttentionLSTMDecoder(nn.Module):
    def __init__(self, vocab_size: int, feature_dim: int, embed_dim: int = 256,
                 hidden_dim: int = 512, attention_dim: int = 512, dropout: float = 0.5,
                 pad_idx: int = 0):
        super().__init__()
        self.vocab_size, self.feature_dim, self.hidden_dim = vocab_size, feature_dim, hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.attention = AdditiveAttention(feature_dim, hidden_dim, attention_dim)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.f_beta = nn.Linear(hidden_dim, feature_dim)
        self.lstm = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        nn.init.zeros_(self.fc.bias)
        nn.init.uniform_(self.fc.weight, -0.1, 0.1)

    def init_state(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """feats (B, N, E) -> h0, c0 (B, H) and the cached attention projection (B, N, A)"""
        mean = feats.mean(dim=1)
        return (torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean)),
                self.attention.project(feats))

    def step(self, tokens: torch.Tensor, h: torch.Tensor, c: torch.Tensor,
             feats: torch.Tensor, feats_proj: torch.Tensor):
        """One decoding step. tokens (B,) -> logits (B, V), h, c, alpha (B, N)"""
        context, alpha = self.attention(feats, h, feats_proj)
        context = torch.sigmoid(self.f_beta(h)) * context
        x = torch.cat([self.embedding(tokens), context], dim=1)
        h, c = self.lstm(x, (h, c))
        return self.fc(self.drop(h)), h, c, alpha

    def forward(self, feats: torch.Tensor, captions: torch.Tensor):
        """
        Teacher forcing.
        feats:    (B, N, E)
        captions: (B, L) = <sos> w1 ... wk <eos> <pad>...
        returns logits (B, L-1, V) predicting captions[:, 1:], and alphas (B, L-1, N)
        """
        h, c, proj = self.init_state(feats)
        inputs = captions[:, :-1]
        logits, alphas = [], []
        for t in range(inputs.size(1)):
            out, h, c, alpha = self.step(inputs[:, t], h, c, feats, proj)
            logits.append(out)
            alphas.append(alpha)
        return torch.stack(logits, 1), torch.stack(alphas, 1)


class CaptionModel(nn.Module):
    """Frozen encoder + attention decoder. Pass `images`, or precomputed `feats`."""

    def __init__(self, encoder: BaseEncoder, decoder: AttentionLSTMDecoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.encoder.freeze()

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W) -> spatial features (B, N, E) from the last encoder stage"""
        self.encoder.eval()
        return flatten_features(self.encoder(images)[-1])

    def forward(self, captions: torch.Tensor, images: Optional[torch.Tensor] = None,
                feats: Optional[torch.Tensor] = None):
        if feats is None:
            if images is None:
                raise ValueError("pass images or feats")
            feats = self.encode(images)
        # cached features are float16; autocast handles the rest under AMP
        feats = feats.to(self.decoder.fc.weight.dtype)
        return self.decoder(feats, captions)


def build_caption_model(model_cfg, vocab_size: int, pad_idx: int = 0,
                        load_weights: bool = True) -> CaptionModel:
    """
    model_cfg.encoder: name, pretrained, backbone_checkpoint (optional backbone_best.pt
                       from classification; used instead of the ImageNet weights)
    model_cfg.decoder: embed_size, hidden_size, attention_dim, dropout
    load_weights=False skips downloads / backbone files (when a full checkpoint follows).
    """
    from src.models.encoders.registry import build_encoder
    from src.utils.checkpoint import load_backbone

    enc_cfg, dec = model_cfg.encoder, model_cfg.decoder
    backbone = enc_cfg.get("backbone_checkpoint") if load_weights else None
    pretrained = bool(enc_cfg.get("pretrained", False)) and load_weights and not backbone
    encoder = build_encoder(enc_cfg.name, pretrained=pretrained)
    if backbone:
        load_backbone(backbone, encoder)
    decoder = AttentionLSTMDecoder(
        vocab_size, encoder.feature_dim,
        embed_dim=int(dec.embed_size), hidden_dim=int(dec.hidden_size),
        attention_dim=int(dec.get("attention_dim", 512)),
        dropout=float(dec.get("dropout", 0.5)), pad_idx=pad_idx)
    return CaptionModel(encoder, decoder)


def load_caption_model(cfg, checkpoint, vocab_size: int, pad_idx: int = 0,
                       device: str = "cpu") -> CaptionModel:
    model = build_caption_model(cfg.model, vocab_size, pad_idx, load_weights=False)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


if __name__ == "__main__":
    # python -m src.models.caption_decoder
    from src.models.encoders.registry import build_encoder

    model = CaptionModel(build_encoder("scratch_resnet"),
                         AttentionLSTMDecoder(vocab_size=50, feature_dim=512,
                                              embed_dim=32, hidden_dim=64, attention_dim=32))
    caps = torch.randint(4, 50, (2, 12))
    logits, alphas = model(caps, images=torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 11, 50) and alphas.shape == (2, 11, 49)
    assert torch.allclose(alphas.sum(-1), torch.ones(2, 11), atol=1e-5)
    model.train()
    assert not model.encoder.training and model.decoder.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    print("logits", tuple(logits.shape), "alphas", tuple(alphas.shape), "ok")
