"""
Inference-time decoding for the attention captioner.

    greedy_decode   batched; picks the arg-max word at every step
    beam_search     per image; keeps the `beam_size` best partial captions, ranks
                    finished ones by  log P(caption) / length ** length_penalty
    generate        dispatcher (method = "greedy" | "beam")

Every function returns one dict per image:
    {"tokens": [ids without <sos>/<eos>], "alphas": (len(tokens), N) tensor, "score": float}
so `alphas` lines up word-for-word with the caption, ready for
src/visualization/attention_visualize.visualize_caption_attention.

Only the decoder's `init_state` and `step` are used, so any decoder with that
interface works.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _prep(decoder, feats: torch.Tensor) -> torch.Tensor:
    p = next(decoder.parameters())
    return feats.to(device=p.device, dtype=p.dtype)


@torch.no_grad()
def greedy_decode(
    decoder, feats: torch.Tensor, bos_idx: int, eos_idx: int, max_len: int = 30
) -> list[dict]:
    """feats (B, N, E) -> list of B results"""
    was_training = decoder.training
    decoder.eval()
    feats = _prep(decoder, feats)
    b = feats.size(0)
    h, c, proj = decoder.init_state(feats)
    tokens = torch.full((b,), bos_idx, dtype=torch.long, device=feats.device)
    out_tokens, out_alphas, out_logp = [], [], []
    done = torch.zeros(b, dtype=torch.bool, device=feats.device)
    for _ in range(max_len):
        logits, h, c, alpha = decoder.step(tokens, h, c, feats, proj)
        logp = logits.float().log_softmax(-1)
        best_logp, tokens = logp.max(-1)
        out_tokens.append(tokens)
        out_alphas.append(alpha)
        out_logp.append(torch.where(done, torch.zeros_like(best_logp), best_logp))
        done |= tokens == eos_idx
        if done.all():
            break
    decoder.train(was_training)

    toks = torch.stack(out_tokens, 1).tolist()
    alphas = torch.stack(out_alphas, 1).float().cpu()
    scores = torch.stack(out_logp, 1).sum(1).tolist()
    results = []
    for i in range(b):
        seq = toks[i]
        k = seq.index(eos_idx) if eos_idx in seq else len(seq)
        results.append({"tokens": seq[:k], "alphas": alphas[i, :k], "score": scores[i]})
    return results


@torch.no_grad()
def _beam_one(
    decoder,
    feats: torch.Tensor,
    bos_idx: int,
    eos_idx: int,
    beam_size: int,
    max_len: int,
    length_penalty: float,
) -> dict:
    """feats (1, N, E) -> best result for one image"""
    k, dev = beam_size, feats.device
    feats = feats.expand(k, -1, -1)
    h, c, proj = decoder.init_state(feats)
    tokens = torch.full((k,), bos_idx, dtype=torch.long, device=dev)
    seqs = torch.empty(k, 0, dtype=torch.long, device=dev)
    seq_alphas = torch.empty(k, 0, feats.size(1), device=dev)
    # only beam 0 is live at the start, so the first expansion has no duplicates
    scores = torch.full((k,), float("-inf"), device=dev)
    scores[0] = 0.0
    finished: list[tuple[float, list[int], torch.Tensor, float]] = []

    def norm(score: float, length: int) -> float:
        return score / max(length, 1) ** length_penalty

    for t in range(max_len):
        logits, h, c, alpha = decoder.step(tokens, h, c, feats, proj)
        cand = scores.unsqueeze(1) + logits.float().log_softmax(-1)  # (k, V)
        vocab = cand.size(1)
        top_scores, top_idx = cand.view(-1).topk(2 * k)
        beam_ids, word_ids = top_idx // vocab, top_idx % vocab

        keep_beams, keep_words, keep_scores = [], [], []
        for s, bi, wi in zip(top_scores.tolist(), beam_ids.tolist(), word_ids.tolist()):
            if s == float("-inf"):
                break
            if wi == eos_idx:
                words = seqs[bi].tolist()
                finished.append(
                    (norm(s, len(words) + 1), words, seq_alphas[bi].float().cpu(), s)
                )
            else:
                keep_beams.append(bi)
                keep_words.append(wi)
                keep_scores.append(s)
            if len(keep_beams) == k:
                break

        if len(finished) >= k or not keep_beams:
            break
        n = len(keep_beams)
        bi = torch.tensor(keep_beams, device=dev)
        wi = torch.tensor(keep_words, device=dev)
        seqs = torch.cat([seqs[bi], wi.unsqueeze(1)], 1)
        seq_alphas = torch.cat(
            [seq_alphas[bi], alpha[bi].unsqueeze(1).to(seq_alphas.dtype)], 1
        )
        h, c, tokens = h[bi], c[bi], wi
        scores = torch.tensor(keep_scores, device=dev)
        if n < k:  # fewer than k live beams left: shrink the batch to match
            feats, proj = feats[:n], proj[:n]
        k = n

    if not finished:  # hit max_len without <eos>: rank the live beams instead
        for i in range(seqs.size(0)):
            words = seqs[i].tolist()
            finished.append(
                (
                    norm(scores[i].item(), len(words)),
                    words,
                    seq_alphas[i].float().cpu(),
                    scores[i].item(),
                )
            )
    _, words, alphas, raw = max(finished, key=lambda f: f[0])
    return {"tokens": words, "alphas": alphas, "score": raw}


@torch.no_grad()
def beam_search(
    decoder,
    feats: torch.Tensor,
    bos_idx: int,
    eos_idx: int,
    beam_size: int = 3,
    max_len: int = 30,
    length_penalty: float = 0.7,
) -> list[dict]:
    """feats (B, N, E) -> list of B results (images are decoded one at a time)"""
    if beam_size <= 1:
        return greedy_decode(decoder, feats, bos_idx, eos_idx, max_len)
    was_training = decoder.training
    decoder.eval()
    feats = _prep(decoder, feats)
    out = [
        _beam_one(
            decoder,
            feats[i : i + 1],
            bos_idx,
            eos_idx,
            beam_size,
            max_len,
            length_penalty,
        )
        for i in range(feats.size(0))
    ]
    decoder.train(was_training)
    return out


@torch.no_grad()
def generate(
    model,
    images: torch.Tensor | None = None,
    feats: torch.Tensor | None = None,
    *,
    bos_idx: int,
    eos_idx: int,
    method: str = "beam",
    beam_size: int = 3,
    max_len: int = 30,
    length_penalty: float = 0.7,
) -> list[dict]:
    """Caption a batch with a CaptionModel, from images or precomputed features."""
    if feats is None:
        feats = model.encode(images)
    if method == "greedy":
        return greedy_decode(model.decoder, feats, bos_idx, eos_idx, max_len)
    if method == "beam":
        return beam_search(
            model.decoder, feats, bos_idx, eos_idx, beam_size, max_len, length_penalty
        )
    raise ValueError(f"unknown decoding method '{method}' (greedy | beam)")


def ids_to_words(ids: Sequence[int], itos: Sequence[str]) -> list[str]:
    return [itos[i] for i in ids]


if __name__ == "__main__":
    # python -m src.decoding
    from src.models.caption_decoder import AttentionLSTMDecoder

    torch.manual_seed(0)
    V, BOS, EOS = 30, 1, 2
    dec = AttentionLSTMDecoder(
        V, feature_dim=16, embed_dim=8, hidden_dim=16, attention_dim=8
    )
    feats = torch.randn(3, 49, 16)

    g = greedy_decode(dec, feats, BOS, EOS, max_len=10)
    assert len(g) == 3 and all(len(r["tokens"]) == r["alphas"].shape[0] for r in g)
    assert all(EOS not in r["tokens"] for r in g)

    b1 = beam_search(dec, feats, BOS, EOS, beam_size=1, max_len=10)
    assert [r["tokens"] for r in b1] == [r["tokens"] for r in g]

    b = beam_search(dec, feats, BOS, EOS, beam_size=4, max_len=10, length_penalty=0.0)
    for rb, rg in zip(b, g):
        assert len(rb["tokens"]) == rb["alphas"].shape[0]
        assert rb["score"] >= rg["score"] - 1e-4, (rb["score"], rg["score"])

    # force <eos> to be very likely: both decoders must stop immediately
    with torch.no_grad():
        dec.fc.bias[EOS] = 100.0
    assert all(r["tokens"] == [] for r in greedy_decode(dec, feats, BOS, EOS))
    assert all(
        r["tokens"] == [] for r in beam_search(dec, feats, BOS, EOS, beam_size=3)
    )
    print("greedy", g[0]["tokens"], "| beam", b[0]["tokens"], "ok")
