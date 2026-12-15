"""Caption metrics: corpus BLEU-1..4 and ROUGE-L against all references per image.

Text is cleaned with the same `tokenize` used to build the references
(src/data/caption_utils.py), and special tokens are dropped from predictions first,
so the scores do not depend on whether the decoder strips <eos>/<pad>.
Corpus BLEU is unsmoothed, to match published numbers; smoothing (method1) is used
only for per-image sentence scores, where zero n-gram counts are common.
"""

from __future__ import annotations

from collections.abc import Sequence

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu

from src.data.caption_utils import tokenize

SPECIAL_TOKENS = frozenset({"<pad>", "<sos>", "<eos>", "<unk>"})

METRIC_DESCRIPTIONS = {
    "bleu1": "Unigram precision with brevity penalty against all references; measures word-level overlap.",
    "bleu2": "Cumulative 1-2 gram BLEU; captures short local phrases (e.g. 'yellow breast').",
    "bleu3": "Cumulative 1-3 gram BLEU; rewards 3-word descriptive chunks.",
    "bleu4": "Cumulative 1-4 gram BLEU (unsmoothed corpus score); standard caption fluency and adequacy score.",
    "rouge_l": "Longest Common Subsequence F1 (max over references per image); measures structural recall.",
}


def _tokenize(text: str | Sequence[str]) -> list[str]:
    """Drop special tokens, then clean and split exactly like the reference captions."""
    words = text.split() if isinstance(text, str) else list(text)
    return tokenize(" ".join(w for w in words if w not in SPECIAL_TOKENS))


def _normalize_inputs(
    predictions: Sequence[str] | Sequence[Sequence[str]],
    references: Sequence[Sequence[str]] | Sequence[Sequence[Sequence[str]]],
) -> tuple[list[list[str]], list[list[list[str]]]]:
    """Normalize string or pre-tokenized inputs into cleaned token lists."""
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references ({len(references)}) must have the same length"
        )
    for i, img_refs in enumerate(references):
        if not img_refs:
            raise ValueError(f"image {i} has no reference captions")
    hyps = [_tokenize(p) for p in predictions]
    refs = [[_tokenize(r) for r in img_refs] for img_refs in references]
    return hyps, refs


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Compute Longest Common Subsequence length in O(len(b)) space."""
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for tok_a in a:
        prev = 0
        for j, tok_b in enumerate(b, start=1):
            cur = dp[j]
            dp[j] = prev + 1 if tok_a == tok_b else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _rouge_l_f1(hyp: Sequence[str], ref: Sequence[str]) -> float:
    lcs = _lcs_length(hyp, ref)
    if lcs == 0:
        return 0.0
    prec = lcs / len(hyp)
    rec = lcs / len(ref)
    return 2.0 * prec * rec / (prec + rec)


def compute_rouge_l(
    hyps: Sequence[Sequence[str]],
    refs: Sequence[Sequence[Sequence[str]]],
) -> float:
    """Average per-image max ROUGE-L F1 across each image's reference captions."""
    if not hyps:
        return 0.0
    scores = [
        max(_rouge_l_f1(hyp, r) for r in img_refs) for hyp, img_refs in zip(hyps, refs)
    ]
    return float(sum(scores) / len(scores))


_BLEU_WEIGHTS = {
    "bleu1": (1.0, 0.0, 0.0, 0.0),
    "bleu2": (0.5, 0.5, 0.0, 0.0),
    "bleu3": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
    "bleu4": (0.25, 0.25, 0.25, 0.25),
}


def compute_caption_metrics(
    predictions: Sequence[str] | Sequence[Sequence[str]],
    references: Sequence[Sequence[str]] | Sequence[Sequence[Sequence[str]]],
) -> dict[str, float]:
    """Compute corpus BLEU-1..4 and ROUGE-L against multi-reference ground truth."""
    hyps, refs = _normalize_inputs(predictions, references)
    if not hyps:
        return {name: 0.0 for name in (*_BLEU_WEIGHTS, "rouge_l")}
    out = {
        name: float(corpus_bleu(refs, hyps, weights=w))
        for name, w in _BLEU_WEIGHTS.items()
    }
    out["rouge_l"] = compute_rouge_l(hyps, refs)
    return out


def sentence_scores(
    prediction: str | Sequence[str],
    references: Sequence[str] | Sequence[Sequence[str]],
) -> dict[str, float]:
    """Compute per-image BLEU-1, BLEU-4, and ROUGE-L for qualitative error analysis."""
    (hyp,), (refs,) = _normalize_inputs([prediction], [references])
    smooth = SmoothingFunction().method1
    return {
        "bleu1": float(
            sentence_bleu(
                refs, hyp, weights=_BLEU_WEIGHTS["bleu1"], smoothing_function=smooth
            )
        ),
        "bleu4": float(
            sentence_bleu(
                refs, hyp, weights=_BLEU_WEIGHTS["bleu4"], smoothing_function=smooth
            )
        ),
        "rouge_l": compute_rouge_l([hyp], [refs]),
    }


if __name__ == "__main__":
    # python -m src.evaluation.caption_metrics
    sample_preds = [
        "a small yellow bird with black wings and a short beak <eos>",
        "a white bird with a long orange bill",
    ]
    sample_refs = [
        [
            "a small yellow bird with black wings and a short dark beak",
            "this yellow bird has black wings and a short beak",
        ],
        [
            "a large white bird with a long orange beak",
            "a white water bird with an orange bill",
        ],
    ]
    metrics = compute_caption_metrics(sample_preds, sample_refs)
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")

    assert compute_caption_metrics(["a bird."], [["A bird"]])["bleu1"] == 1.0
    assert sentence_scores("a bird <eos> <pad>", ["a bird"])["rouge_l"] == 1.0
    try:
        compute_caption_metrics(["a bird"], [[]])
        raise AssertionError("empty references should raise")
    except ValueError:
        pass
    print("ok")
