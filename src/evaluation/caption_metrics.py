from __future__ import annotations

from typing import Sequence
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu

try:
    from rouge_score import rouge_scorer as _rouge_scorer
except ImportError:
    _rouge_scorer = None


METRIC_DESCRIPTIONS = {
    "bleu1": "Unigram precision with brevity penalty against all references; measures word-level overlap.",
    "bleu2": "Cumulative 1-2 gram BLEU; captures short local phrases (e.g. 'yellow breast').",
    "bleu3": "Cumulative 1-3 gram BLEU; rewards 3-word descriptive chunks.",
    "bleu4": "Cumulative 1-4 gram BLEU; standard overall caption fluency and adequacy score.",
    "rouge_l": "Longest Common Subsequence F1 (max over references per image); measures structural recall.",
}


def _tokenize(text: str) -> list[str]:
    return text.lower().strip().split()


def _normalize_inputs(
    predictions: Sequence[str] | Sequence[Sequence[str]],
    references: Sequence[Sequence[str]] | Sequence[Sequence[Sequence[str]]],
) -> tuple[list[list[str]], list[list[list[str]]]]:
    """Normalize string or pre-tokenized inputs into token lists."""
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references ({len(references)}) must have the same length"
        )
    hyps = [_tokenize(p) if isinstance(p, str) else list(p) for p in predictions]
    refs = [
        [_tokenize(r) if isinstance(r, str) else list(r) for r in img_refs]
        for img_refs in references
    ]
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
    if not hyp or not ref:
        return 0.0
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
    scorer = _rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False) if _rouge_scorer else None
    scores: list[float] = []
    for hyp, img_refs in zip(hyps, refs):
        if not img_refs:
            scores.append(0.0)
            continue
        if scorer is not None:
            hyp_str = " ".join(hyp)
            best = max(scorer.score(" ".join(r), hyp_str)["rougeL"].fmeasure for r in img_refs)
        else:
            best = max(_rouge_l_f1(hyp, r) for r in img_refs)
        scores.append(float(best))
    return float(sum(scores) / len(scores))


def compute_caption_metrics(
    predictions: Sequence[str] | Sequence[Sequence[str]],
    references: Sequence[Sequence[str]] | Sequence[Sequence[Sequence[str]]],
) -> dict[str, float]:
    """Compute corpus BLEU-1..4 and ROUGE-L against multi-reference ground truth."""
    hyps, refs = _normalize_inputs(predictions, references)
    if not hyps:
        return {"bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0, "rouge_l": 0.0}

    smooth = SmoothingFunction().method1
    weights = {
        "bleu1": (1.0, 0.0, 0.0, 0.0),
        "bleu2": (0.5, 0.5, 0.0, 0.0),
        "bleu3": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
        "bleu4": (0.25, 0.25, 0.25, 0.25),
    }
    out = {
        name: float(corpus_bleu(refs, hyps, weights=w, smoothing_function=smooth))
        for name, w in weights.items()
    }
    out["rouge_l"] = compute_rouge_l(hyps, refs)
    return out


def sentence_scores(
    prediction: str | Sequence[str],
    references: Sequence[str] | Sequence[Sequence[str]],
) -> dict[str, float]:
    """Compute per-image BLEU-1, BLEU-4, and ROUGE-L for qualitative error analysis."""
    hyp = _tokenize(prediction) if isinstance(prediction, str) else list(prediction)
    refs = [_tokenize(r) if isinstance(r, str) else list(r) for r in references]
    smooth = SmoothingFunction().method1
    return {
        "bleu1": float(sentence_bleu(refs, hyp, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=smooth)),
        "bleu4": float(sentence_bleu(refs, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)),
        "rouge_l": compute_rouge_l([hyp], [refs]),
    }


if __name__ == "__main__":
    # python -m src.evaluation.caption_metrics
    sample_preds = [
        "a small yellow bird with black wings and a short beak",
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
