"""Caption corpus statistics for the report: counts, length distribution and vocabulary size.

    python -m src.data.caption_stats data/processed/captions_train.json [--min-frequency 3] [--max-len 30] [--out FILE]

Input is the file `prepare-data` writes: one list of cleaned captions per image.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.data.caption_utils import load_captions
from src.data.vocab import Vocabulary


def _percentile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q / 100 * len(sorted_values)))]


def caption_statistics(captions, min_frequency=3, max_len=30):
    """captions: list of caption lists, one per image (as from load_captions / extract_captions)."""
    flat = [caption for image_captions in captions for caption in image_captions]
    if not flat:
        return {"image_count": len(captions), "caption_count": 0}
    lengths = sorted(len(caption.split()) for caption in flat)
    per_image = [len(image_captions) for image_captions in captions]
    vocab = Vocabulary.build(flat, min_frequency)
    return {
        "image_count": len(captions),
        "caption_count": len(flat),
        "captions_per_image": {"min": min(per_image), "max": max(per_image)},
        "caption_length": {
            "mean": round(sum(lengths) / len(lengths), 2),
            "min": lengths[0],
            "p50": _percentile(lengths, 50),
            "p90": _percentile(lengths, 90),
            "p95": _percentile(lengths, 95),
            "p99": _percentile(lengths, 99),
            "max": lengths[-1],
            f"share_over_{max_len}_words": round(sum(n > max_len for n in lengths) / len(lengths), 4),
        },
        "length_histogram": dict(sorted(Counter(lengths).items())),
        "distinct_words": len(Counter(word for caption in flat for word in caption.split())),
        f"vocabulary_size_min_frequency_{min_frequency}": len(vocab),   # includes the 4 special tokens
    }


def main():
    parser = argparse.ArgumentParser(description="Caption corpus statistics")
    parser.add_argument("captions_json", help="e.g. data/processed/captions_train.json")
    parser.add_argument("--min-frequency", type=int, default=3, help="vocabulary threshold (configs/caption.yaml)")
    parser.add_argument("--max-len", type=int, default=30, help="caption length cap (configs/caption.yaml)")
    parser.add_argument("--out", help="optional path to save statistics")
    args = parser.parse_args()

    stats = caption_statistics(load_captions(args.captions_json), args.min_frequency, args.max_len)
    print(json.dumps(stats, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
