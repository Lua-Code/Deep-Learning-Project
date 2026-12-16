"""Print basic caption length and vocabulary statistics."""
import argparse
import json
from collections import Counter
from pathlib import Path
from src.data.caption_utils import load_captions


def caption_statistics(records):
    captions = [caption for record in records for caption in record["captions"]]
    lengths = [len(caption.split()) for caption in captions]
    words = Counter(word for caption in captions for word in caption.split())
    return {
        "image_count": len(records),
        "caption_count": len(captions),
        "vocabulary_size": len(words),
        "average_caption_length": sum(lengths) / len(lengths) if lengths else 0,
        "min_caption_length": min(lengths) if lengths else 0,
        "max_caption_length": max(lengths) if lengths else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captions_json")
    parser.add_argument("--out", help="optional path to save statistics")
    args = parser.parse_args()

    stats = caption_statistics(load_captions(args.captions_json))
    print(json.dumps(stats, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
