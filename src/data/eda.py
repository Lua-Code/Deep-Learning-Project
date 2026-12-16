from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Image as HFImage
from PIL import Image
from tqdm import tqdm

from src.data.caption_utils import count_words, extract_captions, find_typo_candidates
from src.data.cub_dataset import CUBData, load_cub


def class_distribution(data: CUBData) -> pd.DataFrame:
    n = data.num_classes
    tr = np.bincount(data.train_labels[data.train_idx], minlength=n)
    va = np.bincount(data.train_labels[data.val_idx], minlength=n)
    te = np.bincount(data.test_labels, minlength=n)
    return pd.DataFrame(
        {
            "class_id": np.arange(n),
            "class_name": data.class_names,
            "train": tr,
            "val": va,
            "test": te,
            "train_total": tr + va,
        }
    )


def class_summary(df: pd.DataFrame) -> dict:
    t = df["train_total"]
    return {
        "classes": len(df),
        "min_per_class": int(t.min()),
        "max_per_class": int(t.max()),
        "mean_per_class": float(t.mean()),
        "imbalance_ratio_max_over_min": float(t.max() / max(t.min(), 1)),
        "smallest_classes": df.nsmallest(5, "train_total")[
            ["class_name", "train_total"]
        ].values.tolist(),
    }


def scan_images(hf_split, split_name: str, full_decode: bool = False) -> pd.DataFrame:
    raw = hf_split.cast_column("image", HFImage(decode=False)).select_columns(["image"])
    rows = []
    for i, rec in enumerate(tqdm(raw, desc=f"scan {split_name}", total=len(raw))):
        img = rec["image"]
        data = img.get("bytes")
        if data is None and img.get("path"):
            data = Path(img["path"]).read_bytes()
        row = dict(
            split=split_name,
            row=i,
            file_bytes=len(data) if data else 0,
            md5=None,
            width=0,
            height=0,
            mode="",
            corrupt=False,
        )
        try:
            row["md5"] = hashlib.md5(data).hexdigest()
            with Image.open(io.BytesIO(data)) as im:
                row.update(width=im.width, height=im.height, mode=im.mode)
                if full_decode:
                    im.load()
                else:
                    im.verify()
        except Exception:
            row["corrupt"] = True
        rows.append(row)
    return pd.DataFrame(rows)


def image_summary(scans: pd.DataFrame, target: int = 224) -> dict:
    ok = scans[~scans["corrupt"]]
    aspect = ok["width"] / ok["height"]
    short = np.minimum(ok["width"], ok["height"])
    sizes = Counter(zip(ok["width"], ok["height"])).most_common(10)
    return {
        "images": len(scans),
        "corrupt": int(scans["corrupt"].sum()),
        "modes": ok["mode"].value_counts().to_dict(),
        "width": ok["width"].describe().round(1).to_dict(),
        "height": ok["height"].describe().round(1).to_dict(),
        "aspect_ratio": aspect.describe().round(3).to_dict(),
        "distinct_sizes": len(set(zip(ok["width"], ok["height"]))),
        "top_sizes": [[f"{w}x{h}", int(c)] for (w, h), c in sizes],
        "file_kb": (ok["file_bytes"] / 1024).describe().round(1).to_dict(),
        f"shorter_side_below_{target}": int((short < target).sum()),
    }


def duplicate_report(scans: pd.DataFrame, max_listed: int = 20) -> dict:
    ok = scans[scans["md5"].notna()]
    dup = ok[ok.duplicated("md5", keep=False)]
    groups = []
    for _, g in dup.groupby("md5"):
        groups.append(sorted(zip(g["split"], g["row"].astype(int))))
    cross = [g for g in groups if len({s for s, _ in g}) > 1]
    return {
        "duplicate_groups": len(groups),
        "images_in_duplicates": len(dup),
        "cross_split_groups(train_vs_test_leakage)": len(cross),
        "examples": groups[:max_listed],
    }


_UPPER, _DIGIT = re.compile(r"[A-Z]"), re.compile(r"\d")
_PUNCT, _NONASCII = re.compile(r"[^\w\s]"), re.compile(r"[^\x00-\x7f]")


def raw_noise_stats(raw_table: list[list[str]]) -> dict:
    flat = [c for caps in raw_table for c in caps]
    n = max(len(flat), 1)
    dup_within = sum(len(caps) - len(set(caps)) for caps in raw_table)
    return {
        "captions": len(flat),
        "with_uppercase": sum(bool(_UPPER.search(c)) for c in flat),
        "with_punctuation": sum(bool(_PUNCT.search(c)) for c in flat),
        "with_digits": sum(bool(_DIGIT.search(c)) for c in flat),
        "with_non_ascii": sum(bool(_NONASCII.search(c)) for c in flat),
        "with_double_space": sum("  " in c for c in flat),
        "duplicate_captions_within_image": dup_within,
        "share_with_punctuation": round(
            sum(bool(_PUNCT.search(c)) for c in flat) / n, 3
        ),
    }


def caption_stats(
    raw_table: list[list[str]], clean_table: list[list[str]], rare_max: int = 2
) -> tuple[dict, np.ndarray, Counter]:
    per_image = Counter(len(c) for c in raw_table)
    lengths = np.array([len(c.split()) for caps in clean_table for c in caps])
    counts = count_words(clean_table)
    total = sum(counts.values())
    coverage = {
        f"min_freq_{k}": round(sum(c for c in counts.values() if c >= k) / total, 4)
        for k in (2, 3, 5, 10)
    }
    shortest = sorted(
        (c for caps in clean_table for c in caps), key=lambda s: len(s.split())
    )[:5]
    stats = {
        "images": len(raw_table),
        "captions_per_image": dict(sorted(per_image.items())),
        "images_without_captions": int(per_image.get(0, 0)),
        "words_per_caption": {
            "mean": round(float(lengths.mean()), 2),
            "median": float(np.median(lengths)),
            "std": round(float(lengths.std()), 2),
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
        },
        "captions_le_3_words": int((lengths <= 3).sum()),
        "shortest_examples": shortest,
        "vocab_size": len(counts),
        "total_tokens": int(total),
        "words_seen_once": sum(c == 1 for c in counts.values()),
        f"words_seen_le_{rare_max}": sum(c <= rare_max for c in counts.values()),
        "token_coverage_if_vocab_keeps": coverage,
        "top_20_words": counts.most_common(20),
        "typo_candidates_top30": find_typo_candidates(counts)[:30],
    }
    return stats, lengths, counts


def oov_rate(train_counts: Counter, test_clean: list[list[str]]) -> dict:
    toks = [w for caps in test_clean for c in caps for w in c.split()]
    unseen = sum(w not in train_counts for w in toks)
    return {
        "test_tokens": len(toks),
        "oov_tokens": unseen,
        "oov_rate": round(unseen / max(len(toks), 1), 4),
    }


def run_eda(
    cache_dir: str | None = None,
    out_dir: str = "outputs/eda",
    full_decode: bool = False,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_cub(cache_dir, val_fraction, seed)

    class_df = class_distribution(data)
    scans = pd.concat(
        [
            scan_images(data.train_hf, "train", full_decode),
            scan_images(data.test_hf, "test", full_decode),
        ],
        ignore_index=True,
    )

    raw_tr, raw_te = (
        extract_captions(data.train_hf, False),
        extract_captions(data.test_hf, False),
    )
    cl_tr, cl_te = (
        extract_captions(data.train_hf, True),
        extract_captions(data.test_hf, True),
    )
    cap_stats, lengths, counts = caption_stats(raw_tr, cl_tr)

    summary = {
        "classes": class_summary(class_df),
        "images": image_summary(scans),
        "duplicates": duplicate_report(scans),
        "raw_caption_noise_train": raw_noise_stats(raw_tr),
        "captions_train": cap_stats,
        "test_oov": oov_rate(counts, cl_te),
        "split_sizes": {
            "train": len(data.train_idx),
            "val": len(data.val_idx),
            "test": len(data.test_labels),
        },
    }
    class_df.to_csv(out / "class_distribution.csv", index=False)
    scans.to_csv(out / "image_scan.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )
    return {
        "data": data,
        "class_df": class_df,
        "scans": scans,
        "summary": summary,
        "caption_lengths": lengths,
        "word_counts": counts,
        "clean_train": cl_tr,
        "raw_train": raw_tr,
    }


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


if __name__ == "__main__":
    # python -m src.data.eda
    ap = argparse.ArgumentParser(description="CUB exploratory data analysis")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", default="outputs/eda")
    ap.add_argument(
        "--full-decode",
        action="store_true",
        help="decode every image fully (slower, catches truncated files)",
    )
    a = ap.parse_args()
    res = run_eda(a.cache_dir, a.out_dir, a.full_decode)
    print(json.dumps(res["summary"], indent=2, default=_json_default))
    print(
        f"\nSaved to {a.out_dir}/ (summary.json, class_distribution.csv, image_scan.csv)"
    )
