from __future__ import annotations

import difflib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

_NON_WORD = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")


def split_captions(description) -> list[str]:
    if not description:
        return []
    if isinstance(description, (list, tuple)):
        lines = [str(x) for x in description]
    else:
        lines = str(description).splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def clean_caption(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("'", "")
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    return clean_caption(text).split()


def extract_captions(hf_split, clean: bool = True) -> list[list[str]]:
    table: list[list[str]] = []
    for desc in hf_split["description"]:
        caps = split_captions(desc)
        if clean:
            caps = [c for c in (clean_caption(x) for x in caps) if c]
        table.append(caps)
    return table


def find_typo_candidates(
    counts: Mapping[str, int],
    rare_max: int = 2,
    common_min: int = 20,
    min_len: int = 4,
    cutoff: float = 0.85,
) -> list[tuple[str, str, float, int]]:
    common = [w for w, c in counts.items() if c >= common_min and w.isalpha()]
    by_len: dict[int, list[str]] = {}
    for w in common:
        by_len.setdefault(len(w), []).append(w)

    out = []
    for word, c in counts.items():
        if c > rare_max or len(word) < min_len or not word.isalpha():
            continue
        pool = [
            w
            for n in (len(word) - 1, len(word), len(word) + 1)
            for w in by_len.get(n, [])
        ]
        match = difflib.get_close_matches(word, pool, n=1, cutoff=cutoff)
        if match:
            ratio = difflib.SequenceMatcher(None, word, match[0]).ratio()
            out.append((word, match[0], round(ratio, 3), c))
    return sorted(out, key=lambda t: -t[2])


def apply_typo_map(text: str, mapping: Mapping[str, str]) -> str:
    return " ".join(mapping.get(w, w) for w in text.split())


def save_captions(captions: Sequence[Sequence[str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(map(list, captions))), encoding="utf-8")


def load_captions(path: str | Path) -> list[list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_words(captions: Iterable[Sequence[str]]) -> Counter:
    counts: Counter = Counter()
    for caps in captions:
        for c in caps:
            counts.update(c.split())
    return counts


if __name__ == "__main__":
    # python -m src.data.caption_utils
    raw = "This bird has a Red-crown,\n\n  and a short, black bill. \nThe bird's wings are gray’s.\n"
    caps = split_captions(raw)
    print(caps)
    print([clean_caption(c) for c in caps])
    assert clean_caption("Red-crown, AND  a bill.") == "red crown and a bill"
    assert clean_caption("The bird’s wing") == "the birds wing"
    assert split_captions("") == [] and split_captions(None) == []
    print("yay")
