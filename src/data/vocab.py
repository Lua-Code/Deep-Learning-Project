"""Caption vocabulary: build from cleaned captions, encode/decode, save/load.

Captions are expected cleaned by src.data.caption_utils (lowercase, no punctuation),
so words are split on spaces. The vocabulary is saved as {"itos": [...]}, the format
load_captioner in src/models/caption_decoder.py reads.

    vocab = Vocabulary.build(train_captions, min_frequency=3)
    ids = vocab.encode("a small yellow bird", max_len=30)   # [<sos>, ..., <eos>]
    vocab.decode(ids)                                       # "a small yellow bird"
"""
import json
from collections import Counter
from pathlib import Path

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]


class Vocabulary:
    def __init__(self, itos):
        self.itos = list(itos)
        self.word_to_id = {word: i for i, word in enumerate(self.itos)}
        self.pad_id, self.sos_id, self.eos_id, self.unk_id = (self.word_to_id[t] for t in SPECIAL_TOKENS)

    @classmethod
    def build(cls, captions, min_frequency=3):
        """Build from a list of caption strings; rarer words map to <unk>."""
        counts = Counter(word for caption in captions for word in caption.split())
        words = sorted(w for w, n in counts.items() if n >= min_frequency and w not in SPECIAL_TOKENS)
        return cls(SPECIAL_TOKENS + words)

    def __len__(self):
        return len(self.itos)

    def __call__(self, word):
        return self.word_to_id.get(word, self.unk_id)

    def encode(self, caption, max_len=None):
        """Caption string -> IDs: <sos>, at most max_len words, <eos>."""
        words = caption.split()[:max_len]
        return [self.sos_id] + [self(word) for word in words] + [self.eos_id]

    def decode(self, ids):
        """IDs -> caption string; stops at <eos>, skips <pad> and <sos>."""
        words = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i not in (self.pad_id, self.sos_id):
                words.append(self.itos[i])
        return " ".join(words)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"itos": self.itos}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "itos" in data:
            return cls(data["itos"])
        return cls(sorted(data, key=data.get))   # older {word: id} files


def build_vocab(captions, min_frequency=3):
    return Vocabulary.build(captions, min_frequency)


if __name__ == "__main__":
    # python -m src.data.vocab
    import tempfile

    captions = ["a small yellow bird", "a small red bird", "a yellow bird with black wings"]
    vocab = Vocabulary.build(captions, min_frequency=2)
    assert vocab.itos[:4] == SPECIAL_TOKENS and (vocab.pad_id, vocab.sos_id, vocab.eos_id, vocab.unk_id) == (0, 1, 2, 3)
    assert "wings" not in vocab.word_to_id                       # seen once, below min_frequency
    ids = vocab.encode("a small blue bird")
    assert ids[0] == vocab.sos_id and ids[-1] == vocab.eos_id and vocab("blue") == vocab.unk_id
    assert vocab.decode(ids) == "a small <unk> bird"
    assert len(vocab.encode(" ".join(["bird"] * 60), max_len=30)) == 32
    with tempfile.TemporaryDirectory() as tmp:
        vocab.save(Path(tmp) / "vocab.json")
        assert Vocabulary.load(Path(tmp) / "vocab.json").itos == vocab.itos
        assert json.loads((Path(tmp) / "vocab.json").read_text())["itos"] == vocab.itos   # load_captioner format
    print(len(vocab), "words:", vocab.itos, "ok")
