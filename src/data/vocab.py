"""Build and use a small caption vocabulary."""
import json
from collections import Counter
from pathlib import Path

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]


class Vocabulary:
    def __init__(self, word_to_id):
        self.word_to_id = word_to_id
        self.id_to_word = {index: word for word, index in word_to_id.items()}

    @classmethod
    def build(cls, captions, min_frequency=2):
        """Build from a list of caption strings."""
        counts = Counter(word for caption in captions for word in caption.split())
        words = sorted(word for word, count in counts.items() if count >= min_frequency)
        word_to_id = {word: i for i, word in enumerate(SPECIAL_TOKENS)}
        for word in words:
            if word not in word_to_id:
                word_to_id[word] = len(word_to_id)
        return cls(word_to_id)

    def __len__(self):
        return len(self.word_to_id)

    def __call__(self, word):
        return self.word_to_id.get(word, self.word_to_id["<unk>"])

    def encode(self, caption):
        """Convert a caption string to IDs, including start and end tokens."""
        ids = [self("<sos>")]
        ids.extend(self(word) for word in caption.split())
        ids.append(self("<eos>"))
        return ids

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.word_to_id, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        word_to_id = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(word_to_id)


def build_vocab(captions, min_frequency=2):
    return Vocabulary.build(captions, min_frequency)
