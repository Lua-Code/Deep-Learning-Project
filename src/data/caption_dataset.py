"""Dataset returning (image, caption IDs, caption length), one item per image-caption pair.

    data = load_cub(...)                                  # src/data/cub_dataset.py
    captions = extract_captions(data.train_hf)            # or load_captions("data/processed/captions_train.json")
    vocab = Vocabulary.build([c for i in data.train_idx for c in captions[i]])
    ds = CaptionDataset(data.train_hf, data.train_idx, captions, vocab, build_eval_transform(224))

`captions[row]` holds the reference captions of HF row `row`, so the same caption list
serves the train and val indices. Images are decoded one at a time, when an item is read.
"""
import torch
from torch.utils.data import Dataset

from src.data.caption_utils import tokenize


class CaptionDataset(Dataset):
    def __init__(self, hf, indices, captions, vocabulary, transform=None, max_len=30, captions_per_image=None):
        """
        hf:                 Hugging Face split with an "image" column
        indices:            rows of `hf` to use (e.g. data.train_idx); None = all rows
        captions:           list of caption lists, aligned with the rows of `hf`
        vocabulary:         a src.data.vocab.Vocabulary
        transform:          image transform (PIL -> tensor)
        max_len:            words kept per caption (longer ones are truncated)
        captions_per_image: use only the first N captions of each image; None = all
        """
        self.hf = hf
        self.vocabulary = vocabulary
        self.transform = transform
        self.max_len = max_len
        rows = range(len(captions)) if indices is None else indices
        self.samples = [(int(row), caption) for row in rows for caption in captions[int(row)][:captions_per_image]]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row, caption = self.samples[index]
        image = self.hf[row]["image"].convert("RGB")
        if self.transform:
            image = self.transform(image)
        caption = " ".join(tokenize(caption))   # no-op on captions already cleaned by caption_utils
        token_ids = self.vocabulary.encode(caption, self.max_len)
        return image, torch.tensor(token_ids), len(token_ids)


if __name__ == "__main__":
    # python -m src.data.caption_dataset   (fake data, no download)
    from PIL import Image
    from torchvision import transforms as T

    from src.data.caption_utils import extract_captions
    from src.data.vocab import Vocabulary

    hf = [{"image": Image.new("RGB", (64, 48), (200, 180, 0))} for _ in range(4)]
    captions = extract_captions({"description": [
        "A small yellow bird.\nThis bird's wings are black.", "A red bird.", "A blue bird.", "A tiny bird."]})
    vocab = Vocabulary.build([c for caps in captions for c in caps], min_frequency=1)
    ds = CaptionDataset(hf, [0, 2], captions, vocab, T.Compose([T.Resize((32, 32)), T.ToTensor()]), max_len=3)
    assert len(ds) == 3                                    # rows 0 (2 captions) and 2 (1 caption)
    image, ids, length = ds[0]
    assert image.shape == (3, 32, 32) and length == len(ids) == 5   # <sos> + 3 words + <eos>
    assert vocab.decode(ids) == "a small yellow"
    print(len(ds), "pairs; first:", vocab.decode(ds[1][1]), "ok")
