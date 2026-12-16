"""Dataset returning (image, caption IDs, caption length)."""
import torch
from torch.utils.data import Dataset
from src.data.caption_utils import tokenize


class CaptionDataset(Dataset):
    """Each record needs an image and a list of captions."""
    def __init__(self, records, vocabulary, transform=None):
        self.samples = []
        self.vocabulary = vocabulary
        self.transform = transform
        for record in records:
            for caption in record["captions"]:
                self.samples.append((record["image"], caption))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, caption = self.samples[index]
        if self.transform:
            image = self.transform(image)
        caption = " ".join(tokenize(caption))
        token_ids = self.vocabulary.encode(caption)
        return image, torch.tensor(token_ids), len(token_ids)
