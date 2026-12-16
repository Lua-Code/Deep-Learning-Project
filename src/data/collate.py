"""Pad caption sequences in a batch."""
import torch


def caption_collate(batch, pad_id=0):
    images, captions, lengths = zip(*batch)
    lengths = torch.tensor(lengths)
    max_length = max(lengths).item()
    padded = torch.full((len(captions), max_length), pad_id, dtype=torch.long)

    for row, caption in enumerate(captions):
        padded[row, :len(caption)] = caption

    mask = torch.arange(max_length)[None, :] < lengths[:, None]
    return torch.stack(images), padded, lengths, mask
