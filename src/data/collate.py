"""Pad caption sequences in a batch of CaptionDataset items.

Returns (images, captions, lengths, mask):
    images   (B, 3, H, W)
    captions (B, L) padded with pad_id (<pad> = 0 in Vocabulary)
    lengths  (B,) tokens per caption, including <sos> and <eos>
    mask     (B, L) True on real tokens, False on padding
"""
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


if __name__ == "__main__":
    # python -m src.data.collate
    batch = [(torch.zeros(3, 8, 8), torch.tensor([1, 5, 6, 2]), 4), (torch.zeros(3, 8, 8), torch.tensor([1, 7, 2]), 3)]
    images, captions, lengths, mask = caption_collate(batch)
    assert images.shape == (2, 3, 8, 8) and captions.tolist() == [[1, 5, 6, 2], [1, 7, 2, 0]]
    assert lengths.tolist() == [4, 3] and mask.tolist() == [[True] * 4, [True, True, True, False]]
    print("ok")
