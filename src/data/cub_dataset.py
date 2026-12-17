from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from datasets import ClassLabel, load_dataset
from datasets import Dataset as HFDataset
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

TRAIN_REPO = "Multimodal-Fatima/CUB_train"
TEST_REPO = "Multimodal-Fatima/CUB_test"


@dataclass
class CUBData:
    train_hf: HFDataset  # 5,994 rows
    test_hf: HFDataset  # 5,794 rows
    train_labels: np.ndarray  # int labels, aligned with train_hf rows
    test_labels: np.ndarray  # int labels, aligned with test_hf rows
    train_idx: np.ndarray  # row indices of train_hf used for training
    val_idx: np.ndarray  # row indices of train_hf held out for validation
    class_names: list[str]  # class_names[label_id] -> species name

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def _resolve_labels(train_hf: HFDataset, test_hf: HFDataset):
    feat = train_hf.features["label"]
    raw_train, raw_test = train_hf["label"], test_hf["label"]  # no image decoding

    if isinstance(feat, ClassLabel):
        assert list(feat.names) == list(test_hf.features["label"].names), (
            "train/test class names differ"
        )
        return np.asarray(raw_train), np.asarray(raw_test), list(feat.names)

    if isinstance(raw_train[0], str):
        names = sorted(set(raw_train) | set(raw_test))
        to_id = {n: i for i, n in enumerate(names)}
        return (
            np.asarray([to_id[x] for x in raw_train]),
            np.asarray([to_id[x] for x in raw_test]),
            names,
        )

    uniq = np.unique(np.concatenate([raw_train, raw_test]))
    to_id = {int(v): i for i, v in enumerate(uniq)}
    return (
        np.asarray([to_id[int(x)] for x in raw_train]),
        np.asarray([to_id[int(x)] for x in raw_test]),
        [f"class_{int(v)}" for v in uniq],
    )


def load_cub(
    cache_dir: str | None = None, val_fraction: float = 0.15, seed: int = 42
) -> CUBData:
    train_hf = load_dataset(TRAIN_REPO, split="train", cache_dir=cache_dir)
    test_hf = load_dataset(TEST_REPO, split="test", cache_dir=cache_dir)

    train_labels, test_labels, class_names = _resolve_labels(train_hf, test_hf)

    train_idx, val_idx = train_test_split(
        np.arange(len(train_hf)),
        test_size=val_fraction,
        stratify=train_labels,
        random_state=seed,
    )
    return CUBData(
        train_hf,
        test_hf,
        train_labels,
        test_labels,
        np.sort(train_idx),
        np.sort(val_idx),
        class_names,
    )


class CUBDataset(Dataset):
    def __init__(
        self,
        hf: HFDataset,
        labels: np.ndarray,
        indices: np.ndarray | None = None,
        transform: Callable | None = None,
    ):
        self.hf = hf
        self.labels = labels
        self.indices = np.arange(len(hf)) if indices is None else np.asarray(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        row = int(self.indices[i])
        image = self.hf[row]["image"].convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {"image": image, "label": int(self.labels[row]), "index": row}


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 2,
    drop_last: bool = False,
    seed: int = 42,
) -> DataLoader:
    from src.utils.seed import make_generator, seed_worker

    generator = make_generator(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=drop_last,
        worker_init_fn=seed_worker,  # reproducible random augmentation in worker processes
        generator=generator,
    )


if __name__ == "__main__":
    # python -m src.data.cub_dataset
    data = load_cub(cache_dir="D:/huggingface-cache")
    print(
        f"classes={data.num_classes}  train={len(data.train_idx)}  "
        f"val={len(data.val_idx)}  test={len(data.test_labels)}"
    )
    val_counts = np.bincount(
        data.train_labels[data.val_idx], minlength=data.num_classes
    )
    print(f"val images per class: min={val_counts.min()} max={val_counts.max()}")
    assert set(data.train_idx).isdisjoint(data.val_idx)
    sample = CUBDataset(data.train_hf, data.train_labels, data.train_idx[:4])[0]
    print(
        "sample:",
        sample["image"].size,
        sample["label"],
        data.class_names[sample["label"]],
    )
