"""
Captioning trainer: frozen shared encoder + attention LSTM decoder.

    python -m src.cli train --task caption --config configs/caption.yaml

- Teacher forcing with masked cross-entropy (padding is ignored), plus the
  doubly stochastic attention penalty of Show, Attend and Tell
  (train.attention_reg * mean((1 - sum_t alpha_t)^2)).
- The encoder is frozen; only the decoder is optimised. The best checkpoint is
  picked on validation cross-entropy (val_ce).
- data.cache_features: true runs the frozen encoder once per split and stores its
  spatial features (float16) under data.feature_cache_dir, so every epoch only
  runs the decoder. This saves most of the T4 time.
- Logs to MLflow (tracking.*) through the shared Tracker.

This module is self-contained on the data side: it reads CUB + captions straight
from Hugging Face, uses a minimal tokenizer/vocabulary, and does not import
src/data/*. If data/processed/splits.json (from `prepare-data`) exists with the
same seed and val_fraction, its train/val indices are reused so the split
matches the classification runs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.config import Config
from src.models.caption_decoder import CaptionModel, build_caption_model
from src.training.base_trainer import BaseTrainer
from src.utils.logging import Tracker, get_logger, make_tracker
from src.utils.seed import set_seed

HF_TRAIN, HF_TEST = "Multimodal-Fatima/CUB_train", "Multimodal-Fatima/CUB_test"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

PAD, SOS, EOS, UNK = (
    "<pad>",
    "<sos>",
    "<eos>",
    "<unk>",
)  # same special tokens as src/data/vocab.py
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


# ---------------------------------------------------------------- vocabulary


def tokenize(text: str) -> list[str]:
    """lowercase words; punctuation and digits are dropped"""
    return _WORD.findall(text.lower())


def split_description(description: str) -> list[str]:
    """CUB `description` holds the ten captions separated by newlines"""
    return [line.strip() for line in description.splitlines() if line.strip()]


class CaptionVocab:
    def __init__(self, itos: Sequence[str]):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_idx, self.bos_idx = self.stoi[PAD], self.stoi[SOS]
        self.eos_idx, self.unk_idx = self.stoi[EOS], self.stoi[UNK]

    @classmethod
    def build(cls, captions: Sequence[str], min_freq: int = 3) -> CaptionVocab:
        counts = Counter(w for c in captions for w in tokenize(c))
        words = sorted(
            (w for w, n in counts.items() if n >= min_freq),
            key=lambda w: (-counts[w], w),
        )
        return cls([PAD, SOS, EOS, UNK] + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, caption: str, max_len: int = 30) -> list[int]:
        """<sos> w1..wk <eos>, at most max_len words"""
        ids = [self.stoi.get(w, self.unk_idx) for w in tokenize(caption)[:max_len]]
        return [self.bos_idx] + ids + [self.eos_idx]

    def decode(self, ids: Sequence[int]) -> str:
        skip = {self.pad_idx, self.bos_idx}
        out = []
        for i in ids:
            if i == self.eos_idx:
                break
            if i not in skip:
                out.append(self.itos[i])
        return " ".join(out)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"itos": self.itos}), encoding="utf-8")

    @classmethod
    def load(cls, path) -> CaptionVocab:
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["itos"])


# ---------------------------------------------------------------------- data


@dataclass
class CaptionSplit:
    """images[i] -> PIL image, captions[i] -> list of reference strings"""

    images: Sequence
    captions: list[list[str]]

    def __len__(self) -> int:
        return len(self.captions)


class _HFImages:
    """lazy view over a subset of a Hugging Face split; decodes on access"""

    def __init__(self, hf, indices: Sequence[int]):
        self.hf, self.indices = hf, [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        return self.hf[self.indices[i]]["image"].convert("RGB")


def _train_val_indices(
    labels: np.ndarray, val_fraction: float, seed: int, processed_dir: str | None
) -> tuple[list[int], list[int]]:
    if processed_dir:
        path = Path(processed_dir) / "splits.json"
        if path.exists():
            s = json.loads(path.read_text())
            if s.get("seed") == seed and s.get("val_fraction") == val_fraction:
                return list(s["train_idx"]), list(s["val_idx"])
    from sklearn.model_selection import train_test_split

    tr, va = train_test_split(
        np.arange(len(labels)),
        test_size=val_fraction,
        stratify=labels,
        random_state=seed,
    )
    return sorted(tr.tolist()), sorted(va.tolist())


def load_caption_data(
    cache_dir: str | None = None,
    val_fraction: float = 0.15,
    seed: int = 42,
    processed_dir: str | None = "data/processed",
    with_test: bool = False,
) -> dict[str, CaptionSplit]:
    """train / val (stratified from the official train set) and optionally test"""
    from datasets import load_dataset

    train_hf = load_dataset(HF_TRAIN, split="train", cache_dir=cache_dir)
    meta = train_hf.remove_columns("image")
    labels = np.asarray(meta["label"])
    caps = [split_description(d) for d in meta["description"]]
    tr, va = _train_val_indices(labels, val_fraction, seed, processed_dir)
    out = {
        "train": CaptionSplit(_HFImages(train_hf, tr), [caps[i] for i in tr]),
        "val": CaptionSplit(_HFImages(train_hf, va), [caps[i] for i in va]),
    }
    if with_test:
        test_hf = load_dataset(HF_TEST, split="test", cache_dir=cache_dir)
        test_caps = [
            split_description(d) for d in test_hf.remove_columns("image")["description"]
        ]
        out["test"] = CaptionSplit(_HFImages(test_hf, range(len(test_hf))), test_caps)
    return out


def build_image_transform(image_size: int = 224):
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize(int(round(image_size * 256 / 224))),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ImageDataset(Dataset):
    def __init__(self, images: Sequence, transform):
        self.images, self.transform = images, transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> dict:
        return {"image": self.transform(self.images[i]), "index": i}


class CaptionPairs(Dataset):
    """
    One item per (image, caption) pair. The image side comes from `source`:
    a float tensor of cached features (n, N, E) or an ImageDataset.
    """

    def __init__(
        self,
        source,
        captions: list[list[str]],
        vocab: CaptionVocab,
        captions_per_image: int = 10,
        max_len: int = 30,
    ):
        self.source = source
        self.items = [
            (i, torch.tensor(vocab.encode(c, max_len)))
            for i, refs in enumerate(captions)
            for c in refs[:captions_per_image]
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> dict:
        i, cap = self.items[k]
        if torch.is_tensor(self.source):
            return {"feats": self.source[i], "caption": cap, "index": i}
        return {"image": self.source[i]["image"], "caption": cap, "index": i}


def make_collate(pad_idx: int):
    def collate(batch: list[dict]) -> dict:
        out = {
            "caption": torch.nn.utils.rnn.pad_sequence(
                [b["caption"] for b in batch], batch_first=True, padding_value=pad_idx
            ),
            "index": torch.tensor([b["index"] for b in batch]),
        }
        key = "feats" if "feats" in batch[0] else "image"
        out[key] = torch.stack([b[key] for b in batch])
        return out

    return collate


# ------------------------------------------------------ frozen-feature cache


def encoder_tag(cfg: Config) -> str:
    """identifies the frozen features: encoder, its weights and the input size"""
    enc = cfg.model.encoder
    parts = [str(enc.name)]
    ckpt = enc.get("backbone_checkpoint")
    if ckpt:
        st = Path(ckpt).stat()
        parts.append(
            hashlib.sha1(
                f"{Path(ckpt).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()
            ).hexdigest()[:8]
        )
    elif enc.get("pretrained", False):
        parts.append("imagenet")
    else:
        parts.append("random")
    parts.append(str(cfg.data.image_size))
    return "_".join(parts)


@torch.no_grad()
def extract_features(
    model: CaptionModel,
    images: Sequence,
    image_size: int,
    batch_size: int = 64,
    num_workers: int = 2,
    device: str | None = None,
    desc: str = "features",
) -> torch.Tensor:
    """run the frozen encoder once over `images` -> float16 tensor (n, N, E)"""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.encoder.to(device).eval()
    loader = DataLoader(
        ImageDataset(images, build_image_transform(image_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    chunks = []
    for batch in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            chunks.append(model.encode(batch["image"].to(device)).half().cpu())
    return torch.cat(chunks)


def cached_features(
    model: CaptionModel, split: CaptionSplit, path: Path, cfg: Config, desc: str
) -> torch.Tensor:
    if path.exists():
        feats = torch.load(path, map_location="cpu")
        if feats.size(0) == len(split):
            get_logger().info(f"loaded cached features {path} {tuple(feats.shape)}")
            return feats
    d = cfg.data
    feats = extract_features(
        model, split.images, d.image_size, d.batch_size, d.num_workers, desc=desc
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, path)
    get_logger().info(f"cached features to {path} {tuple(feats.shape)}")
    return feats


# ------------------------------------------------------------------- trainer


class CaptionTrainer(BaseTrainer):
    monitor, mode = "val_ce", "min"

    def __init__(
        self,
        cfg,
        model: CaptionModel,
        train_loader,
        val_loader,
        vocab: CaptionVocab,
        tracker=None,
        device=None,
    ):
        self.vocab = vocab
        super().__init__(cfg, model, train_loader, val_loader, tracker, device)
        self.attention_reg = float(self.tcfg.get("attention_reg", 1.0))
        self._sample_batch: dict | None = None

    def build_optimizer(self):
        t = self.tcfg
        params = [p for p in self.model.decoder.parameters() if p.requires_grad]
        wd = float(t.get("weight_decay", 0.0))
        groups = [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": wd},
            {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
        ]
        name = str(t.get("optimizer", "adamw")).lower()
        if name == "adamw":
            return torch.optim.AdamW(groups, lr=float(t.lr))
        if name == "adam":
            return torch.optim.Adam(groups, lr=float(t.lr))
        raise ValueError(f"unknown optimizer '{name}' (adamw | adam)")

    def _forward(self, batch: dict):
        caps = batch["caption"]
        logits, alphas = self.model(
            caps, images=batch.get("image"), feats=batch.get("feats")
        )
        targets = caps[:, 1:]
        mask = targets != self.vocab.pad_idx
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=self.vocab.pad_idx,
        )
        # doubly stochastic attention: each region should get ~1 unit of attention
        # over the caption (padding steps excluded)
        att = (alphas.float() * mask.unsqueeze(-1)).sum(1)
        reg = ((1.0 - att) ** 2).mean()
        loss = ce + self.attention_reg * reg
        n_tok = int(mask.sum())
        acc = ((logits.argmax(-1) == targets) & mask).sum().item() / max(n_tok, 1)
        return (
            loss,
            {"loss": loss.item(), "ce": ce.item(), "att_reg": reg.item(), "acc": acc},
            n_tok,
        )

    def training_step(self, batch):
        return self._forward(batch)

    def validation_step(self, batch):
        if self._sample_batch is None:
            self._sample_batch = {
                k: v[:4] for k, v in batch.items() if torch.is_tensor(v)
            }
        _, stats, n = self._forward(batch)
        return stats, n

    def on_best(self) -> None:
        """log a few greedy captions from the first validation batch"""
        from src.decoding import generate

        b = self._sample_batch
        if not b:
            return
        res = generate(
            self.model,
            images=b.get("image"),
            feats=b.get("feats"),
            bos_idx=self.vocab.bos_idx,
            eos_idx=self.vocab.eos_idx,
            method="greedy",
            max_len=int(self.cfg.data.get("max_caption_len", 30)),
        )
        for r, ref in zip(res, b["caption"]):
            self.log.info(
                f"  pred: {self.vocab.decode(r['tokens'])}\n"
                f"           ref:  {self.vocab.decode(ref.tolist())}"
            )


def run_captioning(
    cfg: Config,
    data: dict[str, CaptionSplit] | None = None,
    tracker: Tracker | None = None,
) -> dict:
    set_seed(cfg.seed)
    d = cfg.data
    data = data or load_caption_data(
        d.get("cache_dir"),
        d.val_fraction,
        cfg.seed,
        d.get("processed_dir", "data/processed"),
    )
    train, val = data["train"], data["val"]

    vocab = CaptionVocab.build(
        [c for refs in train.captions for c in refs], int(d.get("min_word_freq", 3))
    )
    ckpt_dir = Path(cfg.train.checkpoint_dir)
    vocab.save(ckpt_dir / "vocab.json")
    get_logger().info(
        f"vocabulary: {len(vocab)} words (min_word_freq={d.get('min_word_freq', 3)})"
    )

    model = build_caption_model(cfg.model, len(vocab), vocab.pad_idx)
    per_img, max_len = (
        int(d.get("captions_per_image", 10)),
        int(d.get("max_caption_len", 30)),
    )

    if d.get("cache_features", False):
        root, tag = (
            Path(d.get("feature_cache_dir", "data/processed/caption_feats")),
            encoder_tag(cfg),
        )
        train_src = cached_features(
            model, train, root / f"{tag}_train.pt", cfg, "train features"
        )
        val_src = cached_features(
            model, val, root / f"{tag}_val.pt", cfg, "val features"
        )
        workers = 0  # features are already in memory; workers would only copy them
    else:
        tf = build_image_transform(d.image_size)
        train_src, val_src = (
            ImageDataset(train.images, tf),
            ImageDataset(val.images, tf),
        )
        workers = int(d.num_workers)

    collate = make_collate(vocab.pad_idx)
    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        CaptionPairs(train_src, train.captions, vocab, per_img, max_len),
        batch_size=int(d.batch_size),
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        collate_fn=collate,
        generator=g,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        CaptionPairs(val_src, val.captions, vocab, per_img, max_len),
        batch_size=int(d.batch_size),
        shuffle=False,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
    )

    own_tracker = tracker is None
    if own_tracker:
        tr = cfg.tracking
        tracker = make_tracker(
            tr.backend,
            tr.project,
            cfg.experiment,
            cfg.to_dict(),
            tr.get("tracking_uri"),
        )
    try:
        tracker.log_params(
            {
                "vocab_size": len(vocab),
                "train_pairs": len(train_loader.dataset),
                "val_pairs": len(val_loader.dataset),
            }
        )
        tracker.log_artifact(str(ckpt_dir / "vocab.json"))
        result = CaptionTrainer(
            cfg, model, train_loader, val_loader, vocab, tracker
        ).fit()
        result["vocab"] = str(ckpt_dir / "vocab.json")
        return result
    finally:
        if own_tracker:
            tracker.finish()


if __name__ == "__main__":
    # python -m src.training.caption_trainer   (offline smoke test, no download)
    import tempfile

    from PIL import Image

    rng = np.random.default_rng(0)
    colours = ["red", "blue", "green", "yellow"]

    def fake_split(n):
        imgs, caps = [], []
        for i in range(n):
            c = i % len(colours)
            arr = np.zeros((48, 64, 3), np.uint8)
            arr[..., c % 3] = 200
            arr += rng.integers(0, 40, arr.shape, dtype=np.uint8)
            imgs.append(Image.fromarray(arr))
            caps.append(
                [
                    f"a {colours[c]} bird with {colours[c]} wings.",
                    f"this bird is {colours[c]}.",
                ]
            )
        return CaptionSplit(imgs, caps)

    data = {"train": fake_split(32), "val": fake_split(8)}

    with tempfile.TemporaryDirectory() as tmp:

        def make_cfg(epochs, cache, resume=False):
            return Config(
                {
                    "experiment": "caption_smoke",
                    "seed": 0,
                    "data": {
                        "val_fraction": 0.15,
                        "image_size": 64,
                        "batch_size": 8,
                        "num_workers": 0,
                        "cache_features": cache,
                        "feature_cache_dir": f"{tmp}/feats",
                        "captions_per_image": 10,
                        "max_caption_len": 12,
                        "min_word_freq": 1,
                    },
                    "model": {
                        "encoder": {
                            "name": "scratch_resnet",
                            "pretrained": False,
                            "backbone_checkpoint": None,
                        },
                        "decoder": {
                            "embed_size": 16,
                            "hidden_size": 32,
                            "attention_dim": 16,
                            "dropout": 0.1,
                        },
                    },
                    "train": {
                        "epochs": epochs,
                        "optimizer": "adamw",
                        "lr": 3e-3,
                        "weight_decay": 0.0,
                        "attention_reg": 1.0,
                        "scheduler": "cosine",
                        "warmup_epochs": 0,
                        "amp": False,
                        "grad_clip": 5.0,
                        "early_stopping_patience": 0,
                        "resume": resume,
                        "checkpoint_dir": f"{tmp}/ckpt_{'c' if cache else 'i'}",
                    },
                    "tracking": {"backend": "none", "project": "smoke"},
                }
            )

        r = run_captioning(make_cfg(2, cache=False), data)
        assert r["epochs_run"] == 2
        r = run_captioning(make_cfg(3, cache=True), data)
        hist = r["history"]
        assert hist[-1]["train_ce"] < hist[0]["train_ce"], hist
        assert len(list(Path(tmp, "feats").glob("*.pt"))) == 2
        r = run_captioning(
            make_cfg(4, cache=True, resume=True), data
        )  # resumes at epoch 3
        assert r["epochs_run"] == 4, r["epochs_run"]
        ck = Path(tmp, "ckpt_c")
        for f in ("best.pt", "last.pt", "vocab.json", "config.yaml", "history.json"):
            assert (ck / f).exists(), f

        from src.config import load_config
        from src.decoding import generate
        from src.models.caption_decoder import load_caption_model

        vocab = CaptionVocab.load(ck / "vocab.json")
        model = load_caption_model(
            load_config(ck / "config.yaml"), ck / "best.pt", len(vocab), vocab.pad_idx
        )
        x = build_image_transform(64)(data["val"].images[0]).unsqueeze(0)
        for method in ("greedy", "beam"):
            out = generate(
                model,
                images=x,
                bos_idx=vocab.bos_idx,
                eos_idx=vocab.eos_idx,
                method=method,
                beam_size=3,
                max_len=12,
            )[0]
            assert out["alphas"].shape[0] == len(out["tokens"])
            print(f"{method:6s}: {vocab.decode(out['tokens'])!r}")
    print("ok")
