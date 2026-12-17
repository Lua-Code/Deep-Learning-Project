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

Data comes from the shared src/data modules: `load_cub` (same stratified train/val
split as classification), `extract_captions` (or data/processed/captions_train.json
from `prepare-data`), `Vocabulary`, `CaptionDataset` and `caption_collate`.
The vocabulary is built from the training captions only and saved as
checkpoint_dir/vocab.json, which `load_captioner` reads.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import Config
from src.data.caption_dataset import CaptionDataset
from src.data.caption_utils import extract_captions, load_captions
from src.data.collate import caption_collate
from src.data.cub_dataset import CUBData, CUBDataset, load_cub
from src.data.transforms import build_eval_transform
from src.data.vocab import Vocabulary
from src.models.caption_decoder import CaptionModel, build_caption_model
from src.training.base_trainer import BaseTrainer
from src.utils.logging import Tracker, get_logger, make_tracker
from src.utils.seed import make_generator, seed_worker, set_seed

# ---------------------------------------------------------------------- data


def load_train_captions(data: CUBData, processed_dir: str | None) -> list[list[str]]:
    """Cleaned captions per row of data.train_hf; reuses prepare-data's file when present."""
    cached = Path(processed_dir) / "captions_train.json" if processed_dir else None
    if cached is not None and cached.exists():
        captions = load_captions(cached)
        if len(captions) == len(data.train_hf):
            return captions
    return extract_captions(data.train_hf)


def make_collate(pad_id: int, key: str):
    """Ahmed's caption_collate, returned as the dict BaseTrainer expects.
    key: "feats" for cached features, "image" for images."""

    def collate(batch) -> dict:
        images, captions, lengths, mask = caption_collate(batch, pad_id)
        return {key: images, "caption": captions, "length": lengths, "mask": mask}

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
    dataset: CUBDataset,
    batch_size: int = 64,
    num_workers: int = 2,
    device: str | None = None,
    desc: str = "features",
) -> torch.Tensor:
    """run the frozen encoder once over `dataset` -> float16 tensor (n, N, E)"""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.encoder.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    chunks = []
    for batch in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            chunks.append(model.encode(batch["image"].to(device)).half().cpu())
    return torch.cat(chunks)


def cached_features(
    model: CaptionModel, data: CUBData, indices: np.ndarray, path: Path, cfg: Config, desc: str
) -> torch.Tensor:
    """features for data.train_hf rows `indices` (in that order), cached at `path`"""
    if path.exists():
        feats = torch.load(path, map_location="cpu")
        if feats.size(0) == len(indices):
            get_logger().info(f"loaded cached features {path} {tuple(feats.shape)}")
            return feats
    d = cfg.data
    dataset = CUBDataset(data.train_hf, data.train_labels, indices, build_eval_transform(d.image_size))
    feats = extract_features(model, dataset, d.batch_size, d.num_workers, desc=desc)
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
        vocab: Vocabulary,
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
        mask = targets != self.vocab.pad_id
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=self.vocab.pad_id,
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
            bos_idx=self.vocab.sos_id,
            eos_idx=self.vocab.eos_id,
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
    data: CUBData | None = None,
    captions: list[list[str]] | None = None,
    tracker: Tracker | None = None,
) -> dict:
    """data: from load_cub (loaded from the config when None);
    captions: cleaned captions per row of data.train_hf (extracted when None)."""
    set_seed(cfg.seed, bool(cfg.get("deterministic", False)))
    d = cfg.data
    if data is None:
        data = load_cub(d.get("cache_dir"), d.val_fraction, cfg.seed)
    if captions is None:
        captions = load_train_captions(data, d.get("processed_dir", "data/processed"))

    min_freq = int(d.get("min_word_freq", 3))
    vocab = Vocabulary.build([c for i in data.train_idx for c in captions[int(i)]], min_freq)
    ckpt_dir = Path(cfg.train.checkpoint_dir)
    vocab.save(ckpt_dir / "vocab.json")
    get_logger().info(f"vocabulary: {len(vocab)} words (min_word_freq={min_freq})")

    model = build_caption_model(cfg.model, len(vocab), vocab.pad_id)
    per_img, max_len = (
        int(d.get("captions_per_image", 10)),
        int(d.get("max_caption_len", 30)),
    )

    if d.get("cache_features", False):
        root, tag = (
            Path(d.get("feature_cache_dir", "data/processed/caption_feats")),
            encoder_tag(cfg),
        )
        train_feats = cached_features(
            model, data, data.train_idx, root / f"{tag}_train.pt", cfg, "train features"
        )
        val_feats = cached_features(
            model, data, data.val_idx, root / f"{tag}_val.pt", cfg, "val features"
        )
        transform, key = None, "feats"
        workers = 0  # features are already in memory; workers would only copy them
    else:
        train_feats = val_feats = None
        transform, key = build_eval_transform(d.image_size), "image"
        workers = int(d.num_workers)

    def pairs(indices, feats):
        return CaptionDataset(data.train_hf, indices, captions, vocab, transform,
                              max_len, per_img, features=feats)

    collate = make_collate(vocab.pad_id, key)
    g = make_generator(cfg.seed)
    train_loader = DataLoader(
        pairs(data.train_idx, train_feats),
        batch_size=int(d.batch_size),
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        collate_fn=collate,
        generator=g,
        worker_init_fn=seed_worker,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        pairs(data.val_idx, val_feats),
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

    from datasets import Dataset, Features, Value
    from datasets import Image as HFImage
    from PIL import Image

    rng = np.random.default_rng(0)
    colours = ["red", "blue", "green", "yellow"]

    def fake_hf(n):
        """a tiny Hugging Face split shaped like CUB: image, description, label"""
        imgs, descs, labels = [], [], []
        for i in range(n):
            c = i % len(colours)
            arr = np.zeros((48, 64, 3), np.uint8)
            arr[..., c % 3] = 200
            arr += rng.integers(0, 40, arr.shape, dtype=np.uint8)
            imgs.append(Image.fromarray(arr))
            descs.append(f"A {colours[c]} bird with {colours[c]} wings.\nThis bird is {colours[c]}.")
            labels.append(c)
        feats = Features({"image": HFImage(), "description": Value("string"), "label": Value("int64")})
        return Dataset.from_dict({"image": imgs, "description": descs, "label": labels}, features=feats)

    hf = fake_hf(40)
    labels = np.asarray(hf["label"])
    data = CUBData(hf, hf, labels, labels, np.arange(32), np.arange(32, 40), colours)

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
                        "processed_dir": None,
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
        from src.models.caption_decoder import load_captioner

        model = load_captioner(load_config(ck / "config.yaml"), ck / "best.pt")
        vocab = Vocabulary.load(ck / "vocab.json")
        assert model.itos == vocab.itos
        x = build_eval_transform(64)(hf[32]["image"]).unsqueeze(0)
        for beam in (1, 3):
            caps, attn = model.generate(x, beam_size=beam)
            assert attn[0].shape[0] == len(caps[0].split())
            print(f"beam {beam}: {caps[0]!r}")
    print("ok")
