"""
Colorization trainer: shared encoder + U-Net decoder, L -> ab in Lab space.

    python -m src.cli train --task colorization --config configs/colorization.yaml
    python -m src.cli train --task colorization --config configs/colorization.yaml --set train.freeze_backbone_epochs=-1
    python -m src.training.color_trainer        # offline smoke test (random images, no download)

- Loss: L1 / smooth L1 on normalized ab (src/losses/color_loss.py).
- Encoder strategy (train.freeze_backbone_epochs):
      -1   frozen for the whole run
       0   fine-tuned from the start
       k   frozen for the first k epochs, then fine-tuned
  The encoder learning rate is train.lr * train.backbone_lr_mult.
- Logged per epoch: loss, mae_ab (normalized ab units) and, on val, psnr in RGB [0, 1]
  (a quick monitor only; the report metrics come from src/evaluation/color_metrics.py).
- Checkpoints: train.checkpoint_dir/{last,best}.pt every epoch, config.yaml beside them,
  backbone_best.pt (encoder only, for the encoder-reuse experiments), history.json.
  Best = lowest val_loss. Set train.resume=true to continue from last.pt.
- Tracking: MLflow through the shared Tracker (tracking.*).
"""
from __future__ import annotations
from typing import Optional
import torch

from src.config import Config
from src.data.colorization_dataset import build_color_datasets, lab_norm_to_rgb
from src.data.cub_dataset import CUBData, load_cub, make_loader
from src.losses.color_loss import build_color_loss
from src.models.colorizer import Colorizer, build_colorizer
from src.training.base_trainer import BaseTrainer
from src.utils.checkpoint import save_backbone
from src.utils.logging import Tracker, make_tracker
from src.utils.seed import set_seed


def batch_psnr(pred_rgb: torch.Tensor, true_rgb: torch.Tensor) -> torch.Tensor:
    """mean over images of PSNR in RGB [0, 1]"""
    mse = ((pred_rgb - true_rgb) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).mean()


class ColorizationTrainer(BaseTrainer):
    monitor, mode = "val_loss", "min"

    def __init__(self, cfg, model: Colorizer, train_loader, val_loader, tracker=None, device=None):
        super().__init__(cfg, model, train_loader, val_loader, tracker, device)
        self.criterion = build_color_loss(cfg.get("loss", Config({})))

    def build_optimizer(self):
        t = self.tcfg
        lr, wd = float(t.lr), float(t.weight_decay)
        mult = float(t.get("backbone_lr_mult", 1.0))
        decoder = torch.nn.ModuleList(self.model.decoder_modules)
        groups = []
        for module, group_lr in ((self.model.encoder, lr * mult), (decoder, lr)):
            decay = [p for p in module.parameters() if p.ndim > 1]
            no_decay = [p for p in module.parameters() if p.ndim <= 1]
            groups.append({"params": decay, "lr": group_lr, "weight_decay": wd})
            groups.append({"params": no_decay, "lr": group_lr, "weight_decay": 0.0})
        name = str(t.get("optimizer", "adamw")).lower()
        if name == "adamw":
            return torch.optim.AdamW(groups)
        if name == "adam":
            return torch.optim.Adam(groups)
        raise ValueError(f"unknown optimizer '{name}' (adamw | adam)")

    def on_epoch_start(self, epoch: int) -> None:
        k = int(self.tcfg.get("freeze_backbone_epochs", 0))
        enc = self.model.encoder
        if k < 0 or epoch < k:
            if not enc._frozen:
                enc.freeze()
        elif enc._frozen:
            enc.unfreeze()
            self.log.info(f"epoch {epoch + 1}: encoder unfrozen")

    def training_step(self, batch):
        L, ab = batch["L"], batch["ab"]
        pred = self.model(L)
        loss = self.criterion(pred, ab)
        mae = (pred.float() - ab).abs().mean().item()
        return loss, {"loss": loss.item(), "mae_ab": mae}, L.size(0)

    def validation_step(self, batch):
        L, ab = batch["L"], batch["ab"]
        pred = self.model(L).float()
        loss = self.criterion(pred, ab).item()
        psnr = batch_psnr(lab_norm_to_rgb(L, pred), lab_norm_to_rgb(L, ab)).item()
        return {"loss": loss, "mae_ab": (pred - ab).abs().mean().item(), "psnr": psnr}, L.size(0)

    def on_best(self) -> None:
        save_backbone(self.ckpt_dir / "backbone_best.pt", self.model.encoder,
                      self.cfg.model.encoder.name, extra={"val_loss": self.best, "task": "colorization"})


def run_colorization(cfg: Config, data: Optional[CUBData] = None,
                     tracker: Optional[Tracker] = None) -> dict:
    set_seed(cfg.seed, bool(cfg.get("deterministic", False)))
    d = cfg.data
    data = data or load_cub(d.cache_dir, d.val_fraction, cfg.seed)
    ds = build_color_datasets(data, d)
    train_loader = make_loader(ds["train"], d.batch_size, shuffle=True,
                               num_workers=d.num_workers, drop_last=True, seed=cfg.seed)
    val_loader = make_loader(ds["val"], d.batch_size, shuffle=False, num_workers=d.num_workers)

    model = build_colorizer(cfg.model)
    own_tracker = tracker is None
    if own_tracker:
        tr = cfg.tracking
        tracker = make_tracker(tr.backend, tr.project, cfg.experiment, cfg.to_dict(),
                               tr.get("tracking_uri"))
    try:
        return ColorizationTrainer(cfg, model, train_loader, val_loader, tracker).fit()
    finally:
        if own_tracker:
            tracker.finish()


if __name__ == "__main__":
    # python -m src.training.color_trainer
    import tempfile
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from src.config import load_config

    rng = np.random.default_rng(0)
    imgs = []
    for _ in range(24):          # smooth random color blobs, so there is something to learn
        base = rng.random((4, 4, 3))
        imgs.append(Image.fromarray((base * 255).astype("uint8")).resize((80, 72), Image.BILINEAR))
    fake = CUBData(train_hf=imgs, test_hf=None, train_labels=np.zeros(24, dtype=int),
                   test_labels=np.zeros(0, dtype=int), train_idx=np.arange(16),
                   val_idx=np.arange(16, 24), class_names=["fake"])

    with tempfile.TemporaryDirectory() as tmp:
        def make_cfg(epochs, resume, freeze):
            return load_config("configs/colorization.yaml", [
                "model.encoder.name=scratch_resnet", "model.encoder.pretrained=false",
                "data.image_size=64", "data.batch_size=8", "data.num_workers=0",
                f"train.epochs={epochs}", f"train.resume={str(resume).lower()}",
                f"train.freeze_backbone_epochs={freeze}", "train.amp=false",
                "train.warmup_epochs=0", f"train.checkpoint_dir={tmp}", "tracking.backend=none"])

        r = run_colorization(make_cfg(2, False, 0), data=fake)
        assert r["epochs_run"] == 2, r
        r = run_colorization(make_cfg(3, True, 0), data=fake)
        assert r["epochs_run"] == 3, r["epochs_run"]
        for f in ("last.pt", "best.pt", "backbone_best.pt", "history.json", "config.yaml"):
            assert (Path(tmp) / f).exists(), f
        assert "val_psnr" in r["history"][-1]

        from src.models.colorizer import load_colorizer
        m = load_colorizer(load_config(Path(tmp) / "config.yaml"), Path(tmp) / "best.pt")
        assert m.colorize(torch.rand(1, 1, 64, 64)).shape == (1, 3, 64, 64)

        cfg = make_cfg(2, False, -1)
        model = build_colorizer(cfg.model)
        ds = build_color_datasets(fake, cfg.data)
        ld = make_loader(ds["train"], 8, True, 0)
        t = ColorizationTrainer(cfg, model, ld, ld)
        t.on_epoch_start(0); t.on_epoch_start(5)
        assert not any(p.requires_grad for p in t.model.encoder.parameters())
        cfg2 = make_cfg(2, False, 1)
        t2 = ColorizationTrainer(cfg2, build_colorizer(cfg2.model), ld, ld)
        t2.on_epoch_start(0)
        assert not any(p.requires_grad for p in t2.model.encoder.parameters())
        t2.on_epoch_start(1)
        assert all(p.requires_grad for p in t2.model.encoder.parameters())
    print("ok")
