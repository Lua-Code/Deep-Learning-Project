# Colorization module (Jana Tamer)

Grayscale bird photo in, color photo out. The model sees only the Lab lightness
channel L and predicts the two color channels a and b.

## Files

| File | What it does |
|---|---|
| `src/data/colorization_dataset.py` | Wraps the shared `load_cub` data (`src/data/cub_dataset.py`), so it uses the same stratified train/val split as classification and captioning. Crop, flip and mild jitter on the color image, then RGB to Lab. Also `rgb_to_lab`, `lab_to_rgb`, `lab_norm_to_rgb` and `l_to_encoder_input` |
| `src/models/colorizer.py` | U-Net decoder on the shared encoder, with skips from strides 4, 8 and 16. `build_colorizer`, `load_colorizer`, `Colorizer.colorize` |
| `src/losses/color_loss.py` | L1 or smooth L1 on normalized ab |
| `src/training/color_trainer.py` | `ColorizationTrainer` (a `BaseTrainer`) and `run_colorization` |
| `configs/colorization.yaml` | default run (pretrained ResNet-50, frozen for 3 epochs, then fine-tuned) |

## Inputs and outputs

- Dataset item: `{"L": (1, H, W) in [0, 1], "ab": (2, H, W) about [-1, 1], "index": row}`, where `row` is the source row in the Hugging Face split.
  L is Lab L / 100 and ab is Lab ab / 110.
- `Colorizer(L)` returns ab in [-1, 1] (tanh). Inside, L is copied to 3 channels and
  normalized with the ImageNet mean and std, which is what the encoder was trained with.
  Callers only pass L.
- For metrics and figures, `lab_norm_to_rgb(L, ab)` gives RGB in [0, 1]. Use the
  input L with the predicted ab.
- Checkpoints go to `checkpoints/colorization/`: `best.pt` (lowest val_loss), `last.pt`
  (every epoch), `config.yaml`, `backbone_best.pt` (encoder only) and `history.json`.
- MLflow logs train/val `loss` and `mae_ab`, plus `val_psnr` (RGB).

## Commands

```bash
python -m src.cli train --task colorization --config configs/colorization.yaml

# encoder strategies (train.freeze_backbone_epochs): -1 frozen, 0 fine-tuned from the start, k frozen for k epochs
python -m src.cli train --task colorization --config configs/colorization.yaml --set train.freeze_backbone_epochs=-1 experiment=color_frozen train.checkpoint_dir=checkpoints/colorization_frozen
python -m src.cli train --task colorization --config configs/colorization.yaml --set model.encoder.name=scratch_resnet model.encoder.pretrained=false

# start from the classification-tuned encoder
python -m src.cli train --task colorization --config configs/colorization.yaml --set model.encoder.backbone_checkpoint=checkpoints/cls_transfer_resnet50/backbone_best.pt

# resume after a Colab timeout
python -m src.cli train --task colorization --config configs/colorization.yaml --set train.resume=true

# offline self-tests (no download)
python -m src.data.colorization_dataset
python -m src.models.colorizer
python -m src.losses.color_loss
python -m src.training.color_trainer
```

Loading a trained model, for eval and predict:

```python
from src.config import load_config
from src.models.colorizer import load_colorizer
cfg = load_config("checkpoints/colorization/config.yaml")
model = load_colorizer(cfg, "checkpoints/colorization/best.pt", device="cuda")
rgb = model.colorize(L.cuda())        # (B, 3, H, W) in [0, 1]
```
