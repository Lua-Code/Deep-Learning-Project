# From Pixels to Language

**CSE 485 / CSE 488: Deep Learning, Final Project**
Ain Shams University, Faculty of Engineering
Instructors: Dr. Mahmoud Khalil, Eng. Seif Yasser

An end-to-end multimodal deep learning system on the CUB-200-2011 bird dataset. One shared CNN encoder powers three tasks:

1. **Classification:** identify the bird species (200 classes).
2. **Colorization:** turn a grayscale bird photo into a color image.
3. **Captioning:** generate a natural-language description of a bird photo.

| Milestone | Scope | Status |
|---|---|---|
| 1 (1 Nov) | EDA, classification, encoder training, tuning, Grad-CAM | Done |
| 2 (18 Dec) | Colorization and captioning | Done |

---

## Table of contents

1. [Team](#1-team)
2. [Project overview](#2-project-overview)
3. [Dataset](#3-dataset)
4. [Repository structure](#4-repository-structure)
5. [Environment setup](#5-environment-setup)
6. [Data preparation](#6-data-preparation)
7. [Usage (CLI)](#7-usage-cli)
8. [Configuration files](#8-configuration-files)
9. [Experiment tracking](#9-experiment-tracking)
10. [Hyperparameter tuning](#10-hyperparameter-tuning)
11. [Explainability (Grad-CAM)](#11-explainability-grad-cam)
12. [Evaluation metrics](#12-evaluation-metrics)
13. [Results](#13-results)
14. [Trained models](#14-trained-models)
15. [Reproducibility](#15-reproducibility)



---

## 1. Team

**Team number:** 17

| Member | ID |
|---| ---|
| Kevin David | 23P0160
| Mahmoud Hassan | 23P0104
| Jana Tamer | 23P0173
| Ahmed Meligy | 23P0112
| Madonna Emad | 23P0325
| Jana Mohammed | 2301032


---

## 2. Project overview

### 2.1 Pipeline

```
                        ┌─────────────────────────┐
  CUB images ──► EDA ──►│  Shared CNN encoder     │
  (+ captions)          │  (scratch or pretrained)│
                        └───────┬───────┬─────────┘
                                │       │        │
                   Classifier   │   U-Net decoder│   Caption decoder
                   (200 species)│   (colorization)   (LSTM + attention)
```

### 2.2 Tasks

**Task 1: Classification and encoder training.**
- A ResNet-style CNN trained **from scratch** as the baseline.
- **Transfer learning** with an ImageNet-pretrained ResNet-50: the backbone is frozen for the first 3 epochs (head only), then fine-tuned. The baseline uses 0.1× the head learning rate for the backbone; the tuned final model uses the full rate.
- Hyperparameter tuning with **grid search and random search**, compared, and both models retrained with the best parameters found.
- Grad-CAM explanations for correct and wrong predictions.

**Task 2: Colorization.**
- The Task 1 encoder (the tuned ResNet-50 fine-tuned on CUB, loaded from `checkpoints/cls_transfer_tuned/backbone_best.pt`) is the contracting path of a U-Net.
- Works in **LAB color space**: the model receives L (lightness) and predicts the a and b channels.
- Loss: smooth L1 on the normalized ab channels (β = 0.1). Metrics: PSNR, MAE, SSIM.

**Task 3: Captioning.**
- The same Task 1 encoder is **frozen**. Its 7×7 spatial feature map feeds an LSTM decoder with soft (additive) attention, trained with teacher forcing and a doubly stochastic attention penalty.
- Decoding: greedy and beam search. Metrics: BLEU-1..4, ROUGE-L.

### 2.3 Key design decisions

- **One encoder interface.** Every encoder returns multi-scale feature maps, so classifier, colorizer and captioner accept any encoder. Swapping scratch for pretrained is a config change.
- **One encoder shared by all three tasks.** Classification training saves the encoder alone as `backbone_best.pt`. Colorization and captioning load it through `model.encoder.backbone_checkpoint`, so what the encoder learned about birds in Task 1 carries into Tasks 2 and 3. Only the encoder is reused; the classifier head is not.
- **Lazy image loading.** Images are decoded on demand and augmented on the fly. Nothing is pre-resized or stored, so the aspect ratio is preserved and augmentation stays random.
- **Stratified validation split** from the official train set. The official test set is never used for tuning.
- **Shared trainer base class.** Mixed precision, logging, checkpointing and resume live in one place; each task only defines its step and validation logic.

---

## 3. Dataset

**Caltech-UCSD Birds-200-2011 (CUB-200-2011)** with captions (Reed et al., 2016).

| Property | Value |
|---|---|
| Species | 200 |
| Total images | 11,788 (about 1.1 GB) |
| Train / test split | 5,994 / 5,794 |
| Captions per image | 10 (human-written) |
| Source | Hugging Face: `Multimodal-Fatima/CUB_train`, `Multimodal-Fatima/CUB_test` |
| Homepage | https://www.vision.caltech.edu/datasets/cub_200_2011/ |

Fields: `image`, `label`, `description`, `file_name`, `id`.

**Splits used in this project**

| Split | Source | Use |
|---|---|---|
| Train | official train, stratified | training |
| Validation | official train, stratified (default 15%, seed 42) | tuning, early stopping, model selection |
| Test | official test | final reporting only |

**Colorization data.** The dataset has no gray/color pairs; they are built on the fly. The original image is the target and its lightness channel is the input.

**Captions.** The `description` string is split into ten captions and cleaned: Unicode folded to ASCII, lowercased, apostrophes dropped, every other non-alphanumeric character replaced by a space, and whitespace collapsed. Captions are capped at 30 words when encoded, and words seen fewer than 3 times in the training captions map to `<unk>`. See `src/data/caption_utils.py` and `src/data/vocab.py`.

The dataset downloads automatically on first use. It is **not** stored in this repository.

---

## 4. Repository structure

```
Deep-Learning-Project/
├── README.md
├── requirements.txt
├── configs/
│   ├── base.yaml               # shared defaults (seed, split, data, tracking); other configs inherit it
│   ├── cls_scratch.yaml        # scratch CNN classification run
│   ├── cls_transfer.yaml       # pretrained ResNet-50 classification run (baseline)
│   ├── cls_transfer_tuned.yaml # same with the best tuned parameters (final classifier, shared encoder)
│   ├── colorization.yaml
│   ├── caption.yaml
│   └── tuning/
│       ├── cls_search.yaml           # grid / random search spaces (scratch CNN)
│       └── cls_transfer_search.yaml  # grid / random search spaces (transfer ResNet-50)
├── data/                       # gitignored
│   └── processed/              # cleaned captions, vocab, split indices, cached caption features
├── notebooks/                  # analysis only (not part of the pipeline)
│   ├── caption_analysis.ipynb
│   └── colorization_analysis.ipynb
├── src/
│   ├── cli.py                  # command line entry point
│   ├── config.py               # YAML loading, base-config inheritance, --set overrides
│   ├── decoding.py             # greedy and beam search
│   ├── data/
│   │   ├── cub_dataset.py      # loading, label mapping, stratified split, Dataset, DataLoader
│   │   ├── transforms.py       # train / eval transforms, denormalize
│   │   ├── eda.py              # exploratory data analysis
│   │   ├── colorization_dataset.py  # RGB <-> Lab, L/ab dataset
│   │   ├── caption_utils.py    # caption splitting and cleaning
│   │   ├── vocab.py            # vocabulary with special tokens
│   │   ├── caption_dataset.py  # (image, caption, length) pairs
│   │   ├── collate.py          # padding and masks
│   │   └── caption_stats.py    # corpus statistics for the report
│   ├── models/
│   │   ├── encoders/           # base.py, scratch_cnn.py, pretrained.py, registry.py
│   │   ├── classifier.py
│   │   ├── colorizer.py        # U-Net decoder on the encoder
│   │   ├── attention.py        # additive soft attention
│   │   └── caption_decoder.py  # attention LSTM decoder
│   ├── losses/color_loss.py    # L1 / smooth L1 on ab
│   ├── training/
│   │   ├── base_trainer.py
│   │   ├── cls_trainer.py
│   │   ├── color_trainer.py
│   │   ├── caption_trainer.py
│   │   └── tuning.py           # grid + random search
│   ├── evaluation/
│   │   ├── cls_metrics.py
│   │   ├── color_metrics.py    # PSNR, MAE, SSIM
│   │   ├── color_eval.py       # eval --task colorization
│   │   ├── caption_metrics.py  # BLEU-1..4, ROUGE-L
│   │   ├── caption_eval.py     # eval --task caption
│   │   └── benchmark.py        # zero-shot CLIP / BLIP / Zhang et al. colorizer baselines
│   ├── visualization/
│   │   ├── plots.py
│   │   ├── gradcam.py
│   │   ├── color_visualize.py
│   │   ├── attention_visualize.py
│   │   └── report_figures.py   # `figures` command: curves, confusion, metric and tuning plots
│   └── utils/                  # seed.py, checkpoint.py, logging.py
├── tests/                      # shape and smoke tests (no dataset or GPU needed)
├── results/                    # metrics written by eval and benchmark
│   ├── cub_encoder/            # final models (Task 1 encoder): caption, finetuned/, frozen/
│   └── ...                     # ImageNet-encoder baselines: caption.json, finetuned/, frozen/; benchmark_*.json
├── outputs/                    # gitignored: figures and logs (eda, eval, gradcam, tuning, attention, figures)
└── checkpoints/                # gitignored; download from the Drive link below
```

Notebooks are used only for analysis. All training and evaluation runs through the CLI.

---

## 5. Environment setup

Requirements: Python 3.10+ (developed on 3.13), an NVIDIA GPU is recommended (a free Colab/Kaggle T4 is enough). About 3 GB free disk for the dataset cache.

### 5.1 Local machine

```bash
git clone https://github.com/Lua-Code/Deep-Learning-Project
cd Deep-Learning-Project

# create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows CMD:         .venv\Scripts\activate.bat
# macOS / Linux:       source .venv/bin/activate

python -m pip install --upgrade pip
```

For an NVIDIA GPU, install the matching PyTorch build first from https://pytorch.org/get-started/locally/, then:

```bash
pip install -r requirements.txt
```

Without a GPU you can install everything from `requirements.txt` directly; training will be slow.

If PowerShell blocks the activation script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 5.2 Google Colab

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
!git clone https://github.com/Lua-Code/Deep-Learning-Project
%cd Deep-Learning-Project
!pip install -r requirements.txt   # torch and torchvision are preinstalled
```

Point the dataset cache at Drive so it downloads only once (see section 6) and save checkpoints under your Drive folder, because the Colab disk is wiped when the session ends.

### 5.3 Kaggle

Enable **Internet** and select a **T4 GPU** in the notebook settings, then clone and install as above. Write outputs to `/kaggle/working`.

### 5.4 Main dependencies

| Purpose | Package |
|---|---|
| Deep learning | `torch`, `torchvision`, `timm` |
| Data | `datasets`, `pillow`, `numpy`, `pandas`, `scikit-learn` |
| Visualization | `matplotlib` |
| Tracking | `mlflow` (`wandb` also supported via `tracking.backend`) |
| Metrics | `scikit-image` (SSIM), `nltk` (BLEU), ROUGE-L implemented in-repo |
| Explainability | in-repo Grad-CAM (`src/visualization/gradcam.py`) |
| Benchmarks | `transformers` (BLIP, CLIP) |
| Config, utilities, tests | `pyyaml`, `tqdm`, `pytest` |

`requirements.txt` lists only these direct dependencies, pinned to the versions the results were produced with. `wandb` (alternative tracker) and `ipykernel` (to run the notebooks) are listed there as optional, commented out.

---

## 6. Data preparation

The dataset is fetched from Hugging Face on first use. To control where it is cached:

```bash
# Linux / macOS
export HF_HOME=/path/to/cache
# Windows PowerShell
$env:HF_HOME = "D:\hf_cache"
```

Build the processed files (cleaned captions and split indices) in `data/processed/`:

```bash
python -m src.cli prepare-data [--cache-dir DIR] [--out-dir data/processed] [--val-fraction 0.15] [--seed 42]
```

Quick data check (prints class, split and sample information):

```bash
python -m src.data.cub_dataset
```

Run the exploratory analysis (class distribution, image sizes, caption statistics and typos, duplicate/corrupt checks). The statistics are written to `outputs/eda/` (`summary.json`, `class_distribution.csv`, `image_scan.csv`):

```bash
python -m src.data.eda [--cache-dir DIR] [--out-dir outputs/eda] [--full-decode]
```

Then draw the EDA figures (class distribution, image sizes, caption lengths, top words, sample images, augmentation examples) into `outputs/figures/`. This reads `outputs/eda/image_scan.csv`, so run it after the command above:

```bash
python -m src.visualization.plots [--cache-dir DIR] [--eda-dir outputs/eda] [--out-dir outputs/figures]
```

---

## 7. Usage (CLI)

All tasks are run through `src/cli.py`:

```bash
python -m src.cli <command> --task <task> [options]
```

| Command | Purpose | Tasks implemented |
|---|---|---|
| `prepare-data` | cache cleaned captions and split indices (no `--task`) | - |
| `train` | train a model from a config | classification, colorization, caption |
| `eval` | metrics on val or test | classification, colorization, caption |
| `predict` | run one image through a model | classification, colorization, caption, `all` |
| `gradcam` | Grad-CAM on correct and wrong predictions | classification |
| `tune` | grid + random hyperparameter search, compared | classification |
| `benchmark` | zero-shot open-source baselines (CLIP, BLIP, Zhang et al. colorizers) on our test split and metrics | classification, colorization, caption |
| `figures` | report figures from saved runs: training curves, confusion matrices, test metrics, tuning (no `--task`) | - |

Tasks: `classification`, `colorization`, `caption`. Run `python -m src.cli <command> --help` for every option.

Any config value can be overridden from the command line with `--set KEY=VALUE` (`train` and `tune`), for example `--set train.lr=0.0003 data.batch_size=64`.

### 7.1 Classification

Train the scratch CNN or the transfer model (pretrained ResNet-50), each as a baseline and with its tuned parameters:

```bash
# baselines
python -m src.cli train --task classification --config configs/cls_scratch.yaml
python -m src.cli train --task classification --config configs/cls_transfer.yaml
# tuned (cls_transfer_tuned is the final classifier and the encoder for Tasks 2 and 3)
python -m src.cli train --task classification --config configs/cls_transfer_tuned.yaml
python -m src.cli train --task classification --config configs/cls_scratch.yaml --set train.lr=0.003 train.weight_decay=0.001 "data.aug.crop_scale=[0.35,1.0]" experiment=cls_scratch_tuned train.checkpoint_dir=checkpoints/cls_scratch_tuned
```

Resume an interrupted run. This continues from `last.pt` in the config's `train.checkpoint_dir`:

```bash
python -m src.cli train --task classification --config configs/cls_transfer.yaml --set train.resume=true
```

Evaluate on the test set (or `--split val`). The config defaults to the `config.yaml` saved next to the checkpoint. Results go to `outputs/eval/<experiment>_<split>/` unless `--out-dir` is given:

```bash
python -m src.cli eval --task classification --checkpoint checkpoints/cls_transfer_tuned/best.pt --split test
```

Predict a single image. This prints the top-k species with probabilities, and `--cam` also saves a Grad-CAM overlay:

```bash
python -m src.cli predict --task classification --checkpoint checkpoints/cls_transfer_tuned/best.pt --image path/to/bird.jpg [--topk 5] [--cam outputs/cam.png]
```

### 7.2 Hyperparameter tuning

`--model` chooses which classifier to tune. Each model has its own search space and output folder:

```bash
python -m src.cli tune --task classification --model scratch    # default; configs/tuning/cls_search.yaml -> outputs/tuning/scratch/
python -m src.cli tune --task classification --model transfer   # configs/tuning/cls_transfer_search.yaml -> outputs/tuning/transfer/
```

Both grid and random search run by default. Pass `--methods grid` or `--methods random` to run only one. Other options are `--search FILE` (a custom search space), `--out-dir DIR` and `--set KEY=VALUE`. A rerun skips trials already saved in the output folder, so an interrupted search picks up where it stopped. When it finishes, the command prints the `train` command that retrains with the best parameters.

### 7.3 Grad-CAM

Saves `gradcam_correct.png` and `gradcam_wrong.png` to `outputs/gradcam/<experiment>_<split>/` unless `--out-dir` is given:

```bash
python -m src.cli gradcam --task classification --checkpoint checkpoints/cls_scratch/best.pt [--split test] [--n 8] [--seed 0] [--out-dir DIR]
```

### 7.4 Colorization (Milestone 2)

The colorization model receives the lightness channel (L) and predicts the chrominance channels (ab). The predicted channels are combined with L and converted to RGB for evaluation.

The encoder is loaded from `checkpoints/cls_transfer_tuned/backbone_best.pt` (`model.encoder.backbone_checkpoint` in `configs/colorization.yaml`), so train the tuned transfer classifier first or download that file from the Drive link (section 14).

**Training**

```bash
# encoder frozen for 3 epochs, then fine-tuned (final model)
python -m src.cli train --task colorization --config configs/colorization.yaml
# encoder frozen for the whole run (comparison)
python -m src.cli train --task colorization --config configs/colorization.yaml --set train.freeze_backbone_epochs=-1 train.checkpoint_dir=checkpoints/colorization_frozen experiment=colorization_frozen
```

**Evaluation**

```bash
python -m src.cli eval --task colorization --checkpoint checkpoints/colorization/best.pt --split test --out-dir results/cub_encoder/finetuned
python -m src.cli eval --task colorization --checkpoint checkpoints/colorization_frozen/best.pt --split test --out-dir results/cub_encoder/frozen
```

Evaluation produces:

- `results/colorization.json`: aggregate PSNR, MAE and SSIM.
- `results/colorization_per_image.json`: per-image metrics plus `pred_chroma` / `true_chroma` (mean ab saturation), used to spot washed-out outputs.
- `outputs/colorization/<experiment>_<split>_grid.png` (first batch) and `..._worst_grid.png` (6 worst images by MAE): grayscale, predicted and ground-truth columns. With `--out-dir DIR`, results go to `DIR/` and figures to `DIR/figures/`.

Metrics and visualization artifacts are logged to the configured experiment tracker.

Each checkpoint is evaluated into its own folder, as in the commands above, and the analysis notebook reads both `results/cub_encoder/finetuned` and `results/cub_encoder/frozen`. The ImageNet-encoder baselines (section 13.3) are in `results/finetuned` and `results/frozen`.

**Metric conventions**

- Metrics compare predicted and reference RGB in `[0, 1]`, after combining the input L with the predicted (or true) ab channels.
- MAE, PSNR and SSIM are computed per image and then averaged (not one metric over the stitched batch).
- MSE is floored at `1e-10`, so PSNR is capped at 100 dB for a pixel-perfect image instead of being infinite.
- The grayscale column is L with neutral `ab = 0`, passed through the same Lab-to-RGB conversion as the predictions.
- Report only held-out test scores, and label which checkpoint (frozen or fine-tuned encoder) they come from.

**Automated testing**

```bash
python -m pip install -r requirements.txt   # includes pytest
python -m pytest tests/test_metrics.py tests/test_datasets.py tests/test_models.py tests/test_color_eval.py -v
```

The automated tests do not require trained checkpoints.

**Analysis**

The notebook `notebooks/colorization_analysis.ipynb` analyzes metric distributions, failure-case candidates and frozen versus fine-tuned encoder performance.

### 7.5 Captioning (Milestone 2)

The frozen encoder is loaded from `checkpoints/cls_transfer_tuned/backbone_best.pt` (`model.encoder.backbone_checkpoint` in `configs/caption.yaml`). Training runs it once over all images and caches the features in `data/processed/caption_feats/`; the cache file name includes a hash of the backbone checkpoint, so a different encoder gets its own cache.

```bash
python -m src.cli train --task caption --config configs/caption.yaml
python -m src.cli eval --task caption --checkpoint checkpoints/caption/best.pt --split test --out-dir results/cub_encoder [--beam-size 3]
```

If `--beam-size` is not given, it uses `decode.beam_width` from the config, or 3.

Evaluation writes `caption.json` (corpus metrics) and `caption_predictions.json` (per-image caption and sentence scores) to `--out-dir` (default `results/`), plus attention figures for the 4 best and 4 worst images by BLEU-4 in `outputs/attention/<experiment>_<split>/`. `notebooks/caption_analysis.ipynb` analyzes good and bad examples and links caption errors to classification errors.

### 7.6 Predict on one image

```bash
python -m src.cli predict --task colorization --checkpoint checkpoints/colorization/best.pt --image bird.jpg [--out outputs/predict/bird_color.png]
python -m src.cli predict --task caption --checkpoint checkpoints/caption/best.pt --image bird.jpg [--beam-size 3]

# all three models at once: top-k species, caption and colorized image (saved with a JSON summary in outputs/predict/)
python -m src.cli predict --task all --image bird.jpg
```

`--task all` uses `checkpoints/cls_transfer_tuned/best.pt`, `checkpoints/colorization/best.pt` and `checkpoints/caption/best.pt` by default. Override them with `--cls-checkpoint`, `--color-checkpoint` and `--caption-checkpoint`.

### 7.7 Benchmarks

Zero-shot baselines on the same 5,794 test images, scored with the same code as `eval`. Model weights download from Hugging Face on first use:

```bash
python -m src.cli benchmark --task classification                      # CLIP ViT-B/32 -> results/benchmark_cls_clip-vit-base-patch32.json
python -m src.cli benchmark --task caption                             # BLIP base     -> results/benchmark_caption_blip-image-captioning-base.json
python -m src.cli benchmark --task caption --prompt "this bird has"    # BLIP prompted -> ..._prompted.json
python -m src.cli benchmark --task colorization --model siggraph17     # Zhang et al. 2017 -> results/benchmark_color_siggraph17.json
python -m src.cli benchmark --task colorization --model eccv16         # Zhang et al. 2016
python -m src.cli benchmark --task colorization --model gray           # no color at all: the floor for PSNR / MAE / SSIM
python -m src.visualization.color_comparison                           # side-by-side figure -> results/figures/
```

`--model` takes any compatible Hugging Face id. `--beam-size` (default 3) and `--batch-size` are also available. Results are in section 13.6.

### 7.8 Recommended order to reproduce everything

```bash
# data and EDA
python -m src.cli prepare-data
python -m src.data.eda
python -m src.visualization.plots

# Task 1: baselines, tuning, then retraining with the tuned parameters
# (cls_transfer_tuned also produces the encoder used by Tasks 2 and 3)
python -m src.cli train --task classification --config configs/cls_scratch.yaml
python -m src.cli train --task classification --config configs/cls_transfer.yaml
python -m src.cli tune --task classification --model scratch
python -m src.cli tune --task classification --model transfer
python -m src.cli train --task classification --config configs/cls_scratch.yaml --set train.lr=0.003 train.weight_decay=0.001 "data.aug.crop_scale=[0.35,1.0]" experiment=cls_scratch_tuned train.checkpoint_dir=checkpoints/cls_scratch_tuned
python -m src.cli train --task classification --config configs/cls_transfer_tuned.yaml
python -m src.cli eval --task classification --checkpoint checkpoints/cls_scratch/best.pt
python -m src.cli eval --task classification --checkpoint checkpoints/cls_scratch_tuned/best.pt
python -m src.cli eval --task classification --checkpoint checkpoints/cls_transfer_resnet50/best.pt
python -m src.cli eval --task classification --checkpoint checkpoints/cls_transfer_tuned/best.pt
python -m src.cli gradcam --task classification --checkpoint checkpoints/cls_scratch/best.pt
python -m src.cli gradcam --task classification --checkpoint checkpoints/cls_transfer_tuned/best.pt

# Task 2: colorization on the Task 1 encoder
python -m src.cli train --task colorization --config configs/colorization.yaml
python -m src.cli train --task colorization --config configs/colorization.yaml --set train.freeze_backbone_epochs=-1 train.checkpoint_dir=checkpoints/colorization_frozen experiment=colorization_frozen
python -m src.cli eval --task colorization --checkpoint checkpoints/colorization/best.pt --out-dir results/cub_encoder/finetuned
python -m src.cli eval --task colorization --checkpoint checkpoints/colorization_frozen/best.pt --out-dir results/cub_encoder/frozen

# Task 3: captioning on the frozen Task 1 encoder
python -m src.cli train --task caption --config configs/caption.yaml
python -m src.cli eval --task caption --checkpoint checkpoints/caption/best.pt --out-dir results/cub_encoder

# benchmarks, report figures, tests
python -m src.cli benchmark --task classification
python -m src.cli benchmark --task caption
python -m src.cli benchmark --task caption --prompt "this bird has"
python -m src.cli benchmark --task colorization --model siggraph17
python -m src.cli benchmark --task colorization --model eccv16
python -m src.cli benchmark --task colorization --model gray
python -m src.visualization.color_comparison
python -m src.cli figures
python -m pytest tests -v
```

**ImageNet-encoder baselines (optional).** The comparison rows in sections 13.3 and 13.4 come from the same configs with the encoder taken straight from ImageNet instead of from Task 1:

```bash
python -m src.cli train --task caption --config configs/caption.yaml --set model.encoder.pretrained=true model.encoder.backbone_checkpoint=null train.checkpoint_dir=checkpoints/caption_imagenet
python -m src.cli eval --task caption --checkpoint checkpoints/caption_imagenet/best.pt --out-dir results
python -m src.cli train --task colorization --config configs/colorization.yaml --set model.encoder.pretrained=true model.encoder.backbone_checkpoint=null train.checkpoint_dir=checkpoints/colorization_imagenet
python -m src.cli eval --task colorization --checkpoint checkpoints/colorization_imagenet/best.pt --out-dir results/finetuned
python -m src.cli train --task colorization --config configs/colorization.yaml --set model.encoder.pretrained=true model.encoder.backbone_checkpoint=null train.freeze_backbone_epochs=-1 train.checkpoint_dir=checkpoints/colorization_frozen_imagenet experiment=colorization_frozen
python -m src.cli eval --task colorization --checkpoint checkpoints/colorization_frozen_imagenet/best.pt --out-dir results/frozen
```

### 7.9 Report figures

```bash
python -m src.cli figures [--checkpoints checkpoints] [--eval-dir outputs/eval] [--tuning-dir outputs/tuning] [--results-dir results] [--out-dir outputs/figures]
```

Builds every figure below from files that `train`, `eval`, `tune` and `benchmark` already saved, so it needs no dataset, GPU or model weights:

| Figure | Built from |
|---|---|
| `training_curves_{classification,colorization,caption}.png`: train (dashed) vs validation (solid) loss and accuracy / MAE, every run of the task overlaid | `checkpoints/*/history.json` |
| `confusion_<run>.png`: row-normalized 200×200 confusion matrix | `outputs/eval/*/confusion.npy` |
| `cls_test_metrics.png`: scratch and transfer (baseline and tuned) vs zero-shot CLIP on test accuracy, top-5, macro precision / recall / F1 | `outputs/eval/*/metrics.json`, `results/benchmark_cls_*.json` |
| `tuning_<search>.png`, one per folder in `outputs/tuning/`: best validation accuracy so far, grid vs random, per trial and per minute | `outputs/tuning/*/*/results.json` |

---

## 8. Configuration files

Every run is described by a YAML file in `configs/`. Command line options override values in the file.

Each task config starts with `base: base.yaml` and lists only what it changes. Keys are deep-merged over `configs/base.yaml`, which holds the shared seed, validation split, image size and tracking settings, so every task trains and evaluates on the same split.

Example (`configs/cls_transfer.yaml`):

```yaml
base: base.yaml
experiment: cls_transfer_resnet50

data:
  batch_size: 32
  aug:
    crop_scale: [0.5, 1.0]
    rotation: 10
    brightness: 0.2
    contrast: 0.2
    saturation: 0.1

model:
  encoder:
    name: resnet50
    pretrained: true
  head:
    dropout: 0.3

train:
  epochs: 30
  optimizer: adamw
  lr: 0.001
  weight_decay: 0.01
  label_smoothing: 0.1
  scheduler: cosine
  warmup_epochs: 2
  early_stopping_patience: 8
  freeze_backbone_epochs: 3     # head only for 3 epochs, then fine-tune the backbone
  backbone_lr_mult: 0.1         # backbone lr = lr * 0.1
  checkpoint_dir: checkpoints/cls_transfer_resnet50
```

The resolved config is saved as `config.yaml` next to each checkpoint, and `eval` / `predict` read it from there by default.

---

## 9. Experiment tracking

Tool: **MLflow** (set `tracking.backend: wandb` to use Weights & Biases instead). Every run logs hyperparameters, train/validation loss and metric curves, and checkpoint references.

```bash
# MLflow
mlflow ui --port 5000
# then open http://localhost:5000
```

All runs are logged to the `pixels-to-language` MLflow experiment (local store `mlflow.db` / `mlruns/`). Each run is named after its config's `experiment` (for example `cls_transfer_resnet50`, `colorization_unet_resnet50`, `caption_attn_lstm_resnet50`), and colorization and captioning eval runs add an `_eval_<split>` suffix (classification test metrics are saved to `outputs/eval/` instead), so runs can be filtered and compared in the UI. Screenshots are in the report.

---

## 10. Hyperparameter tuning

- **Tuned parameters:** scratch: learning rate, weight decay, random-crop scale. Transfer: learning rate, backbone LR multiplier, weight decay.
- **Methods:** grid search and random search with matching budgets (same number of trials and epochs).
- **Comparison:** best validation score reached, number of trials, and total time for each method. Results are in `outputs/tuning/scratch/` and `outputs/tuning/transfer/` (`comparison.csv`, `best_params.json`, per-method `results.json`) and section 13.2. `outputs/tuning/transfer_space1/` holds an earlier transfer search over learning rate, weight decay and crop scale: the space in `cls_search.yaml`, applied to `cls_transfer.yaml`.
- **Search spaces:** `configs/tuning/cls_search.yaml` (scratch) and `configs/tuning/cls_transfer_search.yaml` (transfer).

---

## 11. Explainability (Grad-CAM)

Grad-CAM highlights the image regions that most influenced a prediction. We generate heatmaps for both **correct** and **misclassified** test images, for both the scratch CNN and the tuned transfer ResNet-50, and look for patterns (for example, the model attending to the background instead of the bird). Outputs are saved to `outputs/gradcam/cls_scratch_test/` and `outputs/gradcam/cls_transfer_tuned_test/`, and the analysis is in the report.

---

## 12. Evaluation metrics

| Task | Metric | What it measures |
|---|---|---|
| Classification | Accuracy (top-1, top-5) | fraction of images with the right species |
| | Precision / Recall / F1 (macro) | per-class quality averaged over species; useful because classes are small |
| | Confusion matrix | which species get confused with which |
| Colorization | PSNR | pixel-level fidelity in RGB (higher is better) |
| | MAE | mean absolute error in RGB |
| | SSIM | structural similarity (luminance, contrast, structure) |
| Captioning | BLEU-1..4 | n-gram overlap with the reference captions |
| | ROUGE-L | longest common subsequence overlap |

Colorization metrics are computed in RGB [0, 1] after converting the prediction back from LAB. Captioning is scored against all ten references per image.

---

## 13. Results


### 13.1 Classification (test set, 5,794 images)

| Model | Best val accuracy | Top-1 | Top-5 | Macro F1 |
|---|---|---|---|---|
| Scratch CNN, baseline | 0.516 | 0.538 | 0.772 | 0.533 |
| Scratch CNN, tuned | 0.492 | 0.523 | 0.764 | 0.518 |
| ResNet-50 transfer, baseline | 0.764 | 0.780 | 0.945 | 0.780 |
| **ResNet-50 transfer, tuned (final)** | **0.801** | **0.825** | **0.954** | **0.825** |

"Tuned" means retrained for the full schedule with the best parameters from section 13.2. Tuning helps the transfer model by 4.5 points top-1. It does not help the scratch CNN, which loses 1.5 points, so the baseline stays the better scratch model.

### 13.2 Tuning comparison (12 trials × 6 epochs per method, validation set)

| Model | Method | Best val accuracy | Mean val accuracy | Time to best (min) | Total time (min) |
|---|---|---|---|---|---|
| Scratch CNN | Grid search | 0.081 | 0.056 | 20.8 | 27.5 |
| Scratch CNN | Random search | 0.081 | 0.057 | 6.7 | 26.7 |
| ResNet-50 transfer, first space | Grid search | 0.694 | 0.586 | 26.1 | 28.5 |
| ResNet-50 transfer, first space | Random search | 0.686 | 0.561 | 21.7 | 28.5 |
| ResNet-50 transfer, final space | Grid search | 0.671 | 0.465 | 25.7 | 28.0 |
| ResNet-50 transfer, final space | **Random search** | **0.732** | 0.418 | 13.8 | 27.4 |

The first transfer space covers learning rate, weight decay and crop scale, with the backbone multiplier fixed at 0.1. The final space replaces crop scale with the backbone multiplier.

| Model | Best parameters | Found by |
|---|---|---|
| Scratch CNN | lr 0.003, weight decay 0.001, crop scale [0.35, 1.0] | grid (tied with random) |
| ResNet-50 transfer | lr 0.000811, backbone multiplier 1.0, weight decay 0.000458 | random |

**Transfer.** In the final space random search wins clearly and reaches its best trial in about half the time. Its winning backbone multiplier (1.0) and weight decay are not on the grid at all.

**Scratch.** The two methods tie, and random search gets there after 3 trials instead of 9. The search is a weak guide here, though: 5 of the 6 trial epochs are learning-rate warm-up, and the CNN only reaches 8% validation accuracy, against about 50% after 80 epochs. The trials reward whatever learns fastest at the start, which probably explains why the winner does not beat the baseline over the full schedule.

### 13.3 Colorization (test set, 5,794 images)

| Encoder weights | Encoder during training | PSNR (dB) ↑ | MAE ↓ | SSIM ↑ | Median chroma ratio ↑ | Washed-out ↓ |
|---|---|---|---|---|---|---|
| **Task 1 encoder, tuned** | **frozen 3 epochs, then fine-tuned (final)** | 24.39 | 0.0445 | **0.930** | 0.73 | 21.8% |
| Task 1 encoder, tuned | frozen | 24.23 | 0.0452 | 0.928 | 0.73 | 21.7% |
| Task 1 encoder, before tuning | frozen 3 epochs, then fine-tuned | 24.35 | 0.0446 | **0.930** | **0.74** | 21.3% |
| Task 1 encoder, before tuning | frozen | 24.23 | 0.0450 | 0.928 | 0.73 | 21.8% |
| ImageNet only (baseline) | frozen 3 epochs, then fine-tuned | **24.40** | **0.0443** | **0.930** | 0.72 | 22.0% |
| ImageNet only (baseline) | frozen | 24.32 | 0.0445 | 0.929 | **0.74** | **18.9%** |

All six use the same U-Net decoder on a ResNet-50 and the same config, except for where the encoder weights come from (`model.encoder.backbone_checkpoint`) and `train.freeze_backbone_epochs`. They are evaluated on the official test split in RGB [0, 1]. Chroma ratio is the predicted / true mean ab saturation per image (images that are almost grey in reality are excluded). Washed-out is the share of images whose ratio falls below 0.5.

**Fine-tuned vs frozen.** With the tuned Task 1 encoder, fine-tuning gains 0.15 dB PSNR and has lower error on 52% of individual images. With a U-Net decoder and skip connections, frozen features are already nearly enough, so fine-tuning buys little.

**Task 1 encoder vs ImageNet only.** After fine-tuning the two are tied (0.01 dB apart, and each wins on about half of the images). Frozen, the Task 1 encoder is 0.09 dB behind. A possible reason is that species training specializes the features and drops some general information that colorization can use, which fine-tuning then recovers. These differences are small and come from a single seed.

All models still under-saturate, the usual result of a regression loss on ab. See `notebooks/colorization_analysis.ipynb` for distributions and failure cases.

### 13.4 Captioning (test set, 5,794 images, beam size 3)

| Frozen encoder | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | Distinct captions |
|---|---|---|---|---|---|---|
| **Task 1 encoder, tuned (final)** | **0.924** | **0.839** | **0.754** | **0.674** | **0.752** | **217** |
| Task 1 encoder, before tuning | 0.922 | 0.837 | 0.751 | 0.672 | 0.751 | 197 |
| ImageNet only (baseline) | 0.923 | 0.834 | 0.745 | 0.662 | 0.747 | 177 |

Decoder: LSTM with additive attention. Scores are corpus BLEU against all ten references per image. They are high partly because CUB captions follow a few templates, and ten references make generic captions score well.

BLEU-4 and caption variety both rise as the encoder gets better at classification, but the gains are small: 1.2 points of BLEU-4 from ImageNet only to the tuned encoder, of which 0.3 come from tuning the classifier. That fits what the encoder learned in Task 1, since telling 200 species apart depends on the same parts the captions describe (wings, belly, crown). The output is still template-heavy: the three most common captions ("this bird has wings that are brown/black and has a white/yellow belly") cover 44% of predictions. See `notebooks/caption_analysis.ipynb`.

### 13.5 Final selected models

All three tasks share one encoder: the tuned ResNet-50 fine-tuned on CUB in Task 1.

| Task | Model | Why |
|---|---|---|
| Classification | ResNet-50 transfer, tuned (`cls_transfer_tuned`) | Highest validation accuracy. On test, +4.5 points top-1 over the untuned transfer model and +29 over the best scratch CNN: ImageNet pretraining supplies features that about 5,000 training images cannot teach from scratch |
| Colorization | U-Net on the Task 1 encoder, frozen 3 epochs then fine-tuned | Better than keeping the encoder frozen on all three metrics, and lowest validation loss. It uses the project's shared encoder as required, and ties with the ImageNet-only baseline (0.01 dB apart) |
| Captioning | LSTM + attention on the frozen Task 1 encoder | Best on every BLEU score and ROUGE-L, the most varied captions of the three encoders, and attention gives per-word heatmaps for explanation |

### 13.6 Benchmarks

**Classification (CUB-200-2011 test set, top-1)**

| Model | Training on CUB | Input | Top-1 | Top-5 | Macro F1 | Source |
|---|---|---|---|---|---|---|
| Ours: scratch CNN | full | 224 | 0.538 | 0.772 | 0.533 | this repo |
| Ours: ResNet-50 transfer, baseline | fine-tuned | 224 | 0.780 | 0.945 | 0.780 | this repo |
| **Ours: ResNet-50 transfer, tuned** | fine-tuned | 224 | 0.825 | 0.954 | 0.825 | this repo |
| CLIP ViT-B/32, zero-shot | none | 224 | 0.529 | 0.838 | 0.506 | this repo (`benchmark --task classification`) |
| Bilinear CNN | fine-tuned | 448 | 0.841 | – | – | Lin et al., 2015 (as reported in NTS-Net) |
| ResNet-50 baseline | fine-tuned | 448 | 0.845 | – | – | reported in Yang et al., 2018 (NTS-Net) |
| NTS-Net (ResNet-50) | fine-tuned | 448 | 0.875 | – | – | Yang et al., 2018 |
| TransFG (ViT-B/16) | fine-tuned | 448 | 0.917 | – | – | He et al., 2022 |

The CLIP row was run on our exact test split and metrics, with class names in the prompt "a photo of a {species}, a type of bird." Its 52.9% matches the ~52% published for ViT-B/32. The other published rows use the same official split but are quoted from the papers. Our tuned transfer model is 2 points below the published ResNet-50 baseline (0.825 vs 0.845); before tuning the gap was 6.5 points. Input resolution is a likely reason for the rest: fine-grained methods train at 448×448, which keeps small details such as wing bars and eye rings visible, while we train at 224×224 to fit the T4 budget. Fine-tuning beats zero-shot CLIP by 30 points top-1, which shows how much task-specific training matters for fine-grained species.

**Captioning (test set, 5,794 images, beam 3, all ten references per image)**

| Model | Training on CUB | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | Distinct captions |
|---|---|---|---|---|---|---|---|
| Ours: LSTM + attention (frozen Task 1 encoder) | decoder trained | **0.924** | **0.839** | **0.754** | **0.674** | **0.752** | 217 |
| BLIP base, zero-shot | none | 0.432 | 0.255 | 0.149 | 0.075 | 0.330 | 1,446 |
| BLIP base, zero-shot, prompt "this bird has" | none | 0.454 | 0.371 | 0.296 | 0.196 | 0.494 | 607 |

Both BLIP rows use `Salesforce/blip-image-captioning-base`, run through `benchmark --task caption` and scored with exactly the same cleaning, references and BLEU / ROUGE-L code as our model. Unprompted, BLIP writes COCO-style scene captions ("a small bird perched on a branch of a tree"), which share little wording with CUB's part-based references, so its BLEU-4 is 0.075. Starting the caption with "this bird has" more than doubles BLEU-4 (0.196) and lifts ROUGE-L to 0.494, so phrasing explains much of the gap. BLIP still names mostly overall color ("this bird has brown feathers"), not the parts CUB annotators describe.

Our model wins clearly on every n-gram metric because it learned CUB's caption template. The trade-off is diversity: 217 distinct captions against BLIP's 1,446. High BLEU here measures matching the dataset's style more than describing each individual bird.

**Colorization (test set, 5,794 images, 224 px)**

| Model | Training on CUB | PSNR (dB) ↑ | MAE ↓ | SSIM ↑ | Median chroma ratio (1 = true saturation) | Washed-out ↓ |
|---|---|---|---|---|---|---|
| **Ours: U-Net on the Task 1 encoder** | yes | **24.39** | **0.0445** | **0.930** | 0.73 | 21.8% |
| Zhang et al. 2017 (`siggraph17`, no color hints) | none | 23.70 | 0.0479 | 0.926 | **0.89** | 13.1% |
| Zhang et al. 2016 (`eccv16`) | none | 21.92 | 0.0584 | 0.915 | 1.27 | **1.5%** |
| All gray (no color predicted) | – | 22.63 | 0.0585 | 0.924 | 0.00 | 100% |

All rows use the same images, crops and metric code. The two open-source models use the authors' weights ([richzhang/colorization](https://github.com/richzhang/colorization), BSD licence), trained on ImageNet.

Our model has the lowest pixel error: +0.68 dB over Zhang et al. 2017, with lower MAE on 58% of images. It also has the advantage of training on CUB. Zhang et al. 2017 is closer to the true saturation, so our model is more accurate on average but duller.

The gray row shows how to read these numbers: predicting no color already scores 22.63 dB, so our model is 1.76 dB above the floor. The 2016 model scores below gray on PSNR because it aims for vivid colors, and a vivid wrong color costs more than no color. PSNR and SSIM alone are therefore not enough to judge colorization.

![Colorization benchmark: grayscale input, ours, Zhang 2016, Zhang 2017, ground truth](results/figures/benchmark_color_comparison.jpg)

Test images drawn at random (seed 42).

---

## 14. Trained models

All trained checkpoints: **https://drive.google.com/drive/folders/154goXbIDzcxHnKMLR9e9KCz1AepWgXgz?usp=sharing**

Download the folders into `checkpoints/`, keeping their names. Each folder holds `best.pt` (model state, config and epoch), `config.yaml`, and `history.json` (per-epoch metrics).

| Folder | Task | Description |
|---|---|---|
| `cls_scratch/` | classification | scratch CNN, baseline (`backbone_best.pt`: encoder weights only) |
| `cls_scratch_tuned/` | classification | scratch CNN with tuned parameters |
| `cls_transfer_resnet50/` | classification | pretrained ResNet-50, fine-tuned, baseline |
| `cls_transfer_tuned/` | classification | pretrained ResNet-50, fine-tuned with tuned parameters (final). Its `backbone_best.pt` is **the shared encoder that Tasks 2 and 3 load** |
| `colorization/` | colorization | U-Net on the Task 1 encoder, frozen for 3 epochs then fine-tuned (final) |
| `colorization_frozen/` | colorization | U-Net on the Task 1 encoder, frozen throughout |
| `caption/` | captioning | attention LSTM decoder on the frozen Task 1 encoder (+ `vocab.json`) (final) |
| `colorization_imagenet/` | colorization | baseline: ImageNet-only encoder, frozen for 3 epochs then fine-tuned |
| `colorization_frozen_imagenet/` | colorization | baseline: ImageNet-only encoder, frozen throughout |
| `caption_imagenet/` | captioning | baseline: decoder on the frozen ImageNet-only encoder (+ `vocab.json`) |

The commands above use these paths, e.g. `checkpoints/colorization/best.pt`. To retrain colorization or captioning you only need `cls_transfer_tuned/backbone_best.pt` from this folder. The "before tuning" colorization and captioning runs in section 13 used `cls_transfer_resnet50/backbone_best.pt`; their checkpoints were replaced by the final ones, so only their metrics are kept.

---

## 15. Reproducibility

- Seeds are fixed (default `42`) for Python, NumPy and PyTorch, and for the train/validation split and shuffling.
- Package versions are pinned in `requirements.txt`.
- Every run saves its resolved config next to its checkpoint.
- GPU nondeterminism (cuDNN, mixed precision) can cause small differences between runs.
- To reproduce a result, use the same config file and seed (section 7.8).

---

### Caption data utilities

- `src/data/caption_utils.py` splits and cleans the ten captions stored in each CUB `description` field. `extract_captions(hf_split)` returns one list of cleaned captions per image; `prepare-data` saves it as `data/processed/captions_{train,test}.json`.
- `src/data/vocab.py`: `Vocabulary.build(captions, min_frequency=3)` with `<pad>`, `<sos>`, `<eos>`, `<unk>` (IDs 0 to 3), `encode(caption, max_len)`, `decode(ids)`, and `save`/`load` as `{"itos": [...]}`, the format the captioning model loads.
- `src/data/caption_dataset.py`: `CaptionDataset(hf, indices, captions, vocab, transform, max_len=30)` gives one item per image-caption pair as `(image, caption_ids, length)`. Images are decoded one at a time; `captions` is the per-row list from `extract_captions` or `load_captions`.
- `src/data/collate.py`: `caption_collate` pads a batch and returns `(images, captions, lengths, mask)`.
- `src/data/caption_stats.py`: counts, caption length distribution (percentiles and histogram) and vocabulary size, for the report.

After `python -m src.cli prepare-data`, inspect the corpus with:

```bash
python -m src.data.caption_stats data/processed/captions_train.json --out data/processed/caption_stats.json
```

Each module has a smoke test on fake data: `python -m src.data.vocab`, `src.data.caption_dataset`, `src.data.collate`.
