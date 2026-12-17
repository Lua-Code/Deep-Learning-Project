# Caption Evaluation & Attention Heatmaps (Madonna Emad)

Scores the trained captioning model on CUB-200 using BLEU-1..4 and ROUGE-L, and saves per-word attention heatmaps over the bird images.

## Files

| File | What it does |
|---|---|
| `src/evaluation/caption_metrics.py` | Corpus BLEU-1..4 (unsmoothed) and ROUGE-L (max LCS F1 over the 10 references per image), plus smoothed per-image `sentence_scores` for ranking examples |
| `src/visualization/attention_visualize.py` | `visualize_caption_attention` — skips special tokens (`<pad>`, `<sos>`, `<eos>`, `<unk>`), reshapes attention weights, upsamples them to image size, and overlays per-word heatmaps |
| `src/evaluation/caption_eval.py` | CLI handler `run_caption_eval` (`eval --task caption`): generates captions with `model.generate(..., return_attention=True)`, runs metrics, saves JSONs and figures, and logs to MLflow |
| `notebooks/caption_analysis.ipynb` | Looks at test score distributions, best/worst captions with attention maps, and how caption errors compare to classification errors |

## Inputs and outputs

- **Inputs:**
  - `checkpoints/caption/best.pt` with `config.yaml` and `vocab.json` beside it (`model.generate` must support `return_attention=True`).
  - Reference captions from `data/processed/captions_{train,test}.json` (or loaded directly from the Hugging Face split).
- **Outputs:**
  - `results/caption.json` — corpus BLEU-1..4, ROUGE-L, and run info
  - `results/caption_predictions.json` — per-image `index`, `label`, `prediction`, and sentence scores
  - `outputs/attention/<experiment>_<split>/` — attention heatmaps for the 4 best and 4 worst captions by BLEU-4

## Commands

```bash
# Run caption evaluation on the test split
python -m src.cli eval --task caption --checkpoint checkpoints/caption/best.pt --split test --beam-size 3

# Offline self-tests (no dataset or checkpoint needed)
python -m src.evaluation.caption_metrics
python -m src.visualization.attention_visualize
```
