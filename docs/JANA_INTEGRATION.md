# Jana Mohamed — Colorization evaluation integration

## Prerequisites
- Merge or check out Jana Tamer's `colorization` branch (PR #6): it adds `src/data/colorization_dataset.py`, `src/models/colorizer.py`, `src/training/color_trainer.py`, and a populated `configs/colorization.yaml`.
- Work in your own branch. These drop-in files are designed for the interfaces inspected in PR #6, not for `main` before it is merged.
- Install the project requirements and `pytest` (`python -m pip install pytest`).
- Have a genuine trained checkpoint from `checkpoints/colorization/best.pt` for full test evaluation. No test metrics can be reported before that file exists.

## Integration with `src/cli.py`
Add this handler below the classification eval handler (do not replace other handlers):

```python
@handler("eval", "colorization")
def eval_color(args) -> None:
    from src.evaluation.color_eval import run_color_eval
    run_color_eval(args)
```

No new command-line arguments are needed; `eval` already accepts `--checkpoint`, `--config`, `--split`, and `--out-dir`.

## Commands

```bash
python -m pip install pytest
python -m pytest tests/test_metrics.py tests/test_datasets.py tests/test_models.py -q
python -m src.cli eval --task colorization --config configs/colorization.yaml --checkpoint checkpoints/colorization/best.pt --split test
```

The eval command writes `results/colorization.json`, `results/colorization_per_image.json`, and `outputs/colorization/<experiment>_<split>_grid.png`. It logs all three dataset-wide metrics and figure artifacts to the configured tracker.

## Important README fixes
- `cd Deep-Learning-Project` after cloning (not `cd project`).
- Remove example commands with a nonexistent `--resume` CLI flag. The color trainer uses `train.resume` inside the config (`--set train.resume=true`).
- Use `python -m src.cli tune --search configs/tuning/cls_search.yaml --methods grid random` rather than `--method`.
- Use `python -m src.cli gradcam --task classification --checkpoint <path> --n 8 --out-dir outputs/gradcam`, rather than `--num-images` or `--out`.
- Use `--checkpoint` explicitly in every eval example.
- Document that colorization code resides in PR #6 until it merges. The `main` branch has an empty `configs/colorization.yaml` as of review.

## Metrics conventions
- Metrics compare predicted vs actual RGB on `[0,1]`, *after* combining L and ab channels.
- MAE/PSNR/SSIM are computed per image, then averaged. This matters for PSNR.
- PSNR for an identical image is mathematically infinite and is represented as JSON `null` (not a finite score). The MLflow entry is omitted when the aggregate is infinite.
- The grid shows neutral `ab = 0` reconstructed through the same Lab-to-RGB conversion, predicted RGB, and reference RGB.
- The report should use only true held-out test scores, and should distinguish frozen and fine-tuned checkpoints.

## Git workflow

```bash
git switch -c jana-mohamed/colorization-eval
git status
git add src/evaluation/color_metrics.py src/evaluation/color_eval.py src/visualization/color_visualize.py tests docs/JANA_INTEGRATION.md
git commit -m "feat(colorization): add RGB metrics, evaluation, visualizations and smoke tests"
git push -u origin jana-mohamed/colorization-eval
```

Remember to add the CLI handler and its file to your commit after Tamer's PR is merged; ask Kevin for review. The original README and other team files should be updated in small separate commits after verifying current changes.
