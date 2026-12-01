# Final CNN (frozen 2026-12-01)

This is the CNN carried into the comparison with the random forest. Tuning is paused. Reopen it only for a reason that does not come from these scores (for example a feature the random forest shows matters), with settings fixed before running, 3 seeds to screen, 6 to confirm, and a bar of 0.03 over the number below.

## Setting

`notebooks/cnn_kfold.ipynb` at `CODE_VERSION = "2026-11-29a"`, defaults except `BOX_ONLY = True`:

| Setting | Value |
|---|---|
| Folds | `kfold5_week_season` (whole weeks held out) |
| Test set | the 53 regions of `week_season_701515`, left out, never scored |
| Regions scored | 299 in 33 weeks (184 herring, 115 salmon) |
| Window | `CROP_ROWS = (128, 384)`, `CROP_PINGS = (16, 48)` (about 29 m x 6 min) |
| Channels | sv67, sv125, diff (125 minus 67 kHz) |
| dB ranges | Sv (-75, -20), diff (-20, 20), resized to 224 x 224 |
| Variation | `BOX_ONLY = True`: every pixel outside DFO's box set to the floor |
| Model | ResNet18, ImageNet weights, all layers trained, new 2 class head |
| Training | Adam, LR 1e-4, weight decay 1e-4, batch 32, fixed 7 epochs, last epoch scored |
| Seeds | 42, 43, 44, 45, 46, 47 |

Runs in `data/processed/cnn_kfold_runs.csv`: change `box_only` (2026-11-30 23:52, seeds 42 to 44) and `box_only (seeds 45-47)` (2026-12-01 04:14).

## Result (validation folds, mean of 6 seeds)

| | Pooled macro F1 | AUC | Errors per seed |
|---|---|---|---|
| CNN box_only | **0.833** (seeds 0.792 to 0.874) | 0.916 | 47 (36 to 57) |
| CNN baseline (no variation) | 0.819 | 0.895 | |
| 67 kHz mean Sv threshold (window mean) | 0.860 | 0.940 | 40 |

Paired week bootstrap, 95%:

- box_only minus threshold: -0.026 (-0.059 to +0.015)
- baseline minus threshold: -0.040 (-0.073 to -0.005)
- box_only minus baseline: +0.014 (-0.013 to +0.046)

Per seed on average, box_only calls 160 of 184 herring and 92 of 115 salmon correctly. 211 regions are right in all 6 seeds, 13 wrong in all 6, and 75 change with the seed.

## Caveats

- 7 epochs was the median best epoch of the baseline's five folds, so the scored folds had a small say in it.
- box_only was the best of 11 variations on the same folds, so 0.833 is more likely a little high than low.
- Differences under about 0.03 cannot be resolved with 33 weeks.

## Why it stopped here

11 variations (augmentation, test time shifts, freezing, lower backbone learning rate, no diff channel, lower floor, dB jitter, box only, depth input), day folds and 6 seeds. None beat the threshold. Exploratory work found that mean Sv inside the box (0.881) carries most of the signal and background level adds little once that is used (`scripts/background_test.py`).
