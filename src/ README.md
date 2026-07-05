# lightcurve-cnn

Classifying Kepler exoplanet candidates from raw light curves with a 1D convolutional neural network.

![Phase-folded light curve](figures/fold_one_demo.png)

## Overview

NASA's Kepler mission produced thousands of Kepler Objects of Interest (KOIs) — transit-like
dips in stellar brightness that are eventually labeled **CONFIRMED** (a real planet) or
**FALSE POSITIVE** (eclipsing binaries, instrument artifacts, etc.). This project trains a
small 1D CNN in PyTorch to make that call directly from the raw photometric signal.

It is a deliberate companion to my earlier project
[exoplanet-triage](https://github.com/Husnain987/exoplanet-triage), which classifies the same
KOIs from engineered tabular features with XGBoost. Same problem, two paradigms:
hand-crafted features vs. representation learning from raw signal.

## Results

Held-out test set of 490 KOIs (star-grouped split — see Leakage below):

| Model | Macro F1 | PR-AUC |
|---|---|---|
| Dummy (majority class) | 0.386 | — |
| Logistic regression (201-bin vector) | 0.636 | 0.537 |
| **1D CNN (this project)** | **0.800** | **0.843** |

The CNN recovers 93% of confirmed planets (recall 0.93) at 0.67 precision, and holds
0.95 precision on false positives. For reference, my exoplanet-triage XGBoost reaches
0.83 macro F1 on the same catalog — but from a richer, hand-engineered feature set, so the
comparison is a paradigm contrast rather than a head-to-head: a 15K-parameter CNN gets
within a few points using nothing but the folded light curve.

![Confusion matrix](figures/confusion_matrix.png)

## Method

Following the "global view" methodology of Shallue & Vanderburg (2018):

1. **Catalog** — KOI dispositions, orbital periods, and transit epochs pulled from the
   NASA Exoplanet Archive TAP API. CANDIDATEs excluded (unresolved labels); periods capped
   at 100 days (longer-period KOIs transit too few times to phase-fold cleanly).
2. **Light curves** — long-cadence Kepler photometry for 2,474 KOIs downloaded from MAST
   via `lightkurve`, stitched across quarters. The downloader is resumable via a manifest.
3. **Preprocessing** — each light curve is flattened (removing stellar variability),
   phase-folded on the known period and epoch (stacking all transits), median-binned to a
   fixed 201-point vector, and normalized so baseline ≈ 0 and transit depth = −1. The
   normalization forces the model to learn transit *shape* rather than depth.
4. **Model** — a small AstroNet-style 1D CNN (three Conv1d/ReLU/MaxPool blocks,
   global average pooling, ~15K parameters), trained with class-weighted
   `BCEWithLogitsLoss`, Adam, and early stopping on validation loss. CPU-trainable
   in minutes.

![Global view](figures/global_view_demo.png)

## Leakage discipline

One star can host multiple KOIs whose light curves are nearly identical. All splits
(train/val/test) are therefore grouped by star ID (`kepid`) with `GroupShuffleSplit`,
and the training script asserts zero star overlap between splits. Scaling statistics
and class weights are computed on the training split only.

## Error analysis

![Misclassified examples](figures/misclassified.png)

Most errors are false positives with planet-like U-shaped folds and shallow transits
where the binned view carries limited signal.

## Limitations

- Trained only on KOIs with periods ≤ 100 days; performance on long-period candidates is untested.
- Uses only the "global view"; Shallue & Vanderburg's full model adds a zoomed "local view"
  of the transit, which materially improves separation of V-shaped eclipsing binaries.
- Labels are the current cumulative KOI dispositions and inherit any errors in them.

## Reproducing

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install torch lightkurve pandas numpy scikit-learn matplotlib

python src/download_koi.py          # KOI catalog from the Exoplanet Archive
python src/sample_koi.py            # stratified 2,500-KOI sample, period ≤ 100 d
python src/download_lightcurves.py  # resumable MAST download (several hours)
python src/build_dataset.py         # fold + bin everything into X.npy / y.npy
python src/baselines.py             # dummy + logistic regression
python src/train.py                 # CNN with early stopping
python src/evaluate.py              # test-set metrics + figures
```

## Reference

Shallue, C. J., & Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning: A
Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90.*
The Astronomical Journal, 155(2), 94.